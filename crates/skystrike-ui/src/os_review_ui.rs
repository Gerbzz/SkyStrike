//! Clean-room pure-Rust port of OpenSky's action-review verification engine and floating
//! review card (`opensky/app/controls/review.js` + `review.css`, plus the framing and
//! read-to-end scroll contract from `review-preload.js`).
//!
//! Three cohesive layers:
//! 1. **Visual verification**: patch comparison ([`patch_matches`]), multi-frame movement
//!    tracking ([`MovementTracker`]), typed-text verification ([`left_text`]), small-change
//!    detection ([`small_change`]), and preview cropping ([`picture_of`]).
//! 2. **Sans-IO review session** ([`ReviewSession`]): enforces single-active-prompt gating,
//!    anti-accidental-click settle delay (`400 ms`), key-repeat guard (`1000 ms`), read-to-end
//!    scroll unlocking, spoken-only voice-allow restrictions, timeout (`24 s`), and work-area
//!    placement ([`compute_review_placement`]).
//! 3. **`egui` review card UI** ([`show_review_card`], [`show_review_session`],
//!    [`show_review_card_area`]): PWDS 2026 Dark-Studio / Light translucent card styled from
//!    [`crate::theme::Palette`] with exact `review.css` metrics, marker-centered preview ring,
//!    live mic waveform, scrollable details gate, and accessible action buttons.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use egui::{
    Align, Color32, ColorImage, CornerRadius, Frame, Id, Key, Layout, Margin, Order, Pos2, Rect,
    RichText, ScrollArea, Sense, Shadow, Stroke, StrokeKind, TextureHandle, TextureOptions, Theme,
    Ui, Vec2,
};
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::theme::{Palette, font_body, font_semibold, palette};

// ============================================================================
// Constants — visual comparison & preview cropping (`review.js` + `map.js`)
// ============================================================================

/// OpenSky normalized coordinate space denominator (`0..=1000`).
pub const COORD_SCALE: f64 = 1000.0;

/// Extra pixel border included around a focused area to capture focus rings or warnings.
pub const PATCH_EDGE_PX: u32 = 4;

/// Default patch size around a click point (`opensky/app/controls/map.js`).
pub const CLICK_PATCH: PixelSize = PixelSize {
    width: 240,
    height: 108,
};

/// Exclusion region size around a click point where hover highlights may occur.
pub const BESIDE_PATCH: PixelSize = PixelSize {
    width: 360,
    height: 108,
};

/// Fallback control-interior spot size when no bounding box is available.
pub const SMALL_SPOT: PixelSize = PixelSize {
    width: 32,
    height: 16,
};

/// Small-change pixel tolerance (covers a blinking caret or JPEG shimmer on a small box).
pub const FEW_PIXELS: usize = 78;

/// Upper bound on differing pixels tolerated by [`patch_matches`].
pub const PATCH_DIFF_LIMIT_MAX: usize = 320;

/// Fraction of patch pixels tolerated as differing by [`patch_matches`].
pub const PATCH_DIFF_FRACTION: f64 = 0.003;

/// Maximum fraction of interior spot pixels tolerated when no `area` is specified.
pub const SPOT_DIFF_FRACTION: f64 = 0.05;

/// RGB Manhattan distance above which two pixels are considered different.
pub const PIXEL_DIFF_THRESHOLD: u16 = 84;

/// RGB Manhattan distance above which a pixel counts as moving between consecutive frames.
pub const MOVEMENT_GAP_THRESHOLD: u16 = 8;

/// Block edge length (px) used to bucket moved pixels in [`MovementTracker`].
pub const MOVEMENT_BLOCK: u32 = 8;

/// Minimum number of lively 3-frame rounds before [`MovementTracker`] reports moving regions.
pub const MOVEMENT_LIVELY_ROUNDS: u32 = 3;

/// Maximum tolerated calm rounds (`rounds - lively`) before declaring the region at rest.
pub const MOVEMENT_MAX_CALM_GAP: u32 = 1;

/// Maximum preview width (px) when cropping a landscape `copy_region`.
pub const COPY_PREVIEW_MAX_WIDTH: u32 = 320;

/// Maximum preview height (px) when cropping a portrait/square `copy_region`.
pub const COPY_PREVIEW_MAX_HEIGHT: u32 = 180;

/// Minimum vertical edge trim (px) for [`left_text`] when checking alphanumeric text.
pub const TEXT_TRIM_MIN_PX: u32 = 3;

/// Fractional edge trim applied to box height in [`left_text`] and `min(w, h)` in [`inside`].
pub const BOX_TRIM_FRACTION: f64 = 0.15;

// ============================================================================
// Constants — review session lifecycle (`review.js`)
// ============================================================================

/// Electron/platform global shortcut descriptor for approving or paging the review card.
pub const REVIEW_SHORTCUT_ID: &str = "CommandOrControl+Shift+Enter";

/// macOS display label for the global review shortcut.
pub const REVIEW_SHORTCUT_LABEL_MAC: &str = "⌘ ⇧ Return";

/// Windows/Linux display label for the global review shortcut.
pub const REVIEW_SHORTCUT_LABEL_OTHER: &str = "Ctrl + Shift + Enter";

/// Auto-cancel timeout (ms) for an unanswered review prompt.
pub const REVIEW_TIMEOUT_MS: u64 = 24_000;

/// Minimum elapsed time (ms) after paint before an Allow click is accepted.
pub const REVIEW_SETTLE_MS: u64 = 400;

/// Repeat-key guard window (ms) preventing held shortcut keys from approving unread text.
pub const REVIEW_REPEAT_GUARD_MS: u64 = 1_000;

/// Default placeholder height (logical px) before the card measures its content.
pub const REVIEW_DEFAULT_HEIGHT: f64 = 200.0;

/// Minimum clamped card height (logical px).
pub const REVIEW_MIN_HEIGHT: f64 = 120.0;

/// Vertical breathing room reserved inside the display work area (logical px).
pub const REVIEW_WORK_AREA_HEIGHT_MARGIN: f64 = 24.0;

/// Default vertical inset from the top edge of the work area when no anchor is supplied.
pub const REVIEW_DEFAULT_TOP_INSET: f64 = 7.0;

// ============================================================================
// Constants — layout metrics (`review.css` + `tokens.css` + `review-preload.js`)
// ============================================================================

/// Fixed review card width (`main { width: 352px }`).
pub const REVIEW_CARD_WIDTH: f32 = 352.0;

/// Header height (`header { height: 42px }`).
pub const REVIEW_HEADER_HEIGHT: f32 = 42.0;

/// Gap between header items (`header { gap: 9px }`).
pub const REVIEW_HEADER_GAP: f32 = 9.0;

/// Header left padding (`header { padding: 0 6px 0 7px }`).
pub const REVIEW_HEADER_PAD_LEFT: f32 = 7.0;

/// Header right padding (`header { padding: 0 6px 0 7px }`).
pub const REVIEW_HEADER_PAD_RIGHT: f32 = 6.0;

/// Header icon dimension (`header img { height: 28px; width: 28px }`).
pub const REVIEW_ICON_SIZE: f32 = 28.0;

/// Live voice waveform canvas width (`#wave { width: 56px }`).
pub const REVIEW_WAVE_WIDTH: f32 = 56.0;

/// Live voice waveform canvas height (`#wave { height: 26px }`).
pub const REVIEW_WAVE_HEIGHT: f32 = 26.0;

/// Circular stop button diameter (`.rnd { height: 30px; width: 30px }`).
pub const REVIEW_STOP_SIZE: f32 = 30.0;

/// Section top padding (`section { padding: 4px 16px 16px }`).
pub const REVIEW_SECTION_PAD_TOP: f32 = 4.0;

/// Section horizontal padding (`section { padding: 4px 16px 16px }`).
pub const REVIEW_SECTION_PAD_X: f32 = 16.0;

/// Section bottom padding (`section { padding: 4px 16px 16px }`).
pub const REVIEW_SECTION_PAD_BOTTOM: f32 = 16.0;

/// Maximum height of the scrollable details block (`#details { max-height: 160px }`).
pub const REVIEW_DETAILS_MAX_HEIGHT: f32 = 160.0;

/// Inner picture well width (`352 - 16 * 2`).
pub const REVIEW_PICTURE_WIDTH: f32 = REVIEW_CARD_WIDTH - REVIEW_SECTION_PAD_X * 2.0;

/// Picture well height (`#picture { height: 104px }`).
pub const REVIEW_PICTURE_HEIGHT: f32 = 104.0;

/// Space below the picture well (`#picture { margin-bottom: 14px }`).
pub const REVIEW_PICTURE_MARGIN_BOTTOM: f32 = 14.0;

/// Target ring border thickness (`#ring { border: 3px solid }`).
pub const REVIEW_RING_BORDER_WIDTH: f32 = 3.0;

/// Target ring outer contrast halo thickness (`box-shadow: 0 0 0 2px`).
pub const REVIEW_RING_OUTER_SHADOW_WIDTH: f32 = 2.0;

/// Minimum ring edge dimension (px) from `review-preload.js`.
pub const REVIEW_RING_MIN_EDGE: f32 = 40.0;

/// Maximum ring edge dimension (px) from `review-preload.js`.
pub const REVIEW_RING_MAX_EDGE: f32 = 300.0;

/// Padding added around a scaled control size when sizing the target ring.
pub const REVIEW_RING_PADDING: f32 = 14.0;

/// Horizontal gap between Cancel and Allow buttons (`.two { gap: 9px }`).
pub const REVIEW_BUTTON_GAP: f32 = 9.0;

/// Minimum button height (`.btn { min-height: 36px }`).
pub const REVIEW_BUTTON_MIN_HEIGHT: f32 = 36.0;

/// Top padding on the hint caption (`#how { padding-top: 12px }`).
pub const REVIEW_HOW_PAD_TOP: f32 = 12.0;

/// Bottom tolerance (px) for considering scrollable details read (`> 2`).
pub const REVIEW_READ_BOTTOM_EPSILON: f32 = 2.0;

/// Line overlap (px) retained when paging through scrollable details (`Math.max(24, h - 24)`).
pub const REVIEW_PAGE_SCROLL_OVERLAP: f32 = 24.0;

/// Default outer corner radius (macOS `--radius-sheet: 22px`).
pub const REVIEW_SHEET_RADIUS_MAC: u8 = 22;
/// Outer corner radius on Windows (`.win --radius-sheet: 12px`).
pub const REVIEW_SHEET_RADIUS_WIN: u8 = 12;
/// Preview well corner radius (macOS `--radius-tile: 14px`).
pub const REVIEW_TILE_RADIUS_MAC: u8 = 14;
/// Preview well corner radius on Windows (`.win --radius-tile: 8px`).
pub const REVIEW_TILE_RADIUS_WIN: u8 = 8;
/// Target ring corner radius (macOS `--radius-control: 10px`).
pub const REVIEW_CONTROL_RADIUS_MAC: u8 = 10;
/// Target ring corner radius on Windows (`.win --radius-control: 6px`).
pub const REVIEW_CONTROL_RADIUS_WIN: u8 = 6;
/// Header icon corner radius (macOS `--radius-small: 6px`).
pub const REVIEW_SMALL_RADIUS_MAC: u8 = 6;
/// Header icon corner radius on Windows (`.win --radius-small: 4px`).
pub const REVIEW_SMALL_RADIUS_WIN: u8 = 4;
/// Action button corner radius (macOS `--radius-pill` clipped to half button height).
pub const REVIEW_PILL_RADIUS_MAC: u8 = 18;
/// Action button corner radius on Windows (`.win --radius-pill: 8px`).
pub const REVIEW_PILL_RADIUS_WIN: u8 = 8;

/// Returns the platform-appropriate display string for the global review shortcut.
#[must_use]
pub const fn shortcut_label(is_macos: bool) -> &'static str {
    if is_macos {
        REVIEW_SHORTCUT_LABEL_MAC
    } else {
        REVIEW_SHORTCUT_LABEL_OTHER
    }
}

/// Formats the scroll-to-read instruction shown while long details are not yet at the bottom.
#[must_use]
pub fn scroll_hint(keys: &str) -> String {
    if keys.is_empty() {
        "Scroll to the end first".to_owned()
    } else {
        format!("Scroll to the end first, or press {keys}")
    }
}

/// JavaScript-compatible `Math.round` (halfway ties round toward `+infinity`).
#[inline]
fn js_round(value: f64) -> f64 {
    (value + 0.5).floor()
}

// ============================================================================
// Errors, geometry, and RGBA frame representation
// ============================================================================

/// Errors produced when validating or decoding screenshot frames.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ReviewError {
    #[error("Cannot check the current screen.")]
    EmptyFrame,
    #[error("Invalid image dimensions: {width}x{height}.")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("RGBA buffer length mismatch: expected {expected} bytes, got {actual}.")]
    BufferLengthMismatch { expected: usize, actual: usize },
    #[error("Failed to decode preview image: {0}")]
    ImageDecode(String),
}

/// Integer pixel dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelSize {
    pub width: u32,
    pub height: u32,
}

impl PixelSize {
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Axis-aligned rectangle in integer pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl PixelRect {
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Axis-aligned rectangle in floating-point pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Point in OpenSky's normalized `0..=1000` screen coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPoint {
    pub x: f64,
    pub y: f64,
}

impl NormalizedPoint {
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Rectangle in OpenSky's normalized `0..=1000` screen coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl NormalizedRect {
    #[must_use]
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }
}

/// Target ring marker placed inside a cropped review preview image.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ReviewMarker {
    /// Target center X in cropped image pixels.
    pub x: f64,
    /// Target center Y in cropped image pixels.
    pub y: f64,
    /// Optional full-resolution control width in pixels (`0.0` when unknown).
    pub w: f64,
    /// Optional full-resolution control height in pixels (`0.0` when unknown).
    pub h: f64,
}

/// Proposed automation step being verified or reviewed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewStep {
    pub action: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub text: String,
    pub seconds: Option<u32>,
}

impl ReviewStep {
    /// Creates a minimal step with the given action name.
    #[must_use]
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            text: String::new(),
            seconds: None,
        }
    }

    /// Creates a click-family step at normalized coordinates `(x, y)`.
    #[must_use]
    pub fn click(action: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            action: action.into(),
            x,
            y,
            w: 0.0,
            h: 0.0,
            text: String::new(),
            seconds: None,
        }
    }

    /// Creates a `copy_region` step in normalized coordinates.
    #[must_use]
    pub fn copy_region(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self {
            action: "copy_region".to_owned(),
            x,
            y,
            w,
            h,
            text: String::new(),
            seconds: None,
        }
    }

    /// Returns `true` for any click action (`click`, `double_click`, `right_click`, etc.).
    #[must_use]
    pub fn is_click(&self) -> bool {
        self.action.contains("click")
    }

    /// Returns the step's target point in normalized coordinates.
    #[must_use]
    pub const fn point(&self) -> NormalizedPoint {
        NormalizedPoint {
            x: self.x,
            y: self.y,
        }
    }
}

/// Owned RGBA8 frame buffer (4 bytes per pixel, row-major, unmultiplied alpha).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaFrame {
    /// Creates a solid-filled frame with the given RGBA color.
    #[must_use]
    pub fn filled(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let count = (width as usize).saturating_mul(height as usize);
        let pixels = rgba.repeat(count);
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Wraps an existing tightly packed RGBA8 buffer after validating its byte length.
    pub fn from_rgba(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, ReviewError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(ReviewError::InvalidDimensions { width, height })?;
        if pixels.len() != expected {
            return Err(ReviewError::BufferLengthMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Decodes a PNG or JPEG byte slice into an [`RgbaFrame`] using the workspace `image` crate.
    pub fn decode(bytes: &[u8]) -> Result<Self, ReviewError> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| ReviewError::ImageDecode(e.to_string()))?
            .into_rgba8();
        let (width, height) = img.dimensions();
        if width == 0 || height == 0 {
            return Err(ReviewError::EmptyFrame);
        }
        Ok(Self {
            width,
            height,
            pixels: img.into_raw(),
        })
    }

    #[must_use]
    pub const fn size(&self) -> PixelSize {
        PixelSize {
            width: self.width,
            height: self.height,
        }
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.pixels.is_empty()
    }

    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    #[must_use]
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// Overwrites a single pixel if `(x, y)` lies inside the frame bounds.
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.pixels[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    fn clamped_rect(&self, rect: PixelRect) -> PixelRect {
        let x0 = rect.x.min(self.width);
        let y0 = rect.y.min(self.height);
        let x1 = rect.x.saturating_add(rect.width).min(self.width);
        let y1 = rect.y.saturating_add(rect.height).min(self.height);
        PixelRect {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        }
    }

    /// Crops `rect` (clamped to frame bounds).
    #[must_use]
    pub fn crop(&self, rect: PixelRect) -> Self {
        let r = self.clamped_rect(rect);
        if r.is_empty() {
            return Self {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
        }
        let mut out = Vec::with_capacity((r.width as usize) * (r.height as usize) * 4);
        let src_stride = (self.width as usize) * 4;
        let row_bytes = (r.width as usize) * 4;
        for row in r.y..(r.y + r.height) {
            let start = (row as usize) * src_stride + (r.x as usize) * 4;
            out.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }
        Self {
            width: r.width,
            height: r.height,
            pixels: out,
        }
    }

    /// Resizes the frame to `(new_width, new_height)` using triangle filtering.
    #[must_use]
    pub fn resize_to(&self, new_width: u32, new_height: u32) -> Self {
        let w = new_width.max(1);
        let h = new_height.max(1);
        if self.is_empty() {
            return Self {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            };
        }
        if let Some(src) = image::ImageBuffer::<image::Rgba<u8>, &[u8]>::from_raw(
            self.width,
            self.height,
            self.pixels.as_slice(),
        ) {
            let resized = image::imageops::resize(&src, w, h, FilterType::Triangle);
            Self {
                width: resized.width(),
                height: resized.height(),
                pixels: resized.into_raw(),
            }
        } else {
            Self {
                width: 0,
                height: 0,
                pixels: Vec::new(),
            }
        }
    }

    /// Converts this frame to an [`egui::ColorImage`] for texture upload.
    #[must_use]
    pub fn to_color_image(&self) -> ColorImage {
        ColorImage::from_rgba_unmultiplied(
            [self.width as usize, self.height as usize],
            &self.pixels,
        )
    }

    /// Computes a deterministic hash for invalidating cached `egui` textures.
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.width.hash(&mut hasher);
        self.height.hash(&mut hasher);
        self.pixels.hash(&mut hasher);
        hasher.finish()
    }
}

/// Preview image generated for a review card.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewPicture {
    pub image: RgbaFrame,
    /// Present for click actions (cropped view centered around the marker).
    /// `None` for `copy_region` (rendered whole with `contain` scaling).
    pub marker: Option<ReviewMarker>,
}

// ============================================================================
// Visual comparison helpers (`review.js` lines 17–315)
// ============================================================================

/// Returns the RGB Manhattan distance between two pixels at byte offset `idx`.
#[inline]
#[must_use]
pub fn rgb_apart(a: &[u8], b: &[u8], idx: usize) -> u16 {
    let dr = (a[idx] as i16 - b[idx] as i16).unsigned_abs();
    let dg = (a[idx + 1] as i16 - b[idx + 1] as i16).unsigned_abs();
    let db = (a[idx + 2] as i16 - b[idx + 2] as i16).unsigned_abs();
    dr + dg + db
}

/// Returns `true` when two pixels differ by more than [`PIXEL_DIFF_THRESHOLD`].
#[inline]
#[must_use]
pub fn pixel_differs(a: &[u8], b: &[u8], idx: usize) -> bool {
    rgb_apart(a, b, idx) > PIXEL_DIFF_THRESHOLD
}

/// Computes the pixel region to compare for `step`, optionally widened around `area`.
///
/// Matches `placeOf({ width, height }, step, area)` in `review.js`.
#[must_use]
pub fn place_of(
    size: PixelSize,
    step: &ReviewStep,
    area: Option<NormalizedRect>,
) -> Option<PixelRect> {
    let width = size.width as f64;
    let height = size.height as f64;
    if let Some(area) = area {
        let edge = PATCH_EDGE_PX as f64;
        let left = ((area.x * width) / COORD_SCALE).floor().sub_clamped(edge);
        let top = ((area.y * height) / COORD_SCALE).floor().sub_clamped(edge);
        let right = ((area.x + area.w) * width / COORD_SCALE).ceil() + edge;
        let bottom = ((area.y + area.h) * height / COORD_SCALE).ceil() + edge;
        let x = left.max(0.0).min(width) as u32;
        let y = top.max(0.0).min(height) as u32;
        let r = right.max(0.0).min(width) as u32;
        let b = bottom.max(0.0).min(height) as u32;
        return Some(PixelRect {
            x,
            y,
            width: r.saturating_sub(x),
            height: b.saturating_sub(y),
        });
    }
    if step.is_click() {
        Some(around(size, step.point(), CLICK_PATCH))
    } else {
        None
    }
}

trait SubClamped {
    fn sub_clamped(self, delta: f64) -> f64;
}

impl SubClamped for f64 {
    #[inline]
    fn sub_clamped(self, delta: f64) -> f64 {
        (self - delta).max(0.0)
    }
}

/// Returns a patch of `patch` size centered on normalized `point`, clamped to `size`.
///
/// Matches `around({ width, height }, { x, y }, patch)` in `review.js`.
#[must_use]
pub fn around(size: PixelSize, point: NormalizedPoint, patch: PixelSize) -> PixelRect {
    let w = patch.width.min(size.width);
    let h = patch.height.min(size.height);
    let at = |middle: f64, length: u32, most: u32| -> u32 {
        let max_start = most.saturating_sub(length) as f64;
        js_round(middle - (length as f64) / 2.0)
            .max(0.0)
            .min(max_start) as u32
    };
    PixelRect {
        x: at((point.x * size.width as f64) / COORD_SCALE, w, size.width),
        y: at((point.y * size.height as f64) / COORD_SCALE, h, size.height),
        width: w,
        height: h,
    }
}

/// Trims the edge and rounded corners off a normalized box so background pixels are excluded.
///
/// Matches `inside(size, { x, y, w, h })` in `review.js`.
#[must_use]
pub fn inside(size: PixelSize, box_rect: NormalizedRect) -> FRect {
    let width = (box_rect.w * size.width as f64) / COORD_SCALE;
    let height = (box_rect.h * size.height as f64) / COORD_SCALE;
    let trim = width.min(height) * BOX_TRIM_FRACTION;
    FRect {
        x: (box_rect.x * size.width as f64) / COORD_SCALE + trim,
        y: (box_rect.y * size.height as f64) / COORD_SCALE + trim,
        width: width - 2.0 * trim,
        height: height - 2.0 * trim,
    }
}

/// Extracts the comparison region of `frame` and optionally writes the marker offset
/// relative to the returned crop.
pub fn region(
    frame: &RgbaFrame,
    step: &ReviewStep,
    marker: Option<&mut ReviewMarker>,
    area: Option<NormalizedRect>,
) -> Result<RgbaFrame, ReviewError> {
    if frame.is_empty() {
        return Err(ReviewError::EmptyFrame);
    }
    let size = frame.size();
    let Some(place) = place_of(size, step, area) else {
        return Ok(frame.clone());
    };
    if let Some(m) = marker {
        let max_x = size.width.saturating_sub(1) as f64;
        let max_y = size.height.saturating_sub(1) as f64;
        m.x = js_round((step.x * size.width as f64) / COORD_SCALE).min(max_x) - place.x as f64;
        m.y = js_round((step.y * size.height as f64) / COORD_SCALE).min(max_y) - place.y as f64;
    }
    Ok(frame.crop(place))
}

/// Returns whether the relevant patch of `old` and `current` still matches.
///
/// Ignores small compression fluctuations and a blinking caret. When `except` is set,
/// pixels inside a [`BESIDE_PATCH`] window around that click point (relative to the
/// compared patch) are ignored so hover highlights do not count as a mismatch.
#[must_use]
pub fn patch_matches(
    old: &RgbaFrame,
    current: &RgbaFrame,
    step: &ReviewStep,
    area: Option<NormalizedRect>,
    except: Option<NormalizedPoint>,
) -> bool {
    if old.is_empty() || current.is_empty() {
        return false;
    }
    if old == current {
        return true;
    }
    let rect_a = match place_of(old.size(), step, area) {
        Some(p) => old.clamped_rect(p),
        None => PixelRect::new(0, 0, old.width(), old.height()),
    };
    let rect_b = match place_of(current.size(), step, area) {
        Some(p) => current.clamped_rect(p),
        None => PixelRect::new(0, 0, current.width(), current.height()),
    };
    if rect_a.width != rect_b.width || rect_a.height != rect_b.height || rect_a.is_empty() {
        return false;
    }
    let size = PixelSize::new(rect_a.width, rect_a.height);
    let first = old.pixels();
    let second = current.pixels();
    let stride_a = (old.width() as usize) * 4;
    let stride_b = (current.width() as usize) * 4;
    let x_off_a = (rect_a.x as usize) * 4;
    let x_off_b = (rect_b.x as usize) * 4;
    let pixel_count = (size.width as usize) * (size.height as usize);
    let min_floor = if area.is_some() { FEW_PIXELS } else { 0 };
    let limit = ((pixel_count as f64 * PATCH_DIFF_FRACTION).ceil() as usize)
        .max(min_floor)
        .min(PATCH_DIFF_LIMIT_MAX);
    let own = except.map(|pt| around(size, pt, BESIDE_PATCH));
    let mut different = 0usize;
    for y in 0..size.height {
        let row_a = ((rect_a.y + y) as usize) * stride_a + x_off_a;
        let row_b = ((rect_b.y + y) as usize) * stride_b + x_off_b;
        let a_row = &first[row_a..];
        let b_row = &second[row_b..];
        let row_in_own = own.is_some_and(|o| y >= o.y && y < o.y + o.height);
        for x in 0..size.width {
            let off = (x as usize) * 4;
            if rgb_apart(a_row, b_row, off) <= PIXEL_DIFF_THRESHOLD {
                continue;
            }
            if row_in_own
                && let Some(o) = own
                && x >= o.x
                && x < o.x + o.width
            {
                continue;
            }
            different += 1;
            if different > limit {
                return false;
            }
        }
    }
    true
}

/// Mask produced by [`MovementTracker`] once a lively region is characterized.
#[derive(Debug, Clone)]
pub struct MovementRegion {
    /// `true` if the target spot itself animates (e.g. a glowing button).
    pub itself: bool,
    step: ReviewStep,
    area: Option<NormalizedRect>,
    size: PixelSize,
    place: PixelRect,
    in_spot: Vec<bool>,
    spot_limit: usize,
    moved_blocks: HashSet<u32>,
}

impl MovementRegion {
    fn checked_rect(&self, frame: &RgbaFrame) -> Option<PixelRect> {
        if frame.is_empty() || frame.size() != self.size {
            return None;
        }
        let r = frame.clamped_rect(self.place);
        if r.is_empty() { None } else { Some(r) }
    }

    /// Returns whether the target spot interior still matches between `old` and `now`.
    #[must_use]
    pub fn spot_matches(&self, old: &RgbaFrame, now: &RgbaFrame) -> bool {
        let (Some(ra), Some(rb)) = (self.checked_rect(old), self.checked_rect(now)) else {
            return false;
        };
        if ra.width != rb.width || ra.height != rb.height {
            return false;
        }
        let (pa, pb) = (old.pixels(), now.pixels());
        let stride = (self.size.width as usize) * 4;
        let x_off = (ra.x as usize) * 4;
        let w = ra.width as usize;
        let mut different = 0usize;
        for y in 0..(ra.height as usize) {
            let row_start = (ra.y as usize + y) * stride + x_off;
            let spot_row = y * w;
            for x in 0..w {
                if self.in_spot[spot_row + x] && pixel_differs(pa, pb, row_start + x * 4) {
                    different += 1;
                    if different > self.spot_limit {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns whether every block that stood still during tracking still matches.
    #[must_use]
    pub fn rest_matches(&self, old: &RgbaFrame, now: &RgbaFrame) -> bool {
        let (Some(ra), Some(rb)) = (self.checked_rect(old), self.checked_rect(now)) else {
            return false;
        };
        if ra.width != rb.width || ra.height != rb.height {
            return false;
        }
        let (pa, pb) = (old.pixels(), now.pixels());
        let stride = (self.size.width as usize) * 4;
        let x_off = (ra.x as usize) * 4;
        let w = ra.width;
        let mut different = 0usize;
        for y in 0..ra.height {
            let row_start = ((ra.y + y) as usize) * stride + x_off;
            let block_row = (y / MOVEMENT_BLOCK) * w;
            for x in 0..w {
                let block_key = block_row + (x / MOVEMENT_BLOCK);
                if !self.moved_blocks.contains(&block_key)
                    && pixel_differs(pa, pb, row_start + (x as usize) * 4)
                {
                    different += 1;
                    if different > FEW_PIXELS {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns the step this movement mask was initialized for.
    #[must_use]
    pub fn step(&self) -> &ReviewStep {
        &self.step
    }

    /// Returns the optional focused area this movement mask was initialized for.
    #[must_use]
    pub fn area(&self) -> Option<NormalizedRect> {
        self.area
    }
}

/// Output of feeding one frame into [`MovementTracker::push`].
#[derive(Debug, Clone)]
pub enum MovementStatus {
    /// Needs additional frames before classifying the region.
    NeedMore,
    /// Region came to rest (or frame could not be compared).
    CameToRest,
    /// Region stays lively; compare with the returned [`MovementRegion`].
    Moving(Box<MovementRegion>),
}

/// Stateful 3-frame-per-round motion detector mirroring `movement(step, area, box)` in `review.js`.
#[derive(Debug, Clone)]
pub struct MovementTracker {
    step: ReviewStep,
    area: Option<NormalizedRect>,
    box_rect: Option<NormalizedRect>,
    size: Option<PixelSize>,
    place: Option<PixelRect>,
    in_spot: Vec<bool>,
    spot_limit: usize,
    first: Option<Vec<u8>>,
    second: Option<Vec<u8>>,
    rounds: u32,
    lively: u32,
    itself: bool,
    moved_blocks: HashSet<u32>,
}

impl MovementTracker {
    /// Creates a tracker for `step`, optional focus `area`, and optional control `box_rect`.
    #[must_use]
    pub fn new(
        step: ReviewStep,
        area: Option<NormalizedRect>,
        box_rect: Option<NormalizedRect>,
    ) -> Self {
        Self {
            step,
            area,
            box_rect,
            size: None,
            place: None,
            in_spot: Vec::new(),
            spot_limit: 0,
            first: None,
            second: None,
            rounds: 0,
            lively: 0,
            itself: false,
            moved_blocks: HashSet::new(),
        }
    }

    fn extract_pixels(&mut self, frame: &RgbaFrame) -> Option<Vec<u8>> {
        if frame.is_empty() {
            return None;
        }
        let size = frame.size();
        if self.size.is_none() {
            let place = place_of(size, &self.step, self.area)?;
            if place.is_empty() {
                return None;
            }
            let spot = if let Some(b) = self.box_rect {
                inside(size, b)
            } else {
                let r = around(size, self.step.point(), SMALL_SPOT);
                FRect {
                    x: r.x as f64,
                    y: r.y as f64,
                    width: r.width as f64,
                    height: r.height as f64,
                }
            };
            let right = spot.x + spot.width;
            let bottom = spot.y + spot.height;
            let count = (place.width as usize) * (place.height as usize);
            let mut in_spot = Vec::with_capacity(count);
            let mut own = 0usize;
            for i in 0..count {
                let x = (place.x + (i as u32) % place.width) as f64;
                let y = (place.y + (i as u32) / place.width) as f64;
                let inside_it = x >= spot.x && x < right && y >= spot.y && y < bottom;
                if inside_it {
                    own += 1;
                }
                in_spot.push(inside_it);
            }
            if own == 0 {
                return None;
            }
            // A cursor can blink in a text box, but not on a button.
            self.spot_limit = if self.area.is_some() {
                FEW_PIXELS
            } else {
                FEW_PIXELS.min((own as f64 * SPOT_DIFF_FRACTION).ceil() as usize)
            };
            self.in_spot = in_spot;
            self.size = Some(size);
            self.place = Some(place);
        }
        let place = self.place?;
        if self.size != Some(size) {
            return None;
        }
        let cropped = frame.crop(place);
        if cropped.is_empty() {
            None
        } else {
            Some(cropped.pixels)
        }
    }

    /// Feeds the next captured frame into the tracker.
    pub fn push(&mut self, frame: &RgbaFrame) -> MovementStatus {
        let Some(now) = self.extract_pixels(frame) else {
            return MovementStatus::CameToRest;
        };
        // Three pictures make a round, and the last one starts the next.
        if self.first.is_none() {
            self.first = Some(now);
            return MovementStatus::NeedMore;
        }
        if self.second.is_none() {
            self.second = Some(now);
            return MovementStatus::NeedMore;
        }
        let first = self.first.take().unwrap_or_default();
        let second = self.second.take().unwrap_or_default();
        let place = match self.place {
            Some(p) => p,
            None => return MovementStatus::CameToRest,
        };
        if first.len() != now.len() || second.len() != now.len() {
            return MovementStatus::CameToRest;
        }
        let mut any = 0usize;
        let mut all = 0usize;
        let mut own = 0usize;
        let w = place.width;
        let h = place.height;
        for y in 0..h {
            let row_px = (y as usize) * (w as usize);
            let block_row = (y / MOVEMENT_BLOCK) * w;
            for x in 0..w {
                let i = row_px + (x as usize);
                let offset = i * 4;
                let gap = rgb_apart(&first, &second, offset).max(rgb_apart(&second, &now, offset));
                if gap > 0 {
                    any += 1;
                }
                if gap <= MOVEMENT_GAP_THRESHOLD {
                    continue;
                }
                let block_key = block_row + (x / MOVEMENT_BLOCK);
                self.moved_blocks.insert(block_key);
                all += 1;
                if self.in_spot[i] {
                    own += 1;
                }
            }
        }
        self.first = Some(now);
        self.rounds += 1;
        if any == 0 {
            return MovementStatus::CameToRest;
        }
        if all > FEW_PIXELS {
            self.lively += 1;
        }
        if own > self.spot_limit {
            self.itself = true;
        }
        // One calm round is tolerated for oscillating animations.
        if self.rounds.saturating_sub(self.lively) > MOVEMENT_MAX_CALM_GAP {
            return MovementStatus::CameToRest;
        }
        if self.lively < MOVEMENT_LIVELY_ROUNDS {
            return MovementStatus::NeedMore;
        }
        let Some(size) = self.size else {
            return MovementStatus::CameToRest;
        };
        MovementStatus::Moving(Box::new(MovementRegion {
            itself: self.itself,
            step: self.step.clone(),
            area: self.area,
            size,
            place,
            in_spot: self.in_spot.clone(),
            spot_limit: self.spot_limit,
            moved_blocks: self.moved_blocks.clone(),
        }))
    }
}

/// Returns whether typing `text` left visible text inside `area`.
///
/// Mirrors `leftText(old, current, area, text)` in `review.js`: wider than a blinking
/// cursor (`>= max(4, min(40, letters * 1.5, width / 2))` distinct columns) and at least
/// two rows high for alphanumeric text, trimming top/bottom focus-ring edges.
#[must_use]
pub fn left_text(old: &RgbaFrame, current: &RgbaFrame, area: NormalizedRect, text: &str) -> bool {
    if old.is_empty() || current.is_empty() || old == current {
        return false;
    }
    let step = ReviewStep::new("type");
    // Signs such as a dash can be as thin as a line.
    let thin = !text.chars().any(char::is_alphanumeric);
    if thin && !patch_matches(old, current, &step, Some(area), None) {
        return true;
    }
    let full = old.size();
    let Some(place) = place_of(full, &step, Some(area)) else {
        return false;
    };
    let Some(place_b) = place_of(current.size(), &step, Some(area)) else {
        return false;
    };
    let rect_a = old.clamped_rect(place);
    let rect_b = current.clamped_rect(place_b);
    if rect_a.width != rect_b.width || rect_a.height != rect_b.height || rect_a.is_empty() {
        return false;
    }
    let size = PixelSize::new(rect_a.width, rect_a.height);
    let y = (area.y * full.height as f64) / COORD_SCALE - place.y as f64;
    let h = (area.h * full.height as f64) / COORD_SCALE;
    let trim = if thin {
        -(PATCH_EDGE_PX as i64)
    } else {
        (TEXT_TRIM_MIN_PX as i64).min((h * BOX_TRIM_FRACTION).floor() as i64)
    };
    let top = (y.floor() as i64 + trim).max(0) as u32;
    let bottom = ((y + h).ceil() as i64 - trim)
        .max(0)
        .min(size.height as i64) as u32;
    let first = old.pixels();
    let second = current.pixels();
    let letters = text.chars().filter(|c| !c.is_whitespace()).count();
    let wide = (letters as f64 * 1.5)
        .min(40.0)
        .min(size.width as f64 / 2.0)
        .max(4.0);
    let width = size.width as usize;
    let stride_a = (old.width() as usize) * 4;
    let stride_b = (current.width() as usize) * 4;
    let x_off_a = (rect_a.x as usize) * 4;
    let x_off_b = (rect_b.x as usize) * 4;
    let mut seen_cols = vec![false; width];
    let mut col_count = 0usize;
    let mut row_count = 0usize;
    for row in top..bottom {
        let row_a = ((rect_a.y + row) as usize) * stride_a + x_off_a;
        let row_b = ((rect_b.y + row) as usize) * stride_b + x_off_b;
        let a_row = &first[row_a..];
        let b_row = &second[row_b..];
        let mut row_hit = false;
        for (x, seen) in seen_cols.iter_mut().enumerate().take(width) {
            let off = x * 4;
            if rgb_apart(a_row, b_row, off) > PIXEL_DIFF_THRESHOLD {
                if !*seen {
                    *seen = true;
                    col_count += 1;
                }
                if !row_hit {
                    row_hit = true;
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

/// Returns whether a subtle horizontal change occurred that [`patch_matches`] ignores
/// (for example a single digit changing in a calculator display), while rejecting a tall
/// thin blinking cursor and ignoring pixels around `except`.
#[must_use]
pub fn small_change(
    old: &RgbaFrame,
    current: &RgbaFrame,
    area: Option<NormalizedRect>,
    except: Option<NormalizedPoint>,
) -> bool {
    if old.is_empty() || current.is_empty() || old == current {
        return false;
    }
    let step = ReviewStep::new("wait");
    let full = old.size();
    let place =
        place_of(full, &step, area).unwrap_or(PixelRect::new(0, 0, full.width, full.height));
    let place_b = place_of(current.size(), &step, area).unwrap_or(PixelRect::new(
        0,
        0,
        current.width(),
        current.height(),
    ));
    let rect_a = old.clamped_rect(place);
    let rect_b = current.clamped_rect(place_b);
    if rect_a.width != rect_b.width || rect_a.height != rect_b.height || rect_a.is_empty() {
        return false;
    }
    let own = except.map(|pt| around(full, pt, BESIDE_PATCH));
    let first = old.pixels();
    let second = current.pixels();
    let width = rect_a.width as usize;
    let stride_a = (old.width() as usize) * 4;
    let stride_b = (current.width() as usize) * 4;
    let x_off_a = (rect_a.x as usize) * 4;
    let x_off_b = (rect_b.x as usize) * 4;
    let mut seen_cols = vec![false; width];
    let mut col_count = 0usize;
    let mut row_count = 0usize;
    for y in 0..rect_a.height {
        let row_a = ((rect_a.y + y) as usize) * stride_a + x_off_a;
        let row_b = ((rect_b.y + y) as usize) * stride_b + x_off_b;
        let a_row = &first[row_a..];
        let b_row = &second[row_b..];
        let fy = place.y + y;
        let row_in_own = own.is_some_and(|o| fy >= o.y && fy < o.y + o.height);
        let mut row_hit = false;
        for x in 0..rect_a.width {
            let off = (x as usize) * 4;
            if rgb_apart(a_row, b_row, off) <= PIXEL_DIFF_THRESHOLD {
                continue;
            }
            if row_in_own && let Some(o) = own {
                let fx = place.x + x;
                if fx >= o.x && fx < o.x + o.width {
                    continue;
                }
            }
            let xi = x as usize;
            if !seen_cols[xi] {
                seen_cols[xi] = true;
                col_count += 1;
            }
            if !row_hit {
                row_hit = true;
                row_count += 1;
            }
        }
    }
    col_count > 3 && row_count > 1 && col_count * 4 >= row_count
}

/// Builds the preview image (and optional target marker) displayed in the review card.
///
/// Mirrors `pictureOf(step, frame, item)` in `review.js`.
#[must_use]
pub fn picture_of(
    step: &ReviewStep,
    frame: &RgbaFrame,
    item: Option<NormalizedRect>,
) -> Option<ReviewPicture> {
    if frame.is_empty() {
        return None;
    }
    if step.is_click() {
        let mut marker = ReviewMarker::default();
        let cropped = region(frame, step, Some(&mut marker), None).ok()?;
        if let Some(it) = item {
            let size = frame.size();
            marker.w = (it.w * size.width as f64) / COORD_SCALE;
            marker.h = (it.h * size.height as f64) / COORD_SCALE;
        }
        return Some(ReviewPicture {
            image: cropped,
            marker: Some(marker),
        });
    }
    if step.action != "copy_region" {
        return None;
    }
    let size = frame.size();
    let crop_rect = PixelRect {
        x: ((size.width as f64 * step.x) / COORD_SCALE)
            .floor()
            .max(0.0) as u32,
        y: ((size.height as f64 * step.y) / COORD_SCALE)
            .floor()
            .max(0.0) as u32,
        width: (((size.width as f64 * step.w) / COORD_SCALE)
            .floor()
            .max(1.0)) as u32,
        height: (((size.height as f64 * step.h) / COORD_SCALE)
            .floor()
            .max(1.0)) as u32,
    };
    let cropped = frame.crop(crop_rect);
    if cropped.is_empty() {
        return None;
    }
    let (cw, ch) = (cropped.width() as f64, cropped.height() as f64);
    let (target_w, target_h) = if (size.width as f64) * step.w > (size.height as f64) * step.h {
        let tw = COPY_PREVIEW_MAX_WIDTH;
        let th = ((ch * tw as f64) / cw).round().max(1.0) as u32;
        (tw, th)
    } else {
        let th = COPY_PREVIEW_MAX_HEIGHT;
        let tw = ((cw * th as f64) / ch).round().max(1.0) as u32;
        (tw, th)
    };
    Some(ReviewPicture {
        image: cropped.resize_to(target_w, target_h),
        marker: None,
    })
}

// ============================================================================
// Card placement & preview framing (`review.js` + `review-preload.js`)
// ============================================================================

/// Display work-area rectangle used when clamping the floating review card.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReviewWorkArea {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Top-center anchor emitted by the floating bar so the review card drops down from it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReviewAnchor {
    pub center: f64,
    pub top: f64,
}

/// Computed logical bounds for the floating review card.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReviewPlacement {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Computes the clamped floating bounds for the review card within `work_area`.
///
/// Mirrors the window placement & `painted()` resize clamping logic in `review.js`.
#[must_use]
pub fn compute_review_placement(
    work_area: ReviewWorkArea,
    anchor: Option<ReviewAnchor>,
    measured_height: Option<f64>,
) -> ReviewPlacement {
    let width = REVIEW_CARD_WIDTH as f64;
    let center = anchor.map_or(work_area.x + work_area.width / 2.0, |a| a.center);
    let top = anchor.map_or(work_area.y + REVIEW_DEFAULT_TOP_INSET, |a| a.top);
    let raw_height = match measured_height {
        Some(h) if h.is_finite() => h.ceil(),
        _ => REVIEW_DEFAULT_HEIGHT,
    };
    let max_height = (work_area.height - REVIEW_WORK_AREA_HEIGHT_MARGIN).max(REVIEW_MIN_HEIGHT);
    let height = raw_height.clamp(REVIEW_MIN_HEIGHT, max_height);
    let x = js_round(
        (center - width / 2.0)
            .min(work_area.x + work_area.width - width)
            .max(work_area.x),
    );
    let y = js_round(
        top.min(work_area.y + work_area.height - height)
            .max(work_area.y),
    );
    ReviewPlacement {
        x,
        y,
        width,
        height,
    }
}

/// Layout calculated for a marker-centered preview inside the `104px` picture well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewFrameLayout {
    /// Scaled image height (at container width).
    pub scaled_height: f32,
    /// Vertical offset of the image top relative to the picture well top (<= 0.0).
    pub image_top: f32,
    /// Ring center X relative to the picture well left.
    pub ring_center_x: f32,
    /// Ring center Y relative to the picture well top.
    pub ring_center_y: f32,
    /// Clamped ring width (px).
    pub ring_width: f32,
    /// Clamped ring height (px).
    pub ring_height: f32,
}

/// Positions a cropped preview image so `marker` sits centered in the well with a clamped ring.
///
/// Mirrors `frame(image, marker)` in `review-preload.js`.
#[must_use]
pub fn compute_preview_frame_layout(
    natural_width: u32,
    natural_height: u32,
    marker: ReviewMarker,
    container_width: f32,
    container_height: f32,
) -> Option<PreviewFrameLayout> {
    if natural_width == 0 || natural_height == 0 || container_width <= 0.0 {
        return None;
    }
    let scale = container_width / natural_width as f32;
    let scaled_height = natural_height as f32 * scale;
    let half_h = container_height * 0.5;
    let top = (half_h - marker.y as f32 * scale)
        .max(container_height - scaled_height)
        .min(0.0);
    let edge = |size: f64| -> f32 {
        (size as f32 * scale + REVIEW_RING_PADDING)
            .clamp(REVIEW_RING_MIN_EDGE, REVIEW_RING_MAX_EDGE)
    };
    Some(PreviewFrameLayout {
        scaled_height,
        image_top: top,
        ring_center_x: marker.x as f32 * scale,
        ring_center_y: marker.y as f32 * scale + top,
        ring_width: edge(marker.w),
        ring_height: edge(marker.h),
    })
}

/// Computes the vertical scroll step when turning a page of long review details.
///
/// Mirrors `Math.max(24, text.clientHeight - 24)` in `review-preload.js`.
#[must_use]
pub fn page_scroll_delta(client_height: f32) -> f32 {
    (client_height - REVIEW_PAGE_SCROLL_OVERLAP).max(REVIEW_PAGE_SCROLL_OVERLAP)
}

// ============================================================================
// Sans-IO Review Session state machine (`approve` in `review.js`)
// ============================================================================

/// Final resolution reason for a review prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReviewOutcome {
    Allow,
    No,
    Stop,
    Timeout,
    Gone,
}

/// User response delivered from the card UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReviewResponse {
    Allow,
    Cancel,
    Stop,
}

/// Declarative side effects emitted by [`ReviewSession`] transitions.
#[derive(Debug, Clone, PartialEq)]
pub enum ReviewEffect {
    ShowCard {
        placement: ReviewPlacement,
    },
    RegisterShortcut,
    UnregisterShortcut,
    PageScroll,
    StopRequested,
    CloseVoice,
    VisibleChanged(bool),
    Finished {
        allowed: bool,
        outcome: ReviewOutcome,
    },
}

/// Display content and policy flags for a single review prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewProposal {
    pub title: String,
    pub details: String,
    pub yes_label: String,
    pub no_label: String,
    pub waiting_label: String,
    pub stop_label: String,
    /// Hint shown after details have been read (e.g. `"Ctrl + Shift + Enter allows. Esc cancels."`).
    pub how_label: String,
    /// Hint shown while long details still require scrolling to the end.
    pub scroll_prompt: String,
    /// `true` when voice approval is permitted (never for pay/delete/run actions).
    pub spoken: bool,
    /// Optional preview screenshot (click crop with ring, or `copy_region` whole preview).
    pub picture: Option<ReviewPicture>,
}

impl ReviewProposal {
    /// Creates a concise review proposal with standard English labels.
    #[must_use]
    pub fn new(title: impl Into<String>, details: impl Into<String>) -> Self {
        let keys = shortcut_label(cfg!(target_os = "macos"));
        Self {
            title: title.into(),
            details: details.into(),
            yes_label: "Allow".to_owned(),
            no_label: "Cancel".to_owned(),
            waiting_label: "Waiting for you".to_owned(),
            stop_label: "Stop".to_owned(),
            how_label: format!("{keys} allows. Esc cancels."),
            scroll_prompt: scroll_hint(keys),
            spoken: false,
            picture: None,
        }
    }

    /// Returns the active instruction text based on whether details have been read.
    #[must_use]
    pub fn active_how_text(&self, read: bool) -> &str {
        if read {
            &self.how_label
        } else {
            &self.scroll_prompt
        }
    }
}

/// Deterministic sans-IO state machine governing one review prompt lifecycle.
#[derive(Debug, Clone)]
pub struct ReviewSession {
    id: u64,
    proposal: ReviewProposal,
    work_area: ReviewWorkArea,
    anchor: Option<ReviewAnchor>,
    global_keys: bool,
    listen_voice: bool,
    pending: bool,
    ready_ms: Option<f64>,
    read: bool,
    turned_ms: Option<f64>,
    registered: bool,
    aborted: bool,
    voice_level: f32,
    placement: ReviewPlacement,
    outcome: Option<ReviewOutcome>,
}

impl ReviewSession {
    /// Opens a new review session for `proposal`.
    #[must_use]
    pub fn new(
        id: u64,
        proposal: ReviewProposal,
        work_area: ReviewWorkArea,
        anchor: Option<ReviewAnchor>,
        global_keys: bool,
        listen_voice: bool,
    ) -> Self {
        let placement = compute_review_placement(work_area, anchor, None);
        Self {
            id,
            proposal,
            work_area,
            anchor,
            global_keys,
            listen_voice,
            pending: true,
            ready_ms: None,
            read: false,
            turned_ms: None,
            registered: false,
            aborted: false,
            voice_level: 0.0,
            placement,
            outcome: None,
        }
    }

    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub const fn proposal(&self) -> &ReviewProposal {
        &self.proposal
    }

    #[must_use]
    pub const fn is_pending(&self) -> bool {
        self.pending
    }

    #[must_use]
    pub const fn is_painted(&self) -> bool {
        self.ready_ms.is_some()
    }

    #[must_use]
    pub const fn is_read(&self) -> bool {
        self.read
    }

    #[must_use]
    pub const fn outcome(&self) -> Option<ReviewOutcome> {
        self.outcome
    }

    #[must_use]
    pub const fn placement(&self) -> ReviewPlacement {
        self.placement
    }

    #[must_use]
    pub const fn voice_level(&self) -> f32 {
        self.voice_level
    }

    /// Updates the live microphone level (`0.0..=1.0`) shown in the waveform meter.
    pub fn set_voice_level(&mut self, level: f32) {
        self.voice_level = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Returns whether clicking Allow is currently honored (read AND settle elapsed).
    #[must_use]
    pub fn can_click_allow(&self, now_ms: f64) -> bool {
        self.pending
            && self.read
            && !self.aborted
            && self
                .ready_ms
                .is_some_and(|ready| now_ms - ready >= REVIEW_SETTLE_MS as f64)
    }

    /// Called once when the card has painted with its measured height.
    pub fn on_painted(&mut self, measured_height: f64, now_ms: f64) -> Vec<ReviewEffect> {
        if !self.pending || self.ready_ms.is_some() {
            return Vec::new();
        }
        let placement =
            compute_review_placement(self.work_area, self.anchor, Some(measured_height));
        self.placement = placement;
        self.ready_ms = Some(now_ms);
        let mut effects = vec![
            ReviewEffect::VisibleChanged(true),
            ReviewEffect::ShowCard { placement },
        ];
        if self.global_keys {
            self.registered = true;
            effects.push(ReviewEffect::RegisterShortcut);
        }
        effects
    }

    /// Marks the details area as having been read to the end.
    pub fn mark_read(&mut self) {
        if self.pending {
            self.read = true;
        }
    }

    /// Handles a button click on Cancel, Stop, or Allow.
    pub fn on_click(&mut self, response: ReviewResponse, now_ms: f64) -> Vec<ReviewEffect> {
        if !self.pending {
            return Vec::new();
        }
        match response {
            ReviewResponse::Stop => {
                let mut effects = self.finish(false, ReviewOutcome::Stop);
                effects.push(ReviewEffect::StopRequested);
                effects
            }
            ReviewResponse::Cancel => self.finish(false, ReviewOutcome::No),
            ReviewResponse::Allow => {
                if self.can_click_allow(now_ms) {
                    self.finish(true, ReviewOutcome::Allow)
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Handles pressing the global review shortcut (`CommandOrControl+Shift+Enter`).
    ///
    /// If details have not been read yet, emits [`ReviewEffect::PageScroll`]. Repeated
    /// keypresses within [`REVIEW_REPEAT_GUARD_MS`] never approve unread or newly revealed text.
    pub fn on_shortcut(&mut self, now_ms: f64) -> Vec<ReviewEffect> {
        if !self.pending || self.aborted || !self.global_keys {
            return Vec::new();
        }
        let repeats = self
            .turned_ms
            .is_some_and(|t| now_ms - t < REVIEW_REPEAT_GUARD_MS as f64);
        if !self.read || repeats {
            self.turned_ms = Some(now_ms);
        }
        if !self.read {
            vec![ReviewEffect::PageScroll]
        } else if !repeats {
            self.finish(true, ReviewOutcome::Allow)
        } else {
            Vec::new()
        }
    }

    /// Handles a recognized voice decision (`yes = true` for Allow, `false` for Cancel).
    ///
    /// Voice can always cancel; it can only allow when `proposal.spoken && read`.
    pub fn on_voice(&mut self, yes: bool) -> Vec<ReviewEffect> {
        if !self.pending || !self.listen_voice {
            return Vec::new();
        }
        if !yes {
            self.finish(false, ReviewOutcome::No)
        } else if self.proposal.spoken && self.read {
            self.finish(true, ReviewOutcome::Allow)
        } else {
            Vec::new()
        }
    }

    /// Handles the `24 s` review timeout expiring.
    pub fn on_timeout(&mut self) -> Vec<ReviewEffect> {
        self.finish(false, ReviewOutcome::Timeout)
    }

    /// Handles an external abort signal cancelling the pending action.
    pub fn on_abort(&mut self) -> Vec<ReviewEffect> {
        self.aborted = true;
        self.finish(false, ReviewOutcome::Gone)
    }

    fn finish(&mut self, answer: bool, why: ReviewOutcome) -> Vec<ReviewEffect> {
        if !self.pending {
            return Vec::new();
        }
        self.pending = false;
        let mut effects = Vec::new();
        if self.registered {
            self.registered = false;
            effects.push(ReviewEffect::UnregisterShortcut);
        }
        if self.listen_voice {
            effects.push(ReviewEffect::CloseVoice);
        }
        let was_visible = self.ready_ms.is_some();
        if was_visible {
            effects.push(ReviewEffect::VisibleChanged(false));
        }
        let allowed = answer && was_visible && !self.aborted;
        let outcome = if allowed { ReviewOutcome::Allow } else { why };
        self.outcome = Some(outcome);
        effects.push(ReviewEffect::Finished { allowed, outcome });
        effects
    }
}

/// Tracks the single active review slot and total review count (`pending` / `counter`).
#[derive(Debug, Default)]
pub struct ReviewCoordinator {
    active: Option<ReviewSession>,
    counter: u64,
}

impl ReviewCoordinator {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: None,
            counter: 0,
        }
    }

    /// Returns `true` when a review prompt is currently open.
    #[must_use]
    pub fn is_reviewing(&self) -> bool {
        self.active.as_ref().is_some_and(ReviewSession::is_pending)
    }

    /// Total number of review prompts started so far.
    #[must_use]
    pub const fn review_count(&self) -> u64 {
        self.counter
    }

    /// Returns a reference to the active session, if any.
    #[must_use]
    pub fn active(&self) -> Option<&ReviewSession> {
        self.active.as_ref().filter(|s| s.is_pending())
    }

    /// Returns a mutable reference to the active session, if any.
    pub fn active_mut(&mut self) -> Option<&mut ReviewSession> {
        if self.is_reviewing() {
            self.active.as_mut()
        } else {
            None
        }
    }

    /// Attempts to start a new review. Returns `None` if one is already pending.
    pub fn begin(
        &mut self,
        proposal: ReviewProposal,
        work_area: ReviewWorkArea,
        anchor: Option<ReviewAnchor>,
        global_keys: bool,
        listen_voice: bool,
    ) -> Option<&mut ReviewSession> {
        if self.is_reviewing() {
            return None;
        }
        self.counter += 1;
        let session = ReviewSession::new(
            self.counter,
            proposal,
            work_area,
            anchor,
            global_keys,
            listen_voice,
        );
        self.active = Some(session);
        self.active.as_mut()
    }

    /// Clears the active slot if its session has finished.
    pub fn clear_finished(&mut self) {
        if self.active.as_ref().is_some_and(|s| !s.is_pending()) {
            self.active = None;
        }
    }
}

// ============================================================================
// PWDS 2026 Dark-Studio / Light styling (`review.css` + `tokens.css` + `ui.css`)
// ============================================================================

/// Visual tokens for the `egui` review card, derived from [`crate::theme::Palette`].
#[derive(Debug, Clone, Copy)]
pub struct ReviewCardStyle {
    pub surface_bg: Color32,
    pub surface_border: Color32,
    pub well_bg: Color32,
    pub text: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub primary_bg: Color32,
    pub primary_hover: Color32,
    pub primary_ink: Color32,
    pub secondary_bg: Color32,
    pub secondary_hover: Color32,
    pub disabled_bg: Color32,
    pub disabled_ink: Color32,
    pub stop_bg: Color32,
    pub stop_hover: Color32,
    pub stop_ink: Color32,
    pub ring_sky: Color32,
    pub ring_outer: Color32,
    pub wave_active: Color32,
    pub wave_idle: Color32,
    pub icon_badge_bg: Color32,
    pub icon_badge_ink: Color32,
    pub sheet_radius: u8,
    pub tile_radius: u8,
    pub control_radius: u8,
    pub small_radius: u8,
    pub pill_radius: u8,
    pub shadow: Shadow,
}

impl ReviewCardStyle {
    /// Builds card tokens harmonized with the given PWDS [`Palette`].
    #[must_use]
    pub fn from_palette(p: &Palette, dark: bool, windows_radii: bool) -> Self {
        let surface_bg = if dark {
            Color32::from_rgba_unmultiplied(0x14, 0x1A, 0x24, 246)
        } else {
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 250)
        };
        let well_bg = if dark {
            Color32::from_rgba_unmultiplied(0x09, 0x0C, 0x12, 224)
        } else {
            Color32::from_rgb(0xEC, 0xEF, 0xF4)
        };
        let surface_border = if dark {
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 32)
        } else {
            p.border
        };
        let disabled_bg = if dark {
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 22)
        } else {
            Color32::from_rgb(0xE5, 0xE7, 0xEB)
        };
        let disabled_ink = if dark {
            Color32::from_rgba_unmultiplied(0xF3, 0xF5, 0xF8, 128)
        } else {
            p.weak_text
        };
        let secondary_bg = if dark {
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 28)
        } else {
            p.control
        };
        let secondary_hover = if dark {
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 48)
        } else {
            p.control_hover
        };
        let shadow = Shadow {
            offset: [0, 10],
            blur: 28,
            spread: 0,
            color: if dark {
                Color32::from_rgba_unmultiplied(0x02, 0x07, 0x15, 166)
            } else {
                Color32::from_rgba_unmultiplied(0x0F, 0x17, 0x2A, 46)
            },
        };
        Self {
            surface_bg,
            surface_border,
            well_bg,
            text: p.text,
            text_secondary: p.text_secondary,
            text_muted: p.weak_text,
            primary_bg: p.accent,
            primary_hover: if dark {
                Color32::from_rgb(0xFB, 0x92, 0x3C)
            } else {
                Color32::from_rgb(0x9A, 0x34, 0x12)
            },
            primary_ink: p.accent_ink,
            secondary_bg,
            secondary_hover,
            disabled_bg,
            disabled_ink,
            stop_bg: p.text,
            stop_hover: p.text_secondary,
            stop_ink: if dark { p.canvas } else { Color32::WHITE },
            ring_sky: p.sky_accent,
            ring_outer: p.text,
            wave_active: p.sky_accent,
            wave_idle: p.weak_text,
            icon_badge_bg: p.accent,
            icon_badge_ink: p.accent_ink,
            sheet_radius: if windows_radii {
                REVIEW_SHEET_RADIUS_WIN
            } else {
                REVIEW_SHEET_RADIUS_MAC
            },
            tile_radius: if windows_radii {
                REVIEW_TILE_RADIUS_WIN
            } else {
                REVIEW_TILE_RADIUS_MAC
            },
            control_radius: if windows_radii {
                REVIEW_CONTROL_RADIUS_WIN
            } else {
                REVIEW_CONTROL_RADIUS_MAC
            },
            small_radius: if windows_radii {
                REVIEW_SMALL_RADIUS_WIN
            } else {
                REVIEW_SMALL_RADIUS_MAC
            },
            pill_radius: if windows_radii {
                REVIEW_PILL_RADIUS_WIN
            } else {
                REVIEW_PILL_RADIUS_MAC
            },
            shadow,
        }
    }

    /// Returns tokens for Dark Studio (`dark = true`) or Light (`dark = false`).
    #[must_use]
    pub fn for_dark(dark: bool) -> Self {
        Self::from_palette(palette::for_dark(dark), dark, !cfg!(target_os = "macos"))
    }

    /// Returns tokens for the active `egui::Theme`.
    #[must_use]
    pub fn for_theme(theme: Theme) -> Self {
        Self::for_dark(theme == Theme::Dark)
    }
}

/// UI interaction events returned by [`show_review_card`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewCardAction {
    Allow,
    Cancel,
    Stop,
    ScrolledToEnd,
}

/// Per-card persistent UI state (texture cache, scroll offset, waveform phase).
#[derive(Default)]
pub struct ReviewCardState {
    cached_texture: Option<TextureHandle>,
    cached_hash: u64,
    last_scroll_offset: f32,
    last_client_height: f32,
    pending_scroll_offset: Option<f32>,
    last_measured_height: f32,
    wave_phase: f32,
    smoothed_level: f32,
}

impl ReviewCardState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cached_texture: None,
            cached_hash: 0,
            last_scroll_offset: 0.0,
            last_client_height: REVIEW_DETAILS_MAX_HEIGHT,
            pending_scroll_offset: None,
            last_measured_height: 0.0,
            wave_phase: 0.0,
            smoothed_level: 0.0,
        }
    }

    /// Returns the most recently rendered outer card height in logical pixels.
    #[must_use]
    pub const fn last_measured_height(&self) -> f32 {
        self.last_measured_height
    }

    /// Schedules one page-down scroll step (keeping a `24 px` overlap for context).
    pub fn request_page_scroll(&mut self) {
        let delta = page_scroll_delta(self.last_client_height);
        self.pending_scroll_offset = Some(self.last_scroll_offset + delta);
    }

    /// Clears cached GPU preview texture and resets scroll tracking for a new proposal.
    pub fn reset(&mut self) {
        self.cached_texture = None;
        self.cached_hash = 0;
        self.last_scroll_offset = 0.0;
        self.last_client_height = REVIEW_DETAILS_MAX_HEIGHT;
        self.pending_scroll_offset = None;
        self.last_measured_height = 0.0;
    }

    fn ensure_texture(&mut self, ctx: &egui::Context, image: &RgbaFrame) -> &TextureHandle {
        let hash = image.content_hash();
        if self.cached_texture.is_none() || self.cached_hash != hash {
            let color_image = image.to_color_image();
            let tex = ctx.load_texture("os-review-preview", color_image, TextureOptions::LINEAR);
            self.cached_texture = Some(tex);
            self.cached_hash = hash;
        }
        self.cached_texture.as_ref().expect("texture just loaded")
    }
}

/// Draws the 5-bar microphone waveform meter inside the `56 × 26` header slot.
fn render_voice_wave(
    ui: &mut Ui,
    state: &mut ReviewCardState,
    style: &ReviewCardStyle,
    level: f32,
) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(REVIEW_WAVE_WIDTH, REVIEW_WAVE_HEIGHT),
        Sense::hover(),
    );
    let clamped = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    state.smoothed_level += (clamped - state.smoothed_level) * 0.35;
    state.wave_phase = (state.wave_phase + 0.16) % std::f32::consts::TAU;

    let painter = ui.painter();
    let bars = 5usize;
    let bar_w = 4.0;
    let gap = 5.0;
    let total_w = bars as f32 * bar_w + (bars - 1) as f32 * gap;
    let start_x = rect.center().x - total_w * 0.5;
    let color = if state.smoothed_level > 0.03 {
        style.wave_active
    } else {
        style.wave_idle
    };

    for i in 0..bars {
        let phase = state.wave_phase + i as f32 * 0.72;
        let shape_env = 1.0 - ((i as f32 - 2.0).abs() * 0.22);
        let wobble = 0.5 + 0.5 * phase.sin();
        let norm_h = (0.18 + state.smoothed_level * 0.82 * wobble * shape_env).clamp(0.18, 1.0);
        let h = (REVIEW_WAVE_HEIGHT - 6.0) * norm_h;
        let x = start_x + i as f32 * (bar_w + gap);
        let bar_rect = Rect::from_center_size(
            Pos2::new(x + bar_w * 0.5, rect.center().y),
            Vec2::new(bar_w, h),
        );
        painter.rect_filled(bar_rect, CornerRadius::same(2), color);
    }
}

/// Draws the circular `30 × 30` stop button with a rounded-square stop glyph.
fn render_stop_button(ui: &mut Ui, style: &ReviewCardStyle, label: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(REVIEW_STOP_SIZE), Sense::click());
    let resp = resp.on_hover_text(label);
    let painter = ui.painter();
    let bg = if resp.hovered() {
        style.stop_hover
    } else {
        style.stop_bg
    };
    painter.circle_filled(rect.center(), REVIEW_STOP_SIZE * 0.5, bg);
    // Matches `<rect x="7" y="7" width="10" height="10" rx="2.5" />` in 24×24 viewBox.
    let glyph = Rect::from_center_size(rect.center(), Vec2::splat(10.0));
    painter.rect_filled(glyph, CornerRadius::same(2), style.stop_ink);
    resp.clicked()
}

/// Draws the SkyStrike provenance icon (`28 × 28`) inside the header.
fn render_header_icon(ui: &mut Ui, style: &ReviewCardStyle) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(REVIEW_ICON_SIZE), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius::same(style.small_radius),
        style.icon_badge_bg,
    );
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        "S",
        font_semibold(15.0),
        style.icon_badge_ink,
    );
}

/// Draws the `104 px` preview well (`#picture`, `#preview`, `#ring`).
fn render_preview_well(
    ui: &mut Ui,
    picture: &ReviewPicture,
    state: &mut ReviewCardState,
    style: &ReviewCardStyle,
) {
    let available_w = ui.available_width().max(120.0);
    let (well_rect, _) = ui.allocate_exact_size(
        Vec2::new(available_w, REVIEW_PICTURE_HEIGHT),
        Sense::hover(),
    );
    let radius = CornerRadius::same(style.tile_radius);
    ui.painter().rect_filled(well_rect, radius, style.well_bg);

    if picture.image.is_empty() {
        return;
    }

    let tex_id = state.ensure_texture(ui.ctx(), &picture.image).id();
    let clipped = ui.painter().with_clip_rect(well_rect);
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

    if let Some(marker) = picture.marker {
        if let Some(layout) = compute_preview_frame_layout(
            picture.image.width(),
            picture.image.height(),
            marker,
            well_rect.width(),
            well_rect.height(),
        ) {
            let img_rect = Rect::from_min_size(
                Pos2::new(well_rect.left(), well_rect.top() + layout.image_top),
                Vec2::new(well_rect.width(), layout.scaled_height),
            );
            clipped.image(tex_id, img_rect, uv, Color32::WHITE);

            let ring_rect = Rect::from_center_size(
                Pos2::new(
                    well_rect.left() + layout.ring_center_x,
                    well_rect.top() + layout.ring_center_y,
                ),
                Vec2::new(layout.ring_width, layout.ring_height),
            );
            let ring_radius = CornerRadius::same(style.control_radius);
            let outer_rect = ring_rect.expand(REVIEW_RING_OUTER_SHADOW_WIDTH);
            clipped.rect_stroke(
                outer_rect,
                ring_radius,
                Stroke::new(REVIEW_RING_OUTER_SHADOW_WIDTH, style.ring_outer),
                StrokeKind::Middle,
            );
            clipped.rect_stroke(
                ring_rect,
                ring_radius,
                Stroke::new(REVIEW_RING_BORDER_WIDTH, style.ring_sky),
                StrokeKind::Inside,
            );
        }
    } else {
        // `#preview.whole { height: 100%; object-fit: contain }`
        let img_w = picture.image.width() as f32;
        let img_h = picture.image.height() as f32;
        if img_w > 0.0 && img_h > 0.0 {
            let fit = (well_rect.width() / img_w).min(well_rect.height() / img_h);
            let draw_size = Vec2::new(img_w * fit, img_h * fit);
            let img_rect = Rect::from_center_size(well_rect.center(), draw_size);
            clipped.image(tex_id, img_rect, uv, Color32::WHITE);
        }
    }

    ui.painter().rect_stroke(
        well_rect,
        radius,
        Stroke::new(1.0, style.surface_border),
        StrokeKind::Inside,
    );
}

/// Renders one styled equal-width action button (`.btn.sec` or `.btn.pri`).
fn render_action_button(
    ui: &mut Ui,
    size: Vec2,
    label: &str,
    primary: bool,
    enabled: bool,
    style: &ReviewCardStyle,
) -> bool {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let (bg, fg) = if !enabled {
        (style.disabled_bg, style.disabled_ink)
    } else if primary {
        (
            if resp.hovered() {
                style.primary_hover
            } else {
                style.primary_bg
            },
            style.primary_ink,
        )
    } else {
        (
            if resp.hovered() {
                style.secondary_hover
            } else {
                style.secondary_bg
            },
            style.text,
        )
    };
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(style.pill_radius), bg);
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font_semibold(14.0),
        fg,
    );
    enabled && resp.clicked()
}

/// Renders the review card inline inside `ui` from a [`ReviewProposal`] and explicit gate flags.
#[allow(clippy::too_many_arguments)]
pub fn show_review_card(
    ui: &mut Ui,
    card_id: u64,
    proposal: &ReviewProposal,
    read: bool,
    allow_enabled: bool,
    voice_level: f32,
    state: &mut ReviewCardState,
    style: &ReviewCardStyle,
) -> Option<ReviewCardAction> {
    let mut action = None;

    if ui.ctx().input(|i| i.key_pressed(Key::Escape)) {
        action = Some(ReviewCardAction::Cancel);
    }

    let frame_resp = Frame::new()
        .fill(style.surface_bg)
        .stroke(Stroke::new(1.0, style.surface_border))
        .corner_radius(CornerRadius::same(style.sheet_radius))
        .shadow(style.shadow)
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(REVIEW_CARD_WIDTH);
            ui.spacing_mut().item_spacing = Vec2::ZERO;

            // Header: 42px tall, 9px gap, padding 0 6px 0 7px.
            let (header_rect, _) = ui.allocate_exact_size(
                Vec2::new(REVIEW_CARD_WIDTH, REVIEW_HEADER_HEIGHT),
                Sense::hover(),
            );
            let inner_rect = Rect::from_min_max(
                Pos2::new(
                    header_rect.left() + REVIEW_HEADER_PAD_LEFT,
                    header_rect.top(),
                ),
                Pos2::new(
                    header_rect.right() - REVIEW_HEADER_PAD_RIGHT,
                    header_rect.bottom(),
                ),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(inner_rect), |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(REVIEW_HEADER_GAP, 0.0);
                    render_header_icon(ui, style);

                    let reserve_right = REVIEW_STOP_SIZE
                        + if proposal.spoken {
                            REVIEW_WAVE_WIDTH + REVIEW_HEADER_GAP * 2.0
                        } else {
                            REVIEW_HEADER_GAP
                        };
                    let label_w = (ui.available_width() - reserve_right).max(40.0);
                    ui.add_sized(
                        Vec2::new(label_w, REVIEW_HEADER_HEIGHT),
                        egui::Label::new(
                            RichText::new(&proposal.waiting_label)
                                .font(font_body(14.0))
                                .color(style.text_secondary),
                        )
                        .truncate(),
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(REVIEW_HEADER_GAP, 0.0);
                        if render_stop_button(ui, style, &proposal.stop_label) {
                            action = Some(ReviewCardAction::Stop);
                        }
                        if proposal.spoken {
                            render_voice_wave(ui, state, style, voice_level);
                        }
                    });
                });
            });

            // Section: padding 4px 16px 16px.
            Frame::new()
                .inner_margin(Margin {
                    left: REVIEW_SECTION_PAD_X as i8,
                    right: REVIEW_SECTION_PAD_X as i8,
                    top: REVIEW_SECTION_PAD_TOP as i8,
                    bottom: REVIEW_SECTION_PAD_BOTTOM as i8,
                })
                .show(ui, |ui| {
                    ui.set_width(REVIEW_PICTURE_WIDTH);
                    ui.spacing_mut().item_spacing = Vec2::ZERO;

                    // Title (`#title.sh`).
                    ui.add(
                        egui::Label::new(
                            RichText::new(&proposal.title)
                                .font(font_semibold(17.0))
                                .color(style.text),
                        )
                        .wrap(),
                    );
                    ui.add_space(4.0);

                    // Scrollable details (`#details.sp2`, max-height 160px).
                    if !proposal.details.is_empty() {
                        let mut scroll_area = ScrollArea::vertical()
                            .id_salt(("os_review_details", card_id))
                            .max_height(REVIEW_DETAILS_MAX_HEIGHT)
                            .auto_shrink([false, true]);
                        if let Some(target_offset) = state.pending_scroll_offset.take() {
                            scroll_area = scroll_area.vertical_scroll_offset(target_offset);
                        }
                        let scroll_out = scroll_area.show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&proposal.details)
                                        .font(font_body(14.0))
                                        .color(style.text_secondary),
                                )
                                .wrap(),
                            );
                        });
                        let client_h = scroll_out.inner_rect.height().max(1.0);
                        let content_h = scroll_out.content_size.y;
                        let offset_y = scroll_out.state.offset.y;
                        state.last_client_height = client_h;
                        state.last_scroll_offset = offset_y;
                        if !read && content_h - client_h - offset_y <= REVIEW_READ_BOTTOM_EPSILON {
                            action.get_or_insert(ReviewCardAction::ScrolledToEnd);
                        }
                        ui.add_space(16.0);
                    } else {
                        if !read {
                            action.get_or_insert(ReviewCardAction::ScrolledToEnd);
                        }
                        ui.add_space(12.0);
                    }

                    // Preview picture well (`#picture`, height 104px, margin-bottom 14px).
                    if let Some(picture) = &proposal.picture {
                        render_preview_well(ui, picture, state, style);
                        ui.add_space(REVIEW_PICTURE_MARGIN_BOTTOM);
                    }

                    // Equal-width action buttons (`.two`, gap 9px, min-height 36px).
                    let btn_w = (REVIEW_PICTURE_WIDTH - REVIEW_BUTTON_GAP) * 0.5;
                    let btn_size = Vec2::new(btn_w, REVIEW_BUTTON_MIN_HEIGHT);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(REVIEW_BUTTON_GAP, 0.0);
                        if render_action_button(
                            ui,
                            btn_size,
                            &proposal.no_label,
                            false,
                            true,
                            style,
                        ) {
                            action = Some(ReviewCardAction::Cancel);
                        }
                        if render_action_button(
                            ui,
                            btn_size,
                            &proposal.yes_label,
                            true,
                            allow_enabled,
                            style,
                        ) {
                            action = Some(ReviewCardAction::Allow);
                        }
                    });

                    // Hint line (`#how`, caption 13px, padding-top 12px, hidden when empty).
                    let how = proposal.active_how_text(read);
                    if !how.is_empty() {
                        ui.add_space(REVIEW_HOW_PAD_TOP);
                        ui.add(
                            egui::Label::new(
                                RichText::new(how)
                                    .font(font_body(13.0))
                                    .color(style.text_secondary),
                            )
                            .wrap(),
                        );
                    }
                });
        });

    state.last_measured_height = frame_resp.response.rect.height().ceil();
    action
}

/// Renders an active [`ReviewSession`] inside `ui`, feeding scroll/paint/click events back
/// into the state machine and returning every emitted [`ReviewEffect`].
pub fn show_review_session(
    ui: &mut Ui,
    session: &mut ReviewSession,
    state: &mut ReviewCardState,
    style: &ReviewCardStyle,
    now_ms: f64,
) -> Vec<ReviewEffect> {
    if !session.is_pending() {
        return Vec::new();
    }
    let allow_enabled = session.can_click_allow(now_ms);
    let action = show_review_card(
        ui,
        session.id(),
        session.proposal(),
        session.is_read(),
        allow_enabled,
        session.voice_level(),
        state,
        style,
    );
    let mut effects = Vec::new();
    if !session.is_painted() && state.last_measured_height > 0.0 {
        effects.extend(session.on_painted(state.last_measured_height as f64, now_ms));
    }
    if let Some(act) = action {
        match act {
            ReviewCardAction::ScrolledToEnd => session.mark_read(),
            ReviewCardAction::Allow => {
                effects.extend(session.on_click(ReviewResponse::Allow, now_ms));
            }
            ReviewCardAction::Cancel => {
                effects.extend(session.on_click(ReviewResponse::Cancel, now_ms));
            }
            ReviewCardAction::Stop => {
                effects.extend(session.on_click(ReviewResponse::Stop, now_ms));
            }
        }
    }
    if session.proposal().spoken && session.is_pending() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(33));
    }
    effects
}

/// Renders an active [`ReviewSession`] in a non-movable floating `egui::Area` placed
/// according to [`ReviewSession::placement`].
pub fn show_review_card_area(
    ctx: &egui::Context,
    session: &mut ReviewSession,
    state: &mut ReviewCardState,
    style: &ReviewCardStyle,
    now_ms: f64,
) -> Vec<ReviewEffect> {
    if !session.is_pending() {
        return Vec::new();
    }
    let p = session.placement();
    let mut effects = Vec::new();
    egui::Area::new(Id::new(("os_review_card", session.id())))
        .fixed_pos(Pos2::new(p.x as f32, p.y as f32))
        .movable(false)
        .fade_in(false)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            effects = show_review_session(ui, session, state, style, now_ms);
        });
    effects
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_rect(frame: &mut RgbaFrame, x: u32, y: u32, w: u32, h: u32, rgba: [u8; 4]) {
        for py in y..y.saturating_add(h).min(frame.height()) {
            for px in x..x.saturating_add(w).min(frame.width()) {
                frame.set_pixel(px, py, rgba);
            }
        }
    }

    #[test]
    fn place_of_and_around_clamp_to_screen_edges() {
        let size = PixelSize::new(1000, 600);
        let click_near_origin = ReviewStep::click("click", 10.0, 10.0);
        let p = place_of(size, &click_near_origin, None).unwrap();
        assert_eq!(p, PixelRect::new(0, 0, 240, 108));

        let click_near_corner = ReviewStep::click("click", 995.0, 995.0);
        let p2 = place_of(size, &click_near_corner, None).unwrap();
        assert_eq!(p2, PixelRect::new(760, 492, 240, 108));

        let non_click = ReviewStep::new("type");
        assert!(place_of(size, &non_click, None).is_none());

        let area = NormalizedRect::new(100.0, 200.0, 50.0, 40.0);
        let pa = place_of(size, &non_click, Some(area)).unwrap();
        assert_eq!(pa, PixelRect::new(96, 116, 58, 32));
    }

    #[test]
    fn region_sets_marker_relative_to_crop() {
        let frame = RgbaFrame::filled(1000, 600, [10, 20, 30, 255]);
        let step = ReviewStep::click("click", 500.0, 500.0);
        let mut marker = ReviewMarker::default();
        let crop = region(&frame, &step, Some(&mut marker), None).unwrap();
        assert_eq!(crop.size(), CLICK_PATCH);
        assert_eq!(marker.x, 120.0);
        assert_eq!(marker.y, 54.0);
    }

    #[test]
    fn patch_matches_ignores_small_fluctuations_and_except_area() {
        let mut a = RgbaFrame::filled(400, 200, [100, 100, 100, 255]);
        let mut b = a.clone();
        let step = ReviewStep::click("click", 500.0, 500.0);

        // Identical non-empty frames match.
        assert!(patch_matches(&a, &b, &step, None, None));

        // Sub-threshold RGB jitter (<= 84 Manhattan) still matches.
        paint_rect(&mut b, 0, 0, 400, 200, [120, 120, 120, 255]);
        assert!(patch_matches(&a, &b, &step, None, None));

        // A large change inside the click patch fails.
        b = a.clone();
        paint_rect(&mut b, 150, 70, 30, 30, [255, 255, 255, 255]);
        assert!(!patch_matches(&a, &b, &step, None, None));

        // Same large change masked by `except` passes.
        assert!(patch_matches(
            &a,
            &b,
            &ReviewStep::new("wait"),
            None,
            Some(NormalizedPoint::new(410.0, 425.0))
        ));

        // Empty frames never match.
        a = RgbaFrame::filled(0, 0, [0; 4]);
        assert!(!patch_matches(&a, &a, &step, None, None));
    }

    #[test]
    fn movement_tracker_detects_calm_rest_and_moving_regions() {
        let step = ReviewStep::click("click", 500.0, 500.0);
        let static_frame = RgbaFrame::filled(400, 200, [40, 40, 40, 255]);

        // Static frames come to rest after the first 3-frame round.
        let mut calm = MovementTracker::new(step.clone(), None, None);
        assert!(matches!(calm.push(&static_frame), MovementStatus::NeedMore));
        assert!(matches!(calm.push(&static_frame), MovementStatus::NeedMore));
        assert!(matches!(
            calm.push(&static_frame),
            MovementStatus::CameToRest
        ));

        // Lively background outside the spot reports Moving with `itself == false`.
        let mut tracker = MovementTracker::new(step.clone(), None, None);
        let mut f_alt = static_frame.clone();
        paint_rect(&mut f_alt, 90, 50, 25, 25, [240, 240, 240, 255]);

        let frames = [
            &static_frame,
            &f_alt,
            &static_frame, // round 1 (lively 1)
            &f_alt,
            &static_frame, // round 2 (lively 2)
            &f_alt,
            &static_frame, // round 3 (lively 3 -> Moving!)
        ];
        let mut result = MovementStatus::NeedMore;
        for f in frames {
            result = tracker.push(f);
        }
        let MovementStatus::Moving(mask) = result else {
            panic!("expected Moving region after 3 lively rounds");
        };
        assert!(!mask.itself);
        assert!(mask.spot_matches(&static_frame, &f_alt));
        assert!(mask.rest_matches(&static_frame, &f_alt));

        // Changing a stationary block breaks `rest_matches`.
        let mut broken_rest = static_frame.clone();
        paint_rect(&mut broken_rest, 260, 120, 20, 20, [255, 0, 0, 255]);
        assert!(!mask.rest_matches(&static_frame, &broken_rest));
    }

    #[test]
    fn movement_tracker_tolerates_one_calm_round_and_tracks_itself() {
        let step = ReviewStep::click("click", 500.0, 500.0);
        let a = RgbaFrame::filled(400, 200, [10, 10, 10, 255]);
        let mut b = a.clone();
        // Paint directly over the center spot (200, 100).
        paint_rect(&mut b, 190, 94, 20, 12, [220, 220, 220, 255]);

        let mut tracker = MovementTracker::new(step, None, None);
        assert!(matches!(tracker.push(&a), MovementStatus::NeedMore));
        assert!(matches!(tracker.push(&b), MovementStatus::NeedMore));
        assert!(matches!(tracker.push(&a), MovementStatus::NeedMore)); // lively 1
        // One calm round with slight non-zero diff (only 1 pixel inside crop changed).
        let mut tiny = a.clone();
        tiny.set_pixel(100, 100, [12, 12, 12, 255]);
        assert!(matches!(tracker.push(&tiny), MovementStatus::NeedMore));
        assert!(matches!(tracker.push(&a), MovementStatus::NeedMore)); // round 2, lively 1
        assert!(matches!(tracker.push(&b), MovementStatus::NeedMore));
        assert!(matches!(tracker.push(&a), MovementStatus::NeedMore)); // round 3, lively 2
        assert!(matches!(tracker.push(&b), MovementStatus::NeedMore));
        match tracker.push(&a) {
            MovementStatus::Moving(mask) => assert!(mask.itself),
            other => panic!("expected Moving with itself=true, got {other:?}"),
        }
    }

    #[test]
    fn left_text_distinguishes_text_from_cursor_and_handles_thin_signs() {
        let base = RgbaFrame::filled(400, 200, [255, 255, 255, 255]);
        let area = NormalizedRect::new(100.0, 250.0, 500.0, 200.0);

        // Tall 1px blinking cursor should NOT count as typed text.
        let mut cursor = base.clone();
        paint_rect(&mut cursor, 80, 60, 1, 20, [0, 0, 0, 255]);
        assert!(!left_text(&base, &cursor, area, "hello"));

        // Horizontal typed text (> 4 cols, > 1 row) counts.
        let mut typed = base.clone();
        paint_rect(&mut typed, 60, 65, 24, 6, [0, 0, 0, 255]);
        assert!(left_text(&base, &typed, area, "hello"));

        // Focus ring on top edge alone is trimmed out.
        let mut ring = base.clone();
        paint_rect(&mut ring, 40, 50, 120, 2, [0, 100, 255, 255]);
        assert!(!left_text(&base, &ring, area, "hello"));

        // Thin punctuation sign like "-" can trigger via a narrow horizontal stroke.
        let mut dash = base.clone();
        paint_rect(&mut dash, 60, 70, 6, 1, [0, 0, 0, 255]);
        assert!(left_text(&base, &dash, area, "-"));
    }

    #[test]
    fn small_change_detects_digit_but_ignores_tall_thin_cursor_and_except() {
        let base = RgbaFrame::filled(400, 200, [20, 20, 20, 255]);

        // Tall thin cursor: 2 cols x 20 rows -> cols * 4 (8) < rows (20).
        let mut cursor = base.clone();
        paint_rect(&mut cursor, 100, 50, 2, 20, [255, 255, 255, 255]);
        assert!(!small_change(&base, &cursor, None, None));

        // Calculator digit: 6 cols x 8 rows -> 6 > 3, 8 > 1, 24 >= 8.
        let mut digit = base.clone();
        paint_rect(&mut digit, 100, 50, 6, 8, [255, 255, 255, 255]);
        assert!(small_change(&base, &digit, None, None));

        // Masked when near `except` hover region.
        assert!(!small_change(
            &base,
            &digit,
            None,
            Some(NormalizedPoint::new(250.0, 260.0))
        ));
    }

    #[test]
    fn picture_of_handles_click_marker_and_copy_region_resize() {
        let frame = RgbaFrame::filled(1000, 500, [15, 25, 35, 255]);
        let click = ReviewStep::click("double_click", 500.0, 500.0);
        let item = NormalizedRect::new(450.0, 460.0, 100.0, 80.0);
        let pic = picture_of(&click, &frame, Some(item)).unwrap();
        assert_eq!(pic.image.size(), CLICK_PATCH);
        let marker = pic.marker.unwrap();
        assert_eq!(marker.w, 100.0);
        assert_eq!(marker.h, 40.0);

        let copy = ReviewStep::copy_region(100.0, 100.0, 600.0, 300.0);
        let cpic = picture_of(&copy, &frame, None).unwrap();
        assert!(cpic.marker.is_none());
        assert_eq!(cpic.image.width(), COPY_PREVIEW_MAX_WIDTH);

        let other = ReviewStep::new("type");
        assert!(picture_of(&other, &frame, None).is_none());
    }

    #[test]
    fn placement_clamps_to_work_area_and_centers_on_anchor() {
        let work = ReviewWorkArea {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        };
        let p = compute_review_placement(work, None, None);
        assert_eq!(p.width, 352.0);
        assert_eq!(p.height, 200.0);
        assert_eq!(p.x, 464.0);
        assert_eq!(p.y, 7.0);

        // Anchor near the right edge clamps inside work area.
        let right = compute_review_placement(
            work,
            Some(ReviewAnchor {
                center: 1270.0,
                top: 700.0,
            }),
            Some(300.0),
        );
        assert_eq!(right.x, 1280.0 - 352.0);
        assert_eq!(right.y, 720.0 - 300.0);

        // Oversized content clamps to height - 24.
        let tall = compute_review_placement(work, None, Some(999.0));
        assert_eq!(tall.height, 696.0);
    }

    #[test]
    fn preview_frame_layout_centers_marker_and_clamps_ring() {
        let layout = compute_preview_frame_layout(
            240,
            108,
            ReviewMarker {
                x: 120.0,
                y: 54.0,
                w: 10.0,
                h: 500.0,
            },
            320.0,
            104.0,
        )
        .unwrap();
        assert!((layout.scaled_height - 144.0).abs() < 1e-3);
        assert!((layout.image_top - (-20.0)).abs() < 1e-3);
        assert!((layout.ring_width - 40.0).abs() < 1e-3);
        assert!((layout.ring_height - 300.0).abs() < 1e-3);
        assert_eq!(page_scroll_delta(160.0), 136.0);
        assert_eq!(page_scroll_delta(10.0), 24.0);
    }

    #[test]
    fn session_enforces_settle_read_gate_shortcut_repeat_and_voice_policy() {
        let work = ReviewWorkArea {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        };
        let mut proposal = ReviewProposal::new("Pay for this?", "Long receipt...");
        proposal.spoken = false;
        let mut s = ReviewSession::new(1, proposal, work, None, true, true);

        let painted = s.on_painted(220.0, 1000.0);
        assert!(painted.contains(&ReviewEffect::RegisterShortcut));
        assert!(painted.contains(&ReviewEffect::VisibleChanged(true)));

        // Unread shortcut pages down instead of allowing.
        assert_eq!(s.on_shortcut(1100.0), vec![ReviewEffect::PageScroll]);
        assert!(s.is_pending());

        // Cannot click Allow before read OR before 400ms settle.
        assert!(s.on_click(ReviewResponse::Allow, 1200.0).is_empty());
        s.mark_read();
        assert!(s.on_click(ReviewResponse::Allow, 1300.0).is_empty());

        // Voice cannot approve when `spoken == false`.
        assert!(s.on_voice(true).is_empty());

        // Repeat shortcut within 1000ms of page turn is blocked.
        assert!(s.on_shortcut(1600.0).is_empty());

        // After repeat guard expires, shortcut allows.
        let done = s.on_shortcut(2700.0);
        assert!(done.contains(&ReviewEffect::UnregisterShortcut));
        assert!(done.contains(&ReviewEffect::CloseVoice));
        assert!(done.contains(&ReviewEffect::Finished {
            allowed: true,
            outcome: ReviewOutcome::Allow,
        }));
        assert!(!s.is_pending());
    }

    #[test]
    fn session_handles_stop_timeout_abort_and_single_pending() {
        let work = ReviewWorkArea {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        };
        let mut coord = ReviewCoordinator::new();
        {
            let s = coord
                .begin(
                    ReviewProposal::new("Delete?", "file.txt"),
                    work,
                    None,
                    false,
                    true,
                )
                .unwrap();
            s.on_painted(180.0, 0.0);
            // Second concurrent begin is refused.
        }
        assert!(coord.is_reviewing());
        assert!(
            coord
                .begin(ReviewProposal::new("Other", ""), work, None, false, false)
                .is_none()
        );
        assert_eq!(coord.review_count(), 1);

        let effects = coord
            .active_mut()
            .unwrap()
            .on_click(ReviewResponse::Stop, 500.0);
        assert!(effects.contains(&ReviewEffect::StopRequested));
        assert!(effects.contains(&ReviewEffect::Finished {
            allowed: false,
            outcome: ReviewOutcome::Stop,
        }));
        coord.clear_finished();
        assert!(!coord.is_reviewing());

        // Timeout & abort both deny.
        let mut s2 =
            ReviewSession::new(2, ReviewProposal::new("Wait", ""), work, None, false, false);
        s2.on_painted(180.0, 0.0);
        assert_eq!(
            s2.on_timeout(),
            vec![
                ReviewEffect::VisibleChanged(false),
                ReviewEffect::Finished {
                    allowed: false,
                    outcome: ReviewOutcome::Timeout,
                }
            ]
        );
        let mut s3 = ReviewSession::new(
            3,
            ReviewProposal::new("Abort", ""),
            work,
            None,
            false,
            false,
        );
        s3.on_painted(180.0, 0.0);
        assert_eq!(
            s3.on_abort(),
            vec![
                ReviewEffect::VisibleChanged(false),
                ReviewEffect::Finished {
                    allowed: false,
                    outcome: ReviewOutcome::Gone,
                }
            ]
        );
    }

    #[test]
    fn egui_review_card_renders_gates_allow_until_read_and_triggers_actions() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let style = ReviewCardStyle::for_dark(true);
        let mut state = ReviewCardState::new();
        let work = ReviewWorkArea {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        };
        let mut proposal = ReviewProposal::new("Click “Save”?", "In Notes.");
        proposal.spoken = true;
        proposal.picture = picture_of(
            &ReviewStep::click("click", 500.0, 500.0),
            &RgbaFrame::filled(320, 200, [30, 50, 80, 255]),
            Some(NormalizedRect::new(400.0, 400.0, 200.0, 200.0)),
        );
        let mut session = ReviewSession::new(1, proposal, work, None, true, true);
        session.set_voice_level(0.6);

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let fx = show_review_card_area(ui.ctx(), &mut session, &mut state, &style, 100.0);
            assert!(
                fx.iter()
                    .any(|e| matches!(e, ReviewEffect::ShowCard { .. }))
            );
        });
        out.textures_delta.clear();
        assert!(state.last_measured_height() >= REVIEW_MIN_HEIGHT as f32);
        assert!(session.is_read());

        // Escape cancels immediately.
        let mut esc_input = egui::RawInput::default();
        esc_input.events.push(egui::Event::Key {
            key: Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out2 = ctx.run_ui(esc_input, |ui| {
            let _ = show_review_card_area(ui.ctx(), &mut session, &mut state, &style, 600.0);
        });
        out2.textures_delta.clear();
        assert_eq!(session.outcome(), Some(ReviewOutcome::No));
    }

    #[test]
    fn egui_review_card_long_details_scroll_to_end_unlocks_allow() {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let style = ReviewCardStyle::for_dark(false);
        let mut state = ReviewCardState::new();
        let long_details = (0..40)
            .map(|i| format!("Line {i}: reviewing proposed automation action"))
            .collect::<Vec<_>>()
            .join("\n");
        let proposal = ReviewProposal::new("Run this command?", long_details);

        let mut action = None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            action = show_review_card(ui, 42, &proposal, false, false, 0.0, &mut state, &style);
        });
        out.textures_delta.clear();
        // Tall content should NOT unlock Allow on the initial frame.
        assert_ne!(action, Some(ReviewCardAction::ScrolledToEnd));
        assert!(
            proposal
                .active_how_text(false)
                .starts_with("Scroll to the end")
        );

        // Paging down requests a positive scroll offset.
        state.request_page_scroll();
        assert!(state.pending_scroll_offset.unwrap() > 0.0);
    }

    #[test]
    fn review_card_style_meets_contrast_in_dark_and_light() {
        let lum = |c: Color32| {
            let lin = |v: u8| {
                let s = f64::from(v) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
        };
        let contrast = |a: Color32, b: Color32| {
            let (x, y) = (lum(a), lum(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        };
        for dark in [true, false] {
            let s = ReviewCardStyle::for_dark(dark);
            assert!(
                contrast(s.primary_ink, s.primary_bg) >= 4.5,
                "dark={dark}: primary button contrast too low"
            );
            assert!(
                contrast(s.stop_ink, s.stop_bg) >= 4.5,
                "dark={dark}: stop button contrast too low"
            );
            assert!(
                contrast(s.text, s.surface_bg) >= 4.5,
                "dark={dark}: primary text contrast too low"
            );
        }
    }
}
