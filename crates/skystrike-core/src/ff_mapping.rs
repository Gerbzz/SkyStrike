//! Multi-monitor DPI, screenshot pixel, normalized `[0..1000]` / `[0..1]`, and global
//! display point coordinate mapping.
//!
//! Clean-room Rust rewrite of Freefall's `act/mapping.py` and `FreefallCore/Mapping.swift`.
//!
//! # Coordinate Spaces
//! - **Global points** (Quartz global space on macOS; virtual-desktop logical/physical space on
//!   Windows): origin `(0, 0)` at the main display's top-left, `+X` right, `+Y` down. Secondary
//!   displays are offset by their bounds origin, which may be negative when positioned left of or
//!   above the main display. Retina / HiDPI displays are addressed in logical points rather than
//!   backing pixels.
//! - **AppKit screen space** (macOS `NSScreen`): origin at the main display's bottom-left, `+Y` up.
//!   Convert via [`DisplayGeometry::quartz_to_appkit`] / [`DisplayGeometry::appkit_to_quartz`].
//! - **Screenshot pixels**: downscaled frame `(shot_w x shot_h)` seen by vision models (long edge
//!   typically capped at [`Mapping::DEFAULT_MAX_EDGE`] = `1280`).
//! - **Normalized coordinates**: `[0..=1000]` thousandths (Gemini / `CoordinateSpace::Norm1000`)
//!   or `[0.0..=1.0]` unit fractions of the display/frame.

use serde::{Deserialize, Serialize};

/// Rounds `x` to 1 decimal place using IEEE round-half-to-even, matching Python's `round(x, 1)`.
///
/// Non-finite values (`NaN`, `±inf`) are returned unchanged.
#[inline]
pub fn round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.1}").parse::<f64>().unwrap_or(x)
}

/// Geometry of a single display in global screen space.
///
/// The main display starts at `(0.0, 0.0)` with `+Y` growing downward. Secondary displays may
/// have negative `x` or `y` origins. Dimensions are in Quartz points on macOS and physical pixels
/// (with `scale == 1.0`) or logical DIPs (with `scale == dpi / 96.0`) on Windows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    /// Platform display identifier (e.g. `CGDirectDisplayID` on macOS or monitor index on Windows).
    #[serde(alias = "id")]
    pub display_id: u32,
    /// Left edge of the display in global points (can be negative).
    pub x: f64,
    /// Top edge of the display in global points (can be negative).
    pub y: f64,
    /// Width of the display in points.
    #[serde(alias = "widthPt")]
    pub width_pt: f64,
    /// Height of the display in points.
    #[serde(alias = "heightPt")]
    pub height_pt: f64,
    /// Backing pixels per point (e.g. `2.0` on Retina, `1.0` on standard displays).
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// Whether this is the primary/main display.
    #[serde(default = "default_is_main")]
    pub is_main: bool,
}

fn default_scale() -> f64 {
    1.0
}

fn default_is_main() -> bool {
    true
}

impl DisplayGeometry {
    /// Creates a new [`DisplayGeometry`].
    pub const fn new(
        display_id: u32,
        x: f64,
        y: f64,
        width_pt: f64,
        height_pt: f64,
        scale: f64,
        is_main: bool,
    ) -> Self {
        Self {
            display_id,
            x,
            y,
            width_pt,
            height_pt,
            scale,
            is_main,
        }
    }

    /// Creates a primary display anchored at `(0.0, 0.0)` with `display_id = 0`.
    pub const fn primary(width_pt: f64, height_pt: f64, scale: f64) -> Self {
        Self {
            display_id: 0,
            x: 0.0,
            y: 0.0,
            width_pt,
            height_pt,
            scale,
            is_main: true,
        }
    }

    /// Returns `true` if global point `(gx, gy)` lies within `[x, x + width_pt) x [y, y + height_pt)`.
    #[inline]
    pub fn contains(&self, gx: f64, gy: f64) -> bool {
        gx >= self.x && gx < self.x + self.width_pt && gy >= self.y && gy < self.y + self.height_pt
    }

    /// Backing-store pixel dimensions `(width_pt * scale, height_pt * scale)`.
    #[inline]
    pub fn backing_size(&self) -> (f64, f64) {
        (self.width_pt * self.scale, self.height_pt * self.scale)
    }

    /// Converts a global point on this display to display-local backing pixels, or `None` if
    /// `(gx, gy)` is outside this display.
    pub fn to_backing_pixels(&self, gx: f64, gy: f64) -> Option<(f64, f64)> {
        if !self.contains(gx, gy) {
            return None;
        }
        Some(((gx - self.x) * self.scale, (gy - self.y) * self.scale))
    }

    /// Converts display-local backing pixels `(px, py)` into global points.
    pub fn from_backing_pixels(&self, px: f64, py: f64) -> (f64, f64) {
        if self.scale > 0.0 && self.scale.is_finite() {
            (self.x + px / self.scale, self.y + py / self.scale)
        } else {
            (self.x, self.y)
        }
    }

    /// Converts a Quartz global point (top-left origin, `+Y` down) to AppKit screen coordinates
    /// (bottom-left origin of the main display, `+Y` up).
    #[inline]
    pub fn quartz_to_appkit(gx: f64, gy: f64, main_height: f64) -> (f64, f64) {
        (gx, main_height - gy)
    }

    /// Converts AppKit screen coordinates (bottom-left origin of the main display, `+Y` up)
    /// back to a Quartz global point (top-left origin, `+Y` down).
    #[inline]
    pub fn appkit_to_quartz(ax: f64, ay: f64, main_height: f64) -> (f64, f64) {
        (ax, main_height - ay)
    }
}

/// Pure-math bidirectional mapping between downscaled screenshot pixels and global display points.
///
/// Mirrors `freefall/act/mapping.py` (`Mapping`) and `FreefallCore/Mapping.swift` (`Mapping`).
/// Retina / HiDPI displays are handled by mapping directly to logical points rather than backing
/// pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mapping {
    /// Screenshot width in pixels (always treated as `>= 1`).
    pub shot_w: u32,
    /// Screenshot height in pixels (always treated as `>= 1`).
    pub shot_h: u32,
    /// Underlying display geometry in global points.
    pub display: DisplayGeometry,
}

impl Mapping {
    /// Default maximum long-edge pixel dimension for captured vision frames.
    pub const DEFAULT_MAX_EDGE: u32 = 1280;

    /// Creates a [`Mapping`], clamping `shot_w` and `shot_h` to at least `1`.
    pub fn new(shot_w: u32, shot_h: u32, display: DisplayGeometry) -> Self {
        Self {
            shot_w: shot_w.max(1),
            shot_h: shot_h.max(1),
            display,
        }
    }

    /// Creates a [`Mapping`] for a captured frame of size `(frame_w, frame_h)` and optional
    /// [`DisplayGeometry`]. When `display` is `None`, assumes a `1:1` primary display at `(0, 0)`.
    pub fn for_frame(frame_w: u32, frame_h: u32, display: Option<DisplayGeometry>) -> Self {
        let w = frame_w.max(1);
        let h = frame_h.max(1);
        let d =
            display.unwrap_or_else(|| DisplayGeometry::primary(f64::from(w), f64::from(h), 1.0));
        Self::new(w, h, d)
    }

    /// Creates a `1:1` primary-display [`Mapping`] where screenshot pixels equal global points.
    pub fn for_size(width: u32, height: u32) -> Self {
        Self::for_frame(width, height, None)
    }

    /// Creates a [`Mapping`] for `display` with its screenshot dimensions computed by
    /// [`Mapping::frame_size`] capped at `max_edge`.
    pub fn for_display(display: DisplayGeometry, max_edge: u32) -> Self {
        let (w, h) = Self::frame_size(display.width_pt, display.height_pt, display.scale, max_edge);
        Self::new(w, h, display)
    }

    /// Computes downscaled frame dimensions `(width, height)` whose long edge is capped at
    /// `max_edge` pixels while preserving the display's aspect ratio.
    ///
    /// Mirrors `Mapping.frameSize(widthPt:heightPt:scale:maxEdge:)` in `Mapping.swift`.
    pub fn frame_size(width_pt: f64, height_pt: f64, scale: f64, max_edge: u32) -> (u32, u32) {
        if !width_pt.is_finite() || !height_pt.is_finite() || !scale.is_finite() {
            return (1, 1);
        }
        let max_edge_f = f64::from(max_edge.max(1));
        let pw = (width_pt * scale).max(0.0);
        let ph = (height_pt * scale).max(0.0);
        let long = pw.max(ph);
        let k = if long > max_edge_f {
            max_edge_f / long
        } else {
            1.0
        };
        let w = (pw * k).round().max(1.0) as u32;
        let h = (ph * k).round().max(1.0) as u32;
        (w, h)
    }

    /// Display origin X in global points.
    #[inline]
    pub const fn origin_x(&self) -> f64 {
        self.display.x
    }

    /// Display origin Y in global points.
    #[inline]
    pub const fn origin_y(&self) -> f64 {
        self.display.y
    }

    /// Display width in global points.
    #[inline]
    pub const fn width_pt(&self) -> f64 {
        self.display.width_pt
    }

    /// Display height in global points.
    #[inline]
    pub const fn height_pt(&self) -> f64 {
        self.display.height_pt
    }

    /// Platform display identifier.
    #[inline]
    pub const fn display_id(&self) -> u32 {
        self.display.display_id
    }

    /// Maps a screenshot pixel `(x, y)` (clamped to `[0, shot_w - 1] x [0, shot_h - 1]`) to the
    /// center of that pixel in global points, rounded to `0.1` via [`round1`].
    pub fn to_global(&self, x: f64, y: f64) -> (f64, f64) {
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        // Using `max(0.0).min(hi)` also safely maps NaN -> 0.0 without panicking.
        let cx = x.max(0.0).min(f64::from(sw - 1));
        let cy = y.max(0.0).min(f64::from(sh - 1));
        let gx = self.display.x + (cx + 0.5) * self.display.width_pt / f64::from(sw);
        let gy = self.display.y + (cy + 0.5) * self.display.height_pt / f64::from(sh);
        (round1(gx), round1(gy))
    }

    /// Maps a global point `(gx, gy)` to the containing screenshot pixel `(sx, sy)`, or `None` if
    /// the point does not lie on this display.
    pub fn to_shot(&self, gx: f64, gy: f64) -> Option<(u32, u32)> {
        let lx = gx - self.display.x;
        let ly = gy - self.display.y;
        if !(0.0 <= lx && lx < self.display.width_pt && 0.0 <= ly && ly < self.display.height_pt) {
            return None;
        }
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        let sx = ((lx * f64::from(sw) / self.display.width_pt) as u32).min(sw - 1);
        let sy = ((ly * f64::from(sh) / self.display.height_pt) as u32).min(sh - 1);
        Some((sx, sy))
    }

    /// Scales a relative delta `(dx, dy)` from screenshot pixels into global points.
    pub fn scale_delta(&self, dx: f64, dy: f64) -> (f64, f64) {
        let sw = f64::from(self.shot_w.max(1));
        let sh = f64::from(self.shot_h.max(1));
        (
            dx * self.display.width_pt / sw,
            dy * self.display.height_pt / sh,
        )
    }

    /// Maps normalized `[0..=1000]` coordinates to screenshot pixel coordinates
    /// `[0.0, shot_w - 1] x [0.0, shot_h - 1]`.
    pub fn norm1000_to_shot(&self, nx: f64, ny: f64) -> (f64, f64) {
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        let cx = nx.clamp(0.0, 1000.0);
        let cy = ny.clamp(0.0, 1000.0);
        let sx = (cx * f64::from(sw) / 1000.0).min(f64::from(sw - 1));
        let sy = (cy * f64::from(sh) / 1000.0).min(f64::from(sh - 1));
        (sx, sy)
    }

    /// Maps normalized `[0..=1000]` coordinates directly to global points (rounded to `0.1`).
    pub fn norm1000_to_global(&self, nx: f64, ny: f64) -> (f64, f64) {
        let (sx, sy) = self.norm1000_to_shot(nx, ny);
        self.to_global(sx, sy)
    }

    /// Maps a screenshot pixel `(x, y)` (clamped to the frame) to normalized `[0..=1000]`
    /// coordinates at the pixel's center.
    pub fn shot_to_norm1000(&self, x: f64, y: f64) -> (f64, f64) {
        let sw = self.shot_w.max(1);
        let sh = self.shot_h.max(1);
        let cx = x.max(0.0).min(f64::from(sw - 1));
        let cy = y.max(0.0).min(f64::from(sh - 1));
        let nx = ((cx + 0.5) * 1000.0 / f64::from(sw)).clamp(0.0, 1000.0);
        let ny = ((cy + 0.5) * 1000.0 / f64::from(sh)).clamp(0.0, 1000.0);
        (nx, ny)
    }

    /// Maps a global point `(gx, gy)` to normalized `[0..=1000]` coordinates on this display,
    /// or `None` if `(gx, gy)` is outside this display.
    pub fn global_to_norm1000(&self, gx: f64, gy: f64) -> Option<(f64, f64)> {
        if !self.display.contains(gx, gy) {
            return None;
        }
        let nx = ((gx - self.display.x) * 1000.0 / self.display.width_pt).clamp(0.0, 1000.0);
        let ny = ((gy - self.display.y) * 1000.0 / self.display.height_pt).clamp(0.0, 1000.0);
        Some((nx, ny))
    }

    /// Maps unit-normalized `[0.0..=1.0]` coordinates to global points (rounded to `0.1`).
    pub fn unit_to_global(&self, ux: f64, uy: f64) -> (f64, f64) {
        self.norm1000_to_global(ux * 1000.0, uy * 1000.0)
    }

    /// Maps a global point `(gx, gy)` to unit-normalized `[0.0..=1.0]` coordinates on this
    /// display, or `None` if `(gx, gy)` is outside this display.
    pub fn global_to_unit(&self, gx: f64, gy: f64) -> Option<(f64, f64)> {
        let (nx, ny) = self.global_to_norm1000(gx, gy)?;
        Some((nx / 1000.0, ny / 1000.0))
    }
}

/// Collection of displays forming a multi-monitor virtual desktop layout.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DisplayLayout {
    pub displays: Vec<DisplayGeometry>,
}

impl DisplayLayout {
    /// Creates a new [`DisplayLayout`] from the given displays.
    pub fn new(displays: Vec<DisplayGeometry>) -> Self {
        Self { displays }
    }

    /// Returns the display containing global point `(gx, gy)`, if any.
    pub fn display_at(&self, gx: f64, gy: f64) -> Option<&DisplayGeometry> {
        self.displays.iter().find(|d| d.contains(gx, gy))
    }

    /// Returns the display with the given `display_id`, if present.
    pub fn display_by_id(&self, display_id: u32) -> Option<&DisplayGeometry> {
        self.displays.iter().find(|d| d.display_id == display_id)
    }

    /// Returns the main display (`is_main == true`), falling back to the display at `(0, 0)` or
    /// the first display in the layout.
    pub fn main_display(&self) -> Option<&DisplayGeometry> {
        self.displays
            .iter()
            .find(|d| d.is_main)
            .or_else(|| self.displays.iter().find(|d| d.x == 0.0 && d.y == 0.0))
            .or_else(|| self.displays.first())
    }

    /// Returns the bounding rectangle `(min_x, min_y, width, height)` covering all displays,
    /// or `None` if the layout is empty.
    pub fn virtual_bounds(&self) -> Option<(f64, f64, f64, f64)> {
        let first = self.displays.first()?;
        let mut min_x = first.x;
        let mut min_y = first.y;
        let mut max_x = first.x + first.width_pt;
        let mut max_y = first.y + first.height_pt;
        for d in &self.displays[1..] {
            min_x = min_x.min(d.x);
            min_y = min_y.min(d.y);
            max_x = max_x.max(d.x + d.width_pt);
            max_y = max_y.max(d.y + d.height_pt);
        }
        Some((
            min_x,
            min_y,
            (max_x - min_x).max(0.0),
            (max_y - min_y).max(0.0),
        ))
    }

    /// Converts a Quartz global point `(gx, gy)` to AppKit screen coordinates using the main
    /// display's height, or `None` if the layout has no displays.
    pub fn quartz_to_appkit(&self, gx: f64, gy: f64) -> Option<(f64, f64)> {
        let main = self.main_display()?;
        Some(DisplayGeometry::quartz_to_appkit(gx, gy, main.height_pt))
    }

    /// Builds a [`Mapping`] for the display containing `(gx, gy)` capped at `max_edge`.
    pub fn mapping_at(&self, gx: f64, gy: f64, max_edge: u32) -> Option<Mapping> {
        let display = *self.display_at(gx, gy)?;
        Some(Mapping::for_display(display, max_edge))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn macbook_main() -> DisplayGeometry {
        DisplayGeometry::new(1, 0.0, 0.0, 1512.0, 982.0, 2.0, true)
    }

    #[test]
    fn round1_matches_python_round_half_to_even() {
        assert_eq!(round1(0.25), 0.2);
        assert_eq!(round1(0.35), 0.3);
        assert_eq!(round1(2.675), 2.7);
        assert!(round1(-0.04) == 0.0 && round1(-0.04).is_sign_negative());
        assert!(round1(f64::NAN).is_nan());
        assert_eq!(round1(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn frame_size_caps_long_edge_and_preserves_small_displays() {
        let (w, h) = Mapping::frame_size(1512.0, 982.0, 2.0, Mapping::DEFAULT_MAX_EDGE);
        assert_eq!((w, h), (1280, 831));

        let (w2, h2) = Mapping::frame_size(800.0, 600.0, 1.0, Mapping::DEFAULT_MAX_EDGE);
        assert_eq!((w2, h2), (800, 600));

        // Portrait display caps height at max_edge.
        let (pw, ph) = Mapping::frame_size(1080.0, 1920.0, 2.0, 1280);
        assert_eq!((pw, ph), (720, 1280));

        // Degenerate / non-finite inputs never return 0 or panic.
        assert_eq!(Mapping::frame_size(0.0, 0.0, 1.0, 1280), (1, 1));
        assert_eq!(Mapping::frame_size(f64::NAN, 100.0, 1.0, 1280), (1, 1));
    }

    #[test]
    fn to_global_and_back_on_retina_main_display() {
        let m = Mapping::new(1280, 831, macbook_main());
        let (gx, gy) = m.to_global(640.0, 415.0);
        assert!((gx - 756.6).abs() < 0.2, "gx={gx}");
        assert!((gy - 491.0).abs() < 0.6, "gy={gy}");

        let shot = m.to_shot(gx, gy);
        assert_eq!(shot, Some((640, 415)));

        // Out-of-bounds coordinates clamp cleanly to the screenshot edges.
        let (cx, cy) = m.to_global(-50.0, 99_999.0);
        assert!(cx > 0.0 && cx < 2.0);
        assert!(cy < 982.0 && cy > 980.0);

        // NaN inputs clamp safely to (0, 0) pixel center.
        let (nx, ny) = m.to_global(f64::NAN, f64::NAN);
        assert_eq!((nx, ny), m.to_global(0.0, 0.0));
    }

    #[test]
    fn secondary_display_with_negative_origin() {
        let left = DisplayGeometry::new(2, -1920.0, -200.0, 1920.0, 1080.0, 1.0, false);
        let m = Mapping::new(1280, 720, left);

        let (gx, gy) = m.to_global(0.0, 0.0);
        assert!((gx - (-1919.2)).abs() < 0.1, "gx={gx}");
        assert!((gy - (-199.25)).abs() < 0.06, "gy={gy}");

        // Point on the main display returns None for the left display.
        assert_eq!(m.to_shot(10.0, 10.0), None);
        assert!(left.contains(-5.0, 0.0));
        assert!(!left.contains(5.0, 0.0));
        // Exclusive right/bottom boundary.
        assert!(!left.contains(0.0, 0.0));
        assert!(!left.contains(-1920.0, 880.0));
    }

    #[test]
    fn retina_secondary_parity_with_python() {
        let d = DisplayGeometry::new(2, -1440.0, 0.0, 1440.0, 900.0, 2.0, false);
        let m = Mapping::new(1440, 900, d);
        assert_eq!(m.to_global(0.0, 0.0), (-1439.5, 0.5));
        assert_eq!(m.to_global(5000.0, -3.0), (-0.5, 0.5));
        assert_eq!(m.to_shot(-1439.5, 0.5), Some((0, 0)));
        assert_eq!(m.to_shot(10.0, 0.5), None);
    }

    #[test]
    fn for_frame_without_display_uses_identity_primary() {
        let m = Mapping::for_frame(1280, 720, None);
        assert_eq!(m.display_id(), 0);
        assert_eq!(m.origin_x(), 0.0);
        assert_eq!(m.origin_y(), 0.0);
        assert_eq!(m.width_pt(), 1280.0);
        assert_eq!(m.height_pt(), 720.0);
        assert_eq!(m.to_global(10.0, 20.0), (10.5, 20.5));
        assert_eq!(m.scale_delta(10.0, -5.0), (10.0, -5.0));
    }

    #[test]
    fn scale_delta_accounts_for_downscale_ratio() {
        let d = DisplayGeometry::new(1, 0.0, 0.0, 2560.0, 1440.0, 1.0, true);
        let m = Mapping::new(1280, 720, d);
        assert_eq!(m.scale_delta(10.0, -20.0), (20.0, -40.0));
    }

    #[test]
    fn quartz_appkit_and_backing_pixel_conversions() {
        let main = macbook_main();
        assert_eq!(
            DisplayGeometry::quartz_to_appkit(100.0, 200.0, main.height_pt),
            (100.0, 782.0)
        );
        assert_eq!(
            DisplayGeometry::appkit_to_quartz(100.0, 782.0, main.height_pt),
            (100.0, 200.0)
        );

        assert_eq!(main.backing_size(), (3024.0, 1964.0));
        assert_eq!(main.to_backing_pixels(10.0, 20.0), Some((20.0, 40.0)));
        assert_eq!(main.to_backing_pixels(-1.0, 20.0), None);
        assert_eq!(main.from_backing_pixels(20.0, 40.0), (10.0, 20.0));
    }

    #[test]
    fn normalized_1000_and_unit_round_trips() {
        let d = DisplayGeometry::new(2, -1920.0, 0.0, 1920.0, 1080.0, 1.0, false);
        let m = Mapping::new(1280, 720, d);

        let (sx, sy) = m.norm1000_to_shot(500.0, 500.0);
        assert_eq!((sx, sy), (640.0, 360.0));

        let (gx, gy) = m.norm1000_to_global(500.0, 500.0);
        assert_eq!((gx, gy), m.to_global(640.0, 360.0));

        let (nx, ny) = m.global_to_norm1000(-960.0, 540.0).unwrap();
        assert!((nx - 500.0).abs() < 1e-6);
        assert!((ny - 500.0).abs() < 1e-6);

        let (ux, uy) = m.global_to_unit(-960.0, 540.0).unwrap();
        assert!((ux - 0.5).abs() < 1e-6);
        assert!((uy - 0.5).abs() < 1e-6);
        assert_eq!(m.unit_to_global(0.5, 0.5), (gx, gy));

        // Out-of-range normalized values clamp safely.
        assert_eq!(m.norm1000_to_shot(-50.0, 1500.0), (0.0, 719.0));
        assert_eq!(m.global_to_norm1000(50.0, 50.0), None);
    }

    #[test]
    fn multi_monitor_display_layout() {
        let main = macbook_main();
        let left = DisplayGeometry::new(2, -1920.0, -100.0, 1920.0, 1080.0, 1.0, false);
        let layout = DisplayLayout::new(vec![main, left]);

        assert_eq!(layout.main_display(), Some(&main));
        assert_eq!(layout.display_by_id(2), Some(&left));
        assert_eq!(layout.display_at(500.0, 500.0), Some(&main));
        assert_eq!(layout.display_at(-500.0, 500.0), Some(&left));
        assert_eq!(layout.display_at(5000.0, 5000.0), None);

        // Bounds span [-1920, 1512] x [-100, 982] => width 3432, height 1082.
        assert_eq!(
            layout.virtual_bounds(),
            Some((-1920.0, -100.0, 3432.0, 1082.0))
        );
        assert_eq!(layout.quartz_to_appkit(10.0, 100.0), Some((10.0, 882.0)));

        let m = layout
            .mapping_at(-500.0, 500.0, Mapping::DEFAULT_MAX_EDGE)
            .unwrap();
        assert_eq!(m.display_id(), 2);
        assert_eq!((m.shot_w, m.shot_h), (1280, 720));
    }

    #[test]
    fn zero_shot_dimensions_do_not_panic_or_divide_by_zero() {
        let m = Mapping {
            shot_w: 0,
            shot_h: 0,
            display: DisplayGeometry::primary(100.0, 100.0, 1.0),
        };
        assert_eq!(m.to_global(0.0, 0.0), (50.0, 50.0));
        assert_eq!(m.to_shot(50.0, 50.0), Some((0, 0)));
        assert_eq!(m.scale_delta(1.0, 1.0), (100.0, 100.0));
    }
}
