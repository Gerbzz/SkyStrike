//! Floating command panel placement, screen clamping, max-height, and
//! non-covering buddy pill placement math ported cleanly from Freefall's
//! `PillPlacement.swift`, `CommandBox.swift`, `CommandPanel.swift`, and
//! `Overlay.swift`.
//!
//! # Coordinate Systems
//! - **Top-down (Quartz / Win32 / `egui`)**: origin at the top-left of the
//!   primary display, `x` right, `y` down. Used directly by [`PillPlacement`]
//!   and the `*_top_down` methods on [`CommandBox`].
//! - **Bottom-up (AppKit)**: origin at the bottom-left of the primary display,
//!   `x` right, `y` up. Used by [`CommandBox::clamped`],
//!   [`CommandBox::floating_origin`], and [`CommandBox::move_only_origin`] to
//!   preserve exact parity with Freefall's `CommandBox.swift`.
//!
//! Use [`PillPlacement::quartz_from_appkit`] and
//! [`PillPlacement::appkit_from_quartz`] to convert rectangles between the two
//! spaces.

use serde::{Deserialize, Serialize};

/// Margin in logical points kept between the buddy pill and the edges of the
/// screen's visible frame (`PillPlacement.margin`).
pub const PILL_MARGIN: f64 = 8.0;

/// Vertical gap between the buddy and its pill (`Theme.Buddy.pillGap`).
pub const BUDDY_PILL_GAP: f64 = 22.0;

/// Offset from the buddy body center to the pill center
/// (`Theme.Buddy.pillGap + 15.0`).
pub const PILL_DROP: f64 = BUDDY_PILL_GAP + 15.0;

/// Fallback pill size used until the pill has been measured once
/// (`PillPlacement.defaultSize`).
pub const DEFAULT_PILL_SIZE: Size = Size {
    width: 320.0,
    height: 34.0,
};

/// Offset from the buddy's pointer tip to its body center
/// (`Theme.Buddy.tipToCenter`).
pub const BUDDY_TIP_TO_CENTER: Size = Size {
    width: 13.0,
    height: 13.0,
};

/// Extra padding around a screen's bounds within which the buddy tip is
/// considered near that screen (`Overlay.swift` `-60` inset).
pub const TIP_NEAR_PADDING: f64 = 60.0;

/// Vertical points reserved outside the command box inside a screen's visible
/// frame (popover arrow/border or floating window gap + shadow;
/// `CommandBox.reserve`).
pub const COMMAND_BOX_RESERVE: f64 = 48.0;

/// Default gap in points between the top of the visible frame (below the menu
/// bar / top bar) and the floating command box (`CommandBox.floatingOrigin`).
pub const DEFAULT_FLOATING_GAP: f64 = 12.0;

/// Default backing-scale rounding tolerance in points used by
/// [`CommandBox::fits`] (`CommandBox.fits`).
pub const DEFAULT_FIT_TOLERANCE: f64 = 1.0;

/// 2D point in logical screen points.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn offset(self, dx: f64, dy: f64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

/// 2D extent in logical screen points.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Size {
    pub width: f64,
    pub height: f64,
}

impl Size {
    pub const ZERO: Self = Self {
        width: 0.0,
        height: 0.0,
    };

    #[inline]
    pub const fn new(width: f64, height: f64) -> Self {
        Self { width, height }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }
}

/// Axis-aligned rectangle in logical screen points.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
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
    pub const fn from_origin_size(origin: Point, size: Size) -> Self {
        Self {
            x: origin.x,
            y: origin.y,
            width: size.width,
            height: size.height,
        }
    }

    #[inline]
    pub fn from_center_size(center: Point, size: Size) -> Self {
        Self {
            x: center.x - size.width * 0.5,
            y: center.y - size.height * 0.5,
            width: size.width,
            height: size.height,
        }
    }

    #[inline]
    pub fn from_ltrb(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        }
    }

    /// Converts `[left, top, right, bottom]` pixel bounds (as used by
    /// [`crate::types::UiElement`] and [`crate::types::WindowInfo`]) into a
    /// `Rect`.
    #[inline]
    pub fn from_bounds_i32(bounds: [i32; 4]) -> Self {
        Self::from_ltrb(
            f64::from(bounds[0]),
            f64::from(bounds[1]),
            f64::from(bounds[2]),
            f64::from(bounds[3]),
        )
    }

    #[inline]
    pub const fn origin(self) -> Point {
        Point {
            x: self.x,
            y: self.y,
        }
    }

    #[inline]
    pub const fn size(self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    #[inline]
    pub const fn min_x(self) -> f64 {
        self.x
    }

    #[inline]
    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    #[inline]
    pub fn mid_x(self) -> f64 {
        self.x + self.width * 0.5
    }

    #[inline]
    pub const fn min_y(self) -> f64 {
        self.y
    }

    #[inline]
    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    #[inline]
    pub fn mid_y(self) -> f64 {
        self.y + self.height * 0.5
    }

    #[inline]
    pub fn center(self) -> Point {
        Point {
            x: self.mid_x(),
            y: self.mid_y(),
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    /// Shrinks (positive `dx`/`dy`) or expands (negative `dx`/`dy`) the
    /// rectangle symmetrically about its center.
    #[inline]
    pub fn inset_by(self, dx: f64, dy: f64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: self.width - 2.0 * dx,
            height: self.height - 2.0 * dy,
        }
    }

    #[inline]
    pub fn offset_by(self, dx: f64, dy: f64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: self.width,
            height: self.height,
        }
    }

    /// Half-open point containment `[min_x, max_x) x [min_y, max_y)`, matching
    /// CoreGraphics `CGRect.contains(CGPoint)`.
    #[inline]
    pub fn contains_point(self, p: Point) -> bool {
        !self.is_empty()
            && p.x >= self.min_x()
            && p.x < self.max_x()
            && p.y >= self.min_y()
            && p.y < self.max_y()
    }

    /// Closed point containment `[min_x, max_x] x [min_y, max_y]`.
    ///
    /// Used when resolving display ownership because pointer locations can land
    /// directly on a display's right or bottom/top boundary.
    #[inline]
    pub fn contains_point_inclusive(self, p: Point) -> bool {
        !self.is_empty()
            && p.x >= self.min_x()
            && p.x <= self.max_x()
            && p.y >= self.min_y()
            && p.y <= self.max_y()
    }

    /// Inclusive rectangle containment, matching `CGRect.contains(CGRect)`.
    #[inline]
    pub fn contains_rect(self, other: Rect) -> bool {
        self.width >= 0.0
            && self.height >= 0.0
            && other.width >= 0.0
            && other.height >= 0.0
            && self.min_x() <= other.min_x()
            && self.min_y() <= other.min_y()
            && self.max_x() >= other.max_x()
            && self.max_y() >= other.max_y()
    }

    /// Strict interior overlap (`CGRect.intersects`), so edge-touching
    /// rectangles do not intersect.
    #[inline]
    pub fn intersects(self, other: Rect) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.min_x() < other.max_x()
            && self.max_x() > other.min_x()
            && self.min_y() < other.max_y()
            && self.max_y() > other.min_y()
    }

    /// Squared Euclidean distance from `p` to the nearest point inside or on
    /// the boundary of `self` (`0.0` when `p` lies inside or on an edge).
    #[inline]
    pub fn squared_distance_to_point(self, p: Point) -> f64 {
        let dx = (self.min_x() - p.x).max(0.0).max(p.x - self.max_x());
        let dy = (self.min_y() - p.y).max(0.0).max(p.y - self.max_y());
        dx * dx + dy * dy
    }
}

/// One display: its full bounds and its usable visible frame (excluding the
/// taskbar/Dock, menu bar, and camera notch strip).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Screen {
    pub bounds: Rect,
    pub visible: Rect,
}

impl Screen {
    #[inline]
    pub const fn new(bounds: Rect, visible: Rect) -> Self {
        Self { bounds, visible }
    }

    /// Returns `self.visible` translated into this screen's local coordinate
    /// system (where `self.bounds.origin()` becomes `(0, 0)`).
    #[inline]
    pub fn local_visible(self) -> Rect {
        self.visible.offset_by(-self.bounds.x, -self.bounds.y)
    }
}

/// Resolved buddy pill placement in global top-down screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlacedPill {
    /// Index of the owning display inside the `screens` slice.
    pub screen_index: usize,
    /// Pill center in global top-down points.
    pub center: Point,
    /// Full pill bounding rectangle in global top-down points.
    pub frame: Rect,
}

/// Buddy confirmation/label pill placement math in top-down (Quartz / Win32 /
/// `egui`) global coordinates.
///
/// The pill sits centered below the buddy body, flips above the buddy body
/// when there is no room below (so it never covers the buddy), and clamps
/// cleanly inside the owning display's visible frame minus [`PILL_MARGIN`].
/// If the pill is wider than the usable screen width, its right edge is kept
/// in bounds so the Cancel and Now controls stay reachable.
pub struct PillPlacement;

impl PillPlacement {
    /// Converts a bottom-left-origin (AppKit) rectangle into top-left-origin
    /// (Quartz / Win32) coordinates given `primary_height`, the height of the
    /// primary display.
    #[inline]
    pub fn quartz_from_appkit(rect: Rect, primary_height: f64) -> Rect {
        Rect::new(
            rect.min_x(),
            primary_height - rect.max_y(),
            rect.width,
            rect.height,
        )
    }

    /// Converts a top-left-origin (Quartz / Win32) rectangle into
    /// bottom-left-origin (AppKit) coordinates given `primary_height`.
    #[inline]
    pub fn appkit_from_quartz(rect: Rect, primary_height: f64) -> Rect {
        // Algebraic involution of `quartz_from_appkit`.
        Self::quartz_from_appkit(rect, primary_height)
    }

    /// Picks the single display that owns and draws the pill for `tip`:
    /// - The first screen whose `bounds` contains `tip` (inclusive of all
    ///   edges; where two displays touch, the first listed wins).
    /// - Otherwise, the nearest screen by squared Euclidean distance to
    ///   `bounds` (ties favor the first listed).
    /// - Returns `None` only when `screens` is empty.
    pub fn owner(tip: Point, screens: &[Screen]) -> Option<usize> {
        if let Some(idx) = screens
            .iter()
            .position(|s| s.bounds.contains_point_inclusive(tip))
        {
            return Some(idx);
        }

        let mut best: Option<(usize, f64)> = None;
        for (idx, screen) in screens.iter().enumerate() {
            let dist = screen.bounds.squared_distance_to_point(tip);
            match best {
                None => best = Some((idx, dist)),
                Some((_, best_dist)) if dist < best_dist => best = Some((idx, dist)),
                _ => {}
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Computes the buddy body center from the buddy's tip position.
    #[inline]
    pub fn body_center_from_tip(tip: Point) -> Point {
        Point::new(
            tip.x + BUDDY_TIP_TO_CENTER.width,
            tip.y + BUDDY_TIP_TO_CENTER.height,
        )
    }

    /// Computes the pill center for a buddy body center `body`, pill `size`,
    /// and top-down screen `visible` frame using [`PILL_MARGIN`] and
    /// [`PILL_DROP`].
    #[inline]
    pub fn center(body: Point, size: Size, visible: Rect) -> Point {
        Self::center_with(body, size, visible, PILL_MARGIN, PILL_DROP)
    }

    /// Parameterized version of [`Self::center`] allowing custom `margin` and
    /// vertical `drop` distance.
    pub fn center_with(body: Point, size: Size, visible: Rect, margin: f64, drop: f64) -> Point {
        let area = visible.inset_by(margin, margin);
        if area.width <= 0.0 || area.height <= 0.0 {
            return Point::new(visible.mid_x(), visible.mid_y());
        }
        let hw = size.width * 0.5;
        let hh = size.height * 0.5;

        let x = if size.width >= area.width {
            // Keep the right edge (where Cancel and Now sit) reachable.
            area.max_x() - hw
        } else {
            body.x.max(area.min_x() + hw).min(area.max_x() - hw)
        };

        let mut y = body.y + drop;
        if y + hh > area.max_y() {
            // Not enough room below the buddy: flip above so the pill does not
            // cover the buddy body.
            y = body.y - drop;
        }
        y = if size.height >= area.height {
            area.min_y() + hh
        } else {
            y.max(area.min_y() + hh).min(area.max_y() - hh)
        };

        Point::new(x, y)
    }

    /// Returns the pill bounding rectangle for a buddy body center `body`.
    #[inline]
    pub fn frame(body: Point, size: Size, visible: Rect) -> Rect {
        Rect::from_center_size(Self::center(body, size, visible), size)
    }

    /// Returns the pill bounding rectangle directly from a buddy `tip`.
    #[inline]
    pub fn frame_for_tip(tip: Point, size: Size, visible: Rect) -> Rect {
        Self::frame(Self::body_center_from_tip(tip), size, visible)
    }

    /// Returns whether a screen-local buddy tip lies within
    /// [`TIP_NEAR_PADDING`] points of a screen of `screen_size`.
    #[inline]
    pub fn is_tip_near_screen(local_tip: Point, screen_size: Size) -> bool {
        Rect::from_origin_size(Point::ZERO, screen_size)
            .inset_by(-TIP_NEAR_PADDING, -TIP_NEAR_PADDING)
            .contains_point(local_tip)
    }

    /// Whether a given screen draws the pill (`OverlayRootView.drawsPill`).
    ///
    /// Only the owning screen ever draws it. An active confirmation prompt
    /// (`asking == true`) is always drawn on the owning screen even when the
    /// buddy is hidden or its tip is off-screen; passive status labels follow
    /// the visible buddy when its tip is near the screen.
    #[inline]
    pub const fn draws_pill(buddy_visible: bool, asking: bool, tip_near: bool, owns: bool) -> bool {
        if !owns {
            return false;
        }
        asking || (buddy_visible && tip_near)
    }

    /// End-to-end multi-monitor placement: resolves the owning screen for
    /// `tip` and computes the non-covering, visible-frame-clamped pill center
    /// and rectangle in global top-down coordinates.
    pub fn place_on_screens(tip: Point, size: Size, screens: &[Screen]) -> Option<PlacedPill> {
        let screen_index = Self::owner(tip, screens)?;
        let body = Self::body_center_from_tip(tip);
        let center = Self::center(body, size, screens[screen_index].visible);
        let frame = Rect::from_center_size(center, size);
        Some(PlacedPill {
            screen_index,
            center,
            frame,
        })
    }
}

/// How the command box should be presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandBoxPresentation {
    /// Anchored to the tray / menu-bar icon button.
    Popover,
    /// Standalone floating panel centered beneath the top bar.
    Floating,
}

/// Lightweight shortcut descriptor used for open-shortcut conflict checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShortcutRef {
    /// Canonical key+modifier representation used to detect identical bindings.
    pub canonical: String,
    /// User-facing display label (e.g. `"⇧⌘Space"` or `"Ctrl+Shift+Space"`).
    pub display: String,
}

impl ShortcutRef {
    pub fn new(canonical: impl Into<String>, display: impl Into<String>) -> Self {
        Self {
            canonical: canonical.into(),
            display: display.into(),
        }
    }

    pub fn from_display(display: impl Into<String>) -> Self {
        let display = display.into();
        Self {
            canonical: display.clone(),
            display,
        }
    }
}

/// Vertical axis orientation for [`PanelFitCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateOrientation {
    /// Origin top-left, `y` increases downward (Win32 / Quartz / `egui`).
    TopDown,
    /// Origin bottom-left, `y` increases upward (AppKit).
    BottomUp,
}

/// Floating command panel presentation, notch avoidance, shortcut diagnostics,
/// max-height, fit checks, and screen clamping math ported from Freefall's
/// `CommandBox.swift` and `CommandPanel.swift`.
pub struct CommandBox;

impl CommandBox {
    /// Chooses popover presentation only when the menu-bar/tray button is
    /// visible, has positive dimensions, has its center inside `screen`, and
    /// does not intersect `notch`; otherwise falls back to floating panel.
    pub fn presentation(
        button: Option<Rect>,
        visible: bool,
        screen: Option<Rect>,
        notch: Option<Rect>,
    ) -> CommandBoxPresentation {
        let (Some(b), Some(s)) = (button, screen) else {
            return CommandBoxPresentation::Floating;
        };
        if !visible || b.width <= 0.0 || b.height <= 0.0 || !s.contains_point(b.center()) {
            return CommandBoxPresentation::Floating;
        }
        if let Some(n) = notch
            && n.intersects(b)
        {
            return CommandBoxPresentation::Floating;
        }
        CommandBoxPresentation::Popover
    }

    /// Computes the camera-notch strip between the top-left and top-right
    /// auxiliary areas; returns `None` on displays without a notch or when
    /// areas are empty or non-separated.
    pub fn notch(left_area: Option<Rect>, right_area: Option<Rect>) -> Option<Rect> {
        let (l, r) = (left_area?, right_area?);
        if l.is_empty() || r.is_empty() || r.min_x() <= l.max_x() {
            return None;
        }
        Some(Rect::new(
            l.max_x(),
            l.min_y().min(r.min_y()),
            r.min_x() - l.max_x(),
            l.height.max(r.height),
        ))
    }

    /// Explains why the open-command-box shortcut cannot work, or returns
    /// `None` when the shortcut is disabled (`open.is_none()`) or valid.
    pub fn open_shortcut_problem(
        open: Option<&ShortcutRef>,
        talk: &ShortcutRef,
        stop: Option<&ShortcutRef>,
        system_held: bool,
        registered: bool,
    ) -> Option<String> {
        let open = open?;
        let fix = "Pick another in Settings > Shortcuts > Open the command box.";
        if open.canonical == talk.canonical {
            return Some(format!(
                "{} is your talk shortcut, so it cannot also open the command box. {}",
                open.display, fix
            ));
        }
        if stop.is_some_and(|s| open.canonical == s.canonical) {
            return Some(format!(
                "{} is your stop shortcut, so it cannot also open the command box. {}",
                open.display, fix
            ));
        }
        if system_held {
            return Some(format!(
                "{} switches the keyboard input source on this Mac. {}",
                open.display, fix
            ));
        }
        if !registered {
            return Some(format!(
                "{} is already used by another app. {}",
                open.display, fix
            ));
        }
        None
    }

    /// Tallest height the command box may reach on a display with
    /// `visible_frame`, leaving [`COMMAND_BOX_RESERVE`] points clear so the ask
    /// field, mode selector, and footer remain reachable.
    #[inline]
    pub fn max_height(visible_frame: Rect) -> f64 {
        (visible_frame.height - COMMAND_BOX_RESERVE)
            .floor()
            .max(0.0)
    }

    /// Returns `true` when `frame` lies fully inside `visible_frame` within
    /// [`DEFAULT_FIT_TOLERANCE`] (1 pt).
    #[inline]
    pub fn fits(frame: Rect, visible_frame: Rect) -> bool {
        Self::fits_with_tolerance(frame, visible_frame, DEFAULT_FIT_TOLERANCE)
    }

    /// Returns `true` when `frame` lies fully inside `visible_frame` expanded
    /// by `tolerance` on every edge.
    #[inline]
    pub fn fits_with_tolerance(frame: Rect, visible_frame: Rect, tolerance: f64) -> bool {
        visible_frame
            .inset_by(-tolerance, -tolerance)
            .contains_rect(frame)
    }

    /// Moves `frame` the least distance to lie fully inside `visible_frame`
    /// (**AppKit bottom-left origin, y-up**). Shrinks only when `frame` is
    /// larger than `visible_frame`, preserving its top edge (`max_y`) so the
    /// ask field remains at the top.
    pub fn clamped(frame: Rect, visible_frame: Rect) -> Rect {
        let w = frame.width.max(0.0).min(visible_frame.width.max(0.0));
        let h = frame.height.max(0.0).min(visible_frame.height.max(0.0));
        let x = frame
            .min_x()
            .max(visible_frame.min_x())
            .min(visible_frame.max_x() - w);
        let top = frame
            .max_y()
            .max(visible_frame.min_y() + h)
            .min(visible_frame.max_y());
        Rect::new(x, top - h, w, h)
    }

    /// Moves `frame` the least distance to lie fully inside `visible_frame`
    /// (**top-left origin, y-down**, for Win32 / Quartz / `egui`). Shrinks
    /// only when `frame` is larger than `visible_frame`, preserving its top
    /// edge (`min_y`) so the ask field remains at the top.
    pub fn clamped_top_down(frame: Rect, visible_frame: Rect) -> Rect {
        let w = frame.width.max(0.0).min(visible_frame.width.max(0.0));
        let h = frame.height.max(0.0).min(visible_frame.height.max(0.0));
        let x = frame
            .min_x()
            .max(visible_frame.min_x())
            .min(visible_frame.max_x() - w);
        let y = frame
            .min_y()
            .max(visible_frame.min_y())
            .min(visible_frame.max_y() - h);
        Rect::new(x, y, w, h)
    }

    /// Window origin (bottom-left, AppKit y-up) of the floating command box:
    /// horizontally centered, [`DEFAULT_FLOATING_GAP`] below the top of
    /// `visible_frame`, and clamped inside it.
    #[inline]
    pub fn floating_origin(size: Size, visible_frame: Rect) -> Point {
        Self::floating_origin_with_gap(size, visible_frame, DEFAULT_FLOATING_GAP)
    }

    /// Parameterized AppKit y-up floating origin with an explicit top `gap`.
    pub fn floating_origin_with_gap(size: Size, visible_frame: Rect, gap: f64) -> Point {
        let want = Rect::new(
            (visible_frame.mid_x() - size.width * 0.5).round(),
            (visible_frame.max_y() - size.height - gap).round(),
            size.width,
            size.height,
        );
        Self::clamped(want, visible_frame).origin()
    }

    /// Window origin (top-left, Win32 / Quartz / `egui` y-down) of the
    /// floating command box: horizontally centered, [`DEFAULT_FLOATING_GAP`]
    /// below the top of `visible_frame`, and clamped inside it.
    #[inline]
    pub fn floating_origin_top_down(size: Size, visible_frame: Rect) -> Point {
        Self::floating_origin_top_down_with_gap(size, visible_frame, DEFAULT_FLOATING_GAP)
    }

    /// Parameterized top-down y-down floating origin with an explicit top
    /// `gap`.
    pub fn floating_origin_top_down_with_gap(size: Size, visible_frame: Rect, gap: f64) -> Point {
        let want = Rect::new(
            (visible_frame.mid_x() - size.width * 0.5).round(),
            (visible_frame.min_y() + gap).round(),
            size.width,
            size.height,
        );
        Self::clamped_top_down(want, visible_frame).origin()
    }

    /// Move-only panel origin in **AppKit y-up** coordinates
    /// (`CommandPanelFit.origin`).
    ///
    /// Moves the panel the least distance to lie inside `visible_frame` without
    /// resizing it (preventing layout feedback loops when moving across screens
    /// of different heights). If `frame` is taller than `visible_frame`, its
    /// top edge (`max_y`) stays pinned to `visible_frame.max_y()` so the ask
    /// field stays reachable.
    pub fn move_only_origin(frame: Rect, visible_frame: Rect) -> Point {
        let inside = Self::clamped(frame, visible_frame);
        if frame.height <= visible_frame.height {
            inside.origin()
        } else {
            Point::new(inside.min_x(), visible_frame.max_y() - frame.height)
        }
    }

    /// Move-only panel origin in **top-down y-down** coordinates
    /// (Win32 / Quartz / `egui`).
    ///
    /// Moves the panel the least distance to lie inside `visible_frame` without
    /// resizing it; if `frame` is taller than `visible_frame`, its top edge
    /// (`min_y`) stays pinned to `visible_frame.min_y()`.
    pub fn move_only_origin_top_down(frame: Rect, visible_frame: Rect) -> Point {
        let inside = Self::clamped_top_down(frame, visible_frame);
        if frame.height <= visible_frame.height {
            inside.origin()
        } else {
            Point::new(inside.min_x(), visible_frame.min_y())
        }
    }

    /// Returns the visible frame of the display containing `pointer` (inclusive
    /// of all four edges; where two displays touch, the first listed wins),
    /// falling back to the first display (primary) when `pointer` is off every
    /// display, or `None` when `screens` is empty.
    pub fn visible_frame_at(pointer: Point, screens: &[Screen]) -> Option<Rect> {
        let on = screens
            .iter()
            .find(|s| s.bounds.contains_point_inclusive(pointer));
        on.or_else(|| screens.first()).map(|s| s.visible)
    }
}

/// Output of one [`PanelFitCoordinator::run_pass`] step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanelFitStep {
    /// New max height to apply to the panel's content when the screen height
    /// limit changed.
    pub new_max_height: Option<f64>,
    /// New window origin to move the panel to without resizing, if needed.
    pub move_to_origin: Option<Point>,
    /// Suggested retry delay in seconds when the move was deferred because the
    /// user is currently dragging the window.
    pub retry_after_secs: Option<f64>,
}

/// Pure-Rust state machine porting Freefall's `CommandPanelFit` (public #2672):
/// - Coalesces bursty resize / screen-change events into a single deferred pass.
/// - Updates the content max-height whenever the panel enters a screen with a
///   different visible height so content shrinks cleanly instead of fighting
///   the window size.
/// - Defers repositioning while the user holds the mouse button during a drag
///   so the panel never jumps under the pointer.
/// - Only moves the panel (`move_only_origin`), never forcefully resizing it
///   against its content.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanelFitCoordinator {
    orientation: CoordinateOrientation,
    limit: f64,
    pending: bool,
    passes: usize,
}

impl PanelFitCoordinator {
    /// Retry cadence in seconds while waiting for a window drag to finish.
    pub const DRAG_RETRY_SECS: f64 = 0.1;

    pub fn new(initial_visible: Rect, orientation: CoordinateOrientation) -> Self {
        Self {
            orientation,
            limit: CommandBox::max_height(initial_visible),
            pending: false,
            passes: 0,
        }
    }

    #[inline]
    pub const fn limit(&self) -> f64 {
        self.limit
    }

    #[inline]
    pub const fn is_pending(&self) -> bool {
        self.pending
    }

    #[inline]
    pub const fn passes(&self) -> usize {
        self.passes
    }

    /// Marks a fit pass as pending. Returns `true` only on the transition from
    /// idle to pending so callers schedule at most one deferred check per turn.
    pub fn schedule_fit(&mut self) -> bool {
        if self.pending {
            return false;
        }
        self.pending = true;
        true
    }

    /// Runs one deferred fit pass for the panel's current `frame` and screen
    /// `visible_frame`.
    pub fn run_pass(
        &mut self,
        frame: Rect,
        visible_frame: Rect,
        is_dragging: bool,
    ) -> PanelFitStep {
        self.pending = false;
        self.passes += 1;

        let want = CommandBox::max_height(visible_frame);
        let new_max_height = if (want - self.limit).abs() > f64::EPSILON {
            self.limit = want;
            Some(want)
        } else {
            None
        };

        if is_dragging {
            self.pending = true;
            return PanelFitStep {
                new_max_height,
                move_to_origin: None,
                retry_after_secs: Some(Self::DRAG_RETRY_SECS),
            };
        }

        let target = match self.orientation {
            CoordinateOrientation::TopDown => {
                CommandBox::move_only_origin_top_down(frame, visible_frame)
            }
            CoordinateOrientation::BottomUp => CommandBox::move_only_origin(frame, visible_frame),
        };
        let move_to_origin = if target != frame.origin() {
            Some(target)
        } else {
            None
        };

        PanelFitStep {
            new_max_height,
            move_to_origin,
            retry_after_secs: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- Shared fixtures mirroring Freefall's test suites ---

    /// 1440x900 main display (Quartz top-down): 25 pt menu bar, 70 pt Dock.
    fn pill_main_screen() -> Screen {
        Screen::new(
            Rect::new(0.0, 0.0, 1440.0, 900.0),
            Rect::new(0.0, 25.0, 1440.0, 805.0),
        )
    }

    /// Typical confirmation pill size from `PillPlacementTests.swift`.
    const CONFIRM_PILL: Size = Size::new(330.0, 34.0);

    fn on_screen(rect: Rect, screen: Screen) -> bool {
        screen
            .visible
            .inset_by(PILL_MARGIN - 0.001, PILL_MARGIN - 0.001)
            .contains_rect(rect)
    }

    /// 14-inch MacBook Pro screen (AppKit bottom-up): notch spans x 680..832.
    fn mbp14_screen() -> Rect {
        Rect::new(0.0, 0.0, 1512.0, 982.0)
    }

    fn mbp14_left() -> Rect {
        Rect::new(0.0, 950.0, 680.0, 32.0)
    }

    fn mbp14_right() -> Rect {
        Rect::new(832.0, 950.0, 680.0, 32.0)
    }

    /// 1920x1080 display (AppKit bottom-up): 25 pt menu bar, 70 pt Dock.
    fn full_hd() -> Screen {
        Screen::new(
            Rect::new(0.0, 0.0, 1920.0, 1080.0),
            Rect::new(0.0, 70.0, 1920.0, 985.0),
        )
    }

    /// Notched 14" MBP (AppKit bottom-up).
    fn notched_mbp() -> Screen {
        Screen::new(mbp14_screen(), Rect::new(0.0, 60.0, 1512.0, 890.0))
    }

    /// 2560x1440 display stacked above 1920x1080 main (AppKit bottom-up).
    fn above_display() -> Screen {
        Screen::new(
            Rect::new(-320.0, 1080.0, 2560.0, 1440.0),
            Rect::new(-320.0, 1080.0, 2560.0, 1415.0),
        )
    }

    fn floating_rect(size: Size, visible: Rect) -> Rect {
        Rect::from_origin_size(CommandBox::floating_origin(size, visible), size)
    }

    // =========================================================================
    // PillPlacement tests (1:1 parity with PillPlacementTests.swift & PillSlotTests.swift)
    // =========================================================================

    #[test]
    fn pill_field_in_middle_sits_under_buddy() {
        let main = pill_main_screen();
        let target = Point::new(700.0, 400.0);
        let body = PillPlacement::body_center_from_tip(target);
        let c = PillPlacement::center(body, CONFIRM_PILL, main.visible);
        assert_eq!(c, Point::new(713.0, 413.0 + BUDDY_PILL_GAP + 15.0));
    }

    #[test]
    fn pill_window_at_right_edge_clamps_inside() {
        let main = pill_main_screen();
        let r = PillPlacement::frame_for_tip(Point::new(1410.0, 400.0), CONFIRM_PILL, main.visible);
        assert!(on_screen(r, main));
        assert_eq!(r.max_x(), 1440.0 - PILL_MARGIN);
    }

    #[test]
    fn pill_window_at_bottom_edge_flips_above_buddy() {
        let main = pill_main_screen();
        let target = Point::new(700.0, 815.0);
        let r = PillPlacement::frame_for_tip(target, CONFIRM_PILL, main.visible);
        assert!(on_screen(r, main));
        assert!(r.max_y() < PillPlacement::body_center_from_tip(target).y);
    }

    #[test]
    fn pill_window_at_bottom_right_corner() {
        let main = pill_main_screen();
        let r = PillPlacement::frame_for_tip(Point::new(1425.0, 820.0), CONFIRM_PILL, main.visible);
        assert!(on_screen(r, main));
    }

    #[test]
    fn pill_window_partly_off_screen() {
        let main = pill_main_screen();
        assert!(on_screen(
            PillPlacement::frame_for_tip(Point::new(1436.0, 300.0), CONFIRM_PILL, main.visible),
            main,
        ));
        assert!(on_screen(
            PillPlacement::frame_for_tip(Point::new(500.0, 880.0), CONFIRM_PILL, main.visible),
            main,
        ));
        assert!(on_screen(
            PillPlacement::frame_for_tip(Point::new(-30.0, 10.0), CONFIRM_PILL, main.visible),
            main,
        ));
    }

    #[test]
    fn pill_tiny_window_in_corners() {
        let main = pill_main_screen();
        let window = Rect::new(1320.0, 750.0, 120.0, 80.0);
        let r = PillPlacement::frame_for_tip(window.center(), CONFIRM_PILL, main.visible);
        assert!(r.width > window.width);
        assert!(on_screen(r, main));
        assert!(on_screen(
            PillPlacement::frame_for_tip(Point::new(60.0, 30.0), CONFIRM_PILL, main.visible),
            main,
        ));
    }

    #[test]
    fn pill_wider_than_screen_keeps_right_edge_controls() {
        let narrow = Screen::new(
            Rect::new(0.0, 0.0, 300.0, 400.0),
            Rect::new(0.0, 25.0, 300.0, 375.0),
        );
        let r = PillPlacement::frame_for_tip(
            Point::new(20.0, 100.0),
            Size::new(500.0, 34.0),
            narrow.visible,
        );
        assert_eq!(r.max_x(), 300.0 - PILL_MARGIN);
    }

    #[test]
    fn pill_taller_than_screen_pins_top_and_degenerate_area_centers() {
        let short = Rect::new(0.0, 25.0, 400.0, 40.0);
        let tall_pill = Size::new(200.0, 80.0);
        let r = PillPlacement::frame(Point::new(200.0, 45.0), tall_pill, short);
        assert_eq!(r.min_y(), short.min_y() + PILL_MARGIN);

        // Visible frame smaller than 2*margin falls back to visible center.
        let tiny_visible = Rect::new(10.0, 20.0, 12.0, 12.0);
        assert_eq!(
            PillPlacement::center(Point::new(500.0, 500.0), CONFIRM_PILL, tiny_visible),
            tiny_visible.center(),
        );
    }

    #[test]
    fn pill_second_screen_to_the_right_and_ownership() {
        let main = pill_main_screen();
        let right = Screen::new(
            Rect::new(1440.0, 0.0, 1920.0, 1080.0),
            Rect::new(1440.0, 25.0, 1920.0, 1055.0),
        );
        let screens = [main, right];

        // Target near right edge of main: stays on main, does not spill right.
        let near = Point::new(1430.0, 500.0);
        assert_eq!(PillPlacement::owner(near, &screens), Some(0));
        let placed = PillPlacement::place_on_screens(near, CONFIRM_PILL, &screens).unwrap();
        assert_eq!(placed.screen_index, 0);
        assert!(on_screen(placed.frame, main) && placed.frame.max_x() <= 1440.0);

        // Shared boundary at x = 1440: first listed display wins.
        assert_eq!(
            PillPlacement::owner(Point::new(1440.0, 500.0), &screens),
            Some(0)
        );

        // Target on right display near bottom-left: drawn on right display.
        let other = Point::new(1445.0, 1070.0);
        assert_eq!(PillPlacement::owner(other, &screens), Some(1));
        assert!(on_screen(
            PillPlacement::frame_for_tip(other, CONFIRM_PILL, right.visible),
            right,
        ));

        // Off every display: nearest wins.
        assert_eq!(
            PillPlacement::owner(Point::new(3400.0, 500.0), &screens),
            Some(1)
        );
        assert_eq!(
            PillPlacement::owner(Point::new(-40.0, 500.0), &screens),
            Some(0)
        );
        assert_eq!(PillPlacement::owner(Point::ZERO, &[]), None);
    }

    #[test]
    fn pill_visible_frame_quartz_appkit_conversion() {
        let above = Rect::new(-200.0, 900.0, 1920.0, 1055.0);
        let q_above = PillPlacement::quartz_from_appkit(above, 900.0);
        assert_eq!(q_above, Rect::new(-200.0, -1055.0, 1920.0, 1055.0));
        assert_eq!(PillPlacement::appkit_from_quartz(q_above, 900.0), above);

        let primary = Rect::new(0.0, 70.0, 1440.0, 805.0);
        assert_eq!(
            PillPlacement::quartz_from_appkit(primary, 900.0),
            pill_main_screen().visible,
        );
    }

    #[test]
    fn pill_slot_draws_confirmation_even_when_buddy_hidden_or_off_screen() {
        for (visible, near) in [(true, true), (false, true), (true, false), (false, false)] {
            assert!(PillPlacement::draws_pill(visible, true, near, true));
        }
        // Passive label follows buddy visibility and proximity.
        assert!(PillPlacement::draws_pill(true, false, true, true));
        assert!(!PillPlacement::draws_pill(false, false, true, true));
        assert!(!PillPlacement::draws_pill(true, false, false, true));
        // Non-owning screen never draws the pill.
        assert!(!PillPlacement::draws_pill(true, true, true, false));

        // Far off-screen tip still yields a confirmation pill inside nearest screen.
        let main = Screen::new(
            Rect::new(0.0, 0.0, 1440.0, 900.0),
            Rect::new(0.0, 25.0, 1440.0, 800.0),
        );
        let side = Screen::new(
            Rect::new(1440.0, 0.0, 1920.0, 1080.0),
            Rect::new(1440.0, 25.0, 1920.0, 1055.0),
        );
        let tip = Point::new(-4000.0, 6000.0);
        let placed =
            PillPlacement::place_on_screens(tip, Size::new(420.0, 34.0), &[main, side]).unwrap();
        assert_eq!(placed.screen_index, 0);
        assert!(main.visible.contains_rect(placed.frame));
    }

    // =========================================================================
    // CommandBox tests (1:1 parity with CommandBoxTests.swift)
    // =========================================================================

    #[test]
    fn command_box_notch_extraction() {
        let left = mbp14_left();
        let right = mbp14_right();
        assert_eq!(
            CommandBox::notch(Some(left), Some(right)),
            Some(Rect::new(680.0, 950.0, 152.0, 32.0))
        );
        assert_eq!(CommandBox::notch(None, None), None);
        assert_eq!(CommandBox::notch(Some(Rect::ZERO), Some(Rect::ZERO)), None);
        assert_eq!(CommandBox::notch(Some(right), Some(left)), None);
    }

    #[test]
    fn command_box_presentation_rules() {
        let screen = mbp14_screen();
        let notch = CommandBox::notch(Some(mbp14_left()), Some(mbp14_right()));
        let clear = Rect::new(1200.0, 952.0, 24.0, 24.0);
        let under_notch = Rect::new(760.0, 952.0, 24.0, 24.0);

        assert_eq!(
            CommandBox::presentation(Some(clear), true, Some(screen), notch),
            CommandBoxPresentation::Popover,
        );
        assert_eq!(
            CommandBox::presentation(Some(under_notch), true, Some(screen), notch),
            CommandBoxPresentation::Floating,
        );
        assert_eq!(
            CommandBox::presentation(Some(clear), false, Some(screen), notch),
            CommandBoxPresentation::Floating,
        );
        assert_eq!(
            CommandBox::presentation(None, true, Some(screen), notch),
            CommandBoxPresentation::Floating,
        );
        assert_eq!(
            CommandBox::presentation(Some(Rect::ZERO), true, Some(screen), notch),
            CommandBoxPresentation::Floating,
        );
        assert_eq!(
            CommandBox::presentation(
                Some(Rect::new(-40.0, 952.0, 24.0, 24.0)),
                true,
                Some(screen),
                notch,
            ),
            CommandBoxPresentation::Floating,
        );
        assert_eq!(
            CommandBox::presentation(Some(under_notch), true, Some(screen), None),
            CommandBoxPresentation::Popover,
        );
    }

    #[test]
    fn command_box_floating_origin_centered_under_menu_bar() {
        let visible = Rect::new(0.0, 0.0, 1512.0, 950.0);
        let o = CommandBox::floating_origin(Size::new(340.0, 420.0), visible);
        assert_eq!(o, Point::new(586.0, 518.0));
    }

    #[test]
    fn command_box_1080p_stays_under_menu_bar() {
        let v = full_hd().visible;
        assert_eq!(CommandBox::max_height(v), 937.0);
        assert_eq!(
            floating_rect(Size::new(360.0, 608.0), v),
            Rect::new(780.0, 435.0, 360.0, 608.0),
        );

        let tallest = floating_rect(Size::new(360.0, CommandBox::max_height(v)), v);
        assert!(CommandBox::fits(tallest, v));
        assert_eq!(tallest.max_y(), v.max_y() - 12.0);

        // Top pushed into menu bar moves down just enough.
        let under_menu_bar = Rect::new(1500.0, 1080.0 - 700.0, 360.0, 700.0);
        assert!(!CommandBox::fits(under_menu_bar, v));
        let moved = CommandBox::clamped(under_menu_bar, v);
        assert_eq!(moved, Rect::new(1500.0, 1055.0 - 700.0, 360.0, 700.0));
        assert!(CommandBox::fits(moved, v));

        // Past the right edge.
        assert_eq!(
            CommandBox::clamped(Rect::new(1700.0, 300.0, 360.0, 600.0), v).min_x(),
            1560.0,
        );

        // Taller than visible frame shrinks from bottom so ask field stays at top.
        let huge = CommandBox::clamped(Rect::new(780.0, 0.0, 360.0, 1200.0), v);
        assert_eq!(huge, Rect::new(780.0, 70.0, 360.0, 985.0));
    }

    #[test]
    fn command_box_notched_laptop_clears_notch_and_menu_bar() {
        let v = notched_mbp().visible;
        let notch = CommandBox::notch(Some(mbp14_left()), Some(mbp14_right())).unwrap();
        assert_eq!(CommandBox::max_height(v), 842.0);

        let b = floating_rect(Size::new(360.0, CommandBox::max_height(v)), v);
        assert!(CommandBox::fits(b, v) && !b.intersects(notch));
        assert_eq!(b, Rect::new(576.0, 96.0, 360.0, 842.0));

        let tall = CommandBox::clamped(Rect::new(1200.0, 950.0 - 1100.0, 360.0, 1100.0), v);
        assert_eq!(tall, Rect::new(1152.0, 60.0, 360.0, 890.0));
        assert!(!tall.intersects(notch));

        let short = Rect::new(1100.0, 982.0 - 420.0, 360.0, 420.0);
        assert!(!CommandBox::fits(short, v));
        assert_eq!(CommandBox::clamped(short, v).max_y(), 950.0);
    }

    #[test]
    fn command_box_second_display_above_main_opens_on_pointer_display() {
        let main = full_hd();
        let above = above_display();
        let screens = [main, above];

        assert_eq!(
            CommandBox::visible_frame_at(Point::new(100.0, 2000.0), &screens),
            Some(above.visible),
        );
        assert_eq!(
            CommandBox::visible_frame_at(Point::new(500.0, 500.0), &screens),
            Some(main.visible),
        );
        assert_eq!(
            CommandBox::visible_frame_at(Point::new(-300.0, 2519.0), &screens),
            Some(above.visible),
        );
        assert_eq!(
            CommandBox::visible_frame_at(Point::new(5000.0, 5000.0), &screens),
            Some(main.visible),
        );
        assert_eq!(CommandBox::visible_frame_at(Point::ZERO, &[]), None);

        let v = above.visible;
        assert_eq!(CommandBox::max_height(v), 1367.0);
        let b = floating_rect(Size::new(360.0, 608.0), v);
        assert_eq!(b, Rect::new(780.0, 1875.0, 360.0, 608.0));
        assert!(CommandBox::fits(b, v) && !b.intersects(main.bounds));

        let rose = CommandBox::clamped(Rect::new(1000.0, 900.0, 360.0, 400.0), main.visible);
        assert_eq!(rose.max_y(), 1055.0);
        assert!(!rose.intersects(above.bounds));

        assert_eq!(
            CommandBox::clamped(Rect::new(-400.0, 1500.0, 360.0, 400.0), v).min_x(),
            -320.0,
        );

        // Tolerance: 0.5 pt passes, 2.0 pt fails.
        assert!(CommandBox::fits(
            b.offset_by(0.0, v.max_y() - b.max_y() + 0.5),
            v,
        ));
        assert!(!CommandBox::fits(
            b.offset_by(0.0, v.max_y() - b.max_y() + 2.0),
            v,
        ));
    }

    #[test]
    fn command_box_open_shortcut_problem_messages() {
        let open = ShortcutRef::new("shift+cmd+space", "⇧⌘Space");
        let talk = ShortcutRef::new("ctrl+space", "⌃Space");

        assert_eq!(
            CommandBox::open_shortcut_problem(Some(&open), &talk, None, false, true),
            None
        );
        assert_eq!(
            CommandBox::open_shortcut_problem(None, &talk, None, true, false),
            None
        );

        let talk_err =
            CommandBox::open_shortcut_problem(Some(&open), &open, None, false, true).unwrap();
        assert!(talk_err.contains("is your talk shortcut"));
        assert!(talk_err.contains("Settings > Shortcuts"));

        let stop_err =
            CommandBox::open_shortcut_problem(Some(&open), &talk, Some(&open), false, true)
                .unwrap();
        assert!(stop_err.contains("is your stop shortcut"));

        let sys_err =
            CommandBox::open_shortcut_problem(Some(&open), &talk, None, true, true).unwrap();
        assert!(sys_err.contains("switches the keyboard input source"));

        let reg_err =
            CommandBox::open_shortcut_problem(Some(&open), &talk, None, false, false).unwrap();
        assert!(reg_err.contains("already used by another app"));
    }

    // =========================================================================
    // Move-only origin, top-down parity & PanelFitCoordinator tests
    // =========================================================================

    #[test]
    fn move_only_origin_keeps_top_edge_on_screen() {
        let v = Rect::new(-1512.0, 100.0, 1512.0, 640.0);

        // Fits: moved the least to lie inside.
        let below = Rect::new(v.min_x() - 30.0, v.min_y() - 50.0, 360.0, 400.0);
        let o = CommandBox::move_only_origin(below, v);
        assert!(CommandBox::fits(Rect::from_origin_size(o, below.size()), v));
        assert_eq!(o, Point::new(v.min_x(), v.min_y()));

        // Taller than visible frame: top sits at v.max_y(), x clamped, size preserved.
        let tall = Rect::new(
            v.max_x() - 100.0,
            v.min_y() - 300.0,
            360.0,
            v.height + 200.0,
        );
        let t = CommandBox::move_only_origin(tall, v);
        assert_eq!(t.y + tall.height, v.max_y());
        assert_eq!(t.x, v.max_x() - 360.0);

        // Already inside: unchanged.
        let inside = Rect::new(v.min_x() + 10.0, v.min_y() + 10.0, 360.0, 300.0);
        assert_eq!(CommandBox::move_only_origin(inside, v), inside.origin());
    }

    #[test]
    fn top_down_command_box_matches_appkit_under_quartz_conversion() {
        let primary_h = 1080.0;
        let v_ak = full_hd().visible;
        let v_td = PillPlacement::quartz_from_appkit(v_ak, primary_h);

        // Floating origin matches under coordinate flip.
        let size = Size::new(360.0, 608.0);
        let rect_ak = Rect::from_origin_size(CommandBox::floating_origin(size, v_ak), size);
        let rect_td =
            Rect::from_origin_size(CommandBox::floating_origin_top_down(size, v_td), size);
        assert_eq!(
            rect_td,
            PillPlacement::quartz_from_appkit(rect_ak, primary_h)
        );
        assert_eq!(rect_td.min_y(), v_td.min_y() + DEFAULT_FLOATING_GAP);

        // Clamping equivalence across off-top, off-bottom, off-right, and oversized boxes.
        let cases = [
            Rect::new(1500.0, 1080.0 - 700.0, 360.0, 700.0),
            Rect::new(1700.0, 300.0, 360.0, 600.0),
            Rect::new(780.0, 0.0, 360.0, 1200.0),
            Rect::new(-100.0, -50.0, 360.0, 400.0),
        ];
        for f_ak in cases {
            let f_td = PillPlacement::quartz_from_appkit(f_ak, primary_h);
            let clamped_ak = CommandBox::clamped(f_ak, v_ak);
            let clamped_td = CommandBox::clamped_top_down(f_td, v_td);
            assert_eq!(
                clamped_td,
                PillPlacement::quartz_from_appkit(clamped_ak, primary_h),
            );
        }

        // Top-down move-only keeps min_y pinned at v_td.min_y() when oversized.
        let tall_td = Rect::new(v_td.max_x() - 100.0, v_td.min_y() + 250.0, 360.0, 1200.0);
        let moved_td = CommandBox::move_only_origin_top_down(tall_td, v_td);
        assert_eq!(moved_td, Point::new(v_td.max_x() - 360.0, v_td.min_y()));
    }

    #[test]
    fn panel_fit_coordinator_coalesces_defers_drag_and_adapts_to_shorter_display() {
        let tall = Rect::new(0.0, 0.0, 1920.0, 985.0);
        let short = Rect::new(-1512.0, 40.0, 1512.0, 640.0);

        let mut fit = PanelFitCoordinator::new(tall, CoordinateOrientation::TopDown);
        assert_eq!(fit.limit(), CommandBox::max_height(tall));

        // Multiple resize events coalesce into a single scheduled pass.
        assert!(fit.schedule_fit());
        assert!(!fit.schedule_fit());
        assert!(fit.is_pending());

        // Dragged onto shorter display while mouse button is still down:
        // updates max height immediately, defers moving the window.
        let straddling = Rect::new(short.min_x() - 100.0, short.min_y() + 20.0, 360.0, 500.0);
        let drag_step = fit.run_pass(straddling, short, true);
        assert_eq!(
            drag_step.new_max_height,
            Some(CommandBox::max_height(short))
        );
        assert_eq!(drag_step.move_to_origin, None);
        assert_eq!(
            drag_step.retry_after_secs,
            Some(PanelFitCoordinator::DRAG_RETRY_SECS)
        );
        assert!(fit.is_pending());

        // Mouse released: moves inside without changing height limit again.
        let release_step = fit.run_pass(straddling, short, false);
        assert_eq!(release_step.new_max_height, None);
        assert_eq!(
            release_step.move_to_origin,
            Some(Point::new(short.min_x(), short.min_y() + 20.0))
        );
        assert_eq!(release_step.retry_after_secs, None);
        assert!(!fit.is_pending());

        // Settled frame requires no further movement.
        let settled =
            Rect::from_origin_size(release_step.move_to_origin.unwrap(), straddling.size());
        let quiet_step = fit.run_pass(settled, short, false);
        assert_eq!(quiet_step.new_max_height, None);
        assert_eq!(quiet_step.move_to_origin, None);
        assert_eq!(fit.passes(), 3);
    }
}
