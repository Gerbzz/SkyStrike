//! Floating bar monitor-clamping, top-center anchoring, display-change filtering,
//! and smart auto-visibility rules ported from OpenSky (`bar-bounds.js` and `visibility.js`).
//!
//! Pure Rust, zero-`unsafe` state machines and geometry helpers suitable for Win32,
//! macOS, and Linux (including Hyprland focus-steal recovery).

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// The bar at rest. It only grows when there is something to show.
pub const COMPACT_BAR_SIZE: Size = Size {
    width: 240.0,
    height: 42.0,
};

/// Minimum clamped floating bar width in logical pixels.
pub const MIN_BAR_WIDTH: f64 = 180.0;

/// Maximum clamped floating bar width in logical pixels.
pub const MAX_BAR_WIDTH: f64 = 480.0;

/// Vertical margin reserved within the display work area when clamping bar height.
pub const WORK_AREA_HEIGHT_MARGIN: f64 = 24.0;

/// Default vertical offset from the top of the work area when placing the bar fresh.
pub const DEFAULT_TOP_INSET: f64 = 7.0;

/// Grace period after the bar appears during which stale X11 corner coordinates are ignored.
pub const APPEARED_GRACE_MS: f64 = 500.0;

/// Duration (ms) the bar must have been visible before hiding to count as present in a capture.
pub const VISIBLE_CAPTURE_THRESHOLD_MS: f64 = 150.0;

/// Default polling interval (ms) for active-window tracking.
pub const DEFAULT_ACTIVE_WINDOW_POLL_MS: u64 = 200;

/// Initial fallback delay (ms) before revealing the bar if the compositor helper is slow.
pub const REMAP_INITIAL_FALLBACK_MS: u64 = 100;

/// Focus-watch timeout (ms) when the compositor is already quiet.
pub const REMAP_QUIET_WATCH_MS: u64 = 80;

/// Focus-watch timeout (ms) when the compositor is not quiet or after focus is stolen.
pub const REMAP_ACTIVE_WATCH_MS: u64 = 250;

/// Maximum safe integer value matching JavaScript's `Number.MAX_SAFE_INTEGER`.
const MAX_SAFE_INTEGER: i64 = (1_i64 << 53) - 1;

/// Logical 2D point in virtual desktop coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Logical 2D size in virtual desktop pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Size {
    pub width: f64,
    pub height: f64,
}

impl Size {
    pub const fn new(width: f64, height: f64) -> Self {
        Self { width, height }
    }
}

/// Logical axis-aligned rectangle in virtual desktop coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn size(self) -> Size {
        Size {
            width: self.width,
            height: self.height,
        }
    }

    /// Returns `true` if `point` lies inside `[x, x + width) x [y, y + height)`.
    pub fn contains_point(self, point: Point) -> bool {
        point.x >= self.x
            && point.y >= self.y
            && point.x < self.x + self.width
            && point.y < self.y + self.height
    }

    /// Returns `true` if `self` and `other` have non-empty interior overlap.
    pub fn intersects(self, other: Rect) -> bool {
        !(self.x + self.width <= other.x
            || self.y + self.height <= other.y
            || self.x >= other.x + other.width
            || self.y >= other.y + other.height)
    }
}

/// Top-center anchor point of the floating bar, used to align attached sheets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BarAnchor {
    pub center: f64,
    pub top: f64,
}

/// Snapshot of a single monitor's geometry and DPI metadata.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    pub id: i64,
    pub bounds: Rect,
    pub work_area: Rect,
    pub scale_factor: f64,
    pub rotation: f64,
}

/// Abstraction over OS display enumeration and rectangle-to-monitor matching.
pub trait ScreenProvider {
    fn primary_display(&self) -> Option<DisplayInfo>;
    fn all_displays(&self) -> Option<Vec<DisplayInfo>>;
    fn display_matching(&self, rect: Rect) -> Option<DisplayInfo>;
}

/// JavaScript-compatible `Math.round` (halfway ties round toward `+infinity`).
#[inline]
fn js_round(value: f64) -> f64 {
    (value + 0.5).floor()
}

/// Clamps `ceil(value)` into `[low, high]`, matching `Math.min(high, Math.max(low, Math.ceil(value)))`.
#[inline]
fn within(value: f64, low: f64, high: f64) -> f64 {
    value.ceil().max(low).min(high)
}

/// Normalize `-0.0` to `0.0` so canonical geometry comparisons match JS stringification.
#[inline]
fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

/// Keeps the floating bar's top center as its anchor across size changes and monitors.
///
/// A panel that grows near a display edge may have to shift inward to stay visible,
/// but shrinking it back undoes that shift. Dragging at any size establishes a new
/// anchor on the current display.
#[derive(Debug, Clone)]
pub struct BarBounds {
    epoch: Instant,
    since_ms: f64,
    center: f64,
    top: f64,
    dragged: bool,
    last: Option<Rect>,
}

impl Default for BarBounds {
    fn default() -> Self {
        Self::new()
    }
}

impl BarBounds {
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            since_ms: f64::NEG_INFINITY,
            center: 0.0,
            top: 0.0,
            dragged: false,
            last: None,
        }
    }

    fn elapsed_ms(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64() * 1000.0
    }

    /// Marks the moment the bar appeared using the internal monotonic clock.
    pub fn appeared(&mut self) {
        let now = self.elapsed_ms();
        self.appeared_at(now);
    }

    /// Marks the moment the bar appeared at an explicit timestamp in milliseconds.
    ///
    /// For a brief window (`APPEARED_GRACE_MS`) after appearing, X11 can report
    /// the corner of the screen before the window manager finishes positioning.
    pub fn appeared_at(&mut self, now_ms: f64) {
        self.since_ms = now_ms;
    }

    /// Fits the bar onto the matching display using the internal monotonic clock.
    pub fn fit(
        &mut self,
        screen: &dyn ScreenProvider,
        reported: Rect,
        size: Option<Size>,
    ) -> Option<Rect> {
        let now = self.elapsed_ms();
        self.fit_at(screen, reported, size, now)
    }

    /// Fits the bar onto the matching display at an explicit timestamp in milliseconds.
    ///
    /// At fractional scale, windowing toolkits can report a slightly larger size than
    /// requested; passing `size: None` preserves the last placed size when available.
    /// If the bar's previous display disappeared, falls back to the primary display.
    pub fn fit_at(
        &mut self,
        screen: &dyn ScreenProvider,
        reported: Rect,
        size: Option<Size>,
        now_ms: f64,
    ) -> Option<Rect> {
        let resolved_size = size
            .or_else(|| self.last.map(Rect::size))
            .unwrap_or_else(|| reported.size());
        let current = if now_ms - self.since_ms < APPEARED_GRACE_MS {
            self.last.unwrap_or(reported)
        } else {
            reported
        };

        let Some(matched) = screen.display_matching(current) else {
            let primary = screen.primary_display()?;
            return Some(self.place(primary.work_area, None, Some(resolved_size)));
        };

        if !current.intersects(matched.bounds) {
            let primary = screen.primary_display()?;
            return Some(self.place(primary.work_area, None, Some(resolved_size)));
        }

        Some(self.place(matched.work_area, Some(current), Some(resolved_size)))
    }

    /// Computes where to open the bar on the active display's `work_area`.
    ///
    /// Returns `None` if the user dragged the bar or moved it away from the last
    /// placed origin, keeping it where the user put it.
    pub fn open(&mut self, work_area: Rect, current: Rect) -> Option<Rect> {
        let last = self.last?;
        if self.dragged || current.x != last.x || current.y != last.y {
            return None;
        }
        Some(self.place(work_area, None, Some(last.size())))
    }

    /// Returns the bar's top-center anchor for aligning an attached sheet.
    pub fn anchor(&self) -> Option<BarAnchor> {
        self.last.map(|last| BarAnchor {
            center: self.center,
            top: last.y,
        })
    }

    /// Returns the last placed bounds, if any.
    pub fn last_bounds(&self) -> Option<Rect> {
        self.last
    }

    /// Returns whether the user has dragged the bar to a custom position.
    pub fn is_dragged(&self) -> bool {
        self.dragged
    }

    /// Places and clamps the bar inside `area` for the given `current` window bounds
    /// and target `size` (defaults to `COMPACT_BAR_SIZE`).
    pub fn place(&mut self, area: Rect, current: Option<Rect>, size: Option<Size>) -> Rect {
        let size = size.unwrap_or(COMPACT_BAR_SIZE);
        let width = within(size.width, MIN_BAR_WIDTH, area.width.min(MAX_BAR_WIDTH));
        let height = within(
            size.height,
            COMPACT_BAR_SIZE.height,
            area.height - WORK_AREA_HEIGHT_MARGIN,
        );

        match current {
            None => {
                self.center = area.x + area.width / 2.0;
                self.top = area.y + DEFAULT_TOP_INSET;
                self.dragged = false;
            }
            Some(cur) => {
                let moved = self
                    .last
                    .is_none_or(|last| cur.x != last.x || cur.y != last.y);
                if moved {
                    let prev_width = self.last.map_or(cur.width, |last| last.width);
                    self.center = cur.x + prev_width / 2.0;
                    self.top = cur.y;
                    self.dragged = true;
                }
            }
        }

        let x = js_round(self.center - width / 2.0)
            .min(area.x + area.width - width)
            .max(area.x);
        let y = self.top.min(area.y + area.height - height).max(area.y);

        let placed = Rect {
            x,
            y,
            width,
            height,
        };
        self.last = Some(placed);
        placed
    }
}

/// Computes the physical `(width, height)` needed to trim the invisible Win32 minimum
/// title-bar strip below a short floating bar, if `current_bounds.height > target.height + 1.0`.
pub fn compute_trimmed_physical_size(
    current_bounds: Rect,
    target: Size,
    scale_factor: f64,
) -> Option<(u32, u32)> {
    if current_bounds.height <= target.height + 1.0 {
        return None;
    }
    let phys_w = (target.width * scale_factor).ceil().max(0.0) as u32;
    let phys_h = (target.height * scale_factor).ceil().max(0.0) as u32;
    Some((phys_w, phys_h))
}

/// Invokes `resize(native_handle, phys_width, phys_height)` when the bar's OS height
/// exceeds `target.height + 1.0`. Returns `true` if `resize` was called.
pub fn trim_bar<F>(
    current_bounds: Rect,
    native_handle: u64,
    target: Size,
    scale_factor: f64,
    resize: F,
) -> bool
where
    F: FnOnce(u64, u32, u32),
{
    let Some((w, h)) = compute_trimmed_physical_size(current_bounds, target, scale_factor) else {
        return false;
    };
    resize(native_handle, w, h);
    true
}

/// Returns `true` when the changed display metrics consist exclusively of `"workArea"`.
///
/// The Dock or taskbar took or gave back room without moving display geometry, so
/// clicks still land where expected.
pub fn only_room(metrics: &[&str]) -> bool {
    !metrics.is_empty() && metrics.iter().all(|&metric| metric == "workArea")
}

/// Canonical, validated display geometry fingerprint for change detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayGeometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale_factor: f64,
    pub rotation: f64,
}

/// Validates and extracts a display's geometry fingerprint.
pub fn display_geometry(display: &DisplayInfo) -> Option<DisplayGeometry> {
    let Rect {
        x,
        y,
        width,
        height,
    } = display.bounds;
    let scale_factor = display.scale_factor;
    let rotation = display.rotation;

    if ![x, y, width, height, scale_factor, rotation]
        .iter()
        .all(|v| v.is_finite())
        || width <= 0.0
        || height <= 0.0
        || scale_factor <= 0.0
    {
        return None;
    }

    Some(DisplayGeometry {
        x: normalize_zero(x),
        y: normalize_zero(y),
        width: normalize_zero(width),
        height: normalize_zero(height),
        scale_factor: normalize_zero(scale_factor),
        rotation: normalize_zero(rotation),
    })
}

/// Validated snapshot of the entire multi-monitor layout.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplayLayout {
    pub primary_id: i64,
    pub displays: BTreeMap<i64, DisplayGeometry>,
}

/// Captures a validated multi-monitor layout snapshot from `screen`.
///
/// Rejects invalid sentinel display IDs (`-1`, `-10`), duplicate IDs, non-safe integer IDs,
/// invalid geometries, or a primary display missing/mismatched in `all_displays`.
pub fn capture_layout(screen: &dyn ScreenProvider) -> Option<DisplayLayout> {
    let primary = screen.primary_display()?;
    let all = screen.all_displays()?;
    let mut displays = BTreeMap::new();

    for display in all {
        let id = display.id;
        let frame = display_geometry(&display)?;
        if id.abs() > MAX_SAFE_INTEGER || id == -1 || id == -10 || displays.contains_key(&id) {
            return None;
        }
        displays.insert(id, frame);
    }

    let primary_geom = display_geometry(&primary)?;
    if displays.get(&primary.id) != Some(&primary_geom) {
        return None;
    }

    Some(DisplayLayout {
        primary_id: primary.id,
        displays,
    })
}

/// Tracks display geometry across OS display-metrics-changed notifications.
///
/// On macOS, HDR transitions can emit a change event with empty `metrics`; comparing
/// the full layout snapshot (including primary display) confirms whether geometry
/// actually stayed unchanged.
#[derive(Debug, Clone)]
pub struct DisplayWatcher {
    is_macos: bool,
    previous: Option<DisplayLayout>,
}

impl DisplayWatcher {
    pub fn new(screen: &dyn ScreenProvider, is_macos: bool) -> Self {
        let previous = if is_macos {
            capture_layout(screen)
        } else {
            None
        };
        Self { is_macos, previous }
    }

    /// Evaluates a display-metrics-changed event. Returns `true` when the change is
    /// benign (only work-area or macOS HDR no-op) and display coordinates did not move.
    pub fn on_display_metrics_changed(
        &mut self,
        screen: &dyn ScreenProvider,
        display: Option<&DisplayInfo>,
        metrics: &[&str],
    ) -> bool {
        if !self.is_macos {
            return only_room(metrics);
        }

        let before = self.previous.take();
        let after = capture_layout(screen);
        self.previous = after.clone();

        if !metrics.is_empty() && !only_room(metrics) {
            return false;
        }

        let (Some(before), Some(after), Some(display)) = (before, after, display) else {
            return false;
        };

        if before.primary_id != after.primary_id || before.displays.len() != after.displays.len() {
            return false;
        }

        let Some(display_geom) = display_geometry(display) else {
            return false;
        };
        if after.displays.get(&display.id) != Some(&display_geom) {
            return false;
        }

        before
            .displays
            .iter()
            .all(|(id, frame)| after.displays.get(id) == Some(frame))
    }
}

// ============================================================================
// Visibility, Hyprland Focus-Remap, Coverage, Placement Policies & Mail Queue
// ============================================================================

/// Target operating system platform for visibility and window-level policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Platform {
    Windows,
    MacOs,
    Linux,
    Other,
}

impl Platform {
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }
}

/// Identifies a compositor window (used for Hyprland foreground tracking).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowId {
    pub pid: u32,
    pub address: String,
}

impl WindowId {
    pub fn new(pid: u32, address: impl Into<String>) -> Self {
        Self {
            pid,
            address: address.into(),
        }
    }
}

/// Returns `true` when `a` is `Some` and matches `b` in both `pid` and `address`.
pub fn same_window(a: Option<&WindowId>, b: &WindowId) -> bool {
    a.is_some_and(|lhs| lhs.pid == b.pid && lhs.address == b.address)
}

/// Z-order level used when keeping the floating bar above other windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlwaysOnTopLevel {
    /// Windows `"pop-up-menu"` level so full-screen windows and the taskbar do not bury the bar.
    PopUpMenu,
    /// macOS / Linux `"floating"` panel level.
    Floating,
}

/// Abstraction over the native floating bar window for visibility management.
pub trait BarWindow {
    fn is_visible(&self) -> bool;
    fn is_focused(&self) -> bool;
    fn is_destroyed(&self) -> bool;
    fn bounds(&self) -> Rect;
    fn native_handle(&self) -> u64;
    fn show_inactive(&mut self);
    fn hide(&mut self);
    fn blur(&mut self);
    fn set_visible_on_all_workspaces(
        &mut self,
        visible: bool,
        visible_on_full_screen: bool,
        skip_transform_process_type: bool,
    );
    fn set_always_on_top(&mut self, on_top: bool, level: AlwaysOnTopLevel);
}

/// User input event kind observed on the bar's content surface during focus remap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputEventKind {
    MouseDown,
    KeyDown,
    Other,
}

/// Final resolution of a Hyprland focus-steal remap attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemapOutcome {
    /// Remap failed, was cancelled, or the user interacted with the bar.
    Failed,
    /// Bar stayed unfocused (no focus steal occurred).
    NoSteal,
    /// Bar stole focus briefly and compositor returned focus to `WindowId`.
    ReturnedTo(WindowId),
}

/// Side-effect instructions emitted by [`FocusRemap`] transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemapAction {
    /// Arm (or reset) the single active watch timer to `ms` milliseconds.
    SetTimerMs(u64),
    /// Show the bar without activating it and attach focus/blur/input listeners.
    ShowInactive,
    /// Query the compositor for the currently active window.
    QueryActiveWindow,
    /// Ask the compositor to return keyboard focus to `WindowId`.
    ReleaseTo(WindowId),
    /// Tear down listeners/timers; the attempt has resolved with `RemapOutcome`.
    Finished(RemapOutcome),
}

/// Sans-IO state machine for Hyprland focus-steal recovery (`remap` in `visibility.js`).
///
/// Hyprland can give the bar keyboard focus even when shown with `showInactive`.
/// This tracks the previously focused window before reveal, detects focus theft,
/// re-queries if a blur raced the compositor query, and only confirms return after
/// both `release` and `blur` complete.
#[derive(Debug, Clone)]
pub struct FocusRemap {
    hidden: bool,
    expected: bool,
    target: Option<WindowId>,
    focused: bool,
    released: bool,
    blurred: bool,
    quiet: bool,
    blur_snapshot_before_query: bool,
    outcome: Option<RemapOutcome>,
}

impl Default for FocusRemap {
    fn default() -> Self {
        Self::new()
    }
}

impl FocusRemap {
    /// Starts a new remap attempt. Caller should arm a fallback timer of
    /// `REMAP_INITIAL_FALLBACK_MS` (100 ms) while querying the compositor's active window.
    pub fn new() -> Self {
        Self {
            hidden: true,
            expected: true,
            target: None,
            focused: false,
            released: false,
            blurred: false,
            quiet: false,
            blur_snapshot_before_query: false,
            outcome: None,
        }
    }

    pub fn is_hidden(&self) -> bool {
        self.hidden
    }

    /// `true` until the bar receives keyboard focus once or the attempt finishes.
    pub fn is_expected(&self) -> bool {
        self.expected
    }

    pub fn is_finished(&self) -> bool {
        self.outcome.is_some()
    }

    pub fn outcome(&self) -> Option<&RemapOutcome> {
        self.outcome.as_ref()
    }

    fn finish(&mut self, outcome: RemapOutcome, actions: &mut Vec<RemapAction>) {
        if self.outcome.is_some() {
            return;
        }
        self.expected = false;
        self.outcome = Some(outcome.clone());
        actions.push(RemapAction::Finished(outcome));
    }

    /// Cancels the remap attempt (e.g., on window close or explicit hide).
    pub fn cancel(&mut self) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        self.finish(RemapOutcome::Failed, &mut actions);
        actions
    }

    /// Called when the initial 100 ms fallback timer fires before the compositor responded.
    pub fn on_initial_timeout(
        &mut self,
        win_destroyed: bool,
        win_focused: bool,
        self_pid: u32,
    ) -> Vec<RemapAction> {
        if self.hidden {
            self.reveal(None, win_destroyed, win_focused, self_pid)
        } else {
            Vec::new()
        }
    }

    /// Called when the initial compositor `activeWindow` + optional `quiet` probe settles.
    pub fn on_driver_ready(
        &mut self,
        previous: Option<WindowId>,
        quiet: bool,
        win_destroyed: bool,
        win_focused: bool,
        self_pid: u32,
    ) -> Vec<RemapAction> {
        self.quiet = quiet;
        if self.hidden {
            self.reveal(previous, win_destroyed, win_focused, self_pid)
        } else {
            Vec::new()
        }
    }

    fn reveal(
        &mut self,
        previous: Option<WindowId>,
        win_destroyed: bool,
        win_focused: bool,
        self_pid: u32,
    ) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        if self.outcome.is_some() || win_destroyed {
            self.finish(RemapOutcome::Failed, &mut actions);
            return actions;
        }
        self.target = previous;
        self.hidden = false;
        let watch_ms = if self.quiet {
            REMAP_QUIET_WATCH_MS
        } else {
            REMAP_ACTIVE_WATCH_MS
        };
        actions.push(RemapAction::SetTimerMs(watch_ms));
        actions.push(RemapAction::ShowInactive);
        if !self.focused && win_focused {
            self.handle_focus(self_pid, &mut actions);
        }
        actions
    }

    fn handle_focus(&mut self, self_pid: u32, actions: &mut Vec<RemapAction>) {
        if self.outcome.is_some() {
            return;
        }
        let Some(target) = self.target.as_ref() else {
            self.finish(RemapOutcome::Failed, actions);
            return;
        };
        if self.focused || target.pid == self_pid {
            self.finish(RemapOutcome::Failed, actions);
            return;
        }
        self.focused = true;
        self.expected = false;
        actions.push(RemapAction::SetTimerMs(REMAP_ACTIVE_WATCH_MS));
        self.blur_snapshot_before_query = self.blurred;
        actions.push(RemapAction::QueryActiveWindow);
    }

    /// Called when the bar window receives a `focus` event.
    pub fn on_focus(&mut self, self_pid: u32) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        self.handle_focus(self_pid, &mut actions);
        actions
    }

    /// Called when the compositor's `activeWindow` query returns during focus recovery.
    pub fn on_active_window_checked(
        &mut self,
        active: Option<WindowId>,
        win_destroyed: bool,
        win_focused: bool,
        self_pid: u32,
    ) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        if self.outcome.is_some() {
            return actions;
        }
        if win_destroyed {
            self.finish(RemapOutcome::Failed, &mut actions);
            return actions;
        }
        // Moving the mouse can bring the previous window back while the query was in flight.
        if self.blurred != self.blur_snapshot_before_query {
            self.blur_snapshot_before_query = self.blurred;
            actions.push(RemapAction::QueryActiveWindow);
            return actions;
        }

        let Some(target) = self.target.clone() else {
            self.finish(RemapOutcome::Failed, &mut actions);
            return actions;
        };

        if !same_window(active.as_ref(), &target) {
            let active_is_self = active.as_ref().is_some_and(|w| w.pid == self_pid);
            if self.blurred || !win_focused || !active_is_self {
                self.finish(RemapOutcome::Failed, &mut actions);
                return actions;
            }
            actions.push(RemapAction::ReleaseTo(target));
            return actions;
        }

        self.released = true;
        if self.blurred {
            self.finish(RemapOutcome::ReturnedTo(target), &mut actions);
        }
        actions
    }

    /// Called when the compositor's `release(target)` call completes successfully.
    pub fn on_release_complete(&mut self) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        if self.outcome.is_some() {
            return actions;
        }
        self.released = true;
        if self.blurred
            && let Some(target) = self.target.clone()
        {
            self.finish(RemapOutcome::ReturnedTo(target), &mut actions);
        }
        actions
    }

    /// Called when a compositor query or release fails.
    pub fn on_driver_error(&mut self) -> Vec<RemapAction> {
        self.cancel()
    }

    /// Called when the bar window receives a `blur` event.
    pub fn on_blur(&mut self) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        if self.outcome.is_some() {
            return actions;
        }
        self.blurred = true;
        if self.released
            && let Some(target) = self.target.clone()
        {
            self.finish(RemapOutcome::ReturnedTo(target), &mut actions);
        }
        actions
    }

    /// Called on input events on the bar; mouse/keyboard interaction cancels automatic remap.
    pub fn on_input(&mut self, kind: InputEventKind) -> Vec<RemapAction> {
        if matches!(kind, InputEventKind::MouseDown | InputEventKind::KeyDown) {
            self.cancel()
        } else {
            Vec::new()
        }
    }

    /// Called when the active watch timer fires.
    ///
    /// A timeout can end the watch cleanly when no focus steal happened, but never
    /// approves a pending release.
    pub fn on_watch_timeout(&mut self, win_destroyed: bool, win_focused: bool) -> Vec<RemapAction> {
        let mut actions = Vec::new();
        let outcome = if !self.focused && !win_destroyed && !win_focused {
            RemapOutcome::NoSteal
        } else {
            RemapOutcome::Failed
        };
        self.finish(outcome, &mut actions);
        actions
    }
}

/// Result of verifying that keyboard focus safely returned after a reveal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReturnedOutcome {
    /// Focus did not return safely, the attempt was superseded, or the bar is focused.
    Failed,
    /// Confirmed safe with no specific compositor window target required (`true` in JS).
    ConfirmedNoTarget,
    /// Confirmed safe and compositor foreground matches `WindowId`.
    ConfirmedWindow(WindowId),
}

/// Smart auto-visibility controller (`Visibility` in `visibility.js`).
///
/// Only restores a window that this controller parked itself; user-initiated hides
/// take priority.
#[derive(Debug, Clone)]
pub struct VisibilityController {
    epoch: Instant,
    hypr_enabled: bool,
    shown_ms: f64,
    parked: bool,
    handoff: Option<FocusRemap>,
    handoff_gen: u64,
}

impl VisibilityController {
    pub fn new(hypr_enabled: bool) -> Self {
        Self {
            epoch: Instant::now(),
            hypr_enabled,
            shown_ms: f64::NEG_INFINITY,
            parked: false,
            handoff: None,
            handoff_gen: 0,
        }
    }

    fn elapsed_ms(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64() * 1000.0
    }

    pub fn is_parked(&self) -> bool {
        self.parked
    }

    pub fn is_hypr_enabled(&self) -> bool {
        self.hypr_enabled
    }

    pub fn handoff(&self) -> Option<&FocusRemap> {
        self.handoff.as_ref()
    }

    pub fn handoff_mut(&mut self) -> Option<&mut FocusRemap> {
        self.handoff.as_mut()
    }

    pub fn handoff_generation(&self) -> u64 {
        self.handoff_gen
    }

    /// Hides the bar using the internal monotonic clock, notifying `on_leaving(in_latest_capture)`.
    pub fn hide<W: BarWindow, F: FnOnce(bool)>(&mut self, win: &mut W, on_leaving: F) {
        let now = self.elapsed_ms();
        self.hide_at(win, now, on_leaving);
    }

    /// Hides the bar at `now_ms`. If visible, calls `on_leaving(was_visible_over_150ms)`.
    pub fn hide_at<W: BarWindow, F: FnOnce(bool)>(
        &mut self,
        win: &mut W,
        now_ms: f64,
        on_leaving: F,
    ) {
        if win.is_visible() {
            on_leaving(now_ms - self.shown_ms > VISIBLE_CAPTURE_THRESHOLD_MS);
        }
        win.hide();
    }

    /// Shows the bar without taking focus, recording the current timestamp.
    pub fn show<W: BarWindow>(&mut self, win: &mut W) {
        let now = self.elapsed_ms();
        self.show_at(win, now);
    }

    /// Shows the bar without taking focus at `now_ms`.
    pub fn show_at<W: BarWindow>(&mut self, win: &mut W, now_ms: f64) {
        self.shown_ms = now_ms;
        win.show_inactive();
    }

    /// Cancels any active Hyprland focus handoff. If the bar had not yet been revealed
    /// by the handoff, marks it `parked = true` so a later restore brings it back.
    pub fn cancel_focus(&mut self) {
        if self.handoff.as_ref().is_some_and(FocusRemap::is_hidden) {
            self.parked = true;
        }
        if let Some(mut handoff) = self.handoff.take() {
            let _ = handoff.cancel();
        }
    }

    /// Reveals the bar. On Hyprland, starts a [`FocusRemap`] and returns its generation ID.
    pub fn reveal<W: BarWindow>(&mut self, win: &mut W) -> Option<u64> {
        let now = self.elapsed_ms();
        self.reveal_at(win, now)
    }

    /// Reveals the bar at `now_ms`. On Hyprland, starts a [`FocusRemap`] and returns its generation ID.
    pub fn reveal_at<W: BarWindow>(&mut self, win: &mut W, now_ms: f64) -> Option<u64> {
        if !self.hypr_enabled {
            self.show_at(win, now_ms);
            return None;
        }
        self.cancel_focus();
        self.handoff_gen = self.handoff_gen.wrapping_add(1);
        if self.handoff_gen == 0 {
            self.handoff_gen = 1;
        }
        self.handoff = Some(FocusRemap::new());
        Some(self.handoff_gen)
    }

    /// Verifies that focus returned safely after a reveal (`returned` in `visibility.js`).
    ///
    /// Pass `attempt_gen: None` when no Hyprland handoff was started, or `Some(gen)` matching
    /// the generation returned by [`Self::reveal_at`].
    pub fn verify_returned<W: BarWindow>(
        &mut self,
        win: &W,
        attempt_gen: Option<u64>,
        aborted: bool,
        expected: Option<&WindowId>,
        current_active: Option<&WindowId>,
    ) -> ReturnedOutcome {
        if aborted {
            return ReturnedOutcome::Failed;
        }

        let result_window: Option<WindowId> = match attempt_gen {
            Some(generation) => {
                if self.handoff.is_none() || self.handoff_gen != generation {
                    return ReturnedOutcome::Failed;
                }
                match self.handoff.as_ref().and_then(FocusRemap::outcome) {
                    Some(RemapOutcome::NoSteal) => None,
                    Some(RemapOutcome::ReturnedTo(w)) => Some(w.clone()),
                    Some(RemapOutcome::Failed) | None => return ReturnedOutcome::Failed,
                }
            }
            None => {
                if self.handoff.is_some() {
                    return ReturnedOutcome::Failed;
                }
                None
            }
        };

        let target = expected.cloned().or_else(|| result_window.clone());
        if let Some(ref target_win) = target {
            if let Some(ref res_win) = result_window
                && !same_window(Some(res_win), target_win)
            {
                return ReturnedOutcome::Failed;
            }
            if !same_window(current_active, target_win) {
                return ReturnedOutcome::Failed;
            }
        }

        if win.is_destroyed() || win.is_focused() {
            return ReturnedOutcome::Failed;
        }

        self.handoff = None;
        match target {
            Some(w) => ReturnedOutcome::ConfirmedWindow(w),
            None => ReturnedOutcome::ConfirmedNoTarget,
        }
    }

    /// Handles initial ready-to-show activation.
    ///
    /// Automatic listening can hand focus back before the first paint on Windows, so
    /// when `platform == Platform::Windows && listening`, this shows the bar inactive
    /// (unless already parked/destroyed/visible) instead of calling `activate`.
    pub fn show_on_ready<W: BarWindow, F: FnOnce()>(
        &self,
        win: &mut W,
        activate: F,
        listening: bool,
        platform: Platform,
    ) {
        if platform != Platform::Windows || !listening {
            activate();
            return;
        }
        if !self.parked && !win.is_destroyed() && !win.is_visible() {
            win.show_inactive();
        }
    }

    /// Parks (temporarily hides) the bar if it is visible, unfocused, and—when `point` is
    /// provided—covers `point`. Returns `true` if the bar was parked.
    pub fn park_at<W: BarWindow, F: FnOnce(bool)>(
        &mut self,
        win: &mut W,
        point: Option<Point>,
        now_ms: f64,
        on_leaving: F,
    ) -> bool {
        if self.handoff.as_ref().is_some_and(FocusRemap::is_hidden) {
            self.cancel_focus();
        }
        if win.is_destroyed() || !win.is_visible() || win.is_focused() {
            return false;
        }
        if let Some(pt) = point
            && !win.bounds().contains_point(pt)
        {
            return false;
        }
        self.parked = true;
        self.hide_at(win, now_ms, on_leaving);
        true
    }

    /// Temporarily reveals a bar parked for screen capture, or hides it again before
    /// rechecking the target unless the user has taken focus.
    pub fn review_at<W: BarWindow, F: FnOnce(bool)>(
        &mut self,
        win: &mut W,
        visible: bool,
        now_ms: f64,
        on_leaving: F,
    ) {
        if !self.parked || win.is_destroyed() {
            return;
        }
        if visible {
            self.reveal_at(win, now_ms);
        } else if self.handoff.as_ref().is_some_and(FocusRemap::is_hidden) {
            self.cancel_focus();
        } else if !win.is_focused() {
            self.hide_at(win, now_ms, on_leaving);
        }
    }

    /// Restores the bar if this controller parked it.
    ///
    /// When `recover` is `true`, uses [`Self::reveal_at`] (engaging Hyprland focus recovery);
    /// otherwise shows inactive directly via [`Self::show_at`].
    pub fn restore_at<W: BarWindow>(&mut self, win: &mut W, recover: bool, now_ms: f64) {
        if !self.parked {
            return;
        }
        self.parked = false;
        if !win.is_destroyed() && !win.is_visible() {
            if recover {
                self.reveal_at(win, now_ms);
            } else {
                self.show_at(win, now_ms);
            }
        }
    }
}

/// Normalized `[0, 1]` portion of a display covered by a window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedCoverage {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedCoverage {
    pub const fn to_array(self) -> [f64; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

/// Computes the normalized `[0, 1]` sub-rectangle of `display_bounds` covered by `window`.
///
/// Returns `None` if `window` does not overlap `display_bounds` or if `display_bounds`
/// has non-positive width/height.
pub fn coverage(window: Rect, display_bounds: Rect) -> Option<NormalizedCoverage> {
    if display_bounds.width <= 0.0 || display_bounds.height <= 0.0 {
        return None;
    }

    let part = |start: f64, size: f64, from: f64, length: f64| -> Option<(f64, f64)> {
        let low_px = (start - from).max(0.0);
        let high_px = (start + size - from).min(length);
        if high_px > low_px {
            Some((low_px / length, (high_px - low_px) / length))
        } else {
            None
        }
    };

    let (x, width) = part(
        window.x,
        window.width,
        display_bounds.x,
        display_bounds.width,
    )?;
    let (y, height) = part(
        window.y,
        window.height,
        display_bounds.y,
        display_bounds.height,
    )?;
    Some(NormalizedCoverage {
        x,
        y,
        width,
        height,
    })
}

/// Configures the bar to appear on every workspace and over full-screen apps without
/// transforming the macOS process type (preserving the Dock icon).
pub fn apply_everywhere<W: BarWindow>(win: &mut W) {
    win.set_visible_on_all_workspaces(true, true, true);
}

/// Keeps the bar above other windows using `"pop-up-menu"` on Windows (above taskbar and
/// full-screen windows) and `"floating"` elsewhere.
pub fn apply_on_top<W: BarWindow>(win: &mut W, platform: Platform) {
    let level = if platform == Platform::Windows {
        AlwaysOnTopLevel::PopUpMenu
    } else {
        AlwaysOnTopLevel::Floating
    };
    win.set_always_on_top(true, level);
}

/// Single tick of active-window polling (`watchActiveWindow` in `visibility.js`).
///
/// Returns `false` when the window has been destroyed so the caller stops its timer.
/// Calls `on_active` only when the bar itself is not focused.
pub fn poll_active_window_step<W: BarWindow, F: FnOnce()>(win: &W, on_active: F) -> bool {
    if win.is_destroyed() {
        return false;
    }
    if !win.is_focused() {
        on_active();
    }
    true
}

/// Hands keyboard focus back to `target` (`letGo` in `visibility.js`).
///
/// On Windows, blurring and focusing `target` can still leave the bar focused, which
/// would look like a user takeover. When that happens, hides and re-shows the bar
/// inactive and re-focuses `target`, returning `true`.
pub fn let_go<W: BarWindow, T, F>(
    win: &mut W,
    target: Option<&T>,
    mut focus: F,
    platform: Platform,
) -> bool
where
    F: FnMut(&T),
{
    win.blur();
    if let Some(t) = target {
        focus(t);
    }
    if platform != Platform::Windows || !win.is_visible() || !win.is_focused() {
        return false;
    }
    win.hide();
    win.show_inactive();
    if let Some(t) = target {
        focus(t);
    }
    true
}

/// Verifies whether the bar truly holds OS keyboard focus (`trueFocus` in `visibility.js`).
///
/// Windows can refuse to give the bar keyboard focus (for example while Start is open)
/// even though the UI framework reports it as focused. When `foreground_handle` is `None`
/// or `Some(0)` (no window in front yet), trusts `framework_says_focused`.
pub fn is_true_focus(
    framework_says_focused: bool,
    bar_handle: u64,
    foreground_handle: Option<u64>,
) -> bool {
    if !framework_says_focused {
        return false;
    }
    match foreground_handle {
        None | Some(0) => true,
        Some(front) => front == bar_handle,
    }
}

/// Pre-load message buffer (`mail` in `visibility.js`).
///
/// A window can be painted and shown before its UI scripts finish initializing.
/// Messages sent before [`Self::mark_loaded`] are queued in FIFO order and flushed
/// once the surface is ready.
#[derive(Debug, Clone)]
pub struct MailQueue<M> {
    waiting: Option<Vec<M>>,
}

impl<M> Default for MailQueue<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> MailQueue<M> {
    pub fn new() -> Self {
        Self {
            waiting: Some(Vec::new()),
        }
    }

    pub fn is_ready(&self) -> bool {
        self.waiting.is_none()
    }

    pub fn pending_len(&self) -> usize {
        self.waiting.as_ref().map_or(0, Vec::len)
    }

    /// Sends `message` immediately if loaded, or queues it until [`Self::mark_loaded`].
    pub fn send<F: FnOnce(M)>(&mut self, message: M, deliver: F) {
        if let Some(queue) = self.waiting.as_mut() {
            queue.push(message);
        } else {
            deliver(message);
        }
    }

    /// Marks the surface as loaded and flushes all queued messages in FIFO order.
    pub fn mark_loaded<F: FnMut(M)>(&mut self, mut deliver: F) {
        if let Some(early) = self.waiting.take() {
            for message in early {
                deliver(message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockScreen {
        primary_idx: usize,
        displays: Vec<DisplayInfo>,
        fail_all: bool,
    }

    impl MockScreen {
        fn single(display: DisplayInfo) -> Self {
            Self {
                primary_idx: 0,
                displays: vec![display],
                fail_all: false,
            }
        }
    }

    impl ScreenProvider for MockScreen {
        fn primary_display(&self) -> Option<DisplayInfo> {
            self.displays.get(self.primary_idx).copied()
        }

        fn all_displays(&self) -> Option<Vec<DisplayInfo>> {
            if self.fail_all {
                None
            } else {
                Some(self.displays.clone())
            }
        }

        fn display_matching(&self, rect: Rect) -> Option<DisplayInfo> {
            // Return the first intersecting display, or primary if none intersect
            // (matching Electron's behavior when a screen vanishes).
            self.displays
                .iter()
                .find(|d| rect.intersects(d.bounds))
                .copied()
                .or_else(|| self.primary_display())
        }
    }

    #[derive(Debug)]
    struct MockWindow {
        visible: bool,
        focused: bool,
        destroyed: bool,
        bounds: Rect,
        handle: u64,
        sticky_focus_on_blur: bool,
        events: Vec<String>,
    }

    impl MockWindow {
        fn new(bounds: Rect) -> Self {
            Self {
                visible: true,
                focused: false,
                destroyed: false,
                bounds,
                handle: 0xDEAD_BEEF,
                sticky_focus_on_blur: false,
                events: Vec::new(),
            }
        }
    }

    impl BarWindow for MockWindow {
        fn is_visible(&self) -> bool {
            self.visible
        }

        fn is_focused(&self) -> bool {
            self.focused
        }

        fn is_destroyed(&self) -> bool {
            self.destroyed
        }

        fn bounds(&self) -> Rect {
            self.bounds
        }

        fn native_handle(&self) -> u64 {
            self.handle
        }

        fn show_inactive(&mut self) {
            self.visible = true;
            self.events.push("showInactive".into());
        }

        fn hide(&mut self) {
            self.visible = false;
            self.focused = false;
            self.events.push("hide".into());
        }

        fn blur(&mut self) {
            if !self.sticky_focus_on_blur {
                self.focused = false;
            }
            self.events.push("blur".into());
        }

        fn set_visible_on_all_workspaces(
            &mut self,
            visible: bool,
            visible_on_full_screen: bool,
            skip_transform_process_type: bool,
        ) {
            self.events.push(format!(
                "everywhere:{visible}:{visible_on_full_screen}:{skip_transform_process_type}"
            ));
        }

        fn set_always_on_top(&mut self, on_top: bool, level: AlwaysOnTopLevel) {
            self.events.push(format!("onTop:{on_top}:{level:?}"));
        }
    }

    fn primary_1080p() -> DisplayInfo {
        DisplayInfo {
            id: 1,
            bounds: Rect::new(0.0, 0.0, 1920.0, 1080.0),
            work_area: Rect::new(0.0, 0.0, 1920.0, 1040.0),
            scale_factor: 1.0,
            rotation: 0.0,
        }
    }

    fn secondary_right() -> DisplayInfo {
        DisplayInfo {
            id: 2,
            bounds: Rect::new(1920.0, 0.0, 1280.0, 720.0),
            work_area: Rect::new(1920.0, 0.0, 1280.0, 680.0),
            scale_factor: 1.5,
            rotation: 0.0,
        }
    }

    #[test]
    fn bar_bounds_centers_and_clamps_sizes() {
        let mut bb = BarBounds::new();
        let area = Rect::new(0.0, 0.0, 1920.0, 1040.0);

        let placed = bb.place(area, None, None);
        assert_eq!(placed, Rect::new(840.0, 7.0, 240.0, 42.0));
        assert!(!bb.is_dragged());
        assert_eq!(
            bb.anchor(),
            Some(BarAnchor {
                center: 960.0,
                top: 7.0
            })
        );

        // Clamp too-small width/height and too-large width/height.
        let small = bb.place(area, None, Some(Size::new(50.2, 10.1)));
        assert_eq!(small.width, 180.0);
        assert_eq!(small.height, 42.0);

        let huge = bb.place(area, None, Some(Size::new(900.0, 2000.0)));
        assert_eq!(huge.width, 480.0);
        assert_eq!(huge.height, 1040.0 - 24.0);
    }

    #[test]
    fn bar_bounds_preserves_anchor_when_growing_near_edge_and_shrinking_back() {
        let mut bb = BarBounds::new();
        let area = Rect::new(0.0, 0.0, 1000.0, 800.0);

        // Initial placement.
        bb.place(area, None, None);
        // User drags compact bar near the right edge: x=750, width=240 -> center=870.
        let dragged = bb.place(area, Some(Rect::new(750.0, 40.0, 240.0, 42.0)), None);
        assert!(bb.is_dragged());
        assert_eq!(dragged, Rect::new(750.0, 40.0, 240.0, 42.0));

        // Bar grows to 400 wide: center 870 would put x=670, right=1070 -> clamped to x=600.
        let grown = bb.place(area, Some(dragged), Some(Size::new(400.0, 200.0)));
        assert_eq!(grown, Rect::new(600.0, 40.0, 400.0, 200.0));

        // Bar shrinks back to compact: anchor center 870 is preserved, so x returns to 750!
        let shrunk = bb.place(area, Some(grown), Some(COMPACT_BAR_SIZE));
        assert_eq!(shrunk, Rect::new(750.0, 40.0, 240.0, 42.0));
    }

    #[test]
    fn bar_bounds_fit_ignores_x11_corner_during_grace_window_and_handles_missing_screen() {
        let mut bb = BarBounds::new();
        let screen = MockScreen::single(primary_1080p());

        let initial = bb.place(primary_1080p().work_area, None, None);
        bb.appeared_at(1000.0);

        // Within 500ms, bogus X11 (0, 0) report is ignored in favor of `last`.
        let during_grace = bb
            .fit_at(&screen, Rect::new(0.0, 0.0, 240.0, 42.0), None, 1200.0)
            .unwrap();
        assert_eq!(during_grace, initial);
        assert!(!bb.is_dragged());

        // After 500ms, a vanished monitor off-screen triggers fallback to primary workArea.
        let vanished = bb
            .fit_at(
                &screen,
                Rect::new(5000.0, 5000.0, 240.0, 42.0),
                None,
                2000.0,
            )
            .unwrap();
        assert_eq!(vanished, Rect::new(840.0, 7.0, 240.0, 42.0));
        assert!(!bb.is_dragged());
    }

    #[test]
    fn bar_bounds_open_respects_user_drag() {
        let mut bb = BarBounds::new();
        let area1 = primary_1080p().work_area;
        let area2 = secondary_right().work_area;

        let initial = bb.place(area1, None, None);
        // Undragged and unmoved: `open` moves to the new active display.
        let moved = bb.open(area2, initial).unwrap();
        assert_eq!(moved, Rect::new(1920.0 + 520.0, 7.0, 240.0, 42.0));

        // If reported position differs from `last`, `open` returns None.
        assert!(
            bb.open(area1, Rect::new(100.0, 100.0, 240.0, 42.0))
                .is_none()
        );

        // After dragging, `open` keeps it where the user put it.
        let dragged = bb.place(area2, Some(Rect::new(2000.0, 50.0, 240.0, 42.0)), None);
        assert!(bb.open(area1, dragged).is_none());
    }

    #[test]
    fn trim_bar_only_resizes_when_height_exceeds_tolerance() {
        let target = Size::new(240.0, 42.0);
        assert_eq!(
            compute_trimmed_physical_size(Rect::new(0.0, 0.0, 240.0, 43.0), target, 1.5),
            None
        );
        assert_eq!(
            compute_trimmed_physical_size(Rect::new(0.0, 0.0, 240.0, 50.0), target, 1.25),
            Some((300, 53))
        );

        let mut called = None;
        let trimmed = trim_bar(
            Rect::new(0.0, 0.0, 240.0, 60.0),
            42,
            target,
            1.5,
            |h, w, ht| called = Some((h, w, ht)),
        );
        assert!(trimmed);
        assert_eq!(called, Some((42, 360, 63)));
    }

    #[test]
    fn display_watcher_handles_non_mac_and_mac_hdr_noop() {
        let mut screen = MockScreen {
            primary_idx: 0,
            displays: vec![primary_1080p(), secondary_right()],
            fail_all: false,
        };

        // Non-macOS delegates straight to `only_room`.
        let mut win_watcher = DisplayWatcher::new(&screen, false);
        assert!(win_watcher.on_display_metrics_changed(&screen, None, &["workArea"]));
        assert!(!win_watcher.on_display_metrics_changed(&screen, None, &[]));
        assert!(!win_watcher.on_display_metrics_changed(&screen, None, &["workArea", "bounds"]));

        // macOS allows empty metrics when full geometry is unchanged (HDR toggle).
        let mut mac_watcher = DisplayWatcher::new(&screen, true);
        let d0 = screen.displays[0];
        assert!(mac_watcher.on_display_metrics_changed(&screen, Some(&d0), &[]));
        assert!(mac_watcher.on_display_metrics_changed(&screen, Some(&d0), &["workArea"]));

        // If scale factor changes, macOS watcher rejects it.
        screen.displays[0].scale_factor = 2.0;
        let d0_changed = screen.displays[0];
        assert!(!mac_watcher.on_display_metrics_changed(&screen, Some(&d0_changed), &[]));
    }

    #[test]
    fn capture_layout_rejects_sentinel_and_duplicate_ids() {
        let mut bad = primary_1080p();
        bad.id = -1;
        assert!(capture_layout(&MockScreen::single(bad)).is_none());

        bad.id = -10;
        assert!(capture_layout(&MockScreen::single(bad)).is_none());

        let dup = MockScreen {
            primary_idx: 0,
            displays: vec![primary_1080p(), primary_1080p()],
            fail_all: false,
        };
        assert!(capture_layout(&dup).is_none());
    }

    #[test]
    fn hyprland_focus_remap_recovers_stolen_focus_and_handles_blur_race() {
        let self_pid = 999;
        let prev = WindowId::new(123, "0xabc");
        let self_win = WindowId::new(self_pid, "0xbar");

        let mut remap = FocusRemap::new();
        assert!(remap.is_hidden());
        assert!(remap.is_expected());

        // Driver reports previous window and quiet=true -> 80ms watch + ShowInactive.
        let actions = remap.on_driver_ready(Some(prev.clone()), true, false, false, self_pid);
        assert!(!remap.is_hidden());
        assert_eq!(
            actions,
            vec![
                RemapAction::SetTimerMs(REMAP_QUIET_WATCH_MS),
                RemapAction::ShowInactive,
            ]
        );

        // Hyprland steals focus onto the bar.
        let actions = remap.on_focus(self_pid);
        assert!(!remap.is_expected());
        assert_eq!(
            actions,
            vec![
                RemapAction::SetTimerMs(REMAP_ACTIVE_WATCH_MS),
                RemapAction::QueryActiveWindow,
            ]
        );

        // Blur arrives while activeWindow query is in flight -> must re-query.
        assert!(remap.on_blur().is_empty());
        let actions = remap.on_active_window_checked(Some(self_win), false, false, self_pid);
        assert_eq!(actions, vec![RemapAction::QueryActiveWindow]);

        // Second query confirms compositor already returned focus to `prev` -> Finished!
        let actions = remap.on_active_window_checked(Some(prev.clone()), false, false, self_pid);
        assert_eq!(
            actions,
            vec![RemapAction::Finished(RemapOutcome::ReturnedTo(prev))]
        );
    }

    #[test]
    fn hyprland_focus_remap_releases_and_waits_for_blur() {
        let self_pid = 999;
        let prev = WindowId::new(123, "0xabc");
        let self_win = WindowId::new(self_pid, "0xbar");

        let mut remap = FocusRemap::new();
        remap.on_driver_ready(Some(prev.clone()), false, false, true, self_pid);
        // Active window is our bar -> ask compositor to release back to `prev`.
        let actions = remap.on_active_window_checked(Some(self_win), false, true, self_pid);
        assert_eq!(actions, vec![RemapAction::ReleaseTo(prev.clone())]);

        // Release completes, still waiting for blur.
        assert!(remap.on_release_complete().is_empty());
        // Timeout cannot approve a pending release.
        let mut timed_out = remap.clone();
        assert_eq!(
            timed_out.on_watch_timeout(false, false),
            vec![RemapAction::Finished(RemapOutcome::Failed)]
        );

        // Blur completes the handoff.
        assert_eq!(
            remap.on_blur(),
            vec![RemapAction::Finished(RemapOutcome::ReturnedTo(prev))]
        );
    }

    #[test]
    fn visibility_park_review_restore_and_leaving_threshold() {
        let mut vis = VisibilityController::new(false);
        let mut win = MockWindow::new(Rect::new(100.0, 10.0, 240.0, 42.0));
        win.visible = false;

        vis.show_at(&mut win, 1000.0);
        assert!(win.is_visible());

        // Point outside bar bounds does not park.
        let mut leaving_called = false;
        assert!(
            !vis.park_at(&mut win, Some(Point::new(50.0, 20.0)), 1200.0, |_| {
                leaving_called = true;
            })
        );
        assert!(!leaving_called);
        assert!(!vis.is_parked());

        // Point inside bar bounds after >150ms parks and reports `in_latest_capture = true`.
        let mut in_capture = None;
        assert!(
            vis.park_at(&mut win, Some(Point::new(150.0, 20.0)), 1200.0, |v| {
                in_capture = Some(v);
            })
        );
        assert_eq!(in_capture, Some(true));
        assert!(vis.is_parked());
        assert!(!win.is_visible());

        // Review reveals temporarily, then hides again (<=150ms -> `in_latest_capture = false`).
        vis.review_at(&mut win, true, 1300.0, |_| {});
        assert!(win.is_visible());
        vis.review_at(&mut win, false, 1350.0, |v| in_capture = Some(v));
        assert_eq!(in_capture, Some(false));
        assert!(!win.is_visible());

        // Restore brings it back and clears `parked`.
        vis.restore_at(&mut win, true, 1500.0);
        assert!(!vis.is_parked());
        assert!(win.is_visible());
    }

    #[test]
    fn visibility_verify_returned_validates_hyprland_target() {
        let self_pid = 42;
        let target = WindowId::new(7, "0x777");
        let other = WindowId::new(8, "0x888");

        let mut vis = VisibilityController::new(true);
        let mut win = MockWindow::new(Rect::new(0.0, 0.0, 240.0, 42.0));
        let generation = vis.reveal_at(&mut win, 100.0).unwrap();

        {
            let h = vis.handoff_mut().unwrap();
            h.on_driver_ready(Some(target.clone()), true, false, false, self_pid);
            h.on_watch_timeout(false, false);
        }

        // Wrong active window fails.
        assert_eq!(
            vis.verify_returned(&win, Some(generation), false, Some(&target), Some(&other)),
            ReturnedOutcome::Failed
        );

        // Matching active window succeeds and clears handoff.
        assert_eq!(
            vis.verify_returned(&win, Some(generation), false, Some(&target), Some(&target)),
            ReturnedOutcome::ConfirmedWindow(target)
        );
        assert!(vis.handoff().is_none());
    }

    #[test]
    fn coverage_calculates_normalized_clamped_region() {
        let display = Rect::new(1920.0, 0.0, 1000.0, 500.0);
        // Partially overlapping left edge of secondary display.
        let win = Rect::new(1820.0, 100.0, 300.0, 250.0);
        let cov = coverage(win, display).unwrap();
        assert_eq!(cov.to_array(), [0.0, 0.2, 0.2, 0.5]);

        // Completely outside returns None.
        assert!(coverage(Rect::new(0.0, 0.0, 100.0, 100.0), display).is_none());
    }

    #[test]
    fn platform_policies_let_go_true_focus_and_mail_queue() {
        let mut win = MockWindow::new(Rect::new(0.0, 0.0, 240.0, 42.0));
        apply_everywhere(&mut win);
        apply_on_top(&mut win, Platform::Windows);
        apply_on_top(&mut win, Platform::MacOs);
        assert_eq!(
            win.events,
            vec![
                "everywhere:true:true:true",
                "onTop:true:PopUpMenu",
                "onTop:true:Floating",
            ]
        );

        // `let_go` on Windows hides + showInactive when blur leaves focus stuck.
        win.focused = true;
        win.sticky_focus_on_blur = true;
        let mut focused_targets = Vec::new();
        let bounced = let_go(
            &mut win,
            Some(&"editor"),
            |t| focused_targets.push(*t),
            Platform::Windows,
        );
        assert!(bounced);
        assert_eq!(focused_targets, vec!["editor", "editor"]);
        assert!(win.is_visible());
        assert!(!win.is_focused());

        // `is_true_focus` checks foreground handle.
        assert!(!is_true_focus(false, 10, Some(10)));
        assert!(is_true_focus(true, 10, None));
        assert!(is_true_focus(true, 10, Some(0)));
        assert!(is_true_focus(true, 10, Some(10)));
        assert!(!is_true_focus(true, 10, Some(99)));

        // `MailQueue` buffers until loaded, then delivers immediately.
        let mut mail = MailQueue::new();
        let mut received = Vec::new();
        mail.send("first", |m| received.push(m));
        mail.send("second", |m| received.push(m));
        assert!(!mail.is_ready());
        assert_eq!(mail.pending_len(), 2);
        assert!(received.is_empty());

        mail.mark_loaded(|m| received.push(m));
        assert!(mail.is_ready());
        assert_eq!(received, vec!["first", "second"]);

        mail.send("third", |m| received.push(m));
        assert_eq!(received, vec!["first", "second", "third"]);
    }
}
