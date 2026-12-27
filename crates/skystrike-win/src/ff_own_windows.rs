//! Thread-safe registry of SkyStrike's own Windows HWNDs and interactive
//! hit-test regions so Drive-mode automation never clicks or types into its
//! own floating bar, status pill, overlay, confirmation capsule, or drawing
//! layer.
//!
//! Clean-room Rust rewrite of Freefall's `OwnWindows.swift` (plus its
//! accompanying `OwnWindowFilter` and `Executor` own-window click/key guards).
//!
//! # Threading model
//! UI/overlay window state lives on the Win32/`egui` UI thread, whereas
//! Drive-mode commands execute on the input worker thread and shutdown/halt
//! paths can synchronize back across threads. The click guard therefore never
//! sends synchronous Win32 messages to the UI thread; instead, the floating
//! bar, overlay, and drawing controllers publish their HWND flags and
//! clickable regions here, and the executor and capture filter read an atomic
//! snapshot copy.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// OS-neutral integer representation of a Win32 `HWND` (matching
/// `skystrike_core::WindowIdentity::hwnd` and `ff_win_winlist::RawWindow::hwnd`).
pub type WindowHandle = isize;

/// Default `taking_clicks` source key for the overlay status pill / capsule.
pub const DEFAULT_SOURCE: &str = "pill";

/// `taking_clicks` source key used by the drawing overlay layer.
pub const DRAWINGS_SOURCE: &str = "drawings";

/// `taking_clicks` source key used by SkyStrike's floating bar / command box.
pub const FLOATING_BAR_SOURCE: &str = "floating_bar";

/// Default duration (in seconds) for which the status pill yields clicks right
/// before SkyStrike posts a Drive-mode pointer action (`OwnWindows.yieldPill`).
pub const DEFAULT_PILL_YIELD_SECS: f64 = 0.4;

/// Default [`Duration`] equivalent of [`DEFAULT_PILL_YIELD_SECS`] (`400 ms`).
pub const DEFAULT_PILL_YIELD: Duration = Duration::from_millis(400);

/// Outward hit-test margin (pixels/points) applied to the active pill/capsule
/// click rect (`Overlay.clickRect` `-2` inset).
pub const PILL_HIT_SLOP_PX: f64 = 2.0;

/// Refusal detail when a pointer event would land on a SkyStrike window or
/// interactive overlay region.
pub const OWN_WINDOW_POINT_REFUSAL: &str =
    "a SkyStrike window is at that point; nothing was posted";

/// Refusal detail when a keyboard event would be delivered to a foreground
/// SkyStrike window.
pub const OWN_WINDOW_KEYS_REFUSAL: &str =
    "SkyStrike is the app in front, so keys would go to it; nothing was posted";

/// Refusal detail when a keyboard event would be delivered to SkyStrike's
/// non-activating floating command box.
pub const OWN_BOX_KEYS_REFUSAL: &str =
    "the SkyStrike command box has the keyboard, so keys would go to it; nothing was posted";

/// Returns `true` when `hwnd` is a valid non-null, non-sentinel window handle.
///
/// Mirrors `guard number > 0 else { return }` in Freefall's `OwnWindows.swift`
/// and rejects null (`0`) as well as Win32 negative pseudo-handles
/// (`HWND_TOPMOST = -1`, `HWND_NOTOPMOST = -2`, `HWND_MESSAGE = -3`).
#[inline]
pub const fn is_valid_hwnd(hwnd: WindowHandle) -> bool {
    hwnd > 0
}

/// Top-down virtual-desktop rectangle `(x, y, width, height)` in global screen
/// coordinates (physical pixels on per-monitor DPI-aware Windows; logical
/// global points on Quartz).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ScreenRect {
    /// Creates a new rectangle from top-left origin `(x, y)` and `(width, height)`.
    #[inline]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Creates a rectangle from `[left, top, right, bottom]` edges, clamping
    /// inverted edges to zero width/height.
    #[inline]
    pub fn from_ltrb(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self {
            x: left,
            y: top,
            width: (right - left).max(0.0),
            height: (bottom - top).max(0.0),
        }
    }

    /// Converts Win32 integer bounds `[left, top, right, bottom]` into a [`ScreenRect`].
    #[inline]
    pub fn from_i32_bounds(bounds: [i32; 4]) -> Self {
        Self::from_ltrb(
            f64::from(bounds[0]),
            f64::from(bounds[1]),
            f64::from(bounds[2]),
            f64::from(bounds[3]),
        )
    }

    /// Converts `[x, y, width, height]` array bounds into a [`ScreenRect`].
    #[inline]
    pub const fn from_xywh(rect: [f64; 4]) -> Self {
        Self {
            x: rect[0],
            y: rect[1],
            width: rect[2],
            height: rect[3],
        }
    }

    /// Returns `[x, y, width, height]`.
    #[inline]
    pub const fn to_xywh(self) -> [f64; 4] {
        [self.x, self.y, self.width, self.height]
    }

    /// Returns `[left, top, right, bottom]`.
    #[inline]
    pub fn to_ltrb(self) -> [f64; 4] {
        [self.x, self.y, self.max_x(), self.max_y()]
    }

    /// Left edge (`x`).
    #[inline]
    pub const fn min_x(self) -> f64 {
        self.x
    }

    /// Top edge (`y`).
    #[inline]
    pub const fn min_y(self) -> f64 {
        self.y
    }

    /// Right edge (`x + width`).
    #[inline]
    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge (`y + height`).
    #[inline]
    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    /// Returns `true` when the rectangle has non-positive or non-finite geometry.
    #[inline]
    pub fn is_empty(self) -> bool {
        !self.x.is_finite()
            || !self.y.is_finite()
            || !self.width.is_finite()
            || !self.height.is_finite()
            || self.width <= 0.0
            || self.height <= 0.0
    }

    /// Half-open containment test `[min_x, max_x) × [min_y, max_y)` matching
    /// CoreGraphics `CGRect.contains(CGPoint)` and Win32 `PtInRect`.
    #[inline]
    pub fn contains_point(self, x: f64, y: f64) -> bool {
        if self.is_empty() || !x.is_finite() || !y.is_finite() {
            return false;
        }
        x >= self.x && x < self.max_x() && y >= self.y && y < self.max_y()
    }

    /// Returns `true` when `self` and `other` have non-empty area overlap.
    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        self.min_x() < other.max_x()
            && self.max_x() > other.min_x()
            && self.min_y() < other.max_y()
            && self.max_y() > other.min_y()
    }

    /// Insets the rectangle by `(dx, dy)` on each side. Negative values expand
    /// the rectangle outward (matching `CGRect.insetBy(dx:dy:)`).
    #[inline]
    pub fn inset_by(self, dx: f64, dy: f64) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: (self.width - 2.0 * dx).max(0.0),
            height: (self.height - 2.0 * dy).max(0.0),
        }
    }
}

/// Role of a registered SkyStrike window in [`OwnWindowsRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnWindowRole {
    /// Floating command / action bar.
    FloatingBar,
    /// Full-display transparent HUD / companion overlay panel.
    Overlay,
    /// Interactive status pill or stop-capsule window.
    StatusPill,
    /// Full-display annotation / drawing canvas window.
    DrawLayer,
    /// Non-activating text input command box.
    CommandBox,
    /// Safety confirmation dialog / capsule (never yields clicks).
    Confirmation,
    /// Any other SkyStrike-owned auxiliary window.
    Other,
}

/// Snapshot of the drawing layer's HWNDs and capture visibility policy
/// (`OwnWindows.drawLayer()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawLayerState {
    /// HWNDs belonging to the drawing overlay panels.
    pub ids: Vec<WindowHandle>,
    /// Whether screen capture frames are allowed to show the drawing layer
    /// ("Let the model see its drawings"). Defaults to `true`.
    pub visible: bool,
}

impl Default for DrawLayerState {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            visible: true,
        }
    }
}

impl DrawLayerState {
    /// Returns drawing window handles truncated to `u32` (matching Freefall's
    /// `[UInt32]` window-ID representation where handles fit in 32 bits).
    pub fn ids_u32(&self) -> Vec<u32> {
        self.ids
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect()
    }
}

/// Capture-filter policy for SkyStrike's own windows, ported from Freefall's
/// `OwnWindowFilter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OwnWindowFilter {
    /// Exclude SkyStrike's entire process from capture, except the listed
    /// drawing-layer HWNDs.
    ExcludeApp { except: Vec<WindowHandle> },
    /// Include SkyStrike's windows in capture, except the listed HWNDs.
    ExcludeWindows(Vec<WindowHandle>),
}

impl OwnWindowFilter {
    /// Selects the capture exclusion policy from user settings and the current
    /// drawing-layer HWNDs.
    ///
    /// - `include_own`: user lets the model see SkyStrike's own UI.
    /// - `draw_visible`: user lets the model see its own drawings (default `true`).
    pub fn choose(include_own: bool, draw_visible: bool, draw_windows: &[WindowHandle]) -> Self {
        match (include_own, draw_visible) {
            (false, true) => Self::ExcludeApp {
                except: draw_windows.to_vec(),
            },
            (false, false) => Self::ExcludeApp { except: Vec::new() },
            (true, true) => Self::ExcludeWindows(Vec::new()),
            (true, false) => Self::ExcludeWindows(draw_windows.to_vec()),
        }
    }

    /// Returns `true` when `hwnd` (belonging to SkyStrike) should be excluded
    /// from screen capture (e.g. via `WDA_EXCLUDEFROMCAPTURE` or filter list).
    pub fn should_exclude_own_hwnd(&self, hwnd: WindowHandle) -> bool {
        match self {
            Self::ExcludeApp { except } => !except.contains(&hwnd),
            Self::ExcludeWindows(ids) => ids.contains(&hwnd),
        }
    }
}

/// OS-neutral representation of a top-level window in z-order (frontmost first)
/// for pure-Rust hit-testing against SkyStrike's own windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZOrderWindow {
    pub hwnd: WindowHandle,
    pub pid: u32,
    pub bounds: ScreenRect,
    pub visible: bool,
    /// `true` when the OS itself passes mouse clicks through this window (e.g.
    /// `WS_EX_LAYERED | WS_EX_TRANSPARENT`).
    pub click_through: bool,
    /// Layered window alpha (`0` = fully invisible and skipped).
    pub alpha: u8,
}

impl ZOrderWindow {
    /// Creates an opaque, visible, non-click-through window entry.
    pub const fn new(hwnd: WindowHandle, pid: u32, bounds: ScreenRect) -> Self {
        Self {
            hwnd,
            pid,
            bounds,
            visible: true,
            click_through: false,
            alpha: 255,
        }
    }

    /// Returns `true` when this window is visible, non-zero alpha, and has
    /// positive area.
    #[inline]
    pub fn is_on_screen(&self) -> bool {
        self.visible && self.alpha > 0 && !self.bounds.is_empty()
    }
}

/// Reason a Drive-mode pointer or keyboard event was refused so automation
/// never interacts with SkyStrike's own UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClickBlockReason {
    /// The target coordinate falls inside an interactive `taking_clicks`
    /// sub-rectangle (e.g. status pill, stop button, confirmation capsule,
    /// drawing card, or floating bar hit rect).
    TakingClicksRegion,
    /// A non-click-through SkyStrike window is the frontmost window at the
    /// target coordinate.
    OwnWindowOnTop { hwnd: WindowHandle, pid: u32 },
    /// SkyStrike owns the foreground window while a non-PID-scoped keyboard
    /// action was requested.
    OwnAppInFront { pid: u32 },
    /// SkyStrike's non-activating floating command box holds keyboard focus.
    CommandBoxHasKeyboard,
}

impl ClickBlockReason {
    /// Human-readable refusal detail matching SkyStrike / Freefall diagnostics.
    pub const fn message(&self) -> &'static str {
        match self {
            Self::TakingClicksRegion | Self::OwnWindowOnTop { .. } => OWN_WINDOW_POINT_REFUSAL,
            Self::OwnAppInFront { .. } => OWN_WINDOW_KEYS_REFUSAL,
            Self::CommandBoxHasKeyboard => OWN_BOX_KEYS_REFUSAL,
        }
    }
}

impl fmt::Display for ClickBlockReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// Atomic, lock-free-to-read copy of [`OwnWindowsRegistry`] consumed by the
/// Drive-mode click guard and capture filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OwnWindowsSnapshot {
    /// HWNDs currently ignoring mouse events (`WS_EX_TRANSPARENT` / click-through).
    pub click_through: HashSet<WindowHandle>,
    /// Interactive sub-rectangles of click-through overlays (and floating-bar
    /// regions) that still take clicks, flattened in deterministic sorted
    /// source-name order.
    pub taking_clicks: Vec<ScreenRect>,
    /// Explicitly registered SkyStrike HWNDs (floating bar, overlay panels,
    /// command box, confirmation, draw layer).
    pub own_hwnds: HashSet<WindowHandle>,
    /// Drawing-layer HWNDs.
    pub draw_windows: Vec<WindowHandle>,
    /// Whether frames may include the drawing layer.
    pub draw_visible: bool,
    /// Whether the status pill is currently yielding clicks.
    pub pill_yields: bool,
    /// Whether SkyStrike's non-activating command box currently holds keyboard focus.
    pub command_box_has_keyboard: bool,
}

impl Default for OwnWindowsSnapshot {
    fn default() -> Self {
        Self {
            click_through: HashSet::new(),
            taking_clicks: Vec::new(),
            own_hwnds: HashSet::new(),
            draw_windows: Vec::new(),
            draw_visible: true,
            pill_yields: false,
            command_box_has_keyboard: false,
        }
    }
}

impl OwnWindowsSnapshot {
    /// Returns `true` if `hwnd` is registered as click-through.
    #[inline]
    pub fn is_click_through(&self, hwnd: WindowHandle) -> bool {
        self.click_through.contains(&hwnd)
    }

    /// Returns `true` if `hwnd` was explicitly registered as a SkyStrike window.
    #[inline]
    pub fn is_own_hwnd(&self, hwnd: WindowHandle) -> bool {
        self.own_hwnds.contains(&hwnd)
    }

    /// Returns `true` if any registered `taking_clicks` rectangle contains `(x, y)`.
    pub fn taking_clicks_at(&self, x: f64, y: f64) -> bool {
        self.taking_clicks
            .iter()
            .any(|rect| rect.contains_point(x, y))
    }

    /// Returns the drawing-layer portion of this snapshot.
    pub fn draw_layer(&self) -> DrawLayerState {
        DrawLayerState {
            ids: self.draw_windows.clone(),
            visible: self.draw_visible,
        }
    }

    /// Computes the [`OwnWindowFilter`] capture policy for this snapshot.
    pub fn capture_filter(&self, include_own: bool) -> OwnWindowFilter {
        OwnWindowFilter::choose(include_own, self.draw_visible, &self.draw_windows)
    }

    /// Returns the PID owning the frontmost window at `(x, y)` using this snapshot.
    pub fn top_owner_at(
        &self,
        windows: &[ZOrderWindow],
        x: f64,
        y: f64,
        own_pid: u32,
    ) -> Option<u32> {
        top_owner_at(windows, x, y, own_pid, self)
    }

    /// Checks whether a pointer event at `(x, y)` is safe to post or would hit
    /// one of SkyStrike's own windows or clickable overlay regions.
    pub fn check_pointer_target(
        &self,
        windows: &[ZOrderWindow],
        x: f64,
        y: f64,
        own_pid: u32,
    ) -> Result<(), ClickBlockReason> {
        check_pointer_target(windows, x, y, own_pid, self)
    }

    /// Checks whether a keyboard event is safe to post or would go to
    /// SkyStrike's own foreground window or non-activating command box.
    pub fn check_keyboard_target(
        &self,
        foreground_pid: Option<u32>,
        foreground_hwnd: Option<WindowHandle>,
        own_pid: u32,
        keys_to_pid: bool,
    ) -> Result<(), ClickBlockReason> {
        check_keyboard_target(foreground_pid, foreground_hwnd, own_pid, keys_to_pid, self)
    }
}

#[derive(Debug)]
struct RegistryState {
    click_through: HashSet<WindowHandle>,
    own_hwnds: HashSet<WindowHandle>,
    roles: HashMap<WindowHandle, OwnWindowRole>,
    /// `BTreeMap` guarantees deterministic sorted-key flattening in `snapshot()`.
    taking_clicks: BTreeMap<String, Vec<ScreenRect>>,
    yield_until: Option<Instant>,
    draw_windows: Vec<WindowHandle>,
    draw_visible: bool,
    command_box_has_keyboard: bool,
}

impl Default for RegistryState {
    fn default() -> Self {
        Self {
            click_through: HashSet::new(),
            own_hwnds: HashSet::new(),
            roles: HashMap::new(),
            taking_clicks: BTreeMap::new(),
            yield_until: None,
            draw_windows: Vec::new(),
            draw_visible: true,
            command_box_has_keyboard: false,
        }
    }
}

/// Thread-safe registry of SkyStrike's own HWNDs, click-through state,
/// clickable overlay sub-rectangles, pill yield window, and drawing-layer
/// visibility.
///
/// Use [`OwnWindows::global()`] for the process-wide singleton or construct
/// dedicated instances in unit tests for lock-free parallelism.
#[derive(Debug, Default)]
pub struct OwnWindowsRegistry {
    state: Mutex<RegistryState>,
}

impl OwnWindowsRegistry {
    /// Creates an empty registry with `draw_visible = true` and no active pill yield.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_state(&self) -> MutexGuard<'_, RegistryState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Records whether window `hwnd` ignores mouse events right now.
    ///
    /// Invalid handles (`<= 0`) are ignored, matching `OwnWindows.set(_:ignoresMouseEvents:)`.
    pub fn set_ignores_mouse_events(&self, hwnd: WindowHandle, ignores_mouse_events: bool) {
        if !is_valid_hwnd(hwnd) {
            return;
        }
        let mut state = self.lock_state();
        if ignores_mouse_events {
            state.click_through.insert(hwnd);
        } else {
            state.click_through.remove(&hwnd);
        }
    }

    /// Registers a SkyStrike-owned HWND with its [`OwnWindowRole`] and current
    /// click-through state.
    ///
    /// Invalid handles (`<= 0`) are ignored.
    pub fn register_window(
        &self,
        hwnd: WindowHandle,
        role: OwnWindowRole,
        ignores_mouse_events: bool,
    ) {
        if !is_valid_hwnd(hwnd) {
            return;
        }
        let mut state = self.lock_state();
        state.own_hwnds.insert(hwnd);
        state.roles.insert(hwnd, role);
        if ignores_mouse_events {
            state.click_through.insert(hwnd);
        } else {
            state.click_through.remove(&hwnd);
        }
    }

    /// Unregisters a destroyed or hidden SkyStrike HWND from all handle sets
    /// (`own_hwnds`, `roles`, `click_through`, and `draw_windows`) so an
    /// OS-recycled HWND can never inherit stale click-through or own-window state.
    pub fn unregister_window(&self, hwnd: WindowHandle) {
        if !is_valid_hwnd(hwnd) {
            return;
        }
        let mut state = self.lock_state();
        state.own_hwnds.remove(&hwnd);
        state.roles.remove(&hwnd);
        state.click_through.remove(&hwnd);
        state.draw_windows.retain(|&id| id != hwnd);
    }

    /// Returns the registered [`OwnWindowRole`] for `hwnd`, if known.
    pub fn window_role(&self, hwnd: WindowHandle) -> Option<OwnWindowRole> {
        if !is_valid_hwnd(hwnd) {
            return None;
        }
        self.lock_state().roles.get(&hwnd).copied()
    }

    /// Returns `true` when `hwnd` is currently registered as a SkyStrike window.
    pub fn is_own_hwnd(&self, hwnd: WindowHandle) -> bool {
        if !is_valid_hwnd(hwnd) {
            return false;
        }
        self.lock_state().own_hwnds.contains(&hwnd)
    }

    /// Returns a cloned set of all explicitly registered SkyStrike HWNDs.
    pub fn own_hwnds(&self) -> HashSet<WindowHandle> {
        self.lock_state().own_hwnds.clone()
    }

    /// Publishes parts of click-through windows (or floating overlays) that
    /// still take clicks under `source` (e.g. `"pill"`, `"drawings"`,
    /// `"floating_bar"`).
    ///
    /// Passing an empty iterator clears `source`.
    pub fn set_taking_clicks(
        &self,
        rects: impl IntoIterator<Item = ScreenRect>,
        source: impl Into<String>,
    ) {
        let key = source.into();
        let collected: Vec<ScreenRect> = rects.into_iter().collect();
        let mut state = self.lock_state();
        if collected.is_empty() {
            state.taking_clicks.remove(&key);
        } else {
            state.taking_clicks.insert(key, collected);
        }
    }

    /// Convenience wrapper around [`Self::set_taking_clicks`] using [`DEFAULT_SOURCE`] (`"pill"`).
    pub fn set_pill_taking_clicks(&self, rects: impl IntoIterator<Item = ScreenRect>) {
        self.set_taking_clicks(rects, DEFAULT_SOURCE);
    }

    /// Removes all clickable rectangles published under `source`.
    pub fn clear_taking_clicks(&self, source: &str) {
        self.lock_state().taking_clicks.remove(source);
    }

    /// Returns a copy of the clickable rectangles published under `source`.
    pub fn taking_clicks_for(&self, source: &str) -> Vec<ScreenRect> {
        self.lock_state()
            .taking_clicks
            .get(source)
            .cloned()
            .unwrap_or_default()
    }

    /// Signals that SkyStrike is about to click: for `duration`, the status
    /// pill yields clicks so it never blocks or intercepts SkyStrike's own
    /// pointer action. A confirmation capsule does not yield (see
    /// [`pill_click_rect`]).
    ///
    /// Passing `Duration::ZERO` cancels any active yield immediately.
    pub fn yield_pill(&self, duration: Duration) {
        self.yield_pill_at(Instant::now(), duration);
    }

    /// Signals a status-pill yield for [`DEFAULT_PILL_YIELD`] (`400 ms`).
    pub fn yield_pill_default(&self) {
        self.yield_pill(DEFAULT_PILL_YIELD);
    }

    /// Signals a status-pill yield for `seconds` (matching Swift's
    /// `yieldPill(for seconds: Double = 0.4)`).
    ///
    /// Non-finite or non-positive values cancel any active yield immediately.
    pub fn yield_pill_secs(&self, seconds: f64) {
        let duration = if seconds.is_finite() && seconds > 0.0 {
            Duration::from_secs_f64(seconds)
        } else {
            Duration::ZERO
        };
        self.yield_pill(duration);
    }

    /// Deterministic clock-injected variant of [`Self::yield_pill`] for unit tests.
    pub fn yield_pill_at(&self, now: Instant, duration: Duration) {
        let mut state = self.lock_state();
        if duration.is_zero() {
            state.yield_until = None;
        } else {
            state.yield_until = now.checked_add(duration);
        }
    }

    /// Returns `true` while the status pill is yielding clicks.
    pub fn pill_yields(&self) -> bool {
        self.pill_yields_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::pill_yields`] for unit tests.
    pub fn pill_yields_at(&self, now: Instant) -> bool {
        let state = self.lock_state();
        state.yield_until.is_some_and(|until| now < until)
    }

    /// Returns a consistent snapshot of click-through HWNDs, sorted
    /// `taking_clicks` rectangles, registered own HWNDs, drawing-layer state,
    /// pill yield status, and command-box keyboard focus.
    pub fn snapshot(&self) -> OwnWindowsSnapshot {
        self.snapshot_at(Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::snapshot`] for unit tests.
    pub fn snapshot_at(&self, now: Instant) -> OwnWindowsSnapshot {
        let state = self.lock_state();
        let taking_clicks = state
            .taking_clicks
            .values()
            .flat_map(|rects| rects.iter().copied())
            .collect();
        OwnWindowsSnapshot {
            click_through: state.click_through.clone(),
            taking_clicks,
            own_hwnds: state.own_hwnds.clone(),
            draw_windows: state.draw_windows.clone(),
            draw_visible: state.draw_visible,
            pill_yields: state.yield_until.is_some_and(|until| now < until),
            command_box_has_keyboard: state.command_box_has_keyboard,
        }
    }

    /// Records the drawing layer's window handles and whether screen capture
    /// frames may include them (`OwnWindows.setDrawWindows(_:visible:)`).
    ///
    /// Invalid handles (`<= 0`) are filtered out.
    pub fn set_draw_windows(&self, ids: impl IntoIterator<Item = WindowHandle>, visible: bool) {
        let valid_ids: Vec<WindowHandle> =
            ids.into_iter().filter(|&id| is_valid_hwnd(id)).collect();
        let mut state = self.lock_state();
        state.draw_windows = valid_ids;
        state.draw_visible = visible;
    }

    /// Reads the drawing layer's window handles and capture visibility flag
    /// (`OwnWindows.drawLayer()`).
    pub fn draw_layer(&self) -> DrawLayerState {
        let state = self.lock_state();
        DrawLayerState {
            ids: state.draw_windows.clone(),
            visible: state.draw_visible,
        }
    }

    /// Records whether SkyStrike's non-activating floating command box
    /// currently holds keyboard focus.
    pub fn set_command_box_has_keyboard(&self, held: bool) {
        self.lock_state().command_box_has_keyboard = held;
    }

    /// Returns `true` when SkyStrike's non-activating floating command box
    /// currently holds keyboard focus.
    pub fn command_box_has_keyboard(&self) -> bool {
        self.lock_state().command_box_has_keyboard
    }

    /// Removes any handles for which `is_alive(hwnd)` returns `false` from
    /// `click_through`, `own_hwnds`, `roles`, and `draw_windows`.
    ///
    /// Evaluates `is_alive` without holding the internal mutex so Win32
    /// `IsWindow` queries never block concurrent snapshot readers.
    ///
    /// Returns the number of distinct stale handles removed.
    pub fn prune_handles(&self, mut is_alive: impl FnMut(WindowHandle) -> bool) -> usize {
        let all_handles: HashSet<WindowHandle> = {
            let state = self.lock_state();
            let mut handles = HashSet::new();
            handles.extend(state.click_through.iter().copied());
            handles.extend(state.own_hwnds.iter().copied());
            handles.extend(state.roles.keys().copied());
            handles.extend(state.draw_windows.iter().copied());
            handles
        };

        let dead: HashSet<WindowHandle> = all_handles
            .into_iter()
            .filter(|&hwnd| !is_alive(hwnd))
            .collect();
        if dead.is_empty() {
            return 0;
        }

        let mut state = self.lock_state();
        state.click_through.retain(|hwnd| !dead.contains(hwnd));
        state.own_hwnds.retain(|hwnd| !dead.contains(hwnd));
        state.roles.retain(|hwnd, _| !dead.contains(hwnd));
        state.draw_windows.retain(|hwnd| !dead.contains(hwnd));
        dead.len()
    }

    /// Resets all registry state back to defaults (`draw_visible = true`).
    pub fn clear(&self) {
        *self.lock_state() = RegistryState::default();
    }
}

/// Process-global namespace matching Freefall's `public enum OwnWindows` API.
pub struct OwnWindows;

static GLOBAL_REGISTRY: OnceLock<OwnWindowsRegistry> = OnceLock::new();

impl OwnWindows {
    /// Returns the process-global [`OwnWindowsRegistry`] singleton.
    #[inline]
    pub fn global() -> &'static OwnWindowsRegistry {
        GLOBAL_REGISTRY.get_or_init(OwnWindowsRegistry::new)
    }

    /// Records whether `hwnd` ignores mouse events right now
    /// (`OwnWindows.set(_:ignoresMouseEvents:)`).
    #[inline]
    pub fn set(hwnd: WindowHandle, ignores_mouse_events: bool) {
        Self::global().set_ignores_mouse_events(hwnd, ignores_mouse_events);
    }

    /// Registers a SkyStrike-owned `hwnd` with its [`OwnWindowRole`] and
    /// click-through state.
    #[inline]
    pub fn register(hwnd: WindowHandle, role: OwnWindowRole, ignores_mouse_events: bool) {
        Self::global().register_window(hwnd, role, ignores_mouse_events);
    }

    /// Unregisters a destroyed or hidden SkyStrike `hwnd`.
    #[inline]
    pub fn unregister(hwnd: WindowHandle) {
        Self::global().unregister_window(hwnd);
    }

    /// Publishes clickable overlay sub-rectangles under `source`
    /// (`OwnWindows.setTakingClicks(_:source:)`).
    #[inline]
    pub fn set_taking_clicks(
        rects: impl IntoIterator<Item = ScreenRect>,
        source: impl Into<String>,
    ) {
        Self::global().set_taking_clicks(rects, source);
    }

    /// Publishes clickable rectangles under [`DEFAULT_SOURCE`] (`"pill"`).
    #[inline]
    pub fn set_pill_taking_clicks(rects: impl IntoIterator<Item = ScreenRect>) {
        Self::global().set_pill_taking_clicks(rects);
    }

    /// Clears all clickable rectangles under `source`.
    #[inline]
    pub fn clear_taking_clicks(source: &str) {
        Self::global().clear_taking_clicks(source);
    }

    /// Yields the status pill for `duration`.
    #[inline]
    pub fn yield_pill(duration: Duration) {
        Self::global().yield_pill(duration);
    }

    /// Yields the status pill for [`DEFAULT_PILL_YIELD`] (`400 ms`).
    #[inline]
    pub fn yield_pill_default() {
        Self::global().yield_pill_default();
    }

    /// Yields the status pill for `seconds`.
    #[inline]
    pub fn yield_pill_secs(seconds: f64) {
        Self::global().yield_pill_secs(seconds);
    }

    /// Returns `true` while the status pill is yielding clicks
    /// (`OwnWindows.pillYields`).
    #[inline]
    pub fn pill_yields() -> bool {
        Self::global().pill_yields()
    }

    /// Reads an atomic snapshot of the global registry (`OwnWindows.snapshot()`).
    #[inline]
    pub fn snapshot() -> OwnWindowsSnapshot {
        Self::global().snapshot()
    }

    /// Updates the drawing layer's HWNDs and capture visibility
    /// (`OwnWindows.setDrawWindows(_:visible:)`).
    #[inline]
    pub fn set_draw_windows(ids: impl IntoIterator<Item = WindowHandle>, visible: bool) {
        Self::global().set_draw_windows(ids, visible);
    }

    /// Reads the drawing layer's HWNDs and capture visibility
    /// (`OwnWindows.drawLayer()`).
    #[inline]
    pub fn draw_layer() -> DrawLayerState {
        Self::global().draw_layer()
    }

    /// Updates whether the non-activating floating command box holds keyboard focus.
    #[inline]
    pub fn set_command_box_has_keyboard(held: bool) {
        Self::global().set_command_box_has_keyboard(held);
    }

    /// Returns whether the non-activating floating command box holds keyboard focus.
    #[inline]
    pub fn command_box_has_keyboard() -> bool {
        Self::global().command_box_has_keyboard()
    }
}

/// Computes which part of the overlay currently takes clicks, matching
/// Freefall's `Overlay.clickRect(...)`.
///
/// - When `yields && !confirm_pending`, returns `None` so an imminent agent
///   click passes cleanly through the status pill.
/// - A pending confirmation (`confirm_pending == true`) **never** yields.
/// - With the companion visible (`companion_on == true`), the whole `pill`
///   takes clicks.
/// - With the companion off, only `stop` takes clicks unless a confirmation is
///   pending, in which case the whole `capsule` (Approve + Cancel) takes clicks.
/// - The selected rectangle is expanded outward by [`PILL_HIT_SLOP_PX`] (`2 px`)
///   on every edge (`inset_by(-2.0, -2.0)`).
pub fn pill_click_rect(
    companion_on: bool,
    confirm_pending: bool,
    yields: bool,
    pill: Option<ScreenRect>,
    capsule: Option<ScreenRect>,
    stop: Option<ScreenRect>,
) -> Option<ScreenRect> {
    if yields && !confirm_pending {
        return None;
    }
    let chosen = if companion_on {
        pill
    } else if confirm_pending {
        capsule
    } else {
        stop
    };
    chosen
        .filter(|r| !r.is_empty())
        .map(|r| r.inset_by(-PILL_HIT_SLOP_PX, -PILL_HIT_SLOP_PX))
}

/// Returns the PID owning the frontmost clickable window at `(x, y)` from a
/// front-to-back z-order slice `windows`.
///
/// Mirrors Freefall's `Executor.topOwner`:
/// 1. Interactive `taking_clicks` sub-regions always sit on top and attribute
///    the point to `own_pid`.
/// 2. Invisible, zero-alpha, empty-bounds, and click-through windows are
///    skipped (for SkyStrike windows, either OS `click_through` or membership
///    in `snapshot.click_through` makes the window click-through).
/// 3. The first remaining window whose bounds contain `(x, y)` wins.
pub fn top_owner_at(
    windows: &[ZOrderWindow],
    x: f64,
    y: f64,
    own_pid: u32,
    snapshot: &OwnWindowsSnapshot,
) -> Option<u32> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if snapshot.taking_clicks_at(x, y) {
        return Some(own_pid);
    }
    for w in windows {
        if !w.is_on_screen() {
            continue;
        }
        let is_own = w.pid == own_pid || snapshot.is_own_hwnd(w.hwnd);
        if w.click_through || (is_own && snapshot.is_click_through(w.hwnd)) {
            continue;
        }
        if w.bounds.contains_point(x, y) {
            return Some(if is_own { own_pid } else { w.pid });
        }
    }
    None
}

/// Verifies that a Drive-mode pointer action at `(x, y)` will not land on any
/// SkyStrike window, floating bar, status pill, confirmation capsule, or
/// interactive drawing card.
pub fn check_pointer_target(
    windows: &[ZOrderWindow],
    x: f64,
    y: f64,
    own_pid: u32,
    snapshot: &OwnWindowsSnapshot,
) -> Result<(), ClickBlockReason> {
    if !x.is_finite() || !y.is_finite() {
        return Ok(());
    }
    if snapshot.taking_clicks_at(x, y) {
        return Err(ClickBlockReason::TakingClicksRegion);
    }
    for w in windows {
        if !w.is_on_screen() {
            continue;
        }
        let is_own = w.pid == own_pid || snapshot.is_own_hwnd(w.hwnd);
        if w.click_through || (is_own && snapshot.is_click_through(w.hwnd)) {
            continue;
        }
        if w.bounds.contains_point(x, y) {
            return if is_own {
                Err(ClickBlockReason::OwnWindowOnTop {
                    hwnd: w.hwnd,
                    pid: w.pid,
                })
            } else {
                Ok(())
            };
        }
    }
    Ok(())
}

/// Verifies that a Drive-mode keyboard action will not be delivered to
/// SkyStrike's own foreground window or non-activating floating command box.
///
/// Background actions directed to a specific target PID (`keys_to_pid == true`)
/// bypass the foreground check (matching `Executor.ownWindowRefusal`).
pub fn check_keyboard_target(
    foreground_pid: Option<u32>,
    foreground_hwnd: Option<WindowHandle>,
    own_pid: u32,
    keys_to_pid: bool,
    snapshot: &OwnWindowsSnapshot,
) -> Result<(), ClickBlockReason> {
    if keys_to_pid {
        return Ok(());
    }
    let own_fg_pid = foreground_pid == Some(own_pid);
    let own_fg_hwnd = foreground_hwnd.is_some_and(|h| snapshot.is_own_hwnd(h));
    if own_fg_pid || own_fg_hwnd {
        return Err(ClickBlockReason::OwnAppInFront { pid: own_pid });
    }
    if snapshot.command_box_has_keyboard {
        return Err(ClickBlockReason::CommandBoxHasKeyboard);
    }
    Ok(())
}

/// Live Win32 read-only inspection helpers wired into [`OwnWindowsRegistry`].
///
/// These helpers never send synchronous messages (`SendMessage`) to UI windows,
/// preserving the deadlock-free contract between the Drive input thread and the
/// UI thread.
#[cfg(windows)]
pub mod win32 {
    use std::ffi::c_void;

    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Dwm::{
        DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DwmGetWindowAttribute,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GWL_EXSTYLE, GetForegroundWindow, GetWindowLongPtrW, GetWindowRect,
        GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, WS_EX_LAYERED,
        WS_EX_TRANSPARENT,
    };
    use windows::core::BOOL;

    use super::{
        ClickBlockReason, OwnWindowsRegistry, ScreenRect, WindowHandle, ZOrderWindow,
        check_keyboard_target, check_pointer_target, is_valid_hwnd,
    };

    #[inline]
    fn to_hwnd(raw: WindowHandle) -> HWND {
        HWND(raw as *mut c_void)
    }

    #[inline]
    fn pid_of(h: HWND) -> u32 {
        let mut pid = 0u32;
        // SAFETY: `pid` is a valid stack out-pointer for the duration of the call.
        let _ = unsafe { GetWindowThreadProcessId(h, Some(&mut pid)) };
        pid
    }

    /// Returns `true` when `hwnd` is a valid, currently alive Win32 window.
    pub fn is_window_alive(hwnd: WindowHandle) -> bool {
        if !is_valid_hwnd(hwnd) {
            return false;
        }
        // SAFETY: `IsWindow` safely validates any arbitrary handle value.
        unsafe { IsWindow(Some(to_hwnd(hwnd))).as_bool() }
    }

    /// Returns `true` when `hwnd` carries both `WS_EX_LAYERED` and
    /// `WS_EX_TRANSPARENT` extended styles (Win32 click-through overlay).
    pub fn is_hwnd_click_through(hwnd: WindowHandle) -> bool {
        if !is_valid_hwnd(hwnd) {
            return false;
        }
        let h = to_hwnd(hwnd);
        // SAFETY: read-only window style query; returns 0 if handle is stale.
        let ex = unsafe { GetWindowLongPtrW(h, GWL_EXSTYLE) } as u32;
        (ex & WS_EX_LAYERED.0) != 0 && (ex & WS_EX_TRANSPARENT.0) != 0
    }

    /// Returns `(hwnd, pid)` of the current foreground window, or `None` when
    /// no foreground window exists (e.g. during focus transitions or on a
    /// secure desktop).
    pub fn foreground_window() -> Option<(WindowHandle, u32)> {
        // SAFETY: `GetForegroundWindow` has no preconditions.
        let fg = unsafe { GetForegroundWindow() };
        let raw = fg.0 as WindowHandle;
        if !is_valid_hwnd(raw) {
            return None;
        }
        Some((raw, pid_of(fg)))
    }

    unsafe extern "system" fn collect_hwnd(h: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to a `&mut Vec<HWND>` alive for `EnumWindows`.
        let out = unsafe { &mut *(lparam.0 as *mut Vec<HWND>) };
        out.push(h);
        BOOL(1)
    }

    fn inspect_z_order_window(h: HWND) -> ZOrderWindow {
        // SAFETY: read-only Win32/DWM queries; stale handles fail harmlessly.
        unsafe {
            let visible = IsWindowVisible(h).as_bool() && !IsIconic(h).as_bool();
            let mut cloaked = 0u32;
            let is_cloaked = DwmGetWindowAttribute(
                h,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
            .is_ok()
                && cloaked != 0;

            let mut r = RECT::default();
            if DwmGetWindowAttribute(
                h,
                DWMWA_EXTENDED_FRAME_BOUNDS,
                (&mut r as *mut RECT).cast(),
                std::mem::size_of::<RECT>() as u32,
            )
            .is_err()
            {
                let _ = GetWindowRect(h, &mut r);
            }

            let ex = GetWindowLongPtrW(h, GWL_EXSTYLE) as u32;
            let click_through = (ex & WS_EX_LAYERED.0) != 0 && (ex & WS_EX_TRANSPARENT.0) != 0;

            ZOrderWindow {
                hwnd: h.0 as WindowHandle,
                pid: pid_of(h),
                bounds: ScreenRect::from_i32_bounds([r.left, r.top, r.right, r.bottom]),
                visible: visible && !is_cloaked,
                click_through,
                alpha: 255,
            }
        }
    }

    /// Enumerates all top-level Win32 windows in front-to-back z-order.
    pub fn enumerate_z_order() -> Vec<ZOrderWindow> {
        let mut hwnds: Vec<HWND> = Vec::new();
        // SAFETY: callback appends to `hwnds`, which lives for the entire call.
        if unsafe {
            EnumWindows(
                Some(collect_hwnd),
                LPARAM(&mut hwnds as *mut Vec<HWND> as isize),
            )
        }
        .is_err()
        {
            return Vec::new();
        }
        hwnds.into_iter().map(inspect_z_order_window).collect()
    }

    /// Prunes destroyed Win32 HWNDs from `registry` using `IsWindow`.
    pub fn prune_dead_windows(registry: &OwnWindowsRegistry) -> usize {
        registry.prune_handles(is_window_alive)
    }

    /// Live Drive-mode check: verifies that a pointer action at physical screen
    /// pixel `(x, y)` will not hit any SkyStrike window or `taking_clicks`
    /// overlay region.
    pub fn check_live_pointer_target(
        x: f64,
        y: f64,
        registry: &OwnWindowsRegistry,
    ) -> Result<(), ClickBlockReason> {
        let snap = registry.snapshot();
        if snap.taking_clicks_at(x, y) {
            return Err(ClickBlockReason::TakingClicksRegion);
        }
        let windows = enumerate_z_order();
        check_pointer_target(&windows, x, y, std::process::id(), &snap)
    }

    /// Live Drive-mode check: verifies that a keyboard action will not go to
    /// SkyStrike's own foreground window or non-activating command box.
    pub fn check_live_keyboard_target(
        keys_to_pid: bool,
        registry: &OwnWindowsRegistry,
    ) -> Result<(), ClickBlockReason> {
        let snap = registry.snapshot();
        let (fg_hwnd, fg_pid) = match foreground_window() {
            Some((h, p)) => (Some(h), Some(p)),
            None => (None, None),
        };
        check_keyboard_target(fg_pid, fg_hwnd, std::process::id(), keys_to_pid, &snap)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn ignores_invalid_and_pseudo_hwnds() {
        let reg = OwnWindowsRegistry::new();
        for bad in [0, -1, -2, -3, isize::MIN] {
            assert!(!is_valid_hwnd(bad));
            reg.set_ignores_mouse_events(bad, true);
            reg.register_window(bad, OwnWindowRole::FloatingBar, true);
        }
        let snap = reg.snapshot();
        assert!(snap.click_through.is_empty());
        assert!(snap.own_hwnds.is_empty());
    }

    #[test]
    fn set_ignores_mouse_events_inserts_and_removes() {
        let reg = OwnWindowsRegistry::new();
        reg.set_ignores_mouse_events(101, true);
        reg.set_ignores_mouse_events(202, true);
        assert!(reg.snapshot().is_click_through(101));
        assert!(reg.snapshot().is_click_through(202));

        reg.set_ignores_mouse_events(101, false);
        let snap = reg.snapshot();
        assert!(!snap.is_click_through(101));
        assert!(snap.is_click_through(202));
    }

    #[test]
    fn register_and_unregister_clears_all_handle_sets() {
        let reg = OwnWindowsRegistry::new();
        reg.register_window(10, OwnWindowRole::FloatingBar, false);
        reg.register_window(20, OwnWindowRole::Overlay, true);
        reg.register_window(30, OwnWindowRole::DrawLayer, true);
        reg.set_draw_windows([30, 40], true);

        assert_eq!(reg.window_role(10), Some(OwnWindowRole::FloatingBar));
        assert_eq!(reg.window_role(20), Some(OwnWindowRole::Overlay));
        assert!(reg.is_own_hwnd(10));
        assert!(!reg.snapshot().is_click_through(10));
        assert!(reg.snapshot().is_click_through(20));

        // Unregistering cleans up own_hwnds, roles, click_through, and draw_windows.
        reg.unregister_window(30);
        let snap = reg.snapshot();
        assert!(!snap.is_own_hwnd(30));
        assert!(!snap.is_click_through(30));
        assert_eq!(reg.window_role(30), None);
        assert_eq!(snap.draw_windows, vec![40]);
    }

    #[test]
    fn taking_clicks_flattens_in_deterministic_sorted_source_order() {
        let reg = OwnWindowsRegistry::new();
        let pill = ScreenRect::new(100.0, 20.0, 200.0, 34.0);
        let draw_a = ScreenRect::new(10.0, 10.0, 40.0, 40.0);
        let draw_b = ScreenRect::new(50.0, 50.0, 20.0, 20.0);
        let bar = ScreenRect::new(300.0, 800.0, 400.0, 56.0);

        // Insert out of alphabetical order.
        reg.set_pill_taking_clicks([pill]);
        reg.set_taking_clicks([bar], FLOATING_BAR_SOURCE);
        reg.set_taking_clicks([draw_a, draw_b], DRAWINGS_SOURCE);

        // Expected alphabetical key order: "drawings", "floating_bar", "pill".
        assert_eq!(
            reg.snapshot().taking_clicks,
            vec![draw_a, draw_b, bar, pill]
        );

        // Clearing one source leaves the others intact.
        reg.set_taking_clicks([], DRAWINGS_SOURCE);
        assert_eq!(reg.snapshot().taking_clicks, vec![bar, pill]);
        assert!(reg.taking_clicks_for(DRAWINGS_SOURCE).is_empty());

        reg.clear_taking_clicks(DEFAULT_SOURCE);
        assert_eq!(reg.snapshot().taking_clicks, vec![bar]);
    }

    #[test]
    fn pill_yield_uses_monotonic_deadline_and_can_cancel() {
        let reg = OwnWindowsRegistry::new();
        let t0 = Instant::now();
        assert!(!reg.pill_yields_at(t0));

        reg.yield_pill_at(t0, Duration::from_millis(400));
        assert!(reg.pill_yields_at(t0));
        assert!(reg.pill_yields_at(t0 + Duration::from_millis(399)));
        assert!(!reg.pill_yields_at(t0 + Duration::from_millis(400)));
        assert!(!reg.pill_yields_at(t0 + Duration::from_secs(1)));

        // Snapshot reflects yield state at the supplied timestamp.
        assert!(reg.snapshot_at(t0 + Duration::from_millis(100)).pill_yields);
        assert!(!reg.snapshot_at(t0 + Duration::from_millis(400)).pill_yields);

        // Zero duration cancels active yield immediately.
        reg.yield_pill_at(t0, Duration::ZERO);
        assert!(!reg.pill_yields_at(t0));

        // Non-finite or negative seconds also cancel cleanly without panicking.
        reg.yield_pill_secs(0.5);
        assert!(reg.pill_yields());
        reg.yield_pill_secs(f64::NAN);
        assert!(!reg.pill_yields());
        reg.yield_pill_secs(-1.0);
        assert!(!reg.pill_yields());
    }

    #[test]
    fn draw_layer_defaults_visible_and_filters_invalid_ids() {
        let reg = OwnWindowsRegistry::new();
        assert_eq!(
            reg.draw_layer(),
            DrawLayerState {
                ids: vec![],
                visible: true,
            }
        );

        reg.set_draw_windows([0, -5, 11, 22], false);
        let layer = reg.draw_layer();
        assert_eq!(layer.ids, vec![11, 22]);
        assert_eq!(layer.ids_u32(), vec![11, 22]);
        assert!(!layer.visible);
    }

    #[test]
    fn own_window_filter_truth_table() {
        let draws = [101, 102];

        let f_default = OwnWindowFilter::choose(false, true, &draws);
        assert_eq!(
            f_default,
            OwnWindowFilter::ExcludeApp {
                except: vec![101, 102]
            }
        );
        assert!(f_default.should_exclude_own_hwnd(999)); // floating bar excluded
        assert!(!f_default.should_exclude_own_hwnd(101)); // draw layer visible

        let f_hide_all = OwnWindowFilter::choose(false, false, &draws);
        assert_eq!(f_hide_all, OwnWindowFilter::ExcludeApp { except: vec![] });
        assert!(f_hide_all.should_exclude_own_hwnd(101));
        assert!(f_hide_all.should_exclude_own_hwnd(999));

        let f_show_all = OwnWindowFilter::choose(true, true, &draws);
        assert_eq!(f_show_all, OwnWindowFilter::ExcludeWindows(vec![]));
        assert!(!f_show_all.should_exclude_own_hwnd(101));
        assert!(!f_show_all.should_exclude_own_hwnd(999));

        let f_show_own_hide_draws = OwnWindowFilter::choose(true, false, &draws);
        assert_eq!(
            f_show_own_hide_draws,
            OwnWindowFilter::ExcludeWindows(vec![101, 102])
        );
        assert!(f_show_own_hide_draws.should_exclude_own_hwnd(101));
        assert!(!f_show_own_hide_draws.should_exclude_own_hwnd(999));
    }

    #[test]
    fn screen_rect_half_open_containment_and_insets() {
        let r = ScreenRect::from_i32_bounds([100, 200, 300, 250]);
        assert_eq!(r, ScreenRect::new(100.0, 200.0, 200.0, 50.0));
        assert!(r.contains_point(100.0, 200.0)); // top-left inclusive
        assert!(r.contains_point(299.9, 249.9));
        assert!(!r.contains_point(300.0, 200.0)); // right exclusive
        assert!(!r.contains_point(100.0, 250.0)); // bottom exclusive
        assert!(!r.contains_point(f64::NAN, 220.0));

        let expanded = r.inset_by(-2.0, -2.0);
        assert_eq!(expanded, ScreenRect::new(98.0, 198.0, 204.0, 54.0));

        let empty = ScreenRect::new(0.0, 0.0, 0.0, 10.0);
        assert!(empty.is_empty());
        assert!(!empty.contains_point(0.0, 5.0));
    }

    #[test]
    fn pill_click_rect_yields_status_pill_but_never_confirmation() {
        let pill = Some(ScreenRect::new(100.0, 100.0, 200.0, 30.0));
        let capsule = Some(ScreenRect::new(400.0, 400.0, 180.0, 40.0));
        let stop = Some(ScreenRect::new(540.0, 404.0, 32.0, 32.0));

        // Companion on, not yielding -> whole pill with 2px slop.
        assert_eq!(
            pill_click_rect(true, false, false, pill, capsule, stop),
            Some(ScreenRect::new(98.0, 98.0, 204.0, 34.0))
        );
        // Companion on, yielding, no confirmation -> None.
        assert_eq!(
            pill_click_rect(true, false, true, pill, capsule, stop),
            None
        );
        // Companion off, no confirmation -> stop button only.
        assert_eq!(
            pill_click_rect(false, false, false, pill, capsule, stop),
            Some(ScreenRect::new(538.0, 402.0, 36.0, 36.0))
        );
        // Confirmation pending -> NEVER yields, takes whole capsule when companion off.
        assert_eq!(
            pill_click_rect(false, true, true, pill, capsule, stop),
            Some(ScreenRect::new(398.0, 398.0, 184.0, 44.0))
        );
        // Confirmation pending with companion on -> NEVER yields, takes whole pill.
        assert_eq!(
            pill_click_rect(true, true, true, pill, capsule, stop),
            Some(ScreenRect::new(98.0, 98.0, 204.0, 34.0))
        );
    }

    #[test]
    fn click_guard_blocks_floating_bar_and_pill_but_passes_through_overlay() {
        let own_pid = 900;
        let target_pid = 501;

        let reg = OwnWindowsRegistry::new();
        reg.register_window(1, OwnWindowRole::Overlay, true); // full-screen click-through overlay
        reg.register_window(2, OwnWindowRole::FloatingBar, false); // non-click-through floating bar
        reg.set_pill_taking_clicks([ScreenRect::new(90.0, 90.0, 20.0, 20.0)]);

        let snap = reg.snapshot();
        let z_stack = vec![
            ZOrderWindow::new(1, own_pid, ScreenRect::new(0.0, 0.0, 1000.0, 1000.0)),
            ZOrderWindow::new(2, own_pid, ScreenRect::new(250.0, 200.0, 300.0, 120.0)),
            ZOrderWindow::new(3, target_pid, ScreenRect::new(0.0, 0.0, 1000.0, 800.0)),
        ];

        // Over the floating bar -> blocked.
        assert_eq!(
            snap.top_owner_at(&z_stack, 300.0, 277.0, own_pid),
            Some(own_pid)
        );
        assert_eq!(
            snap.check_pointer_target(&z_stack, 300.0, 277.0, own_pid),
            Err(ClickBlockReason::OwnWindowOnTop {
                hwnd: 2,
                pid: own_pid
            })
        );

        // Over the status pill (taking_clicks region on top of overlay) -> blocked.
        assert_eq!(
            snap.top_owner_at(&z_stack, 100.0, 100.0, own_pid),
            Some(own_pid)
        );
        assert_eq!(
            snap.check_pointer_target(&z_stack, 100.0, 100.0, own_pid),
            Err(ClickBlockReason::TakingClicksRegion)
        );

        // Beside both the pill and the floating bar -> overlay lets click through to target app.
        assert_eq!(
            snap.top_owner_at(&z_stack, 50.0, 50.0, own_pid),
            Some(target_pid)
        );
        assert_eq!(
            snap.check_pointer_target(&z_stack, 50.0, 50.0, own_pid),
            Ok(())
        );

        // Open desktop below all windows -> allowed.
        assert_eq!(snap.top_owner_at(&z_stack, 50.0, 900.0, own_pid), None);
        assert_eq!(
            snap.check_pointer_target(&z_stack, 50.0, 900.0, own_pid),
            Ok(())
        );
    }

    #[test]
    fn click_guard_ignores_faded_alpha_zero_own_window() {
        let own_pid = 900;
        let target_pid = 501;
        let snap = OwnWindowsSnapshot::default();

        let mut faded = ZOrderWindow::new(2, own_pid, ScreenRect::new(0.0, 0.0, 500.0, 500.0));
        faded.alpha = 0;
        let target = ZOrderWindow::new(3, target_pid, ScreenRect::new(0.0, 0.0, 500.0, 500.0));

        assert_eq!(
            snap.top_owner_at(&[faded.clone(), target.clone()], 10.0, 10.0, own_pid),
            Some(target_pid)
        );
        assert_eq!(
            snap.check_pointer_target(&[faded, target], 10.0, 10.0, own_pid),
            Ok(())
        );
    }

    #[test]
    fn click_guard_blocks_registered_own_hwnd_even_under_different_pid() {
        let own_pid = 900;
        let helper_pid = 901;
        let reg = OwnWindowsRegistry::new();
        reg.register_window(77, OwnWindowRole::FloatingBar, false);
        let snap = reg.snapshot();

        let z_stack = vec![
            ZOrderWindow::new(77, helper_pid, ScreenRect::new(10.0, 10.0, 100.0, 40.0)),
            ZOrderWindow::new(88, 501, ScreenRect::new(0.0, 0.0, 800.0, 600.0)),
        ];

        assert_eq!(
            snap.top_owner_at(&z_stack, 20.0, 20.0, own_pid),
            Some(own_pid)
        );
        assert_eq!(
            snap.check_pointer_target(&z_stack, 20.0, 20.0, own_pid),
            Err(ClickBlockReason::OwnWindowOnTop {
                hwnd: 77,
                pid: helper_pid
            })
        );
    }

    #[test]
    fn keyboard_guard_blocks_foreground_own_app_and_command_box() {
        let own_pid = 900;
        let reg = OwnWindowsRegistry::new();
        reg.register_window(42, OwnWindowRole::CommandBox, false);

        // SkyStrike in front -> refused unless keys go directly to a target PID.
        let snap = reg.snapshot();
        assert_eq!(
            snap.check_keyboard_target(Some(own_pid), Some(42), own_pid, false),
            Err(ClickBlockReason::OwnAppInFront { pid: own_pid })
        );
        assert_eq!(
            snap.check_keyboard_target(Some(own_pid), Some(42), own_pid, true),
            Ok(())
        );

        // Another app in front, but non-activating command box holds keyboard -> refused.
        reg.set_command_box_has_keyboard(true);
        let snap = reg.snapshot();
        assert_eq!(
            snap.check_keyboard_target(Some(501), Some(99), own_pid, false),
            Err(ClickBlockReason::CommandBoxHasKeyboard)
        );
        assert_eq!(
            snap.check_keyboard_target(Some(501), Some(99), own_pid, true),
            Ok(())
        );

        // Command box releases keyboard -> allowed.
        reg.set_command_box_has_keyboard(false);
        let snap = reg.snapshot();
        assert_eq!(
            snap.check_keyboard_target(Some(501), Some(99), own_pid, false),
            Ok(())
        );
    }

    #[test]
    fn prune_handles_removes_dead_windows_from_all_sets() {
        let reg = OwnWindowsRegistry::new();
        reg.register_window(10, OwnWindowRole::Overlay, true);
        reg.register_window(20, OwnWindowRole::FloatingBar, false);
        reg.set_draw_windows([10, 30], true);

        // Only HWND 20 remains alive.
        let removed = reg.prune_handles(|hwnd| hwnd == 20);
        assert_eq!(removed, 2);

        let snap = reg.snapshot();
        assert!(!snap.is_own_hwnd(10));
        assert!(!snap.is_click_through(10));
        assert!(snap.is_own_hwnd(20));
        assert!(snap.draw_windows.is_empty());
    }

    #[test]
    fn concurrent_writers_and_snapshot_readers_never_deadlock() {
        let reg = Arc::new(OwnWindowsRegistry::new());
        let mut handles = Vec::new();

        for i in 1..=8_isize {
            let r = Arc::clone(&reg);
            handles.push(thread::spawn(move || {
                for step in 0..200 {
                    let hwnd = i * 1000 + (step % 5) as isize + 1;
                    r.register_window(hwnd, OwnWindowRole::Overlay, step % 2 == 0);
                    r.set_taking_clicks(
                        [ScreenRect::new(step as f64, 0.0, 20.0, 20.0)],
                        format!("src_{i}"),
                    );
                    if step % 10 == 0 {
                        r.yield_pill(Duration::from_millis(5));
                    }
                    let snap = r.snapshot();
                    let _ = snap.taking_clicks_at(step as f64 + 1.0, 1.0);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked");
        }
        assert!(!reg.snapshot().taking_clicks.is_empty());
    }

    #[test]
    fn screen_rect_geometry_helpers_and_block_reason_display() {
        let a = ScreenRect::from_xywh([10.0, 20.0, 30.0, 40.0]);
        assert_eq!(a.to_xywh(), [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(a.to_ltrb(), [10.0, 20.0, 40.0, 60.0]);
        assert!(a.intersects(ScreenRect::new(35.0, 55.0, 10.0, 10.0)));
        assert!(!a.intersects(ScreenRect::new(40.0, 20.0, 10.0, 10.0)));

        let inverted = ScreenRect::from_ltrb(50.0, 60.0, 10.0, 20.0);
        assert!(inverted.is_empty());

        assert_eq!(
            ClickBlockReason::TakingClicksRegion.to_string(),
            OWN_WINDOW_POINT_REFUSAL
        );
        assert_eq!(
            ClickBlockReason::OwnWindowOnTop { hwnd: 7, pid: 10 }.to_string(),
            OWN_WINDOW_POINT_REFUSAL
        );
        assert_eq!(
            ClickBlockReason::OwnAppInFront { pid: 10 }.to_string(),
            OWN_WINDOW_KEYS_REFUSAL
        );
        assert_eq!(
            ClickBlockReason::CommandBoxHasKeyboard.to_string(),
            OWN_BOX_KEYS_REFUSAL
        );
    }

    #[test]
    fn clear_resets_registry_and_snapshot_capture_filter_matches() {
        let reg = OwnWindowsRegistry::new();
        reg.register_window(11, OwnWindowRole::FloatingBar, false);
        reg.set_ignores_mouse_events(12, true);
        reg.set_pill_taking_clicks([ScreenRect::new(1.0, 2.0, 3.0, 4.0)]);
        reg.set_draw_windows([55], false);
        reg.set_command_box_has_keyboard(true);
        reg.yield_pill(Duration::from_secs(10));

        assert_eq!(
            reg.snapshot().capture_filter(true),
            OwnWindowFilter::ExcludeWindows(vec![55])
        );

        reg.clear();
        let snap = reg.snapshot();
        assert!(snap.click_through.is_empty());
        assert!(snap.taking_clicks.is_empty());
        assert!(snap.own_hwnds.is_empty());
        assert!(snap.draw_windows.is_empty());
        assert!(snap.draw_visible);
        assert!(!snap.pill_yields);
        assert!(!snap.command_box_has_keyboard);
    }

    #[cfg(windows)]
    #[test]
    fn win32_null_and_negative_handles_report_not_alive_and_not_click_through() {
        for bad in [0, -1, -2, -3] {
            assert!(!win32::is_window_alive(bad));
            assert!(!win32::is_hwnd_click_through(bad));
        }
    }
}
