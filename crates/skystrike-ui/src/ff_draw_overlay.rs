//! Pure-Rust clean-room port of Freefall's `UI/DrawOverlay.swift` and `UI/Overlay.swift`.
//!
//! Provides the complete drawing-layer and companion-overlay state machines, hit-testing,
//! click-through routing, window/element tracking, secure-field coverage checks, multi-display
//! frame ownership, adaptive 60 Hz / 12 Hz / 4 Hz stepping, and `egui` ink/trail/ripple
//! rendering without any `unsafe` code:
//! - [`DrawingStore`] & [`DrawEvent`]: main-thread drawing board wrapper with pause refusal,
//!   0.5 s debounced move-settlement notifications, and expiration pruning.
//! - [`DrawOverlayMetrics`], [`DrawHit`], [`DrawHitTest`]: topmost-first outline/badge/card
//!   hit-testing keeping shape interiors click-through for underlying apps.
//! - [`DrawOverlayController`] & [`DrawPanelState`]: per-display click-through drawing panels,
//!   left-click dismissal, right/ctrl-click context menus, 8 Hz window/element following,
//!   and `OwnWindows` draw-layer / `taking_clicks` publishing.
//! - [`SecureFields`]: bounded password-field frame collection (bounds only, never values)
//!   and ink-coverage rejection.
//! - [`OverlayPanelState`], [`OverlayInk`], [`OverlayBuddyState`], [`PillSlot`],
//!   [`OverlayScreenLayout`], [`ScreenFramePreferences`], and [`OverlayController`]:
//!   per-display screen-saver-level companion overlay, injected-input dropping, adaptive
//!   frame-rate scheduling, fixed capsule placement, `OwnWindows` click-rect routing, and
//!   `IndicatorWatch` liveness publishing.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Shape, Stroke, StrokeKind, Vec2};
use serde::{Deserialize, Serialize};
use skystrike_core::ff_draw_geom::{
    DisplayGeometry, DrawBoard, DrawColor, DrawError, DrawGeometry, DrawItem, DrawPlacement,
    DrawShape, OverlayGeometry, Point2D, Rect2D, Size2D, Smooth, draw_limits,
};
use skystrike_core::ff_draw_model::DrawEventKind;
use skystrike_core::ff_pill_place::{
    BUDDY_TIP_TO_CENTER, DEFAULT_PILL_SIZE, PillPlacement, Point as PillPoint, Rect as PillRect,
    Screen as PillScreen, Size as PillSize, TIP_NEAR_PADDING,
};
use skystrike_win::ff_event_poster::{InjectedInput, TaggedInputEvent, WinInputMessage};
use skystrike_win::ff_own_windows::{
    DRAWINGS_SOURCE, OwnWindowRole, OwnWindows, OwnWindowsRegistry, ScreenRect, WindowHandle,
};

use crate::ff_activity::{
    ActivityBuddyState, ActivityIndicator, IndicatorKind, IndicatorSeen, IndicatorWatch,
};

// ---------------------------------------------------------------------------
// Shared Constants (mirrors DrawOverlay.swift & Overlay.swift)
// ---------------------------------------------------------------------------

/// Delay (seconds) a moving drawing must stay still before emitting one
/// debounced `DrawEventKind::Moved` event (`DrawingStore.settle`).
pub const MOVE_SETTLE_SECS: f64 = 0.5;

/// Cadence (seconds) for polling tracked windows and accessibility elements
/// (~8 Hz, mirroring `t - lastTrack > 0.125`).
pub const TRACK_INTERVAL_SECS: f64 = 0.125;

/// Minimum window origin delta (points) treated as a move (`abs(dx) > 0.5`).
pub const WINDOW_MOVE_THRESHOLD_PT: f64 = 0.5;

/// Minimum element frame delta (points) treated as a move (`> 1.0`).
pub const ELEMENT_FRAME_THRESHOLD_PT: f64 = 1.0;

/// Extra outward padding (points) around the close button for hit-testing.
pub const CLOSE_HIT_PAD_PT: f64 = 3.0;

/// Minimum stroke hit-test band width (points), matching `max(12, lineWidth + 8)`.
pub const MIN_STROKE_HIT_BAND_PT: f64 = 12.0;

/// Minimum item opacity required for a drawing to receive hover/clicks (`> 0.3`).
pub const HIT_OPACITY_THRESHOLD: f64 = 0.3;

/// Margin (points) added around a non-card shape's bounds when checking if it
/// touches a display (`insetBy(dx: -40, dy: -40)`).
pub const DISPLAY_TOUCH_PAD_PT: f64 = 40.0;

/// Default maximum accessibility nodes scanned when finding password fields
/// (`SecureFields.rects(pid:maxNodes: 3000)`).
pub const SECURE_FIELDS_MAX_NODES: usize = 3000;

/// Active 60 Hz overlay step interval (`1.0 / 60.0` s).
pub const ACTIVE_INTERVAL_SECS: f64 = 1.0 / 60.0;

/// Idle 12 Hz overlay step interval when the companion is visible (`1.0 / 12.0` s).
pub const IDLE_VISIBLE_INTERVAL_SECS: f64 = 1.0 / 12.0;

/// Idle 4 Hz overlay step interval when the companion is hidden (`0.25` s).
pub const IDLE_HIDDEN_INTERVAL_SECS: f64 = 0.25;

/// Duration (seconds) the 60 Hz timer stays awake after pointer or tip motion.
pub const FAST_WAKE_DURATION_SECS: f64 = 0.4;

/// Pointer/tip displacement (points) that wakes the 60 Hz spring timer.
pub const MOTION_WAKE_THRESHOLD_PT: f64 = 0.5;

/// Interval (seconds) at which the fixed capsule re-checks the front window (`0.5` s).
pub const CAPSULE_REPLACE_INTERVAL_SECS: f64 = 0.5;

/// Outward padding (points) applied to the active pill/capsule click rect (`-2` inset).
pub const PILL_CLICK_SLOP_PT: f64 = 2.0;

/// Duration (seconds) a streamed `say.partial` bubble survives without its final line.
pub const PARTIAL_BUBBLE_LIMIT_SECS: f64 = 30.0;

/// Slow fade duration (seconds) used for fading speech bubbles (`Theme.Duration.slow`).
pub const BUBBLE_FADE_SECS: f64 = 0.35;

/// Minimum settle time (seconds) before a confirmation approval can count.
pub const CONFIRM_APPROVE_SETTLE_SECS: f64 = 1.0;

/// Minimum pointer rest duration (seconds) on a confirmation pill before arming.
pub const CONFIRM_POINTER_REST_SECS: f64 = 0.8;

/// Idle breathing cycle period (seconds, `Theme.Buddy.breathPeriod`).
pub const BUDDY_BREATH_PERIOD_SECS: f64 = 3.2;

/// Default rest offset (points) from the pointer tip to the companion tip
/// (`Theme.Buddy.restOffset`).
pub const BUDDY_REST_OFFSET: Size2D = Size2D {
    width: 18.0,
    height: 18.0,
};

/// Notification name emitted whenever the drawing window list or capture visibility changes.
pub const DRAW_WINDOWS_CHANGED_NOTIFICATION: &str = "FreefallDrawWindowsChanged";

/// Error message returned when adding a drawing while the user paused drawing.
pub const DRAW_PAUSED_ERROR: &str = "draw_paused: the user turned drawing off";

// ---------------------------------------------------------------------------
// OwnWindows Bridge & Coordinate Conversions
// ---------------------------------------------------------------------------

/// Selects whether overlay controllers publish to the process-wide
/// [`OwnWindows::global`] registry or an isolated [`OwnWindowsRegistry`]
/// (ideal for deterministic unit tests).
#[derive(Clone)]
pub enum OwnWindowsTarget {
    /// Process-wide singleton (`OwnWindows::global()`).
    Global,
    /// Dedicated registry instance (isolated from global state).
    Isolated(Arc<OwnWindowsRegistry>),
}

impl fmt::Debug for OwnWindowsTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Global => f.write_str("OwnWindowsTarget::Global"),
            Self::Isolated(_) => f.write_str("OwnWindowsTarget::Isolated(..)"),
        }
    }
}

impl OwnWindowsTarget {
    /// Creates an isolated registry target.
    pub fn isolated() -> Self {
        Self::Isolated(Arc::new(OwnWindowsRegistry::new()))
    }

    /// Borrows the underlying [`OwnWindowsRegistry`].
    #[inline]
    pub fn registry(&self) -> &OwnWindowsRegistry {
        match self {
            Self::Global => OwnWindows::global(),
            Self::Isolated(reg) => reg.as_ref(),
        }
    }
}

#[inline]
fn rect2d_to_screen_rect(r: Rect2D) -> ScreenRect {
    let s = r.standardized();
    ScreenRect::new(s.x, s.y, s.width, s.height)
}

#[inline]
fn rect2d_to_pill_rect(r: Rect2D) -> PillRect {
    let s = r.standardized();
    PillRect::new(s.x, s.y, s.width, s.height)
}

#[inline]
fn point2d_to_pill_point(p: Point2D) -> PillPoint {
    PillPoint::new(p.x, p.y)
}

#[inline]
fn pill_point_to_point2d(p: PillPoint) -> Point2D {
    Point2D::new(p.x, p.y)
}

#[inline]
fn size2d_to_pill_size(s: Size2D) -> PillSize {
    PillSize::new(s.width, s.height)
}

#[inline]
fn rect2d_to_egui_rect(r: Rect2D) -> egui::Rect {
    let s = r.standardized();
    egui::Rect::from_min_size(
        Pos2::new(s.x as f32, s.y as f32),
        Vec2::new(s.width as f32, s.height as f32),
    )
}

#[inline]
fn pill_rect_to_egui_rect(r: PillRect) -> egui::Rect {
    egui::Rect::from_min_size(
        Pos2::new(r.x as f32, r.y as f32),
        Vec2::new(r.width as f32, r.height as f32),
    )
}

#[inline]
fn rect_union(a: Rect2D, b: Rect2D) -> Rect2D {
    if a.is_null() {
        return b;
    }
    if b.is_null() {
        return a;
    }
    let sa = a.standardized();
    let sb = b.standardized();
    let min_x = sa.x.min(sb.x);
    let min_y = sa.y.min(sb.y);
    let max_x = (sa.x + sa.width).max(sb.x + sb.width);
    let max_y = (sa.y + sa.height).max(sb.y + sb.height);
    Rect2D::new(min_x, min_y, max_x - min_x, max_y - min_y)
}

#[inline]
fn color32_with_alpha_factor(color: Color32, factor: f64) -> Color32 {
    let k = factor.clamp(0.0, 1.0);
    let a = (f64::from(color.a()) * k).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a)
}

// ---------------------------------------------------------------------------
// Part 1: DrawingStore & DrawEvent (DrawOverlay.swift lines 6-135)
// ---------------------------------------------------------------------------

/// Brain-bound lifecycle notification emitted by [`DrawingStore`] when drawings
/// are cleared, dismissed, moved, paused, or resumed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawEvent {
    pub kind: DrawEventKind,
    #[serde(default)]
    pub ids: Vec<String>,
    pub by_user: bool,
}

impl DrawEvent {
    pub fn new(kind: DrawEventKind, ids: Vec<String>, by_user: bool) -> Self {
        Self { kind, ids, by_user }
    }

    /// Formats the planner feedback sentence matching `DrawEventKind::feedback_line`.
    pub fn feedback_line(&self) -> String {
        let refs: Vec<&str> = self.ids.iter().map(String::as_str).collect();
        self.kind.feedback_line(&refs, self.by_user)
    }
}

/// Handle identifying a live accessibility element followed by a `box #N` drawing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrackedElementRef {
    /// Element table index or platform automation identifier.
    pub token: String,
    /// Optional owning process ID.
    pub pid: Option<u32>,
}

impl TrackedElementRef {
    pub fn new(token: impl Into<String>, pid: Option<u32>) -> Self {
        Self {
            token: token.into(),
            pid,
        }
    }
}

/// Callback type for synchronous [`DrawEvent`] subscribers.
pub type DrawEventCallback = Box<dyn FnMut(DrawEvent) + Send>;

/// Every drawing currently on screen (`DrawOverlay.swift:DrawingStore`).
///
/// Enforces user pause refusal, tracks card frames and followed UI elements,
/// debounces window/element movement notifications over [`MOVE_SETTLE_SECS`],
/// and prunes expired drawings on every frame tick.
pub struct DrawingStore {
    board: DrawBoard,
    now: f64,
    /// The drawing currently under the pointer (shows its close button).
    hover: Option<String>,
    /// User paused drawing: new additions fail with `draw_paused`.
    paused: bool,
    /// Card and answer frames as laid out in global points, for click routing.
    pub card_frames: HashMap<String, Rect2D>,
    /// Elements that drawings follow (`box #N`), re-read by the tracker.
    pub elements: HashMap<String, TrackedElementRef>,
    /// Item ID -> timestamp of last move, drained once settled for [`MOVE_SETTLE_SECS`].
    last_moved: HashMap<String, f64>,
    /// Monotonically incremented whenever board items change (supports idle-wake).
    board_revision: u64,
    /// Optional immediate listener notified on every [`DrawEvent`].
    on_event: Option<DrawEventCallback>,
    /// Buffered events available via [`Self::drain_events`].
    pending_events: Vec<DrawEvent>,
}

impl fmt::Debug for DrawingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DrawingStore")
            .field("item_count", &self.board.items().len())
            .field("now", &self.now)
            .field("hover", &self.hover)
            .field("paused", &self.paused)
            .field("card_frames", &self.card_frames.len())
            .field("elements", &self.elements.len())
            .field("last_moved", &self.last_moved.len())
            .field("board_revision", &self.board_revision)
            .finish()
    }
}

impl Default for DrawingStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawingStore {
    /// Debounce settle period matching `DrawingStore.settle`.
    pub const SETTLE_SECS: f64 = MOVE_SETTLE_SECS;

    pub fn new() -> Self {
        Self {
            board: DrawBoard::new(),
            now: 0.0,
            hover: None,
            paused: false,
            card_frames: HashMap::new(),
            elements: HashMap::new(),
            last_moved: HashMap::new(),
            board_revision: 0,
            on_event: None,
            pending_events: Vec::new(),
        }
    }

    /// Creates a store backed by a custom [`DrawBoard`] (e.g. custom capacity caps).
    pub fn with_board(board: DrawBoard) -> Self {
        Self {
            board,
            ..Self::new()
        }
    }

    /// Installs or clears a synchronous event callback (mirrors `DrawingStore.onEvent`).
    pub fn set_on_event(&mut self, callback: Option<DrawEventCallback>) {
        self.on_event = callback;
    }

    /// Drains all buffered [`DrawEvent`] notifications emitted since the last call.
    pub fn drain_events(&mut self) -> Vec<DrawEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Inspects buffered events without draining them.
    pub fn pending_events(&self) -> &[DrawEvent] {
        &self.pending_events
    }

    #[inline]
    pub fn board(&self) -> &DrawBoard {
        &self.board
    }

    #[inline]
    pub fn items(&self) -> &[DrawItem] {
        self.board.items()
    }

    #[inline]
    pub fn now(&self) -> f64 {
        self.now
    }

    #[inline]
    pub fn hover(&self) -> Option<&str> {
        self.hover.as_deref()
    }

    #[inline]
    pub fn set_hover(&mut self, hover: Option<String>) {
        self.hover = hover;
    }

    #[inline]
    pub fn paused(&self) -> bool {
        self.paused
    }

    #[inline]
    pub fn board_revision(&self) -> u64 {
        self.board_revision
    }

    fn emit(&mut self, event: DrawEvent) {
        if let Some(cb) = self.on_event.as_mut() {
            cb(event.clone());
        }
        self.pending_events.push(event);
    }

    /// Adds a drawing at timestamp `now`, optionally attaching a tracked UI element.
    ///
    /// Fails with `DrawError::Limit("draw_paused: ...")` when paused, or a board
    /// capacity error when too many kept/on-screen drawings exist.
    pub fn add(
        &mut self,
        item: DrawItem,
        element: Option<TrackedElementRef>,
        now: f64,
    ) -> Result<Vec<String>, DrawError> {
        if self.paused {
            return Err(DrawError::Limit(DRAW_PAUSED_ERROR.to_string()));
        }
        let item_id = element.as_ref().map(|_| item.id.clone());
        let evicted = self.board.add(item)?;
        for id in &evicted {
            self.forget(id);
        }
        if let (Some(id), Some(el)) = (item_id, element) {
            self.elements.insert(id, el);
        }
        self.now = now;
        self.board_revision = self.board_revision.wrapping_add(1);
        Ok(evicted)
    }

    /// Drops auxiliary per-item tracking state (`elements`, `card_frames`, `last_moved`, `hover`).
    pub fn forget(&mut self, id: &str) {
        self.elements.remove(id);
        self.card_frames.remove(id);
        self.last_moved.remove(id);
        if self.hover.as_deref() == Some(id) {
            self.hover = None;
        }
    }

    /// `erase @id`: removes the named drawing and returns `true` when one existed.
    pub fn erase_by_name(&mut self, name: &str) -> bool {
        let Some(it) = self.board.erase_by_name(name) else {
            return false;
        };
        self.forget(&it.id);
        self.board_revision = self.board_revision.wrapping_add(1);
        true
    }

    /// `erase X Y W H` (global points): removes all touching drawings and returns how many.
    pub fn erase_touching(&mut self, rect: Rect2D) -> usize {
        let gone = self.board.erase_touching(rect);
        let count = gone.len();
        for it in &gone {
            self.forget(&it.id);
        }
        if count > 0 {
            self.board_revision = self.board_revision.wrapping_add(1);
        }
        count
    }

    /// Clears all drawings (`clear` from model or `Esc` / menu from user).
    ///
    /// Emits `DrawEventKind::Cleared` only when `by_user` is `true` and at least one
    /// drawing was removed.
    pub fn clear(&mut self, by_user: bool) -> usize {
        if self.board.items().is_empty() {
            return 0;
        }
        let names: Vec<String> = if by_user {
            self.board
                .items()
                .iter()
                .filter_map(|it| it.name().map(str::to_string))
                .collect()
        } else {
            Vec::new()
        };
        let removed = self.board.clear();
        if removed == 0 {
            return 0;
        }
        self.elements.clear();
        self.card_frames.clear();
        self.last_moved.clear();
        self.hover = None;
        self.board_revision = self.board_revision.wrapping_add(1);
        if by_user {
            self.emit(DrawEvent::new(DrawEventKind::Cleared, names, true));
        }
        removed
    }

    /// Dismisses a single drawing by unique `id` (click, close button, menu, or vanished element).
    pub fn dismiss_id(&mut self, id: &str, by_user: bool) -> bool {
        let Some(it) = self.board.dismiss_by_id(id) else {
            return false;
        };
        self.forget(id);
        self.board_revision = self.board_revision.wrapping_add(1);
        let ids = it.name().map(|n| vec![n.to_string()]).unwrap_or_default();
        self.emit(DrawEvent::new(DrawEventKind::Dismissed, ids, by_user));
        true
    }

    /// Dismisses every drawing attached to `window` ("Erase drawings in this window" or window closed).
    pub fn dismiss_window(&mut self, window: u32, by_user: bool) -> usize {
        let gone = self.board.dismiss_window(window);
        if gone.is_empty() {
            return 0;
        }
        let count = gone.len();
        let mut names = Vec::new();
        for it in &gone {
            self.forget(&it.id);
            if let Some(name) = it.name() {
                names.push(name.to_string());
            }
        }
        self.board_revision = self.board_revision.wrapping_add(1);
        self.emit(DrawEvent::new(DrawEventKind::Dismissed, names, by_user));
        count
    }

    /// Toggles user drawing pause. Turning pause on clears current drawings silently
    /// (without emitting a separate `Cleared` event) and emits `Paused`; turning it off
    /// emits `Resumed`.
    pub fn set_paused(&mut self, on: bool) {
        if on == self.paused {
            return;
        }
        self.paused = on;
        if on {
            self.clear(false);
        }
        let kind = if on {
            DrawEventKind::Paused
        } else {
            DrawEventKind::Resumed
        };
        self.emit(DrawEvent::new(kind, Vec::new(), true));
    }

    /// Translates all non-element-bound drawings on `window` by `(dx, dy)` and records
    /// their last move timestamp `at`.
    pub fn move_window(&mut self, window: u32, dx: f64, dy: f64, at: f64) -> Vec<String> {
        let moved = self.board.move_window(window, dx, dy);
        for id in &moved {
            self.last_moved.insert(id.clone(), at);
        }
        if !moved.is_empty() {
            self.board_revision = self.board_revision.wrapping_add(1);
        }
        moved
    }

    /// Updates a single drawing's placement (after element tracking) and records `at`.
    pub fn set_place(&mut self, id: &str, place: DrawPlacement, at: f64) {
        self.board.set_place(id, place);
        self.last_moved.insert(id.to_string(), at);
        self.board_revision = self.board_revision.wrapping_add(1);
    }

    /// Emits debounced `Moved` events for drawings that have stayed still for at least
    /// [`Self::SETTLE_SECS`] seconds: one event listing every settled named `@id`, plus
    /// one unnamed event if any settled drawing has no `@id`.
    pub fn settle_moves(&mut self, at: f64) {
        if self.last_moved.is_empty() {
            return;
        }
        let live: HashSet<&str> = self.board.items().iter().map(|it| it.id.as_str()).collect();
        let mut settled: HashSet<String> = HashSet::new();
        self.last_moved.retain(|id, &mut when| {
            if !live.contains(id.as_str()) {
                return false;
            }
            if at - when >= Self::SETTLE_SECS {
                settled.insert(id.clone());
                return false;
            }
            true
        });
        if settled.is_empty() {
            return;
        }
        let mut names = Vec::new();
        let mut has_unnamed = false;
        for it in self.board.items() {
            if settled.contains(it.id.as_str()) {
                if let Some(name) = it.name() {
                    names.push(name.to_string());
                } else {
                    has_unnamed = true;
                }
            }
        }
        if !names.is_empty() {
            self.emit(DrawEvent::new(DrawEventKind::Moved, names, false));
        }
        if has_unnamed {
            self.emit(DrawEvent::new(DrawEventKind::Moved, Vec::new(), false));
        }
    }

    /// Advances the store clock by one frame: settles moves and drops faded drawings.
    pub fn tick(&mut self, t: f64) {
        self.settle_moves(t);
        if self.board.items().is_empty() {
            return;
        }
        let before = self.board.items().len();
        self.board.expire(t);
        if self.board.items().len() != before {
            let ids: HashSet<&str> = self.board.items().iter().map(|it| it.id.as_str()).collect();
            self.elements.retain(|k, _| ids.contains(k.as_str()));
            self.card_frames.retain(|k, _| ids.contains(k.as_str()));
            self.last_moved.retain(|k, _| ids.contains(k.as_str()));
            if let Some(h) = self.hover.as_deref()
                && !ids.contains(h)
            {
                self.hover = None;
            }
            self.board_revision = self.board_revision.wrapping_add(1);
        }
        self.now = t;
    }
}

// ---------------------------------------------------------------------------
// Part 2: DrawOverlayMetrics, DrawHit & DrawHitTest (DrawOverlay.swift 138-198)
// ---------------------------------------------------------------------------

/// Shared visual and hit-test geometry constants mirroring `DrawLayer.swift:DrawMetrics`.
pub struct DrawOverlayMetrics;

impl DrawOverlayMetrics {
    pub const LABEL_FONT_SIZE: f64 = 12.5;
    pub const TEXT_FONT_SIZE: f64 = 15.0;
    pub const CARD_FONT_SIZE: f64 = 12.5;
    pub const BADGE_DIAMETER: f64 = draw_limits::STEP_BADGE_DIAMETER;
    pub const CLOSE_SIZE: f64 = 18.0;
    pub const CARD_WIDTH: f64 = 260.0;
    pub const ANSWER_WIDTH: f64 = 380.0;
    pub const ANSWER_MAX_HEIGHT: f64 = 420.0;
    pub const MARK_DIAMETER: f64 = 14.0;
    pub const MARK_SPAN: f64 = 18.0;
    pub const CARD_HEADER: f64 = 20.0;

    /// Deterministic single/multi-line text size estimate (in points) for headless
    /// hit-testing and layout, matching `NSString.boundingRect` semantics closely.
    pub fn text_size(text: &str, font_size: f64, max_width: f64) -> Size2D {
        if text.is_empty() {
            return Size2D::new(0.0, (font_size * 1.25).ceil());
        }
        let char_w = font_size * 0.56;
        let line_h = (font_size * 1.25).ceil();
        let max_chars_per_line = ((max_width / char_w).floor() as usize).max(1);
        let mut max_line_w: f64 = 0.0;
        let mut total_lines: usize = 0;

        for raw_line in text.split('\n') {
            let count = raw_line.chars().count();
            if count == 0 {
                total_lines += 1;
                continue;
            }
            let wrapped = count.div_ceil(max_chars_per_line);
            total_lines += wrapped;
            let line_w = (count.min(max_chars_per_line) as f64 * char_w).min(max_width);
            max_line_w = max_line_w.max(line_w);
        }

        Size2D::new(
            max_line_w.ceil(),
            (total_lines.max(1) as f64 * line_h).ceil(),
        )
    }

    /// A label pill's global frame with its top centered at `anchor`.
    pub fn label_rect(text: &str, icon: Option<&str>, anchor: Point2D) -> Rect2D {
        let t = Self::text_size(text, Self::LABEL_FONT_SIZE, 280.0);
        let icon_w = if icon.is_some() { 18.0 } else { 0.0 };
        let w = t.width + 20.0 + Self::MARK_SPAN + icon_w;
        let h = (t.height + 8.0).max(22.0);
        Rect2D::new(anchor.x - w / 2.0, anchor.y, w, h)
    }

    /// Top-center anchor of a shape's attached label pill.
    pub fn label_anchor(item: &DrawItem, bounds: Option<Rect2D>) -> Point2D {
        let size =
            Self::label_rect(item.spec.text.as_deref().unwrap_or(""), None, Point2D::ZERO).size();
        DrawGeometry::label_anchor(item.spec.shape, &item.place, size, bounds)
    }

    /// Close button frame (top-right corner of the drawing).
    pub fn close_rect(item: &DrawItem) -> Rect2D {
        let p = &item.place;
        let corner = match item.spec.shape {
            DrawShape::Arrow | DrawShape::Line => p.points.first().copied().unwrap_or(p.anchor),
            DrawShape::Step | DrawShape::Label | DrawShape::Text => {
                Point2D::new(p.anchor.x + 14.0, p.anchor.y - 14.0)
            }
            _ => Point2D::new(p.rect.max_x(), p.rect.min_y()),
        };
        Rect2D::new(
            corner.x - Self::CLOSE_SIZE / 2.0,
            corner.y - Self::CLOSE_SIZE / 2.0,
            Self::CLOSE_SIZE,
            Self::CLOSE_SIZE,
        )
    }

    /// Effective stroke width in points (mirrors `DrawItem.lineWidth`).
    pub fn line_width(item: &DrawItem) -> f64 {
        item.spec
            .width
            .map(f64::from)
            .unwrap_or_else(|| item.spec.shape.default_line_width())
    }

    /// Estimated card frame in global points (mirrors `DrawMetrics.cardRect`).
    pub fn card_rect(item: &DrawItem, bounds: Rect2D, pointer: Point2D) -> Rect2D {
        let text = item.spec.text.as_deref().unwrap_or("");
        if item.spec.shape == DrawShape::Answer {
            let t = Self::text_size(text, 13.0, Self::ANSWER_WIDTH - 28.0);
            let newlines = text.bytes().filter(|&b| b == b'\n').count() as f64;
            let size = Size2D::new(
                Self::ANSWER_WIDTH,
                Self::ANSWER_MAX_HEIGHT.min(t.height + 60.0 + 8.0 * newlines),
            );
            let target = if item.spec.nums.is_empty() && item.spec.element.is_none() {
                None
            } else if item.on_element {
                Some(item.place.rect)
            } else {
                Some(Rect2D::from_origin_size(item.place.anchor, Size2D::ZERO))
            };
            return OverlayGeometry::place_card(
                size,
                target,
                pointer,
                bounds,
                draw_limits::DEFAULT_CARD_MARGIN,
                draw_limits::DEFAULT_CARD_TOP_INSET,
            );
        }
        let extra = 28.0 + 8.0;
        let t = Self::text_size(text, Self::CARD_FONT_SIZE, Self::CARD_WIDTH - extra);
        let size = Size2D::new(
            (Self::CARD_WIDTH + 20.0).min((t.width + extra).max(120.0)),
            t.height + 22.0 + Self::CARD_HEADER,
        );
        let a = item.place.anchor;
        let target = Rect2D::from_origin_size(a, Size2D::ZERO).inset_by(-1.0, -1.0);
        OverlayGeometry::place_card(size, Some(target), pointer, bounds, 8.0, 8.0)
    }

    /// Resolves a drawing's sRGB color into `egui::Color32`, falling back to canopy teal/orange.
    pub fn item_color(item: &DrawItem, fallback: Color32) -> Color32 {
        if let Some(c) = DrawColor::rgba(item.spec.color.as_deref()) {
            Color32::from_rgba_unmultiplied(
                (c.r * 255.0).round().clamp(0.0, 255.0) as u8,
                (c.g * 255.0).round().clamp(0.0, 255.0) as u8,
                (c.b * 255.0).round().clamp(0.0, 255.0) as u8,
                (c.a * 255.0).round().clamp(0.0, 255.0) as u8,
            )
        } else {
            fallback
        }
    }
}

/// What is under a point on the drawing layer (`DrawOverlay.swift:DrawHit`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawHit {
    Shape(String),
    Close(String),
    Card(String),
}

impl DrawHit {
    #[inline]
    pub fn id(&self) -> &str {
        match self {
            Self::Shape(id) | Self::Close(id) | Self::Card(id) => id,
        }
    }
}

/// Pure hit-testing against live drawings (`DrawOverlay.swift:DrawHitTest`).
pub struct DrawHitTest;

impl DrawHitTest {
    /// Topmost-first hit test at global point `p`.
    ///
    /// - The hovered item's close button (padded by 3 pt) wins first.
    /// - Cards claim their entire laid-out card frame.
    /// - Shapes claim only their solid badges/labels and a stroked outline band of width
    ///   `max(12, line_width + 8)` so the interior of a box/circle stays click-through.
    /// - Drawings with opacity `<= 0.3` are ignored.
    pub fn hit<F>(
        p: Point2D,
        items: &[DrawItem],
        cards: &HashMap<String, Rect2D>,
        hover: Option<&str>,
        time: f64,
        mut bounds_for: F,
    ) -> Option<DrawHit>
    where
        F: FnMut(Point2D) -> Option<Rect2D>,
    {
        if let Some(h) = hover
            && let Some(it) = items.iter().find(|it| it.id == h)
            && !it.spec.shape.is_card()
            && DrawOverlayMetrics::close_rect(it)
                .inset_by(-CLOSE_HIT_PAD_PT, -CLOSE_HIT_PAD_PT)
                .contains_point(p)
        {
            return Some(DrawHit::Close(h.to_string()));
        }

        for it in items.iter().rev() {
            if it.opacity(time) <= HIT_OPACITY_THRESHOLD {
                continue;
            }
            if it.spec.shape.is_card() {
                if let Some(&r) = cards.get(&it.id)
                    && r.contains_point(p)
                {
                    return Some(DrawHit::Card(it.id.clone()));
                }
                continue;
            }
            let b = bounds_for(it.place.anchor);
            if Self::for_each_solid(it, b, |rect| rect.contains_point(p)) {
                return Some(DrawHit::Shape(it.id.clone()));
            }
            if Self::hits_stroked_path(it, p) {
                return Some(DrawHit::Shape(it.id.clone()));
            }
        }
        None
    }

    fn for_each_solid(
        item: &DrawItem,
        bounds: Option<Rect2D>,
        mut visit: impl FnMut(Rect2D) -> bool,
    ) -> bool {
        let a = item.place.anchor;
        match item.spec.shape {
            DrawShape::Step => {
                if visit(Rect2D::new(a.x - 13.0, a.y - 13.0, 26.0, 26.0)) {
                    return true;
                }
                if let Some(l) = item.spec.text.as_deref()
                    && !l.is_empty()
                {
                    let mut at = DrawOverlayMetrics::label_anchor(item, bounds);
                    if item.spec.icon.is_some() {
                        at.x += 9.0;
                    }
                    return visit(DrawOverlayMetrics::label_rect(
                        l,
                        item.spec.icon.as_deref(),
                        at,
                    ));
                }
                false
            }
            DrawShape::Label => visit(DrawOverlayMetrics::label_rect(
                item.spec.text.as_deref().unwrap_or(""),
                item.spec.icon.as_deref(),
                a,
            )),
            DrawShape::Text => {
                let s = DrawOverlayMetrics::text_size(
                    item.spec.text.as_deref().unwrap_or(""),
                    DrawOverlayMetrics::TEXT_FONT_SIZE,
                    1000.0,
                );
                visit(Rect2D::new(
                    a.x,
                    a.y - s.height / 2.0,
                    s.width + DrawOverlayMetrics::MARK_SPAN,
                    s.height,
                ))
            }
            _ => {
                if let Some(l) = item.spec.text.as_deref()
                    && !l.is_empty()
                {
                    visit(DrawOverlayMetrics::label_rect(
                        l,
                        None,
                        DrawOverlayMetrics::label_anchor(item, bounds),
                    ))
                } else {
                    false
                }
            }
        }
    }

    /// Solid clickable rectangles (badges, pills, text blocks) belonging to `item`.
    pub fn solids(item: &DrawItem, bounds: Option<Rect2D>) -> Vec<Rect2D> {
        let mut out = Vec::new();
        Self::for_each_solid(item, bounds, |rect| {
            out.push(rect);
            false
        });
        out
    }

    /// Tests whether `p` falls inside the round-cap, round-join stroked outline band
    /// of `item`'s path (`width = max(12, line_width + 8)`).
    pub fn hits_stroked_path(item: &DrawItem, p: Point2D) -> bool {
        let half_band =
            MIN_STROKE_HIT_BAND_PT.max(DrawOverlayMetrics::line_width(item) + 8.0) * 0.5;
        let half_band_sq = half_band * half_band;
        match item.spec.shape {
            DrawShape::Box | DrawShape::Highlight => {
                let r = item.place.rect.standardized();
                let corner_r = 8.0_f64.min(r.width.min(r.height) / 3.0).max(0.0);
                distance_to_rounded_rect_outline(p, r, corner_r) <= half_band
            }
            DrawShape::Circle | DrawShape::Ellipse => {
                let r = item.place.rect.standardized();
                if !r
                    .inset_by(-half_band - 1.0, -half_band - 1.0)
                    .contains_point(p)
                {
                    return false;
                }
                let pts = DrawGeometry::ellipse_points(
                    item.place.rect,
                    draw_limits::DEFAULT_ELLIPSE_SEGMENTS,
                );
                polyline_within_sq(p, &pts, half_band_sq)
            }
            DrawShape::Line => {
                let (Some(&a), Some(&b)) = (item.place.points.first(), item.place.points.last())
                else {
                    return false;
                };
                distance_sq_to_segment(p, a, b) <= half_band_sq
            }
            DrawShape::Arrow => {
                let (Some(&a), Some(&b)) = (item.place.points.first(), item.place.points.last())
                else {
                    return false;
                };
                if DrawGeometry::arrow_control(a, b, item.spec.straight).is_some() {
                    let pts = DrawGeometry::sample_arrow(a, b, false, 32);
                    polyline_within_sq(p, &pts, half_band_sq)
                } else {
                    distance_sq_to_segment(p, a, b) <= half_band_sq
                }
            }
            DrawShape::Stroke | DrawShape::Pen | DrawShape::Marker => {
                let Some(&first) = item.place.points.first() else {
                    return false;
                };
                if item.place.points.len() == 1 {
                    let dx = p.x - first.x;
                    let dy = p.y - first.y;
                    return dx * dx + dy * dy <= half_band_sq;
                }
                let segments = Smooth::segments(&item.place.points);
                let mut prev_anchor = first;
                for seg in segments {
                    const SUBDIVISIONS: usize = 12;
                    let mut last_pt = prev_anchor;
                    for step in 1..=SUBDIVISIONS {
                        let t = (step as f64) / (SUBDIVISIONS as f64);
                        let cur =
                            Smooth::cubic_bezier_point(prev_anchor, seg.c1, seg.c2, seg.end, t);
                        if distance_sq_to_segment(p, last_pt, cur) <= half_band_sq {
                            return true;
                        }
                        last_pt = cur;
                    }
                    prev_anchor = seg.end;
                }
                false
            }
            DrawShape::Erase
            | DrawShape::Step
            | DrawShape::Label
            | DrawShape::Card
            | DrawShape::Text
            | DrawShape::Answer => false,
        }
    }
}

/// Exact distance from `p` to the boundary (outline) of an axis-aligned rounded rectangle.
fn distance_to_rounded_rect_outline(p: Point2D, rect: Rect2D, corner_radius: f64) -> f64 {
    let s = rect.standardized();
    if s.width <= 0.0 && s.height <= 0.0 {
        return p.distance_to(s.origin());
    }
    let hx = s.width * 0.5;
    let hy = s.height * 0.5;
    let cx = s.x + hx;
    let cy = s.y + hy;
    let r = corner_radius.clamp(0.0, hx.min(hy));
    let qx = (p.x - cx).abs() - (hx - r);
    let qy = (p.y - cy).abs() - (hy - r);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    let sdf = outside + inside - r;
    sdf.abs()
}

/// Squared shortest Euclidean distance from `p` to line segment `a..=b`.
#[inline]
fn distance_sq_to_segment(p: Point2D, a: Point2D, b: Point2D) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= f64::EPSILON {
        let px = p.x - a.x;
        let py = p.y - a.y;
        return px * px + py * py;
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let px = p.x - (a.x + t * dx);
    let py = p.y - (a.y + t * dy);
    px * px + py * py
}

/// Returns `true` when `p` is within squared distance `max_dist_sq` of a polyline.
fn polyline_within_sq(p: Point2D, pts: &[Point2D], max_dist_sq: f64) -> bool {
    match pts {
        [] => false,
        [only] => {
            let dx = p.x - only.x;
            let dy = p.y - only.y;
            dx * dx + dy * dy <= max_dist_sq
        }
        many => many
            .windows(2)
            .any(|w| distance_sq_to_segment(p, w[0], w[1]) <= max_dist_sq),
    }
}

// ---------------------------------------------------------------------------
// Part 3: DrawPanelState, DrawOverlayController & SecureFields
// ---------------------------------------------------------------------------

/// Capture visibility policy for an overlay panel (`NSWindow.SharingType` /
/// Win32 `SetWindowDisplayAffinity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelSharingMode {
    /// Excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE` / `.none`).
    None,
    /// Visible to screen capture (`WDA_NONE` / `.readOnly`).
    ReadOnly,
}

/// State of one transparent, click-through per-display drawing panel
/// (`DrawOverlay.swift:DrawPanel` + `FirstClickHostingView`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawPanelState {
    pub window_id: WindowHandle,
    pub display: DisplayGeometry,
    /// Bottom-up AppKit frame (retained for coordinate parity with Freefall).
    pub appkit_frame: Rect2D,
    pub sharing: PanelSharingMode,
    pub ignores_mouse_events: bool,
    pub visible: bool,
}

impl DrawPanelState {
    /// Creates a new click-through drawing panel covering `display`.
    pub fn new(
        window_id: WindowHandle,
        display: DisplayGeometry,
        main_height: f64,
        visible_to_model: bool,
    ) -> Self {
        Self {
            window_id,
            display,
            appkit_frame: OverlayGeometry::appkit_frame(&display, main_height),
            sharing: if visible_to_model {
                PanelSharingMode::ReadOnly
            } else {
                PanelSharingMode::None
            },
            ignores_mouse_events: true,
            visible: true,
        }
    }

    /// Drawing panels never become key (`DrawPanel.canBecomeKey == false`).
    pub const fn can_become_key(&self) -> bool {
        false
    }

    /// Drawing panels never become main (`DrawPanel.canBecomeMain == false`).
    pub const fn can_become_main(&self) -> bool {
        false
    }

    /// Hosting view accepts the first mouse click even though the panel is never key
    /// (`FirstClickHostingView.acceptsFirstMouse == true`).
    pub const fn accepts_first_mouse(&self) -> bool {
        true
    }

    /// Global top-down bounds of this panel's display.
    pub fn global_frame(&self) -> Rect2D {
        OverlayGeometry::frame(&self.display)
    }
}

/// Mouse button event routed into [`DrawOverlayController::handle_mouse_event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawMouseButton {
    LeftDown,
    RightDown,
    Other,
}

/// Pointer click event delivered to a drawing panel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrawMouseEvent {
    pub button: DrawMouseButton,
    pub control_held: bool,
    pub pointer: Point2D,
}

impl DrawMouseEvent {
    pub const fn left(pointer: Point2D) -> Self {
        Self {
            button: DrawMouseButton::LeftDown,
            control_held: false,
            pointer,
        }
    }

    pub const fn right(pointer: Point2D) -> Self {
        Self {
            button: DrawMouseButton::RightDown,
            control_held: false,
            pointer,
        }
    }

    pub const fn ctrl_left(pointer: Point2D) -> Self {
        Self {
            button: DrawMouseButton::LeftDown,
            control_held: true,
            pointer,
        }
    }
}

/// Action attached to an entry in the drawing right-click context menu.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawContextMenuAction {
    EraseDrawing(String),
    EraseWindowDrawings(u32),
    EraseAllDrawings,
}

/// Single entry in the drawing context menu (mirrors `BlockMenuItem` in `DrawOverlay.swift`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawContextMenuItem {
    pub title: String,
    pub action: DrawContextMenuAction,
}

/// Outcome of routing a pointer click through [`DrawOverlayController::handle_mouse_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrawClickOutcome {
    /// Event was not consumed by the drawing overlay (e.g. left click on a card, or miss).
    PassThrough,
    /// Left click on a shape or close button immediately dismissed `id`.
    Dismissed(String),
    /// Right click (or Ctrl+click) opened the drawing context menu.
    ShowMenu(Vec<DrawContextMenuItem>),
}

/// Front-to-back window entry used for `window_at` and `origin_of` queries
/// (OS-neutral mirror of `CGWindowListCopyWindowInfo` / Win32 Z-order enumeration).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowListEntry {
    pub id: u32,
    pub owner_pid: u32,
    pub layer: i32,
    pub alpha: f64,
    pub is_onscreen: bool,
    pub bounds: Rect2D,
}

/// Frontmost non-own normal window found under a point (`DrawOverlayController.window(at:excluding:)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowAtPoint {
    pub id: u32,
    pub origin: Point2D,
    pub pid: u32,
}

/// Snapshot of tracked windows and elements to probe off the UI thread at 8 Hz.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackQuery {
    /// Window IDs of non-element-bound drawings whose origins should be sampled.
    pub windows: Vec<u32>,
    /// `(drawing_id, element_ref)` pairs whose live accessibility bounds should be sampled.
    pub elements: Vec<(String, TrackedElementRef)>,
}

/// Summary of one 60 Hz [`DrawOverlayController::step`] frame.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawStepReport {
    pub hit: Option<DrawHit>,
    pub hover: Option<String>,
    pub interactive: bool,
    pub should_track: bool,
    pub taking_clicks_count: usize,
}

/// Owns the per-display drawing panels, steps them at 60 Hz, routes clicks and
/// context menus, tracks moved windows/elements at 8 Hz, and publishes drawing
/// window state to [`OwnWindowsRegistry`] (`DrawOverlay.swift:DrawOverlayController`).
pub struct DrawOverlayController {
    pub store: DrawingStore,
    panels: Vec<DrawPanelState>,
    displays: Vec<DisplayGeometry>,
    last_track: f64,
    window_origins: HashMap<u32, Point2D>,
    element_frames: HashMap<String, Rect2D>,
    tracking: bool,
    visible_to_model: bool,
    windows_changed_seq: u64,
    own_windows: OwnWindowsTarget,
}

impl fmt::Debug for DrawOverlayController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DrawOverlayController")
            .field("store", &self.store)
            .field("panels", &self.panels.len())
            .field("displays", &self.displays.len())
            .field("visible_to_model", &self.visible_to_model)
            .field("tracking", &self.tracking)
            .field("windows_changed_seq", &self.windows_changed_seq)
            .finish()
    }
}

impl Default for DrawOverlayController {
    fn default() -> Self {
        Self::new(DrawingStore::new())
    }
}

impl DrawOverlayController {
    /// Creates a controller backed by an isolated [`OwnWindowsRegistry`].
    pub fn new(store: DrawingStore) -> Self {
        Self::with_own_windows(store, OwnWindowsTarget::isolated())
    }

    /// Creates a controller publishing to the process-wide [`OwnWindows::global`] registry.
    pub fn new_global(store: DrawingStore) -> Self {
        Self::with_own_windows(store, OwnWindowsTarget::Global)
    }

    /// Creates a controller publishing to a caller-supplied [`OwnWindowsTarget`].
    pub fn with_own_windows(store: DrawingStore, own_windows: OwnWindowsTarget) -> Self {
        Self {
            store,
            panels: Vec::new(),
            displays: Vec::new(),
            last_track: 0.0,
            window_origins: HashMap::new(),
            element_frames: HashMap::new(),
            tracking: false,
            visible_to_model: true,
            windows_changed_seq: 0,
            own_windows,
        }
    }

    #[inline]
    pub fn own_windows(&self) -> &OwnWindowsRegistry {
        self.own_windows.registry()
    }

    #[inline]
    pub fn panels(&self) -> &[DrawPanelState] {
        &self.panels
    }

    #[inline]
    pub fn displays(&self) -> &[DisplayGeometry] {
        &self.displays
    }

    #[inline]
    pub fn visible_to_model(&self) -> bool {
        self.visible_to_model
    }

    #[inline]
    pub fn is_tracking(&self) -> bool {
        self.tracking
    }

    /// Monotonic counter incremented every time [`Self::publish`] fires
    /// (mirrors `DrawOverlayController.windowsChanged`).
    #[inline]
    pub fn windows_changed_seq(&self) -> u64 {
        self.windows_changed_seq
    }

    /// Active drawing panel window handles (`OwnWindows` representation).
    pub fn window_handles(&self) -> Vec<WindowHandle> {
        self.panels.iter().map(|p| p.window_id).collect()
    }

    /// Active drawing panel window numbers truncated to `u32` (mirrors `windowNumbers: [UInt32]`).
    pub fn window_numbers(&self) -> Vec<u32> {
        self.panels
            .iter()
            .filter_map(|p| u32::try_from(p.window_id).ok())
            .collect()
    }

    /// Controls whether frames captured for the model include the drawing layer (default `true`).
    pub fn set_visible_to_model(&mut self, on: bool) {
        self.visible_to_model = on;
        let mode = if on {
            PanelSharingMode::ReadOnly
        } else {
            PanelSharingMode::None
        };
        for p in &mut self.panels {
            p.sharing = mode;
        }
        self.publish();
    }

    /// Publishes drawing panel handles and model visibility to `OwnWindows` and increments
    /// the windows-changed sequence number.
    pub fn publish(&mut self) {
        let handles = self.window_handles();
        self.own_windows
            .registry()
            .set_draw_windows(handles, self.visible_to_model);
        self.windows_changed_seq = self.windows_changed_seq.wrapping_add(1);
    }

    /// Shows the drawing layer across `displays`.
    pub fn show(
        &mut self,
        displays: Vec<DisplayGeometry>,
        main_height: f64,
        alloc_hwnd: impl FnMut(&DisplayGeometry) -> WindowHandle,
    ) {
        self.rebuild(displays, main_height, alloc_hwnd);
    }

    /// Hides every drawing panel and clears drawing click regions in `OwnWindows`.
    pub fn hide(&mut self) {
        for p in &mut self.panels {
            p.visible = false;
        }
        self.own_windows
            .registry()
            .clear_taking_clicks(DRAWINGS_SOURCE);
    }

    /// Tears down existing panels (clearing stale click-through flags) and allocates one
    /// fresh click-through [`DrawPanelState`] per display.
    pub fn rebuild(
        &mut self,
        displays: Vec<DisplayGeometry>,
        main_height: f64,
        mut alloc_hwnd: impl FnMut(&DisplayGeometry) -> WindowHandle,
    ) {
        let reg = self.own_windows.registry();
        for p in &mut self.panels {
            p.visible = false;
            reg.set_ignores_mouse_events(p.window_id, false);
            reg.unregister_window(p.window_id);
        }
        self.displays = displays;
        self.panels = self
            .displays
            .iter()
            .map(|&d| {
                let hwnd = alloc_hwnd(&d);
                let panel = DrawPanelState::new(hwnd, d, main_height, self.visible_to_model);
                reg.register_window(hwnd, OwnWindowRole::DrawLayer, true);
                panel
            })
            .collect();
        self.publish();
    }

    /// Display bounds containing (or nearest to) global point `p`.
    pub fn bounds_for(&self, p: Point2D) -> Option<Rect2D> {
        OverlayGeometry::display_for(p, &self.displays).map(|d| OverlayGeometry::frame(&d))
    }

    /// Steps the drawing layer by one 60 Hz frame.
    ///
    /// - Advances `store.tick(now)`.
    /// - Hit-tests `pointer`, updating `store.hover`.
    /// - Toggles each panel's `ignores_mouse_events` and syncs it to `OwnWindows`.
    /// - Publishes card frames + hovered close/solid rects under `"drawings"` in `OwnWindows`.
    /// - Signals `should_track` at 8 Hz when any drawing tracks a window or element.
    pub fn step(&mut self, pointer: Point2D, now: f64) -> DrawStepReport {
        self.store.tick(now);

        let displays = &self.displays;
        let hit = if self.store.items().is_empty() {
            None
        } else {
            DrawHitTest::hit(
                pointer,
                self.store.items(),
                &self.store.card_frames,
                self.store.hover(),
                now,
                |pt| OverlayGeometry::display_for(pt, displays).map(|d| OverlayGeometry::frame(&d)),
            )
        };

        let hover = match &hit {
            Some(DrawHit::Shape(id)) | Some(DrawHit::Close(id)) => Some(id.clone()),
            _ => None,
        };
        if hover.as_deref() != self.store.hover() {
            self.store.set_hover(hover.clone());
        }

        let interactive = hit.is_some();
        let reg = self.own_windows.registry();
        for p in &mut self.panels {
            let on = interactive && p.global_frame().contains_point(pointer);
            if p.ignores_mouse_events == on {
                p.ignores_mouse_events = !on;
                reg.set_ignores_mouse_events(p.window_id, p.ignores_mouse_events);
            }
        }

        let mut rects: Vec<ScreenRect> = Vec::with_capacity(
            self.store.card_frames.len() + usize::from(self.store.hover().is_some()) * 3,
        );
        rects.extend(
            self.store
                .card_frames
                .values()
                .copied()
                .map(rect2d_to_screen_rect),
        );
        if let Some(h) = self.store.hover()
            && let Some(it) = self.store.items().iter().find(|it| it.id == h)
        {
            rects.push(rect2d_to_screen_rect(DrawOverlayMetrics::close_rect(it)));
            let anchor_bounds = OverlayGeometry::display_for(it.place.anchor, &self.displays)
                .map(|d| OverlayGeometry::frame(&d));
            DrawHitTest::for_each_solid(it, anchor_bounds, |solid| {
                rects.push(rect2d_to_screen_rect(solid));
                false
            });
        }
        let taking_clicks_count = rects.len();
        reg.set_taking_clicks(rects, DRAWINGS_SOURCE);

        let has_tracked = self
            .store
            .items()
            .iter()
            .any(|it| it.window.is_some() || it.on_element);
        let should_track = if now - self.last_track > TRACK_INTERVAL_SECS && has_tracked {
            self.last_track = now;
            true
        } else {
            false
        };

        DrawStepReport {
            hit,
            hover,
            interactive,
            should_track,
            taking_clicks_count,
        }
    }

    // -- Click & Context Menu Routing (DrawOverlay.swift lines 331-363) --

    /// Routes a mouse click on a drawing panel.
    ///
    /// - Left click on a shape or close button dismisses it.
    /// - Right click (or Ctrl+left click) on a shape or card opens the context menu.
    /// - Left click on a card passes through so the card handles its own Copy/Close controls.
    pub fn handle_mouse_event(&mut self, event: DrawMouseEvent) -> DrawClickOutcome {
        let is_left = event.button == DrawMouseButton::LeftDown;
        let is_right = event.button == DrawMouseButton::RightDown;
        if !is_left && !is_right {
            return DrawClickOutcome::PassThrough;
        }
        let displays = &self.displays;
        let hit = DrawHitTest::hit(
            event.pointer,
            self.store.items(),
            &self.store.card_frames,
            self.store.hover(),
            self.store.now(),
            |pt| OverlayGeometry::display_for(pt, displays).map(|d| OverlayGeometry::frame(&d)),
        );
        let Some(hit) = hit else {
            return DrawClickOutcome::PassThrough;
        };
        let right = is_right || event.control_held;
        match hit {
            DrawHit::Card(id) => {
                if right {
                    DrawClickOutcome::ShowMenu(self.menu_items_for(&id))
                } else {
                    DrawClickOutcome::PassThrough
                }
            }
            DrawHit::Close(id) => {
                self.store.dismiss_id(&id, true);
                DrawClickOutcome::Dismissed(id)
            }
            DrawHit::Shape(id) => {
                if right {
                    DrawClickOutcome::ShowMenu(self.menu_items_for(&id))
                } else {
                    self.store.dismiss_id(&id, true);
                    DrawClickOutcome::Dismissed(id)
                }
            }
        }
    }

    /// Builds the context menu entries for drawing `id` (mirrors `DrawOverlayController.menu`).
    pub fn menu_items_for(&self, id: &str) -> Vec<DrawContextMenuItem> {
        let mut items = Vec::with_capacity(3);
        items.push(DrawContextMenuItem {
            title: "Erase this drawing".to_string(),
            action: DrawContextMenuAction::EraseDrawing(id.to_string()),
        });
        if let Some(window) = self
            .store
            .items()
            .iter()
            .find(|it| it.id == id)
            .and_then(|it| it.window)
        {
            items.push(DrawContextMenuItem {
                title: "Erase drawings in this window".to_string(),
                action: DrawContextMenuAction::EraseWindowDrawings(window),
            });
        }
        items.push(DrawContextMenuItem {
            title: "Erase all drawings".to_string(),
            action: DrawContextMenuAction::EraseAllDrawings,
        });
        items
    }

    /// Executes a user-selected context menu action on [`Self::store`].
    pub fn execute_menu_action(&mut self, action: DrawContextMenuAction) {
        match action {
            DrawContextMenuAction::EraseDrawing(id) => {
                self.store.dismiss_id(&id, true);
            }
            DrawContextMenuAction::EraseWindowDrawings(window) => {
                self.store.dismiss_window(window, true);
            }
            DrawContextMenuAction::EraseAllDrawings => {
                self.store.clear(true);
            }
        }
    }

    // -- Following Windows & Elements (DrawOverlay.swift lines 365-445) --

    /// Returns the frontmost normal (`layer == 0`), visible (`alpha > 0`), non-own window
    /// containing `p` from a front-to-back window list.
    pub fn window_at(
        p: Point2D,
        z_order: &[WindowListEntry],
        exclude_pid: u32,
    ) -> Option<WindowAtPoint> {
        for w in z_order {
            if w.layer == 0
                && w.owner_pid != exclude_pid
                && w.alpha > 0.0
                && w.bounds.contains_point(p)
            {
                return Some(WindowAtPoint {
                    id: w.id,
                    origin: w.bounds.origin(),
                    pid: w.owner_pid,
                });
            }
        }
        None
    }

    /// Returns the current global origin of onscreen `window_id`, or `None` if closed/minimized.
    pub fn origin_of(window_id: u32, z_order: &[WindowListEntry]) -> Option<Point2D> {
        z_order
            .iter()
            .find(|w| w.id == window_id && w.is_onscreen)
            .map(|w| w.bounds.origin())
    }

    /// Records the initial origin of `window` if not yet anchored.
    pub fn anchor_window(&mut self, window: u32, origin: Point2D) {
        self.window_origins.entry(window).or_insert(origin);
    }

    /// Starts an 8 Hz tracking pass if one is not already in flight, returning the
    /// windows and elements to sample off the UI thread.
    pub fn begin_track(&mut self) -> Option<TrackQuery> {
        if self.tracking {
            return None;
        }
        self.tracking = true;
        let mut seen_windows = HashSet::new();
        let mut windows = Vec::new();
        for it in self.store.items() {
            if let Some(w) = it.window
                && !it.on_element
                && seen_windows.insert(w)
            {
                windows.push(w);
            }
        }
        let elements: Vec<(String, TrackedElementRef)> = self
            .store
            .elements
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Some(TrackQuery { windows, elements })
    }

    /// Applies sampled window origins and element frames back on the UI thread
    /// (`DrawOverlayController.apply(origins:frames:)`).
    pub fn apply_tracking(
        &mut self,
        origins: &[(u32, Option<Point2D>)],
        frames: &[(String, Option<Rect2D>)],
        now: f64,
    ) {
        self.tracking = false;

        for &(w, origin) in origins {
            let Some(o) = origin else {
                // Closed or minimized: its drawings go with it.
                self.store.dismiss_window(w, false);
                self.window_origins.remove(&w);
                continue;
            };
            let Some(&old) = self.window_origins.get(&w) else {
                self.window_origins.insert(w, o);
                continue;
            };
            let dx = o.x - old.x;
            let dy = o.y - old.y;
            if dx.abs() > WINDOW_MOVE_THRESHOLD_PT || dy.abs() > WINDOW_MOVE_THRESHOLD_PT {
                self.window_origins.insert(w, o);
                self.store.move_window(w, dx, dy, now);
            }
        }

        for (id, frame) in frames {
            let Some(item_idx) = self.store.items().iter().position(|it| it.id == *id) else {
                continue;
            };
            let Some(f) = *frame else {
                self.store.dismiss_id(id, false);
                continue;
            };
            if f.width <= 0.0 {
                self.store.dismiss_id(id, false);
                continue;
            }
            if let Some(old) = self.element_frames.get_mut(id) {
                if (old.min_x() - f.min_x()).abs() <= ELEMENT_FRAME_THRESHOLD_PT
                    && (old.min_y() - f.min_y()).abs() <= ELEMENT_FRAME_THRESHOLD_PT
                    && (old.width - f.width).abs() <= ELEMENT_FRAME_THRESHOLD_PT
                    && (old.height - f.height).abs() <= ELEMENT_FRAME_THRESHOLD_PT
                {
                    continue;
                }
                *old = f;
            } else {
                self.element_frames.insert(id.clone(), f);
                continue;
            }
            let display_bounds = self.bounds_for(f.center());
            if let Some(place) = DrawGeometry::place(
                &self.store.items()[item_idx].spec,
                None,
                Some(f),
                display_bounds,
            ) {
                self.store.set_place(id, place, now);
            }
        }

        let live_ids: HashSet<&str> = self.store.items().iter().map(|it| it.id.as_str()).collect();
        self.element_frames
            .retain(|k, _| live_ids.contains(k.as_str()));
    }
}

/// Returns whether `item` should render on the display with global `bounds`
/// (`DrawOverlay.swift:DrawLayerView.touches(_:)`).
pub fn item_touches_display(
    item: &DrawItem,
    bounds: Rect2D,
    pointer: Point2D,
    displays: &[DisplayGeometry],
) -> bool {
    if item.spec.shape.is_card() {
        let p = if item.spec.shape == DrawShape::Answer
            && item.spec.nums.is_empty()
            && item.spec.element.is_none()
        {
            pointer
        } else {
            item.place.anchor
        };
        return bounds.contains_point(p)
            || OverlayGeometry::display_for(p, displays)
                .is_some_and(|d| OverlayGeometry::frame(&d) == bounds);
    }
    bounds.intersects(
        item.place
            .rect
            .inset_by(-DISPLAY_TOUCH_PAD_PT, -DISPLAY_TOUCH_PAD_PT),
    ) || bounds.contains_point(item.place.anchor)
}

/// OS-neutral accessibility tree node inspected only for password-field bounds
/// (never values), matching `DrawOverlay.swift:SecureFields`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecureFieldNode {
    pub is_secure: bool,
    pub frame: Option<Rect2D>,
    #[serde(default)]
    pub children: Vec<SecureFieldNode>,
}

impl SecureFieldNode {
    pub fn secure(frame: Option<Rect2D>) -> Self {
        Self {
            is_secure: true,
            frame,
            children: Vec::new(),
        }
    }

    pub fn container(children: Vec<SecureFieldNode>) -> Self {
        Self {
            is_secure: false,
            frame: None,
            children,
        }
    }
}

/// Password-field bounds collection and ink-coverage checks (`DrawOverlay.swift:SecureFields`).
pub struct SecureFields;

impl SecureFields {
    /// Iterative DFS over `roots` collecting secure-field frames only (never values),
    /// stopping after `max_nodes` visited nodes and never descending into a password field.
    pub fn rects_from_roots(roots: &[SecureFieldNode], max_nodes: usize) -> Vec<Rect2D> {
        let mut out = Vec::new();
        let mut seen = 0usize;
        let mut stack: Vec<&SecureFieldNode> = roots.iter().collect();
        while let Some(node) = stack.pop() {
            if seen >= max_nodes {
                break;
            }
            seen += 1;
            if node.is_secure {
                if let Some(frame) = node.frame {
                    out.push(frame);
                }
                continue; // nothing under a password field is read
            }
            for child in &node.children {
                stack.push(child);
            }
        }
        out
    }

    /// Returns `true` when the drawing's ink would cover any part of a password field.
    pub fn covers(place: &DrawPlacement, shape: DrawShape, fields: &[Rect2D]) -> bool {
        if fields.is_empty() {
            return false;
        }
        let r = match shape {
            DrawShape::Step
            | DrawShape::Label
            | DrawShape::Text
            | DrawShape::Card
            | DrawShape::Answer => rect_union(
                Rect2D::new(place.anchor.x - 14.0, place.anchor.y - 14.0, 28.0, 28.0),
                place.rect,
            ),
            _ => place.rect.inset_by(-4.0, -4.0),
        };
        fields.iter().any(|f| f.intersects(r))
    }
}

// ---------------------------------------------------------------------------
// Part 4: Companion Overlay Panel, Ink, Root Layout & Controller (Overlay.swift)
// ---------------------------------------------------------------------------

/// Transparent screen-saver-level panel covering one display (`Overlay.swift:OverlayPanel`).
///
/// Click-through everywhere except when the pointer is over an active pill/capsule;
/// excludes itself from capture unless the user opts in; drops any input event tagged
/// as SkyStrike's own synthetic injection so the agent can never answer its own confirmation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayPanelState {
    pub window_id: WindowHandle,
    pub display_id: u32,
    pub bounds: Rect2D,
    pub sharing: PanelSharingMode,
    pub ignores_mouse_events: bool,
    pub is_visible: bool,
    pub alpha_value: f64,
    pub occlusion_visible: bool,
}

impl OverlayPanelState {
    pub fn new(window_id: WindowHandle, display_id: u32, bounds: Rect2D) -> Self {
        Self {
            window_id,
            display_id,
            bounds,
            sharing: PanelSharingMode::None,
            ignores_mouse_events: true,
            is_visible: true,
            alpha_value: 1.0,
            occlusion_visible: true,
        }
    }

    /// Can become key so `Esc` reaches the confirmation pill (`OverlayPanel.canBecomeKey == true`).
    pub const fn can_become_key(&self) -> bool {
        true
    }

    /// Never becomes the main application window (`OverlayPanel.canBecomeMain == false`).
    pub const fn can_become_main(&self) -> bool {
        false
    }

    /// Returns `true` when `msg` / `event` is synthetic input posted by SkyStrike itself
    /// and must be dropped before reaching the overlay (`OverlayPanel.dropsInjected`).
    pub fn drops_injected(msg: WinInputMessage, event: Option<&TaggedInputEvent>) -> bool {
        InjectedInput::drops_at_own_window(msg, event)
    }

    /// Returns `true` when an incoming event should be forwarded to the overlay view.
    pub fn should_forward_event(msg: WinInputMessage, event: Option<&TaggedInputEvent>) -> bool {
        !Self::drops_injected(msg, event)
    }
}

/// Shape kind rendered by `Overlay.swift:InkLayer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OverlayInkShape {
    Circle,
    Highlight,
    Arrow,
    Label,
    Text,
    Rect,
}

impl OverlayInkShape {
    /// Parses a wire/legacy shape name, defaulting to `Rect` (`inspect`), mirroring `InkLayer`.
    pub fn from_name(name: &str) -> Self {
        match name {
            "circle" => Self::Circle,
            "highlight" => Self::Highlight,
            "arrow" => Self::Arrow,
            "label" => Self::Label,
            "text" => Self::Text,
            _ => Self::Rect,
        }
    }
}

/// Companion overlay ink primitive (`BuddyModel.Ink` rendered by `Overlay.swift:InkLayer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayInk {
    pub id: u64,
    pub shape: OverlayInkShape,
    /// Global screen bounds (arrow origin sits at `rect.origin()`).
    pub rect: Rect2D,
    /// Unmultiplied sRGB RGBA bytes.
    pub color: [u8; 4],
    /// Expiration timestamp in seconds.
    pub until: f64,
    pub text: Option<String>,
    /// Global arrowhead tip when `shape == OverlayInkShape::Arrow`.
    pub end: Option<Point2D>,
    /// Optional target-app window clip rectangles (ignored for `Label` so edge labels stay readable).
    pub clip: Option<Vec<Rect2D>>,
    /// Tail fade-out duration in seconds (default `0.8`).
    pub fade: f64,
}

impl OverlayInk {
    pub const DEFAULT_FADE_SECS: f64 = 0.8;

    pub fn new(id: u64, shape: OverlayInkShape, rect: Rect2D, color: [u8; 4], until: f64) -> Self {
        Self {
            id,
            shape,
            rect,
            color,
            until,
            text: None,
            end: None,
            clip: None,
            fade: Self::DEFAULT_FADE_SECS,
        }
    }

    /// Opacity in `0.0..=1.0` at timestamp `t` (mirrors `BuddyModel.Ink.opacity(at:)`).
    pub fn opacity(&self, t: f64) -> f64 {
        if self.fade <= 0.0 {
            return if t < self.until { 1.0 } else { 0.0 };
        }
        ((self.until - t) / self.fade).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn color32(&self) -> Color32 {
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], self.color[3])
    }
}

/// Precomputed straight shaft + triangular arrowhead for `InkLayer.arrow`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkArrowGeometry {
    pub start: Point2D,
    pub shaft_end: Point2D,
    pub tip: Point2D,
    pub left_wing: Point2D,
    pub right_wing: Point2D,
}

/// Computes `Overlay.swift:InkLayer.arrow` shaft and 14 pt triangular arrowhead geometry.
pub fn ink_arrow_geometry(from: Point2D, to: Point2D) -> InkArrowGeometry {
    let angle = (to.y - from.y).atan2(to.x - from.x);
    let head = 14.0_f64;
    let shaft_end = Point2D::new(
        to.x - angle.cos() * head * 0.6,
        to.y - angle.sin() * head * 0.6,
    );
    let spread = PI / 7.0;
    let left_wing = Point2D::new(
        to.x - (angle - spread).cos() * head,
        to.y - (angle - spread).sin() * head,
    );
    let right_wing = Point2D::new(
        to.x - (angle + spread).cos() * head,
        to.y - (angle + spread).sin() * head,
    );
    InkArrowGeometry {
        start: from,
        shaft_end,
        tip: to,
        left_wing,
        right_wing,
    }
}

/// Computes the screen-clamped label bubble box for `Overlay.swift:InkLayer.label`:
/// sits 10 pt below `near` (flipping 10 pt above near the bottom edge), clamped horizontally
/// with an 8 pt screen margin.
pub fn ink_label_box(text_size: Size2D, near: Rect2D, canvas_size: Size2D) -> Rect2D {
    let w = text_size.width + 20.0;
    let h = text_size.height + 10.0;
    let below = near.max_y() + 10.0 + h < canvas_size.height;
    let x = (near.mid_x() - w / 2.0)
        .max(8.0)
        .min(canvas_size.width - w - 8.0);
    let y = if below {
        near.max_y() + 10.0
    } else {
        near.min_y() - 10.0 - h
    };
    Rect2D::new(x, y, w, h)
}

/// One glowing motion trail dot behind the flying companion (`BuddyModel.TrailDot`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrailDot {
    pub id: usize,
    pub point: Point2D,
    pub size: f64,
    pub alpha: f64,
}

/// Animated pose of the companion drop at a frame (`BuddyModel.Pose`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuddyPose {
    pub tip: Point2D,
    pub tilt: f64,
    pub scale: f64,
    pub breath: f64,
    pub trail: Vec<TrailDot>,
    pub shake: f64,
    pub time: f64,
}

impl Default for BuddyPose {
    fn default() -> Self {
        Self {
            tip: Point2D::ZERO,
            tilt: 0.0,
            scale: 1.0,
            breath: 0.0,
            trail: Vec::new(),
            shake: 0.0,
            time: 0.0,
        }
    }
}

/// Style of the companion's speech bubble (`BuddyModel.Bubble.Style`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BubbleStyle {
    Transcript,
    Say,
}

/// Speech or transcript bubble next to the companion (`BuddyModel.Bubble`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuddyBubble {
    pub text: String,
    pub style: BubbleStyle,
    pub start: f64,
    pub partial: bool,
}

impl BuddyBubble {
    /// Seconds per typed-on character, capped so total type-on never exceeds 0.9 s.
    pub fn per_char(char_count: usize) -> f64 {
        0.022_f64.min(0.9 / (char_count.max(1) as f64))
    }

    /// Number of visible characters at `time`.
    pub fn visible_chars(&self, time: f64) -> usize {
        let count = self.text.chars().count();
        if self.style != BubbleStyle::Say {
            return count;
        }
        let elapsed = (time - self.start).max(0.0);
        let n = (elapsed / Self::per_char(count)) as usize;
        n.min(count)
    }

    /// Returns `true` when this bubble has finished displaying and fading out.
    pub fn is_expired(&self, time: f64) -> bool {
        if self.style != BubbleStyle::Say {
            return false;
        }
        if self.partial {
            return time > self.start + PARTIAL_BUBBLE_LIMIT_SECS;
        }
        let count = self.text.chars().count() as f64;
        let typed = (0.022 * count).min(0.9);
        let words = self.text.split_whitespace().count() as f64;
        time > self.start + typed + 3.0 + 0.04 * words + BUBBLE_FADE_SECS
    }

    /// Bubble opacity in `0.0..=1.0` at `time`.
    pub fn opacity(&self, time: f64) -> f64 {
        if self.style != BubbleStyle::Say || self.partial {
            return 1.0;
        }
        let count = self.text.chars().count() as f64;
        let typed = (0.022 * count).min(0.9);
        let words = self.text.split_whitespace().count() as f64;
        let fade_start = self.start + typed + 3.0 + 0.04 * words;
        if time < fade_start {
            1.0
        } else {
            (1.0 - (time - fade_start) / BUBBLE_FADE_SECS).max(0.0)
        }
    }
}

/// Pending confirmation prompt rendered in the overlay pill (`BuddyModel.Confirm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfirmPrompt {
    pub id: String,
    pub summary: String,
    pub total: f64,
    pub start: f64,
    pub paused_for: f64,
    pub hover_start: Option<f64>,
    pub rest_start: Option<f64>,
}

impl ConfirmPrompt {
    pub fn new(id: impl Into<String>, summary: impl Into<String>, total: f64, start: f64) -> Self {
        Self {
            id: id.into(),
            summary: summary.into(),
            total: total.max(1.0),
            start,
            paused_for: 0.0,
            hover_start: None,
            rest_start: None,
        }
    }

    /// Remaining countdown seconds at `time` (pauses while hovered).
    pub fn remaining(&self, time: f64) -> f64 {
        let paused = self.paused_for + self.hover_start.map_or(0.0, |h| (time - h).max(0.0));
        (self.total - (time - self.start - paused)).max(0.0)
    }

    /// Returns `true` once the pill has settled for [`CONFIRM_APPROVE_SETTLE_SECS`] and
    /// the user's pointer has rested on it for [`CONFIRM_POINTER_REST_SECS`].
    pub fn is_armed(&self, time: f64) -> bool {
        (time - self.start) >= CONFIRM_APPROVE_SETTLE_SECS
            && self
                .rest_start
                .is_some_and(|r| (time - r) >= CONFIRM_POINTER_REST_SECS)
    }
}

/// Click landing ripple (`BuddyModel.ripple`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RippleState {
    pub point: Point2D,
    pub time: f64,
}

impl RippleState {
    pub const DURATION_SECS: f64 = 0.6;

    /// Scale multiplier and alpha at `now` (`OverlayRootView` lines 127-131).
    pub fn scale_and_opacity(&self, now: f64) -> (f64, f64) {
        let k = ((now - self.time) / Self::DURATION_SECS).max(0.0);
        let scale = 0.4 + 1.2 * k;
        let opacity = (0.7 * (1.0 - k)).max(0.0);
        (scale, opacity)
    }
}

/// Companion overlay state consumed and stepped by [`OverlayController`] and
/// [`OverlayScreenLayout`] (mirroring `BuddyModel` fields used by `Overlay.swift`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayBuddyState {
    pub state: ActivityBuddyState,
    pub label_text: String,
    pub pose: BuddyPose,
    pub bubble: Option<BuddyBubble>,
    pub confirm: Option<ConfirmPrompt>,
    pub mic_level: f64,
    pub raw_mic_level: f64,
    pub ink: Vec<OverlayInk>,
    pub visible: bool,
    pub follow_pointer: bool,
    pub reduce_motion: bool,
    pub burst_start: Option<f64>,
    pub ripple: Option<RippleState>,
    pub hold_until: Option<f64>,
    pub error_start: Option<f64>,
    pub flight_active: bool,
    pub trace_active: bool,
    pub has_pending_landing: bool,
    /// Global frame of the visible pill (for click routing).
    pub pill_rect: Option<Rect2D>,
    /// Global frame of the Stop button on the shown label pill or capsule.
    pub stop_rect: Option<Rect2D>,
    /// Fixed capsule top-left origin when the companion is hidden.
    pub capsule_origin: Option<Point2D>,
    /// Global frame of the shown fixed capsule.
    pub capsule_rect: Option<Rect2D>,
    velocity: Point2D,
    last_advance: f64,
    last_state_change: f64,
}

impl Default for OverlayBuddyState {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayBuddyState {
    pub const QUIET_MIC_LEVEL: f64 = 0.001;

    pub fn new() -> Self {
        Self {
            state: ActivityBuddyState::Idle,
            label_text: String::new(),
            pose: BuddyPose::default(),
            bubble: None,
            confirm: None,
            mic_level: 0.0,
            raw_mic_level: 0.0,
            ink: Vec::new(),
            visible: true,
            follow_pointer: true,
            reduce_motion: false,
            burst_start: None,
            ripple: None,
            hold_until: None,
            error_start: None,
            flight_active: false,
            trace_active: false,
            has_pending_landing: false,
            pill_rect: None,
            stop_rect: None,
            capsule_origin: None,
            capsule_rect: None,
            velocity: Point2D::ZERO,
            last_advance: 0.0,
            last_state_change: 0.0,
        }
    }

    /// Which indicator surface is active (`BuddyModel.indicatorKind`).
    pub fn indicator_kind(&self) -> IndicatorKind {
        ActivityIndicator::kind(self.state, self.visible, self.confirm.is_some())
    }

    /// Returns `true` while something other than the idle breath is animating
    /// (`BuddyModel.wantsFastSteps`).
    pub fn wants_fast_steps(&self) -> bool {
        if self.flight_active
            || self.trace_active
            || self.has_pending_landing
            || self.error_start.is_some()
        {
            return true;
        }
        if self.raw_mic_level > 0.0 || self.ripple.is_some() {
            return true;
        }
        if let Some(end) = self.hold_until
            && self.visible
            && self.follow_pointer
            && end - self.pose.time <= 0.1
        {
            return true;
        }
        if !matches!(
            self.state,
            ActivityBuddyState::Idle | ActivityBuddyState::Listening | ActivityBuddyState::Paused
        ) {
            return true;
        }
        self.mic_level > Self::QUIET_MIC_LEVEL
            || self.bubble.is_some()
            || self.confirm.is_some()
            || self.burst_start.is_some()
            || !self.ink.is_empty()
    }

    /// Updates confirmation hover & pointer-rest state (`BuddyModel.hoverConfirm`).
    pub fn hover_confirm(&mut self, inside: bool, now: f64, injected: bool) {
        let Some(c) = self.confirm.as_mut() else {
            return;
        };
        if inside {
            if c.hover_start.is_none() {
                c.hover_start = Some(now);
            }
            if injected {
                c.rest_start = None;
            } else if c.rest_start.is_none() {
                c.rest_start = Some(now);
            }
        } else {
            if let Some(h) = c.hover_start.take() {
                c.paused_for += (now - h).max(0.0);
            }
            c.rest_start = None;
        }
    }

    /// 60 Hz overlay poll: leaving the pill clears rest/hover even if OS hover-exit was missed
    /// (`BuddyModel.pointerPolled(overPill:)`).
    pub fn pointer_polled(&mut self, over_pill: bool, now: f64) {
        if !over_pill {
            self.hover_confirm(false, now, false);
        }
    }

    /// Updates state and records `last_state_change` / `error_start` / `burst_start`.
    pub fn set_state(&mut self, state: ActivityBuddyState, text: Option<String>, now: f64) {
        if state != self.state {
            self.last_state_change = now;
        }
        self.state = state;
        self.label_text = text.unwrap_or_else(|| state.word().to_string());
        self.error_start = (state == ActivityBuddyState::Error).then_some(now);
        if state == ActivityBuddyState::Done {
            self.burst_start = Some(now);
        }
    }

    /// Appends an ink annotation, capping at 24 live entries (mirrors `BuddyModel.draw`).
    pub fn add_ink(&mut self, item: OverlayInk) {
        self.ink.push(item);
        if self.ink.len() > 24 {
            let excess = self.ink.len() - 24;
            self.ink.drain(0..excess);
        }
    }

    /// Advances spring follow, mic smoothing, breathing, shake, and expirations for one frame
    /// (mirrors `BuddyModel.advance(pointer:now:)`).
    ///
    /// Returns `Some(confirm_id)` if a pending confirmation timed out on this frame.
    pub fn advance(&mut self, pointer: Point2D, now: f64) -> Option<String> {
        let dt = if self.last_advance == 0.0 {
            ACTIVE_INTERVAL_SECS
        } else {
            (now - self.last_advance).clamp(0.0, 0.05)
        };
        self.last_advance = now;
        self.pose.time = now;

        // Mic level: 40 ms attack, 180 ms release.
        let tau = if self.raw_mic_level > self.mic_level {
            0.04
        } else {
            0.18
        };
        let lv = self.mic_level + (self.raw_mic_level - self.mic_level) * (1.0 - (-dt / tau).exp());
        if (lv - self.mic_level).abs() > 0.002 {
            self.mic_level = lv;
        } else if self.raw_mic_level == 0.0 && self.mic_level != 0.0 {
            self.mic_level = 0.0;
        }

        // Critically-damped-ish spring toward pointer + rest offset when following freely.
        let holding = self.hold_until.is_some_and(|h| now < h);
        if !self.flight_active
            && !self.trace_active
            && self.follow_pointer
            && self.state != ActivityBuddyState::Working
            && self.state != ActivityBuddyState::Waiting
            && !holding
        {
            let target = Point2D::new(
                pointer.x + BUDDY_REST_OFFSET.width,
                pointer.y + BUDDY_REST_OFFSET.height,
            );
            let k = 120.0_f64;
            let damp = 2.0 * k.sqrt() * 0.72;
            let ax = k * (target.x - self.pose.tip.x) - damp * self.velocity.x;
            let ay = k * (target.y - self.pose.tip.y) - damp * self.velocity.y;
            self.velocity = Point2D::new(self.velocity.x + ax * dt, self.velocity.y + ay * dt);
            self.pose.tip = Point2D::new(
                self.pose.tip.x + self.velocity.x * dt,
                self.pose.tip.y + self.velocity.y * dt,
            );
            self.pose.trail.clear();
        }

        // Idle breathing 2 s after last state change.
        if !self.reduce_motion && !self.flight_active && (now - self.last_state_change) > 2.0 {
            self.pose.breath = (1.0
                - (2.0 * PI * (now - self.last_state_change - 2.0) / BUDDY_BREATH_PERIOD_SECS)
                    .cos())
                * 0.5;
        } else {
            self.pose.breath = 0.0;
        }

        // Error shake: 3 cycles, 6 pt, 0.4 s.
        if let Some(e) = self.error_start
            && (now - e) < 0.4
            && !self.reduce_motion
        {
            let elapsed = (now - e).max(0.0);
            self.pose.shake =
                6.0 * ((elapsed / 0.4) * 3.0 * 2.0 * PI).sin() * (1.0 - elapsed / 0.4);
        } else {
            self.pose.shake = 0.0;
        }

        if self.bubble.as_ref().is_some_and(|b| b.is_expired(now)) {
            self.bubble = None;
        }
        let timed_out_confirm = if self
            .confirm
            .as_ref()
            .is_some_and(|c| c.remaining(now) <= 0.0)
        {
            let id = self.confirm.take().map(|c| c.id);
            self.set_state(ActivityBuddyState::Idle, Some(String::new()), now);
            id
        } else {
            None
        };
        self.ink.retain(|i| i.until >= now);
        if self.hold_until.is_some_and(|h| now >= h) {
            self.hold_until = None;
            self.velocity = Point2D::ZERO;
        }
        if self
            .ripple
            .is_some_and(|r| (now - r.time) > RippleState::DURATION_SECS)
        {
            self.ripple = None;
        }
        if self.burst_start.is_some_and(|b| (now - b) > 0.7) {
            self.burst_start = None;
        }
        timed_out_confirm
    }
}

/// What the overlay pill's single slot displays (`Overlay.swift:PillContent.Slot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PillSlot {
    Confirm,
    Label,
    Empty,
}

impl PillSlot {
    /// Selects the active slot for `model` (`PillContent.slot(for:)`).
    pub fn for_model(model: &OverlayBuddyState) -> Self {
        if model.confirm.is_some() {
            return Self::Confirm;
        }
        if model.state != ActivityBuddyState::Idle && !model.label_text.is_empty() {
            return Self::Label;
        }
        Self::Empty
    }
}

/// Per-screen configuration passed to [`OverlayController::rebuild`] and
/// [`OverlayController::show`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OverlayScreenSpec {
    pub display: DisplayGeometry,
    /// Usable visible frame in global top-down points (excluding taskbar/dock/menu bar).
    pub visible: Rect2D,
}

impl OverlayScreenSpec {
    pub const fn new(display: DisplayGeometry, visible: Rect2D) -> Self {
        Self { display, visible }
    }

    /// Converts an AppKit bottom-up `visible_frame` into a top-down [`OverlayScreenSpec`]
    /// using `primary_height` (mirrors `OverlayController.rebuild`).
    pub fn from_appkit_visible(
        display: DisplayGeometry,
        appkit_visible: Rect2D,
        primary_height: f64,
    ) -> Self {
        let q =
            PillPlacement::quartz_from_appkit(rect2d_to_pill_rect(appkit_visible), primary_height);
        Self {
            display,
            visible: Rect2D::new(q.x, q.y, q.width, q.height),
        }
    }

    pub fn to_pill_screen(self) -> PillScreen {
        PillScreen::new(
            rect2d_to_pill_rect(OverlayGeometry::frame(&self.display)),
            rect2d_to_pill_rect(self.visible),
        )
    }
}

/// Computed per-screen layout snapshot mirroring `Overlay.swift:OverlayRootView.body`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayScreenLayout {
    pub local_tip: Point2D,
    pub body_center: Point2D,
    pub on_this_screen: bool,
    pub owns_pill: bool,
    pub draws_pill: bool,
    pub capsule_here: bool,
    pub pill_center_local: Point2D,
    pub bubble_flipped: bool,
    pub bubble_center_local: Point2D,
    pub accessibility_hidden: bool,
}

impl OverlayScreenLayout {
    /// Whether this screen draws the pill (`OverlayRootView.drawsPill`).
    #[inline]
    pub const fn draws_pill(buddy_visible: bool, asking: bool, tip_near: bool, owns: bool) -> bool {
        PillPlacement::draws_pill(buddy_visible, asking, tip_near, owns)
    }

    /// Computes all per-screen layout positions for screen `index` in `screens`.
    pub fn compute(
        model: &OverlayBuddyState,
        origin: Point2D,
        size: Size2D,
        screens: &[PillScreen],
        index: usize,
        pill_size: Size2D,
    ) -> Self {
        let local = |p: Point2D| Point2D::new(p.x - origin.x, p.y - origin.y);
        let local_tip = local(model.pose.tip);
        let body_center = Point2D::new(
            local_tip.x + BUDDY_TIP_TO_CENTER.width,
            local_tip.y + BUDDY_TIP_TO_CENTER.height,
        );
        let screen_local_rect = Rect2D::from_origin_size(Point2D::ZERO, size);
        let on_this_screen = screen_local_rect
            .inset_by(-TIP_NEAR_PADDING, -TIP_NEAR_PADDING)
            .contains_point(local_tip);
        let owns_pill = PillPlacement::owner(point2d_to_pill_point(model.pose.tip), screens)
            .is_none_or(|owner| owner == index);
        let local_visible = screens
            .get(index)
            .map(|s| s.visible.offset_by(-origin.x, -origin.y))
            .unwrap_or_else(|| rect2d_to_pill_rect(screen_local_rect));
        let pill_center_local = pill_point_to_point2d(PillPlacement::center(
            point2d_to_pill_point(body_center),
            size2d_to_pill_size(pill_size),
            local_visible,
        ));
        let draws_pill = Self::draws_pill(
            model.visible,
            model.confirm.is_some(),
            on_this_screen,
            owns_pill,
        );
        let capsule_here = model
            .capsule_origin
            .is_some_and(|o| screen_local_rect.contains_point(local(o)));
        let bubble_flipped = body_center.x + 24.0 + 240.0 > size.width;
        let bubble_w = 264.0;
        let bubble_x = if bubble_flipped {
            body_center.x - 16.0 - bubble_w / 2.0
        } else {
            body_center.x + 16.0 + bubble_w / 2.0
        };
        let bubble_center_local = Point2D::new(bubble_x, body_center.y);
        Self {
            local_tip,
            body_center,
            on_this_screen,
            owns_pill,
            draws_pill,
            capsule_here,
            pill_center_local,
            bubble_flipped,
            bubble_center_local,
            accessibility_hidden: model.confirm.is_none(),
        }
    }
}

/// Multi-monitor frame-preference update guards mirroring `PillFrameKey`, `CapsuleFrameKey`,
/// and `StopFrameKey` `onPreferenceChange` handlers in `Overlay.swift` lines 182-198.
///
/// Ensures that a display that just handed the pill or capsule to another display never
/// overwrites the new display's click rect with `None`.
pub struct ScreenFramePreferences;

impl ScreenFramePreferences {
    /// Updates `model.stop_rect` from a screen-local frame (`None` / null clears only on the
    /// screen currently showing the pill or capsule).
    pub fn apply_stop_frame(
        model: &mut OverlayBuddyState,
        local_frame: Option<Rect2D>,
        screen_origin: Point2D,
        owns_pill: bool,
        capsule_here: bool,
    ) {
        let shows = if model.visible {
            owns_pill
        } else {
            capsule_here
        };
        match local_frame.filter(|r| !r.is_null()) {
            None => {
                if shows {
                    model.stop_rect = None;
                }
            }
            Some(r) => {
                model.stop_rect = Some(r.offset_by(screen_origin.x, screen_origin.y));
            }
        }
    }

    /// Updates `model.capsule_rect` from a screen-local frame (`None` / null clears only if
    /// `capsule_here` is true).
    pub fn apply_capsule_frame(
        model: &mut OverlayBuddyState,
        local_frame: Option<Rect2D>,
        screen_origin: Point2D,
        capsule_here: bool,
    ) {
        match local_frame.filter(|r| !r.is_null()) {
            None => {
                if capsule_here {
                    model.capsule_rect = None;
                }
            }
            Some(r) => {
                model.capsule_rect = Some(r.offset_by(screen_origin.x, screen_origin.y));
            }
        }
    }

    /// Updates `pill_size` and `model.pill_rect` from a screen-local frame (`None` / null
    /// clears only if `owns_pill` is true).
    pub fn apply_pill_frame(
        model: &mut OverlayBuddyState,
        pill_size: &mut Size2D,
        local_frame: Option<Rect2D>,
        screen_origin: Point2D,
        owns_pill: bool,
    ) {
        match local_frame.filter(|r| !r.is_null()) {
            None => {
                if owns_pill {
                    model.pill_rect = None;
                }
            }
            Some(r) => {
                *pill_size = r.size();
                model.pill_rect = Some(r.offset_by(screen_origin.x, screen_origin.y));
            }
        }
    }
}

/// Summary produced by one [`OverlayController::step`] tick.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayStepReport {
    /// Recommended interval (seconds) for the next frame tick (60 Hz / 12 Hz / 4 Hz).
    pub next_interval_secs: f64,
    /// Whether the pointer currently hovers over the clickable pill/capsule/stop rect.
    pub over_pill: bool,
    /// Active clickable pill/capsule/stop rect (including 2 pt slop) published to `OwnWindows`.
    pub pill_click_rect: Option<Rect2D>,
    /// Confirmation ID if a confirmation prompt timed out during this step.
    pub timed_out_confirm: Option<String>,
    /// Values published to [`IndicatorWatch`] on this step.
    pub indicator_acting: bool,
    pub indicator_shown: bool,
    /// Sub-step summary from the child [`DrawOverlayController`].
    pub draw_report: DrawStepReport,
}

/// Owns the per-display companion overlay panels and [`DrawOverlayController`], adapting
/// step cadence between 60 Hz, 12 Hz, and 4 Hz (`Overlay.swift:OverlayController`).
pub struct OverlayController {
    pub model: OverlayBuddyState,
    /// The drawing layer: shapes, ink, and answer cards.
    pub drawing: DrawOverlayController,
    panels: Vec<OverlayPanelState>,
    screen_frames: Vec<PillScreen>,
    capsule_placed_at: f64,
    last_pointer: Point2D,
    fast_until: f64,
    visible_to_capture: bool,
    current_interval: f64,
    stepping: bool,
    active: bool,
    last_observed_board_rev: u64,
    own_windows: OwnWindowsTarget,
    indicator_watch: Arc<IndicatorWatch>,
}

impl fmt::Debug for OverlayController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OverlayController")
            .field("active", &self.active)
            .field("panels", &self.panels.len())
            .field("visible_to_capture", &self.visible_to_capture)
            .field("current_interval", &self.current_interval)
            .field("drawing", &self.drawing)
            .finish()
    }
}

impl Default for OverlayController {
    fn default() -> Self {
        Self::new(OverlayBuddyState::new())
    }
}

impl OverlayController {
    /// Creates an overlay controller with an isolated [`OwnWindowsRegistry`] and [`IndicatorWatch`].
    pub fn new(model: OverlayBuddyState) -> Self {
        Self::with_dependencies(
            model,
            OwnWindowsTarget::isolated(),
            Arc::new(IndicatorWatch::new()),
        )
    }

    /// Creates an overlay controller wired to the process-wide [`OwnWindows::global`] registry.
    pub fn new_global(model: OverlayBuddyState, indicator_watch: Arc<IndicatorWatch>) -> Self {
        Self::with_dependencies(model, OwnWindowsTarget::Global, indicator_watch)
    }

    /// Creates an overlay controller sharing `own_windows` with its child [`DrawOverlayController`].
    pub fn with_dependencies(
        model: OverlayBuddyState,
        own_windows: OwnWindowsTarget,
        indicator_watch: Arc<IndicatorWatch>,
    ) -> Self {
        let drawing =
            DrawOverlayController::with_own_windows(DrawingStore::new(), own_windows.clone());
        let last_observed_board_rev = drawing.store.board_revision();
        Self {
            model,
            drawing,
            panels: Vec::new(),
            screen_frames: Vec::new(),
            capsule_placed_at: f64::NEG_INFINITY,
            last_pointer: Point2D::ZERO,
            fast_until: 0.0,
            visible_to_capture: false,
            current_interval: ACTIVE_INTERVAL_SECS,
            stepping: false,
            active: false,
            last_observed_board_rev,
            own_windows,
            indicator_watch,
        }
    }

    #[inline]
    pub fn own_windows(&self) -> &OwnWindowsRegistry {
        self.own_windows.registry()
    }

    #[inline]
    pub fn indicator_watch(&self) -> &IndicatorWatch {
        self.indicator_watch.as_ref()
    }

    #[inline]
    pub fn panels(&self) -> &[OverlayPanelState] {
        &self.panels
    }

    #[inline]
    pub fn panels_mut(&mut self) -> &mut [OverlayPanelState] {
        &mut self.panels
    }

    #[inline]
    pub fn screen_frames(&self) -> &[PillScreen] {
        &self.screen_frames
    }

    #[inline]
    pub fn visible_to_capture(&self) -> bool {
        self.visible_to_capture
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn current_interval(&self) -> f64 {
        self.current_interval
    }

    /// Overlay panel handles to exclude from capture by ID (`OverlayController.windowNumbers`).
    pub fn window_numbers(&self) -> Vec<WindowHandle> {
        self.panels.iter().map(|p| p.window_id).collect()
    }

    /// Controls whether the companion overlay appears in screen captures (default `false`).
    pub fn set_visible_to_capture(&mut self, on: bool) {
        self.visible_to_capture = on;
        let mode = if on {
            PanelSharingMode::ReadOnly
        } else {
            PanelSharingMode::None
        };
        for p in &mut self.panels {
            p.sharing = mode;
        }
    }

    /// Shows both the drawing layer and the companion overlay across `screens` and arms
    /// the 60 Hz step cadence (`OverlayController.show`).
    pub fn show(
        &mut self,
        screens: &[OverlayScreenSpec],
        main_height: f64,
        pointer: Point2D,
        alloc_overlay_hwnd: impl FnMut(&OverlayScreenSpec) -> WindowHandle,
        alloc_draw_hwnd: impl FnMut(&DisplayGeometry) -> WindowHandle,
    ) {
        let displays: Vec<DisplayGeometry> = screens.iter().map(|s| s.display).collect();
        self.drawing.show(displays, main_height, alloc_draw_hwnd);
        self.rebuild(screens, alloc_overlay_hwnd);
        self.start_stepping(pointer);
    }

    /// Rebuilds both layers after a display configuration change (mirrors the
    /// `didChangeScreenParametersNotification` observer in `OverlayController.show`).
    pub fn handle_screen_parameters_changed(
        &mut self,
        screens: &[OverlayScreenSpec],
        main_height: f64,
        alloc_overlay_hwnd: impl FnMut(&OverlayScreenSpec) -> WindowHandle,
        alloc_draw_hwnd: impl FnMut(&DisplayGeometry) -> WindowHandle,
    ) {
        let displays: Vec<DisplayGeometry> = screens.iter().map(|s| s.display).collect();
        self.drawing.rebuild(displays, main_height, alloc_draw_hwnd);
        self.rebuild(screens, alloc_overlay_hwnd);
    }

    /// Hides the overlay and drawing panels and clears pill/drawing click rects
    /// (`OverlayController.hide`).
    pub fn hide(&mut self) {
        self.active = false;
        for p in &mut self.panels {
            p.is_visible = false;
        }
        self.own_windows
            .registry()
            .set_pill_taking_clicks(std::iter::empty());
        self.drawing.hide();
    }

    /// Rebuilds per-display overlay panels (`OverlayController.rebuild`).
    pub fn rebuild(
        &mut self,
        screens: &[OverlayScreenSpec],
        mut alloc_hwnd: impl FnMut(&OverlayScreenSpec) -> WindowHandle,
    ) {
        let reg = self.own_windows.registry();
        for p in &mut self.panels {
            p.is_visible = false;
            reg.set_ignores_mouse_events(p.window_id, false);
            reg.unregister_window(p.window_id);
        }
        self.screen_frames = screens
            .iter()
            .copied()
            .map(OverlayScreenSpec::to_pill_screen)
            .collect();
        let mode = if self.visible_to_capture {
            PanelSharingMode::ReadOnly
        } else {
            PanelSharingMode::None
        };
        self.panels = screens
            .iter()
            .map(|spec| {
                let hwnd = alloc_hwnd(spec);
                let mut panel = OverlayPanelState::new(
                    hwnd,
                    spec.display.id,
                    OverlayGeometry::frame(&spec.display),
                );
                panel.sharing = mode;
                reg.register_window(hwnd, OwnWindowRole::Overlay, panel.ignores_mouse_events);
                panel
            })
            .collect();
    }

    /// Initializes adaptive timer state (`OverlayController.startStepping`).
    pub fn start_stepping(&mut self, pointer: Point2D) {
        self.last_pointer = pointer;
        self.fast_until = 0.0;
        self.current_interval = ACTIVE_INTERVAL_SECS;
        self.active = true;
    }

    /// 60 Hz while animating (`fast`), otherwise 12 Hz idle breath when visible, or 4 Hz
    /// when hidden (`OverlayController.stepInterval(visible:fast:)`).
    pub const fn step_interval(visible: bool, fast: bool) -> f64 {
        if fast {
            ACTIVE_INTERVAL_SECS
        } else if visible {
            IDLE_VISIBLE_INTERVAL_SECS
        } else {
            IDLE_HIDDEN_INTERVAL_SECS
        }
    }

    /// Computes the next frame interval at timestamp `now` (`OverlayController.nextInterval`).
    pub fn next_interval(&self, now: f64) -> f64 {
        if self.model.wants_fast_steps() {
            return ACTIVE_INTERVAL_SECS;
        }
        let visible = self.model.visible;
        let fast = (visible && now < self.fast_until) || !self.drawing.store.items().is_empty();
        Self::step_interval(visible, fast)
    }

    /// Returns `true` when an idle timer (12 Hz or 4 Hz) should wake immediately to 60 Hz
    /// because companion animations started or the drawing board changed
    /// (mirrors the Combine `idleWake` subscription in `OverlayController.schedule`).
    pub fn should_wake_from_idle(&self) -> bool {
        if !self.active || self.stepping || self.current_interval == ACTIVE_INTERVAL_SECS {
            return false;
        }
        self.model.wants_fast_steps()
            || self.drawing.store.board_revision() != self.last_observed_board_rev
            || !self.drawing.store.items().is_empty()
    }

    /// The clickable rectangle (global points, padded outward by 2 pt) for click-through
    /// routing (`OverlayController.clickRect`).
    ///
    /// - Companion on: entire pill.
    /// - Companion off: only the capsule's Stop button, except confirmations take the whole capsule.
    /// - Status pill yields (`None`) while SkyStrike posts clicks; confirmations never yield.
    pub fn click_rect(
        companion_on: bool,
        confirm_pending: bool,
        yields: bool,
        pill: Option<Rect2D>,
        capsule: Option<Rect2D>,
        stop: Option<Rect2D>,
    ) -> Option<Rect2D> {
        if yields && !confirm_pending {
            return None;
        }
        let r = if companion_on {
            pill
        } else if confirm_pending {
            capsule
        } else {
            stop
        };
        r.map(|rect| rect.inset_by(-PILL_CLICK_SLOP_PT, -PILL_CLICK_SLOP_PT))
    }

    /// Positions the fixed escape capsule next to `front_window` at most twice a second
    /// when the companion is hidden (`OverlayController.placeCapsule(now:)`).
    pub fn place_capsule(&mut self, now: f64, front_window: Option<Rect2D>, pointer: Point2D) {
        if self.model.visible || self.model.indicator_kind() != IndicatorKind::Capsule {
            if self.model.capsule_origin.is_some() {
                self.model.capsule_origin = None;
            }
            self.model.capsule_rect = None;
            if !self.model.visible {
                self.model.stop_rect = None;
            }
            self.capsule_placed_at = f64::NEG_INFINITY;
            return;
        }
        if now - self.capsule_placed_at < CAPSULE_REPLACE_INTERVAL_SECS
            && self.model.capsule_origin.is_some()
        {
            return;
        }
        self.capsule_placed_at = now;
        let anchor = front_window.map(|f| f.center()).unwrap_or(pointer);
        let Some(screen_idx) =
            PillPlacement::owner(point2d_to_pill_point(anchor), &self.screen_frames)
        else {
            return;
        };
        let screen = self.screen_frames[screen_idx];
        let size = self
            .model
            .capsule_rect
            .map(|r| Vec2::new(r.width as f32, r.height as f32))
            .unwrap_or_else(|| {
                Vec2::new(
                    DEFAULT_PILL_SIZE.width as f32,
                    DEFAULT_PILL_SIZE.height as f32,
                )
            });
        let intersecting_front = front_window
            .filter(|&f| screen.bounds.intersects(rect2d_to_pill_rect(f)))
            .map(rect2d_to_egui_rect);
        let origin_pos = ActivityIndicator::capsule_origin(
            size,
            intersecting_front,
            pill_rect_to_egui_rect(screen.visible),
        );
        let origin = Point2D::new(f64::from(origin_pos.x), f64::from(origin_pos.y));
        if self.model.capsule_origin != Some(origin) {
            self.model.capsule_origin = Some(origin);
        }
    }

    /// Returns `true` when the active pill or capsule is visibly ordered in, opaque enough,
    /// and unoccluded on its owning display (`OverlayController.indicatorSeen`).
    pub fn indicator_seen(&self) -> bool {
        let Some(r) = (if self.model.visible {
            self.model.pill_rect
        } else {
            self.model.capsule_rect
        }) else {
            return false;
        };
        let mid = point2d_to_pill_point(r.center());
        let Some(i) = PillPlacement::owner(mid, &self.screen_frames) else {
            return false;
        };
        let Some(p) = self.panels.get(i) else {
            return false;
        };
        ActivityIndicator::seen(&IndicatorSeen::new(
            p.is_visible,
            p.alpha_value,
            p.occlusion_visible,
            true,
        ))
    }

    /// Runs one overlay frame (`OverlayController.step`).
    pub fn step(
        &mut self,
        pointer: Point2D,
        now: f64,
        front_window: Option<Rect2D>,
    ) -> OverlayStepReport {
        self.stepping = true;

        // Pointer movement wakes the 60 Hz spring follow.
        let wake_threshold_sq = MOTION_WAKE_THRESHOLD_PT * MOTION_WAKE_THRESHOLD_PT;
        let pdx = pointer.x - self.last_pointer.x;
        let pdy = pointer.y - self.last_pointer.y;
        if pdx * pdx + pdy * pdy > wake_threshold_sq {
            self.fast_until = now + FAST_WAKE_DURATION_SECS;
        }
        self.last_pointer = pointer;

        let old_tip = self.model.pose.tip;
        let timed_out_confirm = self.model.advance(pointer, now);
        let new_tip = self.model.pose.tip;
        let tdx = new_tip.x - old_tip.x;
        let tdy = new_tip.y - old_tip.y;
        if tdx * tdx + tdy * tdy > wake_threshold_sq {
            self.fast_until = now + FAST_WAKE_DURATION_SECS;
        }

        let pose_time = self.model.pose.time;
        let draw_report = self.drawing.step(pointer, pose_time);
        self.place_capsule(pose_time, front_window, pointer);

        let yields = self.own_windows.registry().pill_yields();
        let pill_click_rect = Self::click_rect(
            self.model.visible,
            self.model.confirm.is_some(),
            yields,
            self.model.pill_rect,
            self.model.capsule_rect,
            self.model.stop_rect,
        );
        self.own_windows
            .registry()
            .set_pill_taking_clicks(pill_click_rect.map(rect2d_to_screen_rect));

        let over_pill = pill_click_rect.is_some_and(|r| r.contains_point(pointer));
        self.model.pointer_polled(over_pill, now);

        let reg = self.own_windows.registry();
        for p in &mut self.panels {
            if p.ignores_mouse_events == over_pill {
                p.ignores_mouse_events = !over_pill;
                reg.set_ignores_mouse_events(p.window_id, p.ignores_mouse_events);
            }
        }

        let indicator_acting =
            ActivityIndicator::acting(self.model.state) || self.model.confirm.is_some();
        let indicator_shown = self.indicator_seen();
        self.indicator_watch
            .publish(indicator_acting, indicator_shown, now);

        self.stepping = false;
        let next_interval_secs = self.next_interval(now);
        self.current_interval = next_interval_secs;
        self.last_observed_board_rev = self.drawing.store.board_revision();

        OverlayStepReport {
            next_interval_secs,
            over_pill,
            pill_click_rect,
            timed_out_confirm,
            indicator_acting,
            indicator_shown,
            draw_report,
        }
    }
}

// ---------------------------------------------------------------------------
// Part 5: egui InkLayer, Trail & Ripple Renderers (Overlay.swift lines 115-273)
// ---------------------------------------------------------------------------

/// Paints all [`OverlayInk`] items for one screen using `egui::Painter`
/// (clean-room port of `Overlay.swift:InkLayer`).
///
/// Shapes other than `Label` honor their optional `clip` rects (target app windows);
/// labels are unclipped so callouts next to a window edge stay readable.
pub fn paint_ink_layer(
    painter: &egui::Painter,
    inks: &[OverlayInk],
    origin: Point2D,
    canvas_size: Size2D,
    time: f64,
) {
    let base_clip = painter.clip_rect();
    for ink in inks {
        let alpha = ink.opacity(time);
        if alpha <= 0.001 {
            continue;
        }
        let color = color32_with_alpha_factor(ink.color32(), alpha);
        let local_rect = ink.rect.offset_by(-origin.x, -origin.y);

        if ink.shape != OverlayInkShape::Label
            && let Some(clips) = ink.clip.as_deref()
        {
            for &clip_world in clips {
                let clip_local = rect2d_to_egui_rect(clip_world.offset_by(-origin.x, -origin.y));
                let clipped = base_clip.intersect(clip_local);
                if clipped.width() > 0.0 && clipped.height() > 0.0 {
                    let sub = painter.with_clip_rect(clipped);
                    paint_single_ink(&sub, ink, local_rect, origin, canvas_size, color, alpha);
                }
            }
        } else {
            paint_single_ink(painter, ink, local_rect, origin, canvas_size, color, alpha);
        }
    }
}

fn paint_single_ink(
    painter: &egui::Painter,
    ink: &OverlayInk,
    local_rect: Rect2D,
    origin: Point2D,
    canvas_size: Size2D,
    color: Color32,
    alpha: f64,
) {
    let egui_rect = rect2d_to_egui_rect(local_rect);
    match ink.shape {
        OverlayInkShape::Circle => {
            let pts: Vec<Pos2> = DrawGeometry::ellipse_points(local_rect, 48)
                .into_iter()
                .map(|p| Pos2::new(p.x as f32, p.y as f32))
                .collect();
            painter.add(Shape::closed_line(pts, Stroke::new(3.0, color)));
        }
        OverlayInkShape::Highlight => {
            let expanded = egui_rect.expand(3.0);
            let fill = color32_with_alpha_factor(ink.color32(), alpha * 0.14);
            painter.rect_filled(expanded, CornerRadius::same(6), fill);
            painter.rect_stroke(
                expanded,
                CornerRadius::same(6),
                Stroke::new(2.5, color),
                StrokeKind::Middle,
            );
        }
        OverlayInkShape::Arrow => {
            let Some(end_global) = ink.end else {
                return;
            };
            let end_local = Point2D::new(end_global.x - origin.x, end_global.y - origin.y);
            let geom = ink_arrow_geometry(local_rect.origin(), end_local);
            painter.line_segment(
                [
                    Pos2::new(geom.start.x as f32, geom.start.y as f32),
                    Pos2::new(geom.shaft_end.x as f32, geom.shaft_end.y as f32),
                ],
                Stroke::new(3.0, color),
            );
            painter.add(Shape::convex_polygon(
                vec![
                    Pos2::new(geom.tip.x as f32, geom.tip.y as f32),
                    Pos2::new(geom.left_wing.x as f32, geom.left_wing.y as f32),
                    Pos2::new(geom.right_wing.x as f32, geom.right_wing.y as f32),
                ],
                color,
                Stroke::NONE,
            ));
        }
        OverlayInkShape::Label => {
            let text = ink.text.as_deref().unwrap_or("");
            if text.is_empty() {
                return;
            }
            let measured = DrawOverlayMetrics::text_size(text, 13.5, 280.0);
            let box_rect = ink_label_box(measured, local_rect, canvas_size);
            let egui_box = rect2d_to_egui_rect(box_rect);
            let radius = (box_rect.height * 0.5).round().clamp(0.0, 255.0) as u8;
            painter.rect_filled(egui_box, CornerRadius::same(radius), color);
            let text_color = color32_with_alpha_factor(Color32::WHITE, alpha);
            painter.text(
                egui_box.center(),
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(13.5),
                text_color,
            );
        }
        OverlayInkShape::Text => {
            let text = ink.text.as_deref().unwrap_or("");
            if !text.is_empty() {
                painter.text(
                    egui_rect.center(),
                    Align2::CENTER_CENTER,
                    text,
                    FontId::proportional(14.0),
                    color,
                );
            }
        }
        OverlayInkShape::Rect => {
            paint_dashed_rect(painter, egui_rect, 6.0, 4.0, Stroke::new(2.0, color));
        }
    }
}

fn paint_dashed_rect(
    painter: &egui::Painter,
    rect: egui::Rect,
    dash: f32,
    gap: f32,
    stroke: Stroke,
) {
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.right_bottom(),
        rect.left_bottom(),
    ];
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        let delta = b - a;
        let len = delta.length();
        if len <= f32::EPSILON {
            continue;
        }
        let dir = delta / len;
        let mut cursor = 0.0_f32;
        while cursor < len {
            let seg_end = (cursor + dash).min(len);
            painter.line_segment([a + dir * cursor, a + dir * seg_end], stroke);
            cursor += dash + gap;
        }
    }
}

/// Paints the companion's flight motion trail and click landing ripple on one screen
/// (`Overlay.swift:OverlayRootView` lines 116-134).
pub fn paint_overlay_trail_and_ripple(
    painter: &egui::Painter,
    model: &OverlayBuddyState,
    origin: Point2D,
    accent: Color32,
) {
    if !model.pose.trail.is_empty() && !model.reduce_motion {
        for dot in &model.pose.trail {
            let center = Pos2::new(
                (dot.point.x - origin.x) as f32,
                (dot.point.y - origin.y) as f32,
            );
            let radius = (dot.size * 0.5) as f32;
            let fill = color32_with_alpha_factor(accent, dot.alpha);
            painter.circle_filled(center, radius, fill);
        }
    }
    if let Some(ripple) = model.ripple {
        let (scale, opacity) = ripple.scale_and_opacity(model.pose.time);
        if opacity > 0.001 {
            let center = Pos2::new(
                (ripple.point.x - origin.x) as f32,
                (ripple.point.y - origin.y) as f32,
            );
            let radius = (13.0 * scale) as f32;
            let stroke_color = color32_with_alpha_factor(accent, opacity);
            painter.circle_stroke(center, radius, Stroke::new(2.0, stroke_color));
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::ff_draw_geom::DrawSpec;
    use skystrike_win::ff_event_poster::SKYSTRIKE_EVENT_TAG;

    fn display(id: u32, x: f64, y: f64, w: f64, h: f64) -> DisplayGeometry {
        DisplayGeometry::new(id, x, y, w, h, 2.0)
    }

    fn box_item(
        id: &str,
        name: Option<&str>,
        rect: Rect2D,
        start: f64,
        keep: bool,
        window: Option<u32>,
    ) -> DrawItem {
        let mut spec = DrawSpec::new(DrawShape::Box);
        spec.id = name.map(str::to_string);
        spec.keep = keep;
        DrawItem::new(
            id,
            spec,
            DrawPlacement::new(rect),
            start,
            draw_limits::LIFE_SECS,
            0.45,
            window,
            false,
        )
    }

    fn card_item(id: &str, shape: DrawShape, anchor: Point2D, start: f64) -> DrawItem {
        let mut spec = DrawSpec::new(shape);
        spec.text = Some("Answer body".to_string());
        DrawItem::new(
            id,
            spec,
            DrawPlacement::with_points_and_anchor(
                Rect2D::from_origin_size(anchor, Size2D::ZERO),
                Vec::new(),
                anchor,
            ),
            start,
            draw_limits::LIFE_SECS,
            0.0,
            None,
            false,
        )
    }

    // -- DrawingStore tests --

    #[test]
    fn drawing_store_paused_refuses_add_and_emits_events() {
        let mut store = DrawingStore::new();
        store
            .add(
                box_item(
                    "1",
                    Some("target"),
                    Rect2D::new(10.0, 10.0, 100.0, 60.0),
                    1.0,
                    true,
                    None,
                ),
                None,
                1.0,
            )
            .expect("add while active");
        assert_eq!(store.items().len(), 1);

        store.set_paused(true);
        assert!(store.paused());
        assert!(store.items().is_empty());
        // Pausing clears silently without emitting Cleared, then emits Paused.
        let events = store.drain_events();
        assert_eq!(
            events,
            vec![DrawEvent::new(DrawEventKind::Paused, Vec::new(), true)]
        );

        let err = store
            .add(
                box_item(
                    "2",
                    None,
                    Rect2D::new(0.0, 0.0, 50.0, 50.0),
                    2.0,
                    false,
                    None,
                ),
                None,
                2.0,
            )
            .unwrap_err();
        assert!(err.to_string().contains("draw_paused"));

        // Redundant set_paused(true) is a no-op.
        store.set_paused(true);
        assert!(store.drain_events().is_empty());

        store.set_paused(false);
        assert_eq!(
            store.drain_events(),
            vec![DrawEvent::new(DrawEventKind::Resumed, Vec::new(), true)]
        );
    }

    #[test]
    fn drawing_store_move_settlement_debounces_named_and_unnamed() {
        let mut store = DrawingStore::new();
        store
            .add(
                box_item(
                    "a",
                    Some("btn"),
                    Rect2D::new(20.0, 20.0, 80.0, 40.0),
                    0.0,
                    true,
                    Some(7),
                ),
                None,
                0.0,
            )
            .unwrap();
        store
            .add(
                box_item(
                    "b",
                    None,
                    Rect2D::new(120.0, 20.0, 80.0, 40.0),
                    0.0,
                    true,
                    Some(7),
                ),
                None,
                0.0,
            )
            .unwrap();

        // Repeated drag ticks before settle should not emit yet.
        store.move_window(7, 10.0, 5.0, 1.0);
        store.tick(1.3);
        assert!(store.drain_events().is_empty());

        // Another drag tick resets the settle clock.
        store.move_window(7, 4.0, 2.0, 1.4);
        store.tick(1.8);
        assert!(store.drain_events().is_empty());

        // Once 0.5 s elapses after last move (1.4 + 0.5 = 1.9), both named & unnamed settle once.
        store.tick(1.95);
        let events = store.drain_events();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0],
            DrawEvent::new(DrawEventKind::Moved, vec!["btn".to_string()], false)
        );
        assert_eq!(
            events[1],
            DrawEvent::new(DrawEventKind::Moved, Vec::new(), false)
        );

        // Subsequent tick emits nothing more.
        store.tick(2.5);
        assert!(store.drain_events().is_empty());
    }

    #[test]
    fn drawing_store_tick_expiry_prunes_elements_cards_and_hover() {
        let mut store = DrawingStore::new();
        let item = box_item(
            "exp1",
            Some("temp"),
            Rect2D::new(10.0, 10.0, 60.0, 40.0),
            0.0,
            false,
            None,
        );
        store
            .add(item, Some(TrackedElementRef::new("#3", Some(42))), 0.0)
            .unwrap();
        store
            .card_frames
            .insert("exp1".to_string(), Rect2D::new(10.0, 10.0, 60.0, 40.0));
        store.set_hover(Some("exp1".to_string()));

        // Expires at start (0) + draw_time (0.45) + life (6.0) + fade_out (0.8) = 7.25.
        store.tick(7.5);
        assert!(store.items().is_empty());
        assert!(store.elements.is_empty());
        assert!(store.card_frames.is_empty());
        assert_eq!(store.hover(), None);
    }

    #[test]
    fn drawing_store_clear_by_user_vs_model_and_dismiss_window() {
        let mut store = DrawingStore::new();
        store
            .add(
                box_item(
                    "1",
                    Some("first"),
                    Rect2D::new(0.0, 0.0, 50.0, 50.0),
                    0.0,
                    true,
                    Some(9),
                ),
                None,
                0.0,
            )
            .unwrap();
        store
            .add(
                box_item(
                    "2",
                    Some("second"),
                    Rect2D::new(60.0, 0.0, 50.0, 50.0),
                    0.0,
                    true,
                    Some(9),
                ),
                None,
                0.0,
            )
            .unwrap();

        assert_eq!(store.dismiss_window(9, true), 2);
        assert_eq!(
            store.drain_events(),
            vec![DrawEvent::new(
                DrawEventKind::Dismissed,
                vec!["first".to_string(), "second".to_string()],
                true
            )]
        );

        store
            .add(
                box_item(
                    "3",
                    Some("third"),
                    Rect2D::new(0.0, 0.0, 40.0, 40.0),
                    1.0,
                    true,
                    None,
                ),
                None,
                1.0,
            )
            .unwrap();
        assert_eq!(store.clear(false), 1);
        assert!(store.drain_events().is_empty());

        store
            .add(
                box_item(
                    "4",
                    Some("fourth"),
                    Rect2D::new(0.0, 0.0, 40.0, 40.0),
                    2.0,
                    true,
                    None,
                ),
                None,
                2.0,
            )
            .unwrap();
        assert_eq!(store.clear(true), 1);
        assert_eq!(
            store.drain_events(),
            vec![DrawEvent::new(
                DrawEventKind::Cleared,
                vec!["fourth".to_string()],
                true
            )]
        );
    }

    // -- DrawHitTest tests --

    #[test]
    fn hit_test_box_outline_hits_while_interior_is_click_through() {
        let item = box_item(
            "box1",
            None,
            Rect2D::new(100.0, 100.0, 200.0, 120.0),
            0.0,
            true,
            None,
        );
        let items = vec![item];
        let cards = HashMap::new();
        let bounds = |_| Some(Rect2D::new(0.0, 0.0, 1920.0, 1080.0));

        // Center of the box is far from its outline -> click-through.
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(200.0, 160.0),
                &items,
                &cards,
                None,
                1.0,
                bounds
            ),
            None
        );
        // On top edge -> hits shape.
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(200.0, 100.0),
                &items,
                &cards,
                None,
                1.0,
                bounds
            ),
            Some(DrawHit::Shape("box1".to_string()))
        );
        // 5 pt inside top edge (half_band = 6.0 for 3 pt stroke) -> hits shape.
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(200.0, 105.0),
                &items,
                &cards,
                None,
                1.0,
                bounds
            ),
            Some(DrawHit::Shape("box1".to_string()))
        );
        // Close button wins when item is hovered (top-right corner (300, 100)).
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(300.0, 100.0),
                &items,
                &cards,
                Some("box1"),
                1.0,
                bounds
            ),
            Some(DrawHit::Close("box1".to_string()))
        );
    }

    #[test]
    fn hit_test_respects_opacity_threshold_cards_and_solids() {
        let mut step_spec = DrawSpec::new(DrawShape::Step);
        step_spec.step = Some(1);
        step_spec.text = Some("Click Save".to_string());
        let step_item = DrawItem::new(
            "step1",
            step_spec,
            DrawPlacement::with_points_and_anchor(
                Rect2D::new(400.0, 200.0, 0.0, 0.0),
                Vec::new(),
                Point2D::new(400.0, 200.0),
            ),
            0.0,
            1.0,
            0.0,
            None,
            false,
        );
        let card = card_item("ans1", DrawShape::Answer, Point2D::new(50.0, 50.0), 0.0);
        let items = vec![step_item, card];
        let mut cards = HashMap::new();
        cards.insert("ans1".to_string(), Rect2D::new(20.0, 20.0, 300.0, 120.0));
        let bounds = |_| Some(Rect2D::new(0.0, 0.0, 1920.0, 1080.0));

        // Card hit anywhere inside its frame.
        assert_eq!(
            DrawHitTest::hit(Point2D::new(150.0, 80.0), &items, &cards, None, 0.5, bounds),
            Some(DrawHit::Card("ans1".to_string()))
        );
        // Step badge hit at anchor while opaque.
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(400.0, 200.0),
                &items,
                &cards,
                None,
                0.5,
                bounds
            ),
            Some(DrawHit::Shape("step1".to_string()))
        );
        // Once step faded below opacity 0.3 (at t = 1.0 + 0.8 - 0.2 = 1.6 -> opacity 0.25), ignored.
        assert_eq!(
            DrawHitTest::hit(
                Point2D::new(400.0, 200.0),
                &items,
                &cards,
                None,
                1.6,
                bounds
            ),
            None
        );
    }

    #[test]
    fn hit_test_curved_arrow_and_marker_band() {
        let mut arrow_spec = DrawSpec::new(DrawShape::Arrow);
        arrow_spec.straight = false;
        let a = Point2D::new(100.0, 300.0);
        let b = Point2D::new(300.0, 300.0);
        let arrow = DrawItem::new(
            "arr1",
            arrow_spec,
            DrawPlacement::with_points(Rect2D::new(100.0, 250.0, 200.0, 50.0), vec![a, b]),
            0.0,
            6.0,
            0.0,
            None,
            false,
        );
        // Midpoint of straight chord is at (200, 300), but curved arrow bends upward by 40 pt -> control (200, 260), apex at (200, 280).
        assert!(!DrawHitTest::hits_stroked_path(
            &arrow,
            Point2D::new(200.0, 300.0)
        ));
        assert!(DrawHitTest::hits_stroked_path(
            &arrow,
            Point2D::new(200.0, 280.0)
        ));

        let marker_spec = DrawSpec::new(DrawShape::Marker); // default width 16 -> band 24 -> half_band 12
        let marker = DrawItem::new(
            "m1",
            marker_spec,
            DrawPlacement::with_points(
                Rect2D::new(10.0, 10.0, 100.0, 1.0),
                vec![Point2D::new(10.0, 10.0), Point2D::new(110.0, 10.0)],
            ),
            0.0,
            6.0,
            0.0,
            None,
            false,
        );
        assert!(DrawHitTest::hits_stroked_path(
            &marker,
            Point2D::new(50.0, 21.0)
        ));
        assert!(!DrawHitTest::hits_stroked_path(
            &marker,
            Point2D::new(50.0, 25.0)
        ));
    }

    // -- DrawOverlayController & SecureFields tests --

    #[test]
    fn draw_overlay_controller_clicks_menu_and_own_windows() {
        let mut ctrl = DrawOverlayController::new(DrawingStore::new());
        let d1 = display(1, 0.0, 0.0, 1440.0, 900.0);
        let d2 = display(2, 1440.0, 0.0, 1920.0, 1080.0);
        let mut next_hwnd = 100isize;
        ctrl.show(vec![d1, d2], 900.0, |_| {
            next_hwnd += 1;
            next_hwnd
        });
        assert_eq!(ctrl.window_handles(), vec![101, 102]);
        assert!(ctrl.own_windows().snapshot().draw_layer().visible);
        assert_eq!(ctrl.windows_changed_seq(), 1);

        ctrl.set_visible_to_model(false);
        assert!(!ctrl.own_windows().snapshot().draw_layer().visible);
        assert_eq!(ctrl.panels()[0].sharing, PanelSharingMode::None);
        assert_eq!(ctrl.windows_changed_seq(), 2);

        ctrl.store
            .add(
                box_item(
                    "b1",
                    Some("hero"),
                    Rect2D::new(100.0, 100.0, 120.0, 80.0),
                    0.0,
                    true,
                    Some(55),
                ),
                None,
                0.0,
            )
            .unwrap();

        // Pointer over top edge on display 1 makes panel 1 interactive, panel 2 stays click-through.
        let report = ctrl.step(Point2D::new(150.0, 100.0), 1.0);
        assert_eq!(report.hover.as_deref(), Some("b1"));
        assert!(!ctrl.panels()[0].ignores_mouse_events);
        assert!(ctrl.panels()[1].ignores_mouse_events);
        assert!(ctrl.own_windows().snapshot().is_click_through(102));
        assert!(!ctrl.own_windows().snapshot().is_click_through(101));

        // Right-click produces a 3-item menu including window erase.
        let outcome = ctrl.handle_mouse_event(DrawMouseEvent::right(Point2D::new(150.0, 100.0)));
        let DrawClickOutcome::ShowMenu(menu) = outcome else {
            panic!("expected context menu");
        };
        assert_eq!(menu.len(), 3);
        assert_eq!(
            menu[1].action,
            DrawContextMenuAction::EraseWindowDrawings(55)
        );

        // Left-click dismisses the shape immediately.
        let left = ctrl.handle_mouse_event(DrawMouseEvent::left(Point2D::new(150.0, 100.0)));
        assert_eq!(left, DrawClickOutcome::Dismissed("b1".to_string()));
        assert!(ctrl.store.items().is_empty());
    }

    #[test]
    fn draw_overlay_controller_window_and_element_tracking() {
        let mut ctrl = DrawOverlayController::new(DrawingStore::new());
        ctrl.show(vec![display(1, 0.0, 0.0, 1920.0, 1080.0)], 1080.0, |_| 201);

        // Window-tracked box + element-tracked box.
        ctrl.store
            .add(
                box_item(
                    "wbox",
                    Some("win"),
                    Rect2D::new(50.0, 50.0, 100.0, 40.0),
                    0.0,
                    true,
                    Some(10),
                ),
                None,
                0.0,
            )
            .unwrap();
        let mut el_spec = DrawSpec::new(DrawShape::Box);
        el_spec.id = Some("el".to_string());
        el_spec.keep = true;
        el_spec.element = Some(1);
        let el_item = DrawItem::new(
            "ebox",
            el_spec,
            DrawPlacement::new(Rect2D::new(200.0, 200.0, 80.0, 30.0)),
            0.0,
            6.0,
            0.0,
            Some(10),
            true,
        );
        ctrl.store
            .add(el_item, Some(TrackedElementRef::new("#1", Some(99))), 0.0)
            .unwrap();

        ctrl.anchor_window(10, Point2D::new(0.0, 0.0));
        let query = ctrl.begin_track().expect("track starts");
        assert_eq!(query.windows, vec![10]);
        assert_eq!(query.elements.len(), 1);
        assert!(ctrl.begin_track().is_none(), "re-entrant track blocked");

        // First element observation records baseline without moving; window moves by (20, 10).
        ctrl.apply_tracking(
            &[(10, Some(Point2D::new(20.0, 10.0)))],
            &[(
                "ebox".to_string(),
                Some(Rect2D::new(200.0, 200.0, 80.0, 30.0)),
            )],
            1.0,
        );
        assert_eq!(ctrl.store.items()[0].place.rect.x, 70.0);
        assert_eq!(ctrl.store.items()[0].place.rect.y, 60.0);

        // Element moves by > 1 pt -> re-placed; sub-pixel window jitter (0.3 pt) ignored.
        ctrl.apply_tracking(
            &[(10, Some(Point2D::new(20.3, 10.2)))],
            &[(
                "ebox".to_string(),
                Some(Rect2D::new(250.0, 240.0, 90.0, 30.0)),
            )],
            1.2,
        );
        assert_eq!(ctrl.store.items()[0].place.rect.x, 70.0);
        assert_eq!(ctrl.store.items()[1].place.rect.x, 246.0); // box pads element by 4 pt

        // Closed window dismisses its drawings.
        ctrl.apply_tracking(&[(10, None)], &[], 1.5);
        assert!(ctrl.store.items().is_empty());
    }

    #[test]
    fn window_at_filters_own_pid_layer_and_alpha() {
        let z = vec![
            WindowListEntry {
                id: 1,
                owner_pid: 999, // own pid
                layer: 0,
                alpha: 1.0,
                is_onscreen: true,
                bounds: Rect2D::new(0.0, 0.0, 500.0, 500.0),
            },
            WindowListEntry {
                id: 2,
                owner_pid: 42,
                layer: 25, // non-normal layer
                alpha: 1.0,
                is_onscreen: true,
                bounds: Rect2D::new(0.0, 0.0, 500.0, 500.0),
            },
            WindowListEntry {
                id: 3,
                owner_pid: 42,
                layer: 0,
                alpha: 0.0, // invisible
                is_onscreen: true,
                bounds: Rect2D::new(0.0, 0.0, 500.0, 500.0),
            },
            WindowListEntry {
                id: 4,
                owner_pid: 42,
                layer: 0,
                alpha: 1.0,
                is_onscreen: true,
                bounds: Rect2D::new(10.0, 20.0, 300.0, 200.0),
            },
        ];
        let found = DrawOverlayController::window_at(Point2D::new(50.0, 50.0), &z, 999).unwrap();
        assert_eq!(
            found,
            WindowAtPoint {
                id: 4,
                origin: Point2D::new(10.0, 20.0),
                pid: 42,
            }
        );
        assert_eq!(
            DrawOverlayController::origin_of(4, &z),
            Some(Point2D::new(10.0, 20.0))
        );
    }

    #[test]
    fn secure_fields_skips_children_and_detects_coverage() {
        let tree = vec![SecureFieldNode::container(vec![
            SecureFieldNode {
                is_secure: true,
                frame: Some(Rect2D::new(100.0, 200.0, 220.0, 32.0)),
                children: vec![SecureFieldNode::secure(Some(Rect2D::new(
                    999.0, 999.0, 10.0, 10.0,
                )))],
            },
            SecureFieldNode::secure(Some(Rect2D::new(400.0, 200.0, 120.0, 28.0))),
        ])];
        let rects = SecureFields::rects_from_roots(&tree, SECURE_FIELDS_MAX_NODES);
        // Should collect both top-level secure fields and NEVER descend into the first's child.
        assert_eq!(rects.len(), 2);
        assert!(!rects.contains(&Rect2D::new(999.0, 999.0, 10.0, 10.0)));

        // A box 2 pt away from the password field still triggers the 4 pt pad.
        let near_box = DrawPlacement::new(Rect2D::new(100.0, 168.0, 100.0, 30.0));
        assert!(SecureFields::covers(&near_box, DrawShape::Box, &rects));

        // A label anchored well away does not cover any password field.
        let far_label = DrawPlacement::with_points_and_anchor(
            Rect2D::new(10.0, 10.0, 1.0, 1.0),
            Vec::new(),
            Point2D::new(10.0, 10.0),
        );
        assert!(!SecureFields::covers(&far_label, DrawShape::Label, &rects));
    }

    #[test]
    fn item_touches_display_handles_unanchored_answers_and_padded_shapes() {
        let d1 = display(1, 0.0, 0.0, 1440.0, 900.0);
        let d2 = display(2, 1440.0, 0.0, 1920.0, 1080.0);
        let displays = [d1, d2];
        let ans = card_item("a1", DrawShape::Answer, Point2D::ZERO, 0.0);
        // Pointer on display 2 -> unanchored answer belongs to display 2 only.
        assert!(!item_touches_display(
            &ans,
            OverlayGeometry::frame(&d1),
            Point2D::new(1600.0, 200.0),
            &displays
        ));
        assert!(item_touches_display(
            &ans,
            OverlayGeometry::frame(&d2),
            Point2D::new(1600.0, 200.0),
            &displays
        ));
    }

    // -- Overlay.swift tests --

    #[test]
    fn overlay_panel_drops_own_injected_input_only() {
        let injected_click = TaggedInputEvent {
            message: WinInputMessage::LeftMouseDown,
            extra_info: SKYSTRIKE_EVENT_TAG,
            injected: Some(true),
            vk_code: None,
            point: None,
        };
        assert!(OverlayPanelState::drops_injected(
            WinInputMessage::LeftMouseDown,
            Some(&injected_click)
        ));
        assert!(!OverlayPanelState::should_forward_event(
            WinInputMessage::LeftMouseDown,
            Some(&injected_click)
        ));

        let user_click = TaggedInputEvent {
            message: WinInputMessage::LeftMouseDown,
            extra_info: 0,
            injected: Some(false),
            vk_code: None,
            point: None,
        };
        assert!(!OverlayPanelState::drops_injected(
            WinInputMessage::LeftMouseDown,
            Some(&user_click)
        ));
        assert!(OverlayPanelState::should_forward_event(
            WinInputMessage::LeftMouseDown,
            Some(&user_click)
        ));
    }

    #[test]
    fn overlay_ink_arrow_and_label_box_geometry() {
        let arrow = ink_arrow_geometry(Point2D::new(0.0, 0.0), Point2D::new(100.0, 0.0));
        assert!((arrow.shaft_end.x - (100.0 - 14.0 * 0.6)).abs() < 1e-6);
        assert!((arrow.tip.x - 100.0).abs() < 1e-6);
        assert!(arrow.left_wing.y > 0.0 && arrow.right_wing.y < 0.0);

        // Near bottom edge flips label above `near`.
        let near_bottom = Rect2D::new(500.0, 860.0, 80.0, 30.0);
        let box_above = ink_label_box(
            Size2D::new(100.0, 20.0),
            near_bottom,
            Size2D::new(1440.0, 900.0),
        );
        assert!(box_above.max_y() < near_bottom.min_y());

        // Near left edge clamps x to 8 pt.
        let near_left = Rect2D::new(0.0, 100.0, 20.0, 20.0);
        let box_clamped = ink_label_box(
            Size2D::new(120.0, 20.0),
            near_left,
            Size2D::new(1440.0, 900.0),
        );
        assert_eq!(box_clamped.x, 8.0);
    }

    #[test]
    fn overlay_root_layout_and_multi_monitor_preference_guards() {
        let mut model = OverlayBuddyState::new();
        model.visible = false;
        model.confirm = Some(ConfirmPrompt::new("c1", "Send email", 10.0, 1.0));
        assert_eq!(PillSlot::for_model(&model), PillSlot::Confirm);

        // Even with buddy hidden and tip far off-screen, owning screen still draws confirmation.
        assert!(OverlayScreenLayout::draws_pill(false, true, false, true));
        assert!(!OverlayScreenLayout::draws_pill(false, true, true, false));
        assert!(!OverlayScreenLayout::draws_pill(false, false, true, true));

        // Preference guard: non-owning display sending `None` must not clear `pill_rect`.
        let mut pill_size = Size2D::new(320.0, 34.0);
        ScreenFramePreferences::apply_pill_frame(
            &mut model,
            &mut pill_size,
            Some(Rect2D::new(100.0, 200.0, 240.0, 36.0)),
            Point2D::new(1440.0, 0.0),
            true,
        );
        assert_eq!(
            model.pill_rect,
            Some(Rect2D::new(1540.0, 200.0, 240.0, 36.0))
        );
        ScreenFramePreferences::apply_pill_frame(
            &mut model,
            &mut pill_size,
            None,
            Point2D::ZERO,
            false,
        );
        assert!(
            model.pill_rect.is_some(),
            "non-owning screen must never clear pill_rect"
        );
        ScreenFramePreferences::apply_pill_frame(
            &mut model,
            &mut pill_size,
            None,
            Point2D::new(1440.0, 0.0),
            true,
        );
        assert_eq!(model.pill_rect, None);
    }

    #[test]
    fn overlay_controller_adaptive_step_rate_click_rect_and_indicator_watch() {
        let mut ctrl = OverlayController::new(OverlayBuddyState::new());
        let s1 = OverlayScreenSpec::new(
            display(1, 0.0, 0.0, 1440.0, 900.0),
            Rect2D::new(0.0, 24.0, 1440.0, 836.0),
        );
        let mut h_overlay = 300isize;
        let mut h_draw = 400isize;
        ctrl.show(
            &[s1],
            900.0,
            Point2D::new(500.0, 500.0),
            |_| {
                h_overlay += 1;
                h_overlay
            },
            |_| {
                h_draw += 1;
                h_draw
            },
        );
        ctrl.model.pose.tip = Point2D::new(518.0, 518.0);

        // Idle & visible with no motion -> 12 Hz.
        assert_eq!(
            OverlayController::step_interval(true, false),
            IDLE_VISIBLE_INTERVAL_SECS
        );
        // Idle & hidden -> 4 Hz.
        assert_eq!(
            OverlayController::step_interval(false, false),
            IDLE_HIDDEN_INTERVAL_SECS
        );
        // Fast -> 60 Hz.
        assert_eq!(
            OverlayController::step_interval(false, true),
            ACTIVE_INTERVAL_SECS
        );

        // Click rect rules:
        let pill = Some(Rect2D::new(100.0, 100.0, 200.0, 30.0));
        let capsule = Some(Rect2D::new(50.0, 700.0, 180.0, 30.0));
        let stop = Some(Rect2D::new(190.0, 703.0, 36.0, 24.0));
        // Status pill yields when yields == true.
        assert_eq!(
            OverlayController::click_rect(true, false, true, pill, capsule, stop),
            None
        );
        // Confirmation NEVER yields, and takes full capsule when companion is off.
        assert_eq!(
            OverlayController::click_rect(false, true, true, pill, capsule, stop),
            Some(Rect2D::new(48.0, 698.0, 184.0, 34.0))
        );
        // Companion off without confirmation takes only the Stop button (padded by 2 pt).
        assert_eq!(
            OverlayController::click_rect(false, false, false, pill, capsule, stop),
            Some(Rect2D::new(188.0, 701.0, 40.0, 28.0))
        );

        // End-to-end step with active Working state and companion off places capsule & updates watch.
        ctrl.model.visible = false;
        ctrl.model.set_state(
            ActivityBuddyState::Working,
            Some("Clicking Save".to_string()),
            10.0,
        );
        let front = Some(Rect2D::new(100.0, 100.0, 600.0, 400.0));
        let step1 = ctrl.step(Point2D::new(500.0, 500.0), 10.0, front);
        assert_eq!(step1.next_interval_secs, ACTIVE_INTERVAL_SECS);
        assert!(ctrl.model.capsule_origin.is_some());
        assert!(step1.indicator_acting);
        assert!(!step1.indicator_shown); // capsule_rect not yet reported by view

        // Once the view reports capsule_rect + stop_rect, indicator_seen becomes true and
        // hovering the Stop button turns mouse events on for the overlay panel.
        let origin = ctrl.model.capsule_origin.unwrap();
        ctrl.model.capsule_rect = Some(Rect2D::new(origin.x, origin.y, 180.0, 32.0));
        ctrl.model.stop_rect = Some(Rect2D::new(origin.x + 140.0, origin.y + 4.0, 36.0, 24.0));
        let step2 = ctrl.step(Point2D::new(origin.x + 150.0, origin.y + 12.0), 10.1, front);
        assert!(step2.indicator_shown);
        assert!(step2.over_pill);
        assert!(!ctrl.panels()[0].ignores_mouse_events);
        assert!(ctrl.indicator_watch().is_shown());
    }
}
