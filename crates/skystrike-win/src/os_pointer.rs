//! OpenSky-derived non-fighting pointer borrow/pin/hand-delta restoration engine,
//! normalized `0..=1000` display-grid pixel mapper, and `Unseen` screenshot-exclusion
//! / Windows 10 layered-opacity fallback state machine (`opensky/app/pointer.js`).
//!
//! Combines:
//! - [`Pointer`]: Borrows the single OS hardware cursor for a few tens of milliseconds to
//!   deliver an input action at `target`, waits up to `5 s` (`100 × 50 ms`) for any active
//!   physical drag to finish first (`free`), pins the cursor via a 1×1 `ClipCursor` rect on
//!   Windows (`pin`/`unpin`), aborts immediately without holding the pin if the user starts a
//!   drag mid-loan, re-centers + re-verifies if physical hand movement nudged the cursor before
//!   dispatch, holds `30 ms` post-action, and restores `home + hand_delta` (rejecting implausible
//!   `> 200 px` jumps and stale `now == home` readbacks, while tolerating UIPI blocks if the
//!   click opened an elevated foreground window). Includes a cancellation-safe RAII `Drop` guard
//!   so an aborted Tokio future never leaves `ClipCursor` pinned.
//! - [`Unseen`]: Keeps SkyStrike's own pointer/annotation overlay out of pre-click verification
//!   and model screenshots. Queries `WDA_EXCLUDEFROMCAPTURE` (`0x11`) dynamically on every
//!   capture (avoiding stale `false` answers cached while the overlay HWND was hidden), uses a
//!   `0 ms` fast path on Windows 11 except after [`Unseen::leave`] (`120 ms` frame-pipeline
//!   settle fence for previously visible labels), and falls back on Windows 10 / virtual adapters
//!   to ref-counted `opacity = 0.0` fade-out (`120 ms` `PICTURE_LAG_MS`) with a `300 ms` linger
//!   timer so back-to-back screenshots neither blink nor wait twice.
//! - [`grid_point`] & [`grid_point_clamped`]: Converts normalized `0..=1000` monitor-grid
//!   coordinates into physical virtual-desktop pixels, capping grid `1000` at `extent - 1` so
//!   right/bottom edge targets never spill onto an adjacent monitor.
//! - [`Win32PointerDriver`] & [`Win32OverlayWindow`]: Native `user32.dll` implementations
//!   (`SetCursorPos`, `GetCursorPos`, `ClipCursor`, `GetAsyncKeyState`,
//!   `GetWindowDisplayAffinity`/`SetWindowDisplayAffinity`, `SetLayeredWindowAttributes`,
//!   and `MonitorFromRect`/`GetMonitorInfoW`).

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::WinError;
use crate::capture::CaptureRect;

/// Hover settle time (`100 ms`) required before sending a mouse-wheel event on Windows so
/// Chromium-based apps do not double-count a scroll when the cursor arrived `< 45 ms` earlier
/// (`pointer.js::wheelRest`).
pub const WHEEL_REST_MS: u64 = 100;

/// Default pre-action hover settle duration (`15 ms`) after moving to `target` so the target
/// application updates its hover/hit-test state before receiving the click (`pointer.js`).
pub const DEFAULT_BORROW_REST_MS: u64 = 15;

/// Post-action hold duration (`30 ms`) keeping the borrowed cursor at `target` before unpinning
/// and restoring the user's hand position (`pointer.js`).
pub const POST_ACTION_HOLD_MS: u64 = 30;

/// Maximum poll iterations (`100`) while waiting for a held physical mouse button / drag to
/// release before giving up (`pointer.js::Pointer.free`).
pub const FREE_POLL_LIMIT: usize = 100;

/// Poll cadence (`50 ms`) between drag-release checks inside [`Pointer::free`] (`5,000 ms` max).
pub const FREE_POLL_INTERVAL_MS: u64 = 50;

/// Maximum plausible physical hand movement (`200 px`) during a brief pointer borrow. Larger
/// deltas indicate a stale/late OS cursor readback and are zeroed (`pointer.js`).
pub const MAX_HAND_DELTA_PX: f64 = 200.0;

/// Exact integer square (`200 * 200 = 40,000`) backing [`compute_hand_delta`].
pub const MAX_HAND_DELTA_SQ: i64 = 40_000;

/// Upper bound (`120 ms`) on Windows shared-screen frame pipeline latency (~24 fps capture,
/// measured `25..113 ms` end-to-end) used by [`Unseen`] (`pointer.js::pictureLag`).
pub const PICTURE_LAG_MS: u64 = 120;

/// Linger window (`300 ms`) keeping a faded Windows 10 overlay at `opacity = 0.0` after the
/// last active screenshot reader completes so follow-up captures do not blink or wait again.
pub const UNSEEN_LINGER_MS: u64 = 300;

/// Normalized grid coordinate maximum (`1000`), representing the last pixel inside a display.
pub const GRID_SCALE: i32 = 1_000;

/// Win32 `WDA_EXCLUDEFROMCAPTURE` (`0x00000011`) display affinity constant.
pub const WDA_EXCLUDE_FROM_CAPTURE_AFFINITY: u32 = 0x0000_0011;

/// Canonical status message reported when a physical drag holds or interrupts the pointer.
pub const USER_TOOK_CONTROL_MSG: &str = "Paused · You took control";

/// Canonical status message reported when cursor readback, `ClipCursor`, or pinned verification fails.
pub const TARGET_CHANGED_MSG: &str = "Paused · The target changed. Ask again.";

/// Canonical status message reported when UIPI / secure desktop blocks `SetCursorPos` or `SendInput`.
pub const WINDOWS_BLOCKED_INPUT_MSG: &str = "Windows blocked input to this window.";

/// Canonical status message reported when physical monitor bounds no longer match the expected display.
pub const DISPLAY_CHANGED_MSG: &str = "Display changed. Ask again.";

/// Errors returned by [`Pointer`], [`Win32PointerDriver`], and monitor bounds verification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PointerError {
    /// Physical mouse button remained pressed across [`Pointer::free`] or started mid-borrow.
    #[error("Paused · You took control")]
    UserTookControl,
    /// Pre-input cancellation, focus, or target-stability check rejected the borrow.
    #[error("{0}")]
    CheckFailed(String),
    /// OS cursor query, `SetCursorPos`, `ClipCursor`, or display bounds verification failed.
    #[error("{0}")]
    Driver(String),
    /// The borrowed input callback (`act`) returned an error after positioning.
    #[error("{0}")]
    Action(String),
}

impl From<PointerError> for WinError {
    fn from(err: PointerError) -> Self {
        match err {
            PointerError::UserTookControl => Self::Aborted(err.to_string()),
            PointerError::CheckFailed(msg) => Self::Aborted(msg),
            PointerError::Driver(msg) | PointerError::Action(msg) => Self::Os(msg),
        }
    }
}

/// 2D coordinate in either cursor/logical space or physical virtual-desktop pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ScreenPoint {
    pub x: i32,
    pub y: i32,
}

impl ScreenPoint {
    /// Constructs a [`ScreenPoint`] at `(x, y)`.
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Exact squared Euclidean distance to `other` using saturating 64-bit integer math.
    pub fn distance_sq(self, other: Self) -> i64 {
        let dx = i64::from(self.x) - i64::from(other.x);
        let dy = i64::from(self.y) - i64::from(other.y);
        dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
    }

    /// Euclidean distance in pixels to `other`.
    pub fn distance_to(self, other: Self) -> f64 {
        (self.distance_sq(other) as f64).sqrt()
    }
}

impl From<(i32, i32)> for ScreenPoint {
    fn from((x, y): (i32, i32)) -> Self {
        Self { x, y }
    }
}

impl From<ScreenPoint> for (i32, i32) {
    fn from(pt: ScreenPoint) -> Self {
        (pt.x, pt.y)
    }
}

impl From<[i32; 2]> for ScreenPoint {
    fn from([x, y]: [i32; 2]) -> Self {
        Self { x, y }
    }
}

impl From<ScreenPoint> for [i32; 2] {
    fn from(pt: ScreenPoint) -> Self {
        [pt.x, pt.y]
    }
}

/// 2D cursor displacement vector `(dx, dy)` in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ScreenDelta {
    pub dx: i32,
    pub dy: i32,
}

impl ScreenDelta {
    /// Zero movement delta `(0, 0)`.
    pub const ZERO: Self = Self { dx: 0, dy: 0 };

    /// Constructs a [`ScreenDelta`] with components `(dx, dy)`.
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self { dx, dy }
    }

    /// Squared Euclidean magnitude `dx² + dy²`.
    pub fn hypot_sq(self) -> i64 {
        let dx = i64::from(self.dx);
        let dy = i64::from(self.dy);
        dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
    }

    /// Euclidean magnitude `sqrt(dx² + dy²)`.
    pub fn hypot(self) -> f64 {
        (self.hypot_sq() as f64).sqrt()
    }
}

/// Physical monitor or desktop sub-region bounds in virtual-desktop pixel space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct DisplayBounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl DisplayBounds {
    /// Constructs a [`DisplayBounds`] origin + extent rectangle.
    pub const fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` when `pt` falls strictly inside `[x, x + width) × [y, y + height)`.
    pub fn contains(self, pt: ScreenPoint) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let x0 = i64::from(self.x);
        let y0 = i64::from(self.y);
        let x1 = x0 + i64::from(self.width);
        let y1 = y0 + i64::from(self.height);
        let px = i64::from(pt.x);
        let py = i64::from(pt.y);
        px >= x0 && px < x1 && py >= y0 && py < y1
    }
}

impl From<CaptureRect> for DisplayBounds {
    fn from(rect: CaptureRect) -> Self {
        Self {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        }
    }
}

impl From<DisplayBounds> for CaptureRect {
    fn from(bounds: DisplayBounds) -> Self {
        Self {
            x: bounds.x,
            y: bounds.y,
            width: bounds.width,
            height: bounds.height,
        }
    }
}

/// Computes the single-axis pixel offset for a `0..=1000` grid value across `extent` pixels.
///
/// Mirrors `Math.min(extent - 1, Math.round((value * extent) / 1000))` in `pointer.js` using
/// exact integer half- toward-`+∞` rounding (`floor(x + 0.5)`) so grid `1000` always maps to
/// `extent - 1` (the final pixel on the target display).
pub fn grid_offset(value: i32, extent: u32) -> i32 {
    if extent == 0 {
        return 0;
    }
    let ext = i64::from(extent);
    let rounded = (i64::from(value) * ext + 500).div_euclid(i64::from(GRID_SCALE));
    let capped = rounded.min(ext - 1);
    capped.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Maps a `0..=1000` display-grid coordinate onto physical desktop pixels within `bounds`
/// (`pointer.js::gridPoint`).
///
/// Grid `1000` resolves to the last pixel of `bounds` (`x + width - 1`, `y + height - 1`),
/// even when another monitor starts immediately beside or below `bounds`.
pub fn grid_point(bounds: DisplayBounds, grid: ScreenPoint) -> ScreenPoint {
    let x = i64::from(bounds.x) + i64::from(grid_offset(grid.x, bounds.width));
    let y = i64::from(bounds.y) + i64::from(grid_offset(grid.y, bounds.height));
    ScreenPoint {
        x: x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        y: y.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
    }
}

/// Clamps `grid.x` and `grid.y` into `0..=1000` before applying [`grid_point`] so out-of-range
/// coordinates cannot spill outside `bounds` on either edge.
pub fn grid_point_clamped(bounds: DisplayBounds, grid: ScreenPoint) -> ScreenPoint {
    grid_point(
        bounds,
        ScreenPoint {
            x: grid.x.clamp(0, GRID_SCALE),
            y: grid.y.clamp(0, GRID_SCALE),
        },
    )
}

/// Computes the physical hand movement delta `(now - target)` accumulated while the pointer
/// was borrowed (`pointer.js`).
///
/// Returns [`ScreenDelta::ZERO`] when:
/// - `now == home` (the OS returned a stale pre-move cursor position), or
/// - `hypot(now.x - target.x, now.y - target.y) > 200` (no physical hand travels `> 200 px`
///   within the ~45 ms loan window; prevents flinging the cursor across the desktop).
pub fn compute_hand_delta(home: ScreenPoint, target: ScreenPoint, now: ScreenPoint) -> ScreenDelta {
    if now == home {
        return ScreenDelta::ZERO;
    }
    let dx = i64::from(now.x) - i64::from(target.x);
    let dy = i64::from(now.y) - i64::from(target.y);
    let dist_sq = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
    if dist_sq > MAX_HAND_DELTA_SQ {
        return ScreenDelta::ZERO;
    }
    ScreenDelta {
        dx: dx as i32,
        dy: dy as i32,
    }
}

/// Computes the restored cursor coordinate `home + compute_hand_delta(home, target, now)`
/// placed back when a [`Pointer`] borrow finishes.
pub fn compute_restored_point(
    home: ScreenPoint,
    target: ScreenPoint,
    now: ScreenPoint,
) -> ScreenPoint {
    let hand = compute_hand_delta(home, target, now);
    let rx =
        (i64::from(home.x) + i64::from(hand.dx)).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    let ry =
        (i64::from(home.y) + i64::from(hand.dy)).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    ScreenPoint {
        x: rx as i32,
        y: ry as i32,
    }
}

/// Validates that a queried physical monitor rectangle matches a DIP-derived `estimate` within
/// `ceil(scale_factor)` pixels on every field (`native.js::monitorPixels`).
pub fn validate_monitor_bounds_match(
    estimate: DisplayBounds,
    actual: DisplayBounds,
    scale_factor: f64,
) -> Result<DisplayBounds, PointerError> {
    if actual.width == 0 || actual.height == 0 {
        return Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()));
    }
    let sanitized_scale = if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    let max_slop = (sanitized_scale.ceil() as i64).max(1);
    let diffs = [
        (i64::from(actual.x) - i64::from(estimate.x)).abs(),
        (i64::from(actual.y) - i64::from(estimate.y)).abs(),
        (i64::from(actual.width) - i64::from(estimate.width)).abs(),
        (i64::from(actual.height) - i64::from(estimate.height)).abs(),
    ];
    if diffs.into_iter().all(|d| d <= max_slop) {
        Ok(actual)
    } else {
        Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
    }
}

/// Cancellable one-shot timer handle returned by [`AsyncClock::schedule_timer`].
pub trait TimerHandle: Send + Sync {
    /// Cancels the scheduled callback if it has not yet fired.
    fn cancel(&self);
}

/// Time & one-shot timer abstraction used by [`Pointer`] and [`Unseen`].
///
/// Defaults to [`TokioClock`] in production and accepts [`VirtualClock`] for zero-sleep,
/// deterministic race and linger-timer tests.
pub trait AsyncClock: Send + Sync + 'static {
    /// Asynchronously waits for `duration`.
    fn sleep(&self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>>;

    /// Schedules `callback` to run once after `delay`, returning a cancellation handle.
    fn schedule_timer(
        &self,
        delay: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Box<dyn TimerHandle>;
}

struct TokioTimerHandle {
    cancelled: Arc<AtomicBool>,
    abort: Option<tokio::task::AbortHandle>,
}

impl TimerHandle for TokioTimerHandle {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(abort) = &self.abort {
            abort.abort();
        }
    }
}

/// Production [`AsyncClock`] backed by `tokio::time::sleep` and background Tokio timer tasks.
#[derive(Clone, Default)]
pub struct TokioClock {
    runtime: Arc<Mutex<Option<tokio::runtime::Handle>>>,
}

impl TokioClock {
    /// Creates a [`TokioClock`], capturing the ambient Tokio runtime handle if already active.
    pub fn new() -> Self {
        let handle = tokio::runtime::Handle::try_current().ok();
        Self {
            runtime: Arc::new(Mutex::new(handle)),
        }
    }

    fn current_or_cached_handle(&self) -> Option<tokio::runtime::Handle> {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let mut guard = self
                .runtime
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if guard.is_none() {
                *guard = Some(handle.clone());
            }
            return Some(handle);
        }
        self.runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }
}

impl std::fmt::Debug for TokioClock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokioClock").finish_non_exhaustive()
    }
}

impl AsyncClock for TokioClock {
    fn sleep(&self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        let _ = self.current_or_cached_handle();
        // Anchor the deadline at call time so synchronous callers (such as `Unseen::leave`)
        // measure elapsed lag from the moment `leave()` was invoked without panicking if called
        // from a non-Tokio thread.
        let deadline = Instant::now() + duration;
        Box::pin(async move {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !remaining.is_zero() {
                tokio::time::sleep(remaining).await;
            }
        })
    }

    fn schedule_timer(
        &self,
        delay: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Box<dyn TimerHandle> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        if let Some(handle) = self.current_or_cached_handle() {
            let join = handle.spawn(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if !flag.load(Ordering::SeqCst) {
                    callback();
                }
            });
            Box::new(TokioTimerHandle {
                cancelled,
                abort: Some(join.abort_handle()),
            })
        } else {
            let _ = std::thread::Builder::new()
                .name("skystrike-unseen-linger".into())
                .spawn(move || {
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                    }
                    if !flag.load(Ordering::SeqCst) {
                        callback();
                    }
                });
            Box::new(TokioTimerHandle {
                cancelled,
                abort: None,
            })
        }
    }
}

/// Controls how [`VirtualClock::sleep`] resolves in deterministic tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualSleepMode {
    /// Resolves `sleep(d)` immediately while recording `d` and running any sleep hook.
    Immediate,
    /// Suspends `sleep(d)` until [`VirtualClock::advance_ms`] reaches `now_ms + d`.
    Timed,
}

enum VirtualPendingKind {
    Sleep(tokio::sync::oneshot::Sender<()>),
    Timer {
        cancelled: Arc<AtomicBool>,
        callback: Box<dyn FnOnce() + Send>,
    },
}

struct VirtualPendingEntry {
    due_ms: u64,
    seq: u64,
    kind: VirtualPendingKind,
}

struct VirtualClockState {
    now_ms: u64,
    next_seq: u64,
    sleeps_ms: Vec<u64>,
    pending: Vec<VirtualPendingEntry>,
}

struct VirtualTimerHandle {
    cancelled: Arc<AtomicBool>,
}

impl TimerHandle for VirtualTimerHandle {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

/// Deterministic virtual clock for unit-testing [`Pointer`] and [`Unseen`] without wall-clock sleeps.
#[derive(Clone)]
pub struct VirtualClock {
    mode: VirtualSleepMode,
    state: Arc<Mutex<VirtualClockState>>,
    on_sleep: Option<Arc<dyn Fn(u64) + Send + Sync>>,
}

impl std::fmt::Debug for VirtualClock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let now_ms = self.now_ms();
        f.debug_struct("VirtualClock")
            .field("mode", &self.mode)
            .field("now_ms", &now_ms)
            .finish_non_exhaustive()
    }
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::immediate()
    }
}

impl VirtualClock {
    /// Creates a [`VirtualClock`] whose `sleep()` calls resolve immediately while recording
    /// requested durations and scheduling timers on manual [`VirtualClock::advance_ms`] ticks.
    pub fn immediate() -> Self {
        Self::new(VirtualSleepMode::Immediate, None)
    }

    /// Creates an immediate-sleep [`VirtualClock`] that invokes `hook(duration_ms)` on every sleep.
    pub fn immediate_with_hook(hook: impl Fn(u64) + Send + Sync + 'static) -> Self {
        Self::new(VirtualSleepMode::Immediate, Some(Arc::new(hook)))
    }

    /// Creates a [`VirtualClock`] whose `sleep(d)` futures remain pending until
    /// [`VirtualClock::advance_ms`] advances past `d`.
    pub fn timed() -> Self {
        Self::new(VirtualSleepMode::Timed, None)
    }

    fn new(mode: VirtualSleepMode, on_sleep: Option<Arc<dyn Fn(u64) + Send + Sync>>) -> Self {
        Self {
            mode,
            state: Arc::new(Mutex::new(VirtualClockState {
                now_ms: 0,
                next_seq: 0,
                sleeps_ms: Vec::new(),
                pending: Vec::new(),
            })),
            on_sleep,
        }
    }

    /// Current virtual timestamp in milliseconds.
    pub fn now_ms(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .now_ms
    }

    /// Snapshot of all sleep durations (in milliseconds) requested so far.
    pub fn recorded_sleeps_ms(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .sleeps_ms
            .clone()
    }

    /// Advances virtual time by `delta_ms`, waking due sleeps and firing uncancelled timers in
    /// exact chronological `(due_ms, sequence)` order without holding the clock lock across callbacks.
    pub fn advance_ms(&self, delta_ms: u64) {
        let target_ms = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            state.now_ms.saturating_add(delta_ms)
        };

        loop {
            let next_due = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                let best_idx = state
                    .pending
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| entry.due_ms <= target_ms)
                    .min_by_key(|(_, entry)| (entry.due_ms, entry.seq))
                    .map(|(idx, _)| idx);

                if let Some(idx) = best_idx {
                    let entry = state.pending.swap_remove(idx);
                    state.now_ms = state.now_ms.max(entry.due_ms);
                    Some(entry)
                } else {
                    state.now_ms = target_ms;
                    None
                }
            };

            let Some(entry) = next_due else {
                break;
            };

            match entry.kind {
                VirtualPendingKind::Sleep(tx) => {
                    let _ = tx.send(());
                }
                VirtualPendingKind::Timer {
                    cancelled,
                    callback,
                } => {
                    if !cancelled.load(Ordering::SeqCst) {
                        callback();
                    }
                }
            }
        }
    }
}

impl AsyncClock for VirtualClock {
    fn sleep(&self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        let ms = duration.as_millis().min(u128::from(u64::MAX)) as u64;
        let hook = self.on_sleep.clone();
        match self.mode {
            VirtualSleepMode::Immediate => {
                {
                    let mut state = self
                        .state
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    state.sleeps_ms.push(ms);
                }
                Box::pin(async move {
                    if let Some(cb) = hook {
                        cb(ms);
                    }
                })
            }
            VirtualSleepMode::Timed => {
                let rx = {
                    let mut state = self
                        .state
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    state.sleeps_ms.push(ms);
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let seq = state.next_seq;
                    state.next_seq += 1;
                    let due_ms = state.now_ms.saturating_add(ms);
                    state.pending.push(VirtualPendingEntry {
                        due_ms,
                        seq,
                        kind: VirtualPendingKind::Sleep(tx),
                    });
                    rx
                };
                if let Some(cb) = hook {
                    cb(ms);
                }
                Box::pin(async move {
                    if ms == 0 {
                        return;
                    }
                    let _ = rx.await;
                })
            }
        }
    }

    fn schedule_timer(
        &self,
        delay: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) -> Box<dyn TimerHandle> {
        let ms = delay.as_millis().min(u128::from(u64::MAX)) as u64;
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let seq = state.next_seq;
        state.next_seq += 1;
        let due_ms = state.now_ms.saturating_add(ms);
        state.pending.push(VirtualPendingEntry {
            due_ms,
            seq,
            kind: VirtualPendingKind::Timer {
                cancelled: Arc::clone(&cancelled),
                callback,
            },
        });
        Box::new(VirtualTimerHandle { cancelled })
    }
}

/// Low-level OS pointer operations required by [`Pointer`] (`pointer.js` + `native.js`).
pub trait PointerDriver: Send + Sync {
    /// Moves the OS hardware cursor to `point` in driver screen coordinates.
    fn move_to(&self, point: ScreenPoint) -> Result<(), String>;

    /// Returns `true` if any physical mouse button is currently pressed (e.g. an active drag).
    fn pressing(&self) -> bool {
        false
    }

    /// Confines the OS cursor to a 1×1 pixel area at `point` during a borrowed click/wheel step.
    fn pin(&self, _point: ScreenPoint) -> Result<(), String> {
        Ok(())
    }

    /// Releases any active cursor confinement established by [`PointerDriver::pin`].
    fn unpin(&self) {}
}

struct BorrowCleanupGuard<'a, D: PointerDriver> {
    driver: &'a D,
    cursor: &'a (dyn Fn() -> Result<ScreenPoint, String> + Send + Sync),
    to_screen: &'a (dyn Fn(ScreenPoint) -> ScreenPoint + Send + Sync),
    home: ScreenPoint,
    target: ScreenPoint,
    armed: bool,
}

impl<D: PointerDriver> BorrowCleanupGuard<'_, D> {
    fn restore_now(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        self.driver.unpin();
        // If a click just triggered UAC / secure desktop, `GetCursorPos` or `SetCursorPos` may
        // fail due to UIPI. Fall back to zero hand delta and ignore restoration move errors so
        // an otherwise-successful click is never reported as failed.
        let now = (self.cursor)().unwrap_or(self.target);
        let restored = compute_restored_point(self.home, self.target, now);
        let destination = (self.to_screen)(restored);
        let _ = self.driver.move_to(destination);
    }
}

impl<D: PointerDriver> Drop for BorrowCleanupGuard<'_, D> {
    fn drop(&mut self) {
        self.restore_now();
    }
}

/// Non-fighting hardware mouse borrow controller ported from OpenSky's `Pointer` (`pointer.js`).
///
/// SkyStrike renders its own visual pointer and leaves the user's cursor untouched until the
/// instant an OS click or wheel event must be delivered. [`Pointer::borrow`] loans the real OS
/// cursor for ~45 ms, pins it onto the target pixel, verifies no user drag or target change
/// intervened, dispatches the input at most once, and places the cursor back where the user's
/// hand movement would have left it.
pub struct Pointer<D: PointerDriver, C: AsyncClock = TokioClock> {
    driver: Arc<D>,
    cursor: Arc<dyn Fn() -> Result<ScreenPoint, String> + Send + Sync>,
    to_screen: Arc<dyn Fn(ScreenPoint) -> ScreenPoint + Send + Sync>,
    clock: Arc<C>,
}

impl<D: PointerDriver, C: AsyncClock> Clone for Pointer<D, C> {
    fn clone(&self) -> Self {
        Self {
            driver: Arc::clone(&self.driver),
            cursor: Arc::clone(&self.cursor),
            to_screen: Arc::clone(&self.to_screen),
            clock: Arc::clone(&self.clock),
        }
    }
}

impl<D: PointerDriver> Pointer<D, TokioClock> {
    /// Creates a [`Pointer`] backed by [`TokioClock`] and an identity `to_screen` transform.
    pub fn new(
        driver: D,
        cursor: impl Fn() -> Result<ScreenPoint, String> + Send + Sync + 'static,
    ) -> Self {
        Self::with_clock(driver, cursor, TokioClock::new())
    }
}

impl Pointer<Win32PointerDriver, TokioClock> {
    /// Creates a turnkey Windows [`Pointer`] backed by `user32.dll` (`SetCursorPos`,
    /// `GetCursorPos`, `ClipCursor`, `GetAsyncKeyState`).
    pub fn win32() -> Self {
        let driver = Arc::new(Win32PointerDriver::new());
        let cursor_driver = Arc::clone(&driver);
        Self {
            driver,
            cursor: Arc::new(move || cursor_driver.cursor_pixels()),
            to_screen: Arc::new(|pt| pt),
            clock: Arc::new(TokioClock::new()),
        }
    }
}

impl<D: PointerDriver, C: AsyncClock> Pointer<D, C> {
    /// Creates a [`Pointer`] with an explicit [`AsyncClock`] (e.g. [`VirtualClock`] in tests).
    pub fn with_clock(
        driver: D,
        cursor: impl Fn() -> Result<ScreenPoint, String> + Send + Sync + 'static,
        clock: C,
    ) -> Self {
        Self {
            driver: Arc::new(driver),
            cursor: Arc::new(cursor),
            to_screen: Arc::new(|pt| pt),
            clock: Arc::new(clock),
        }
    }

    /// Configures a coordinate mapper converting `cursor`/`target` coordinates into driver
    /// screen coordinates (`pointer.js::toScreen`).
    pub fn with_to_screen(
        mut self,
        mapper: impl Fn(ScreenPoint) -> ScreenPoint + Send + Sync + 'static,
    ) -> Self {
        self.to_screen = Arc::new(mapper);
        self
    }

    /// Shared reference to the underlying [`PointerDriver`].
    pub fn driver(&self) -> &D {
        &self.driver
    }

    /// Shared reference to the underlying [`AsyncClock`].
    pub fn clock(&self) -> &C {
        &self.clock
    }

    /// Reads the current cursor coordinate in logical/cursor space.
    pub fn cursor_pos(&self) -> Result<ScreenPoint, PointerError> {
        (self.cursor)().map_err(PointerError::Driver)
    }

    /// Maps a point from logical/cursor space into driver screen coordinates via `to_screen`.
    pub fn to_screen_point(&self, point: ScreenPoint) -> ScreenPoint {
        (self.to_screen)(point)
    }

    /// Waits for any physical mouse drag / button press to end before touching the cursor
    /// (`pointer.js::Pointer.free`).
    ///
    /// Polls up to [`FREE_POLL_LIMIT`] (`100`) times at [`FREE_POLL_INTERVAL_MS`] (`50 ms`),
    /// running `check()` before every sample and returning [`PointerError::UserTookControl`]
    /// (`"Paused · You took control"`) if a button remains pressed after `5,000 ms`.
    pub async fn free<Check, CheckFut>(&self, mut check: Check) -> Result<(), PointerError>
    where
        Check: FnMut() -> CheckFut,
        CheckFut: Future<Output = Result<(), String>>,
    {
        for _ in 0..FREE_POLL_LIMIT {
            check().await.map_err(PointerError::CheckFailed)?;
            if !self.driver.pressing() {
                return Ok(());
            }
            self.clock
                .sleep(Duration::from_millis(FREE_POLL_INTERVAL_MS))
                .await;
        }
        Err(PointerError::UserTookControl)
    }

    /// Borrows the OS cursor using the default `15 ms` hover rest ([`DEFAULT_BORROW_REST_MS`]).
    pub async fn borrow<Check, CheckFut, Act, ActFut, T>(
        &self,
        target: ScreenPoint,
        check: Check,
        act: Act,
    ) -> Result<T, PointerError>
    where
        Check: FnMut() -> CheckFut,
        CheckFut: Future<Output = Result<(), String>>,
        Act: FnOnce(ScreenPoint) -> ActFut,
        ActFut: Future<Output = Result<T, String>>,
    {
        self.borrow_with_rest(target, DEFAULT_BORROW_REST_MS, check, act)
            .await
    }

    /// Borrows the OS cursor using [`WHEEL_REST_MS`] (`100 ms`) so Chromium-based apps on Windows
    /// never double-count a scroll wheel event delivered right after cursor arrival.
    pub async fn borrow_for_wheel<Check, CheckFut, Act, ActFut, T>(
        &self,
        target: ScreenPoint,
        check: Check,
        act: Act,
    ) -> Result<T, PointerError>
    where
        Check: FnMut() -> CheckFut,
        CheckFut: Future<Output = Result<(), String>>,
        Act: FnOnce(ScreenPoint) -> ActFut,
        ActFut: Future<Output = Result<T, String>>,
    {
        self.borrow_with_rest(target, WHEEL_REST_MS, check, act)
            .await
    }

    /// Borrows the OS cursor for `rest_ms`, pins it on `to_screen(target)`, re-checks safety and
    /// cursor drift, invokes `act(place)` at most once, holds `30 ms`, and restores the cursor
    /// (`pointer.js::Pointer.borrow`).
    pub async fn borrow_with_rest<Check, CheckFut, Act, ActFut, T>(
        &self,
        target: ScreenPoint,
        rest_ms: u64,
        mut check: Check,
        act: Act,
    ) -> Result<T, PointerError>
    where
        Check: FnMut() -> CheckFut,
        CheckFut: Future<Output = Result<(), String>>,
        Act: FnOnce(ScreenPoint) -> ActFut,
        ActFut: Future<Output = Result<T, String>>,
    {
        self.free(&mut check).await?;
        let home = (self.cursor)().map_err(PointerError::Driver)?;
        let place = (self.to_screen)(target);

        // Initial placement runs before arming restoration: if UIPI already blocks SetCursorPos,
        // propagate the driver error directly without pinning or attempting a restore move.
        self.driver.move_to(place).map_err(PointerError::Driver)?;

        let mut cleanup = BorrowCleanupGuard {
            driver: &*self.driver,
            cursor: &*self.cursor,
            to_screen: &*self.to_screen,
            home,
            target,
            armed: true,
        };

        let outcome = async {
            self.driver.pin(place).map_err(PointerError::Driver)?;
            self.clock.sleep(Duration::from_millis(rest_ms)).await;

            // If a drag starts during the loan, release immediately rather than keeping the
            // user's cursor pinned on Windows.
            check().await.map_err(PointerError::CheckFailed)?;
            if self.driver.pressing() {
                return Err(PointerError::UserTookControl);
            }

            // A hand on the mouse (on unpinned platforms) may have nudged it during `rest_ms`.
            // Re-place and re-verify before dispatching input.
            let now = (self.cursor)().map_err(PointerError::Driver)?;
            if now != target {
                self.driver.move_to(place).map_err(PointerError::Driver)?;
                check().await.map_err(PointerError::CheckFailed)?;
                if self.driver.pressing() {
                    return Err(PointerError::UserTookControl);
                }
            }

            let result = act(place).await.map_err(PointerError::Action)?;
            self.clock
                .sleep(Duration::from_millis(POST_ACTION_HOLD_MS))
                .await;
            Ok(result)
        }
        .await;

        cleanup.restore_now();
        outcome
    }
}

/// Shared, cancellation-safe once-delay backing `Unseen.gone` and `Unseen.settled`.
///
/// Multiple concurrent callers awaiting [`SharedDelay::wait`] drive the single underlying sleep
/// future without restarting or duplicating it; even if the first awaiting task is dropped
/// mid-poll, the next waiting task seamlessly finishes driving the same sleep future.
type SharedDelayDriver = Arc<tokio::sync::Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>>;

#[derive(Clone)]
struct SharedDelay {
    rx: tokio::sync::watch::Receiver<bool>,
    driver: SharedDelayDriver,
}

impl SharedDelay {
    fn new(fut: Pin<Box<dyn Future<Output = ()> + Send>>) -> Self {
        let (tx, rx) = tokio::sync::watch::channel(false);
        let wrapped: Pin<Box<dyn Future<Output = ()> + Send>> = Box::pin(async move {
            fut.await;
            let _ = tx.send(true);
        });
        Self {
            rx,
            driver: Arc::new(tokio::sync::Mutex::new(Some(wrapped))),
        }
    }

    async fn wait(&self) {
        let already_done = *self.rx.borrow();
        if already_done {
            return;
        }
        let mut guard = self.driver.lock().await;
        if let Some(fut) = guard.as_mut() {
            fut.as_mut().await;
            *guard = None;
        }
    }
}

/// Minimal overlay window interface required by [`Unseen`] (`pointer.js::Unseen`).
pub trait OverlayWindow: Send + Sync + 'static {
    /// Returns `true` once the overlay window has been closed or destroyed.
    fn is_destroyed(&self) -> bool;

    /// Sets the overlay window's opacity in `[0.0, 1.0]` (`0.0` = fully transparent, `1.0` = opaque).
    fn set_opacity(&self, opacity: f32);
}

struct UnseenMachineState {
    reading: usize,
    gone: Option<SharedDelay>,
    settled: Option<SharedDelay>,
    timer: Option<Box<dyn TimerHandle>>,
    timer_generation: u64,
}

impl UnseenMachineState {
    fn cancel_timer(&mut self) {
        if let Some(timer) = self.timer.take() {
            timer.cancel();
        }
    }
}

impl Drop for UnseenMachineState {
    fn drop(&mut self) {
        self.cancel_timer();
    }
}

struct UnseenInner<W: OverlayWindow, C: AsyncClock> {
    win: W,
    left_out: Box<dyn Fn() -> bool + Send + Sync>,
    showing: Box<dyn Fn() -> bool + Send + Sync>,
    clock: C,
    picture_lag_ms: u64,
    linger_ms: u64,
    state: Mutex<UnseenMachineState>,
}

impl<W: OverlayWindow, C: AsyncClock> UnseenInner<W, C> {
    fn show_now(&self, required_timer_gen: Option<u64>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(expected) = required_timer_gen
            && state.timer_generation != expected
        {
            return;
        }
        if state.reading > 0 || state.gone.is_none() {
            return;
        }
        state.cancel_timer();
        state.gone = None;
        if !self.win.is_destroyed() {
            self.win.set_opacity(1.0);
        }
    }
}

struct ReadScopeGuard<W: OverlayWindow, C: AsyncClock> {
    inner: Arc<UnseenInner<W, C>>,
    active: bool,
}

impl<W: OverlayWindow, C: AsyncClock> Drop for ReadScopeGuard<W, C> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.reading = state.reading.saturating_sub(1);
        if state.reading == 0 {
            state.cancel_timer();
            state.timer_generation = state.timer_generation.wrapping_add(1);
            let expected_gen = state.timer_generation;
            let weak_inner = Arc::downgrade(&self.inner);
            let linger = Duration::from_millis(self.inner.linger_ms);
            let timer = self.inner.clock.schedule_timer(
                linger,
                Box::new(move || {
                    if let Some(inner) = weak_inner.upgrade() {
                        inner.show_now(Some(expected_gen));
                    }
                }),
            );
            state.timer = Some(timer);
        }
    }
}

/// Overlay screenshot-exclusion & Windows 10 opacity fade controller (`pointer.js::Unseen`).
///
/// Ensures SkyStrike's own pointer/label overlay never contaminates pre-click target checks or
/// model screenshots:
/// - When the window is destroyed or `!showing()`, captures run immediately.
/// - When `left_out()` reports `true` (Windows 11 `WDA_EXCLUDEFROMCAPTURE` is active), captures
///   run with `0 ms` wait unless [`Unseen::leave`] recently hid a non-excluded element (which
///   waits one `120 ms` [`PICTURE_LAG_MS`] pipeline flush).
/// - When `left_out()` reports `false` (Windows 10 / virtual display adapter), fades the window
///   to `opacity = 0.0`, waits `120 ms` once across concurrent or rapid back-to-back captures,
///   and restores `opacity = 1.0` after `300 ms` of capture quiet ([`UNSEEN_LINGER_MS`]) or
///   immediately upon [`Unseen::show`] once no capture is in flight.
pub struct Unseen<W: OverlayWindow, C: AsyncClock = TokioClock> {
    inner: Arc<UnseenInner<W, C>>,
}

impl<W: OverlayWindow, C: AsyncClock> Clone for Unseen<W, C> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<W: OverlayWindow> Unseen<W, TokioClock> {
    /// Creates an [`Unseen`] state machine using [`TokioClock`] and standard OpenSky timings
    /// (`120 ms` picture lag, `300 ms` linger).
    pub fn new(
        win: W,
        left_out: impl Fn() -> bool + Send + Sync + 'static,
        showing: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Self {
        Self::with_clock(win, left_out, showing, TokioClock::new())
    }
}

impl Unseen<Win32OverlayWindow, TokioClock> {
    /// Creates a Windows [`Unseen`] controller bound to `hwnd`, dynamically querying
    /// `GetWindowDisplayAffinity(hwnd) == WDA_EXCLUDEFROMCAPTURE` on every screenshot.
    pub fn for_hwnd(hwnd: isize, showing: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self::new(
            Win32OverlayWindow::new(hwnd),
            move || is_window_left_out_of_capture(hwnd),
            showing,
        )
    }
}

impl<W: OverlayWindow, C: AsyncClock> Unseen<W, C> {
    /// Creates an [`Unseen`] state machine with an explicit [`AsyncClock`].
    pub fn with_clock(
        win: W,
        left_out: impl Fn() -> bool + Send + Sync + 'static,
        showing: impl Fn() -> bool + Send + Sync + 'static,
        clock: C,
    ) -> Self {
        Self::with_timings(
            win,
            left_out,
            showing,
            clock,
            PICTURE_LAG_MS,
            UNSEEN_LINGER_MS,
        )
    }

    /// Creates an [`Unseen`] state machine with custom `picture_lag_ms` and `linger_ms` timings.
    pub fn with_timings(
        win: W,
        left_out: impl Fn() -> bool + Send + Sync + 'static,
        showing: impl Fn() -> bool + Send + Sync + 'static,
        clock: C,
        picture_lag_ms: u64,
        linger_ms: u64,
    ) -> Self {
        Self {
            inner: Arc::new(UnseenInner {
                win,
                left_out: Box::new(left_out),
                showing: Box::new(showing),
                clock,
                picture_lag_ms,
                linger_ms,
                state: Mutex::new(UnseenMachineState {
                    reading: 0,
                    gone: None,
                    settled: None,
                    timer: None,
                    timer_generation: 0,
                }),
            }),
        }
    }

    /// Executes a screen capture closure `picture` while guaranteeing the overlay is absent from
    /// the captured pixels (`pointer.js::Unseen.read`).
    pub async fn read<Pic, PicFut, T, E>(&self, picture: Pic) -> Result<T, E>
    where
        Pic: FnOnce() -> PicFut,
        PicFut: Future<Output = Result<T, E>>,
    {
        if self.inner.win.is_destroyed() || !(self.inner.showing)() {
            return picture().await;
        }
        if (self.inner.left_out)() {
            let settled = {
                let state = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                state.settled.clone()
            };
            if let Some(wait) = settled {
                wait.wait().await;
            }
            return picture().await;
        }

        let (gone_wait, _guard) = {
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            state.reading += 1;
            state.cancel_timer();
            let wait = if let Some(existing) = &state.gone {
                existing.clone()
            } else {
                self.inner.win.set_opacity(0.0);
                let delay = SharedDelay::new(
                    self.inner
                        .clock
                        .sleep(Duration::from_millis(self.inner.picture_lag_ms)),
                );
                state.gone = Some(delay.clone());
                delay
            };
            (
                wait,
                ReadScopeGuard {
                    inner: Arc::clone(&self.inner),
                    active: true,
                },
            )
        };

        gone_wait.wait().await;
        picture().await
    }

    /// Marks that previously non-excluded content (such as an on-screen label) just left the
    /// screen so the next `left_out()` capture waits one `120 ms` frame-lag interval for stale
    /// buffered frames to drain (`pointer.js::Unseen.leave`).
    pub fn leave(&self) {
        let delay = SharedDelay::new(
            self.inner
                .clock
                .sleep(Duration::from_millis(self.inner.picture_lag_ms)),
        );
        let mut state = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.settled = Some(delay);
    }

    /// Restores overlay opacity to `1.0` immediately (e.g. when the pointer starts moving or taps),
    /// unless a fallback screenshot `read()` is currently in flight (`pointer.js::Unseen.show`).
    pub fn show(&self) {
        self.inner.show_now(None);
    }

    /// Number of fallback screenshot `read()` operations currently in flight.
    pub fn active_readers(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .reading
    }

    /// Returns `true` while the overlay is faded to `opacity = 0.0` (either mid-read or lingering).
    pub fn is_faded_out(&self) -> bool {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .gone
            .is_some()
    }
}

#[derive(Default)]
struct Win32PinState {
    pinned: bool,
    #[cfg(windows)]
    previous_clip: Option<windows::Win32::Foundation::RECT>,
}

/// Native Windows `user32.dll` [`PointerDriver`] (`native.js::windows`).
///
/// Wraps `SetCursorPos`, `GetCursorPos`, 1×1 `ClipCursor` pinning (restoring any prior clip rect
/// on `unpin` or `Drop`), and `GetAsyncKeyState` physical button press detection.
#[derive(Default)]
pub struct Win32PointerDriver {
    pin_state: Mutex<Win32PinState>,
}

impl std::fmt::Debug for Win32PointerDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Win32PointerDriver")
            .field("is_pinned", &self.is_pinned())
            .finish()
    }
}

impl Win32PointerDriver {
    /// Creates a new unpinned [`Win32PointerDriver`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if this driver currently holds an active 1×1 `ClipCursor` pin.
    pub fn is_pinned(&self) -> bool {
        self.pin_state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .pinned
    }

    /// Queries the live physical cursor coordinate via `GetCursorPos` (`native.js::cursorPixels`).
    pub fn cursor_pixels(&self) -> Result<ScreenPoint, String> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;
            let mut pt = POINT::default();
            unsafe { GetCursorPos(&mut pt) }.map_err(|_| TARGET_CHANGED_MSG.to_string())?;
            Ok(ScreenPoint { x: pt.x, y: pt.y })
        }
        #[cfg(not(windows))]
        {
            Err("Win32PointerDriver requires Windows".into())
        }
    }

    /// Confirms that a currently pinned cursor still sits on `expected` right before `SendInput`
    /// (`native.js` post-check inside `click`).
    pub fn verify_pinned_cursor(&self, expected: ScreenPoint) -> Result<(), PointerError> {
        if self.is_pinned() {
            let at = self.cursor_pixels().map_err(PointerError::Driver)?;
            if at != expected {
                return Err(PointerError::Driver(TARGET_CHANGED_MSG.into()));
            }
        }
        Ok(())
    }

    fn release_pin_inner(&self) {
        let mut guard = self
            .pin_state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !guard.pinned {
            return;
        }
        guard.pinned = false;
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::ClipCursor;
            let prev = guard.previous_clip.take();
            unsafe {
                if ClipCursor(prev.as_ref().map(std::ptr::from_ref)).is_err() {
                    let _ = ClipCursor(None);
                }
            }
        }
    }
}

impl Drop for Win32PointerDriver {
    fn drop(&mut self) {
        self.release_pin_inner();
    }
}

impl PointerDriver for Win32PointerDriver {
    fn move_to(&self, point: ScreenPoint) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::SetCursorPos;
            unsafe { SetCursorPos(point.x, point.y) }
                .map_err(|_| WINDOWS_BLOCKED_INPUT_MSG.to_string())
        }
        #[cfg(not(windows))]
        {
            let _ = point;
            Err("Win32PointerDriver requires Windows".into())
        }
    }

    fn pressing(&self) -> bool {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                GetAsyncKeyState, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON,
            };
            [VK_LBUTTON.0, VK_RBUTTON.0, VK_MBUTTON.0]
                .into_iter()
                .any(|vk| (unsafe { GetAsyncKeyState(i32::from(vk)) } as u16 & 0x8000) != 0)
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    fn pin(&self, point: ScreenPoint) -> Result<(), String> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::RECT;
            use windows::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClipCursor};

            let mut guard = self
                .pin_state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if !guard.pinned {
                let mut prev = RECT::default();
                if unsafe { GetClipCursor(&mut prev) }.is_ok() {
                    guard.previous_clip = Some(prev);
                }
            }
            let area = RECT {
                left: point.x,
                top: point.y,
                right: point.x.saturating_add(1),
                bottom: point.y.saturating_add(1),
            };
            unsafe { ClipCursor(Some(&area)) }.map_err(|_| TARGET_CHANGED_MSG.to_string())?;
            guard.pinned = true;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            let _ = point;
            Err("Win32PointerDriver requires Windows".into())
        }
    }

    fn unpin(&self) {
        self.release_pin_inner();
    }
}

/// Native Win32 layered [`OverlayWindow`] adapter for [`Unseen`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Win32OverlayWindow {
    hwnd: isize,
}

impl Win32OverlayWindow {
    /// Wraps a raw Win32 `HWND` (`isize`).
    pub const fn new(hwnd: isize) -> Self {
        Self { hwnd }
    }

    /// Raw Win32 `HWND` value.
    pub const fn hwnd(self) -> isize {
        self.hwnd
    }
}

impl OverlayWindow for Win32OverlayWindow {
    fn is_destroyed(&self) -> bool {
        if self.hwnd == 0 {
            return true;
        }
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::HWND;
            use windows::Win32::UI::WindowsAndMessaging::IsWindow;
            let h = HWND(self.hwnd as *mut std::ffi::c_void);
            !unsafe { IsWindow(Some(h)) }.as_bool()
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    fn set_opacity(&self, opacity: f32) {
        if self.hwnd == 0 {
            return;
        }
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::{COLORREF, HWND};
            use windows::Win32::UI::WindowsAndMessaging::{
                GWL_EXSTYLE, GetWindowLongPtrW, IsWindow, LWA_ALPHA, SetLayeredWindowAttributes,
                SetWindowLongPtrW, WS_EX_LAYERED,
            };
            let h = HWND(self.hwnd as *mut std::ffi::c_void);
            if !unsafe { IsWindow(Some(h)) }.as_bool() {
                return;
            }
            let clamped = if opacity.is_finite() {
                opacity.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let alpha = (clamped * 255.0).round() as u8;
            unsafe {
                let ex_style = GetWindowLongPtrW(h, GWL_EXSTYLE);
                let layered_bit = WS_EX_LAYERED.0 as isize;
                if (ex_style & layered_bit) == 0 {
                    let _ = SetWindowLongPtrW(h, GWL_EXSTYLE, ex_style | layered_bit);
                }
                if let Err(err) = SetLayeredWindowAttributes(h, COLORREF(0), alpha, LWA_ALPHA) {
                    tracing::debug!(
                        "SetLayeredWindowAttributes({:#x}, {alpha}) failed: {err}",
                        self.hwnd
                    );
                }
            }
        }
        #[cfg(not(windows))]
        {
            let _ = opacity;
        }
    }
}

/// Returns `true` when Windows currently honors `WDA_EXCLUDEFROMCAPTURE` (`0x11`) on `hwnd`
/// (`native.js::leftOut`).
///
/// Must be queried dynamically rather than cached while `hwnd` is hidden, because Windows
/// refuses or defers display-affinity queries on hidden windows even when exclusion takes effect
/// immediately upon showing.
pub fn is_window_left_out_of_capture(hwnd_raw: isize) -> bool {
    if hwnd_raw == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
        };
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        let mut affinity = 0u32;
        unsafe { GetWindowDisplayAffinity(hwnd, &mut affinity) }.is_ok()
            && affinity == WDA_EXCLUDEFROMCAPTURE.0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Requests `WDA_EXCLUDEFROMCAPTURE` on `hwnd_raw` and verifies via readback that DWM accepted it.
pub fn enable_window_capture_exclusion(hwnd_raw: isize) -> bool {
    if hwnd_raw == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE,
        };
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        if unsafe { SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) }.is_err() {
            return false;
        }
        is_window_left_out_of_capture(hwnd_raw)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Queries the exact physical pixel rectangle of the Windows monitor matching `estimate`
/// (`MonitorFromRect(..., MONITOR_DEFAULTTONULL)` + `GetMonitorInfoW`), rejecting stale or
/// rescaled displays (`native.js::monitorPixels`).
pub fn query_monitor_physical_bounds(
    estimate: DisplayBounds,
    scale_factor: f64,
) -> Result<DisplayBounds, PointerError> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONULL, MONITORINFO, MonitorFromRect,
        };

        if estimate.width == 0 || estimate.height == 0 {
            return Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()));
        }
        let rect = RECT {
            left: estimate.x,
            top: estimate.y,
            right: estimate
                .x
                .saturating_add(estimate.width.min(i32::MAX as u32) as i32),
            bottom: estimate
                .y
                .saturating_add(estimate.height.min(i32::MAX as u32) as i32),
        };
        let hmon = unsafe { MonitorFromRect(&raw const rect, MONITOR_DEFAULTTONULL) };
        if hmon.is_invalid() {
            return Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()));
        }
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !unsafe { GetMonitorInfoW(hmon, &mut info) }.as_bool() {
            return Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()));
        }
        let width =
            (i64::from(info.rcMonitor.right) - i64::from(info.rcMonitor.left)).max(0) as u32;
        let height =
            (i64::from(info.rcMonitor.bottom) - i64::from(info.rcMonitor.top)).max(0) as u32;
        let actual = DisplayBounds {
            x: info.rcMonitor.left,
            y: info.rcMonitor.top,
            width,
            height,
        };
        validate_monitor_bounds_match(estimate, actual, scale_factor)
    }
    #[cfg(not(windows))]
    {
        let _ = (estimate, scale_factor);
        Err(PointerError::Driver(
            "Monitor query requires Windows".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum DeskEvent {
        Move(i32, i32),
        Pin(i32, i32),
        Unpin,
        Wait(u64),
        Click(i32, i32),
        Input,
    }

    struct DeskState {
        at: ScreenPoint,
        log: Vec<DeskEvent>,
        waits: usize,
        pinned: bool,
    }

    type MoveHook = Box<dyn FnMut(ScreenPoint, &mut DeskState) -> Result<(), String> + Send>;

    struct MockDriver {
        state: Arc<Mutex<DeskState>>,
        pressing_fn: Box<dyn Fn(&DeskState) -> bool + Send + Sync>,
        move_hook: Mutex<Option<MoveHook>>,
        record_pins: AtomicBool,
        fail_pin: AtomicBool,
    }

    impl PointerDriver for MockDriver {
        fn move_to(&self, point: ScreenPoint) -> Result<(), String> {
            let mut hook_guard = self.move_hook.lock().unwrap();
            let mut state = self.state.lock().unwrap();
            if let Some(hook) = hook_guard.as_mut() {
                hook(point, &mut state)
            } else {
                state.at = point;
                state.log.push(DeskEvent::Move(point.x, point.y));
                Ok(())
            }
        }

        fn pressing(&self) -> bool {
            let state = self.state.lock().unwrap();
            (self.pressing_fn)(&state)
        }

        fn pin(&self, point: ScreenPoint) -> Result<(), String> {
            let mut state = self.state.lock().unwrap();
            if self.record_pins.load(Ordering::SeqCst) {
                state.log.push(DeskEvent::Pin(point.x, point.y));
            }
            if self.fail_pin.load(Ordering::SeqCst) {
                return Err(TARGET_CHANGED_MSG.into());
            }
            state.pinned = true;
            Ok(())
        }

        fn unpin(&self) {
            let mut state = self.state.lock().unwrap();
            if self.record_pins.load(Ordering::SeqCst) {
                state.log.push(DeskEvent::Unpin);
            }
            state.pinned = false;
        }
    }

    struct DeskHarness {
        state: Arc<Mutex<DeskState>>,
        pointer: Pointer<MockDriver, VirtualClock>,
    }

    impl DeskHarness {
        fn new(
            hand: impl Fn(&mut DeskState, usize) + Send + Sync + 'static,
            pressing: impl Fn(&DeskState) -> bool + Send + Sync + 'static,
            log_waits: bool,
        ) -> Self {
            let state = Arc::new(Mutex::new(DeskState {
                at: ScreenPoint::new(10, 20),
                log: Vec::new(),
                waits: 0,
                pinned: false,
            }));
            let clock_state = Arc::clone(&state);
            let clock = VirtualClock::immediate_with_hook(move |ms| {
                let mut guard = clock_state.lock().unwrap();
                guard.waits += 1;
                let wait_num = guard.waits;
                if log_waits {
                    guard.log.push(DeskEvent::Wait(ms));
                }
                hand(&mut guard, wait_num);
            });
            let driver = MockDriver {
                state: Arc::clone(&state),
                pressing_fn: Box::new(pressing),
                move_hook: Mutex::new(None),
                record_pins: AtomicBool::new(false),
                fail_pin: AtomicBool::new(false),
            };
            let cursor_state = Arc::clone(&state);
            let pointer =
                Pointer::with_clock(driver, move || Ok(cursor_state.lock().unwrap().at), clock);
            Self { state, pointer }
        }

        fn cursor(&self) -> ScreenPoint {
            self.state.lock().unwrap().at
        }

        fn waits(&self) -> usize {
            self.state.lock().unwrap().waits
        }

        fn log(&self) -> Vec<DeskEvent> {
            self.state.lock().unwrap().log.clone()
        }
    }

    fn fine() -> impl Future<Output = Result<(), String>> {
        std::future::ready(Ok(()))
    }

    const TARGET: ScreenPoint = ScreenPoint::new(500, 300);

    #[tokio::test]
    async fn click_borrows_mouse_and_puts_it_back() {
        let desk = DeskHarness::new(|_, _| {}, |_| false, false);
        let state = Arc::clone(&desk.state);
        desk.pointer
            .borrow(TARGET, fine, |p| async move {
                state.lock().unwrap().log.push(DeskEvent::Click(p.x, p.y));
                Ok(())
            })
            .await
            .unwrap();

        assert_eq!(
            desk.log(),
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Click(500, 300),
                DeskEvent::Move(10, 20),
            ]
        );
    }

    #[tokio::test]
    async fn borrowed_mouse_rests_for_default_and_wheel_durations() {
        let desk = DeskHarness::new(|_, _| {}, |_| false, true);
        let state1 = Arc::clone(&desk.state);
        desk.pointer
            .borrow(TARGET, fine, |_| async move {
                state1.lock().unwrap().log.push(DeskEvent::Input);
                Ok(())
            })
            .await
            .unwrap();

        let state2 = Arc::clone(&desk.state);
        desk.pointer
            .borrow_for_wheel(TARGET, fine, |_| async move {
                state2.lock().unwrap().log.push(DeskEvent::Input);
                Ok(())
            })
            .await
            .unwrap();

        let non_moves: Vec<DeskEvent> = desk
            .log()
            .into_iter()
            .filter(|ev| !matches!(ev, DeskEvent::Move(_, _)))
            .collect();
        assert_eq!(
            non_moves,
            vec![
                DeskEvent::Wait(15),
                DeskEvent::Input,
                DeskEvent::Wait(30),
                DeskEvent::Wait(100),
                DeskEvent::Input,
                DeskEvent::Wait(30),
            ]
        );
    }

    #[tokio::test]
    async fn moving_hand_does_not_stop_click_and_keeps_its_movement() {
        let desk = DeskHarness::new(
            |state, _| {
                state.at = ScreenPoint::new(state.at.x + 40, state.at.y - 5);
            },
            |_| false,
            false,
        );
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let clicks_ref = Arc::clone(&clicks);
        let state_ref = Arc::clone(&desk.state);
        desk.pointer
            .borrow(TARGET, fine, |p| async move {
                let actual_x = state_ref.lock().unwrap().at.x;
                clicks_ref.lock().unwrap().push((p.x, p.y, actual_x));
                Ok(())
            })
            .await
            .unwrap();

        assert_eq!(*clicks.lock().unwrap(), vec![(500, 300, 500)]);
        assert_eq!(desk.cursor(), ScreenPoint::new(50, 15));
    }

    #[tokio::test]
    async fn stop_while_mouse_is_borrowed_sends_no_click_and_gives_it_back() {
        let desk = DeskHarness::new(|_, _| {}, |_| false, false);
        let checks = Arc::new(AtomicUsize::new(0));
        let checks_ref = Arc::clone(&checks);
        let res: Result<(), PointerError> = desk
            .pointer
            .borrow(
                TARGET,
                move || {
                    let n = checks_ref.fetch_add(1, Ordering::SeqCst) + 1;
                    async move {
                        if n == 2 {
                            Err("Cancelled".into())
                        } else {
                            Ok(())
                        }
                    }
                },
                |_| async { panic!("must not click after cancellation") },
            )
            .await;

        assert_eq!(res, Err(PointerError::CheckFailed("Cancelled".into())));
        assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
    }

    #[tokio::test]
    async fn stop_or_changed_target_during_corrective_move_prevents_input() {
        for reason in ["Cancelled", "target changed"] {
            let desk = DeskHarness::new(
                |state, _| {
                    state.at.x += 1;
                },
                |_| false,
                false,
            );
            let stopped = Arc::new(AtomicBool::new(false));
            let stopped_in_move = Arc::clone(&stopped);
            *desk.pointer.driver().move_hook.lock().unwrap() = Some(Box::new(move |pt, state| {
                state.at = pt;
                state.log.push(DeskEvent::Move(pt.x, pt.y));
                if state.log.len() == 2 {
                    stopped_in_move.store(true, Ordering::SeqCst);
                }
                Ok(())
            }));

            let reason_owned = reason.to_string();
            let stopped_in_check = Arc::clone(&stopped);
            let res: Result<(), PointerError> = desk
                .pointer
                .borrow(
                    TARGET,
                    move || {
                        let flag = stopped_in_check.load(Ordering::SeqCst);
                        let msg = reason_owned.clone();
                        async move { if flag { Err(msg) } else { Ok(()) } }
                    },
                    |_| async { panic!("must not dispatch input") },
                )
                .await;

            assert_eq!(res, Err(PointerError::CheckFailed(reason.into())));
            assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
        }
    }

    #[tokio::test]
    async fn drag_starting_while_pointer_is_borrowed_releases_without_clicking() {
        let desk = DeskHarness::new(|_, _| {}, |state| state.waits > 0, false);
        desk.pointer
            .driver()
            .record_pins
            .store(true, Ordering::SeqCst);

        let res: Result<(), PointerError> = desk
            .pointer
            .borrow(TARGET, fine, |_| async {
                panic!("must not click during user drag")
            })
            .await;

        assert_eq!(res, Err(PointerError::UserTookControl));
        assert_eq!(res.unwrap_err().to_string(), USER_TOOK_CONTROL_MSG);
        assert_eq!(desk.waits(), 1);
        assert_eq!(
            desk.log(),
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Pin(500, 300),
                DeskEvent::Unpin,
                DeskEvent::Move(10, 20),
            ]
        );
    }

    #[tokio::test]
    async fn failed_click_is_not_repeated_and_mouse_still_goes_back() {
        let desk = DeskHarness::new(|_, _| {}, |_| false, false);
        let clicks = Arc::new(AtomicUsize::new(0));
        let clicks_ref = Arc::clone(&clicks);
        let res: Result<(), PointerError> = desk
            .pointer
            .borrow(TARGET, fine, |_| async move {
                clicks_ref.fetch_add(1, Ordering::SeqCst);
                Err("blocked".into())
            })
            .await;

        assert_eq!(res, Err(PointerError::Action("blocked".into())));
        assert_eq!(clicks.load(Ordering::SeqCst), 1);
        assert_eq!(desk.cursor(), ScreenPoint::new(10, 20));
    }

    #[tokio::test]
    async fn click_opening_admin_window_still_succeeds_if_restore_move_blocked() {
        let desk = DeskHarness::new(|_, _| {}, |_| false, false);
        let clicks = Arc::new(AtomicUsize::new(0));
        let clicks_in_move = Arc::clone(&clicks);
        *desk.pointer.driver().move_hook.lock().unwrap() = Some(Box::new(move |pt, state| {
            if clicks_in_move.load(Ordering::SeqCst) > 0 {
                return Err(WINDOWS_BLOCKED_INPUT_MSG.into());
            }
            state.at = pt;
            state.log.push(DeskEvent::Move(pt.x, pt.y));
            Ok(())
        }));

        let clicks_in_act = Arc::clone(&clicks);
        desk.pointer
            .borrow(TARGET, fine, |_| async move {
                clicks_in_act.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(clicks.load(Ordering::SeqCst), 1);

        // A subsequent borrow where the initial move is blocked still reports why.
        let second = desk
            .pointer
            .borrow(TARGET, fine, |_| async { Ok(()) })
            .await;
        assert_eq!(
            second,
            Err(PointerError::Driver(WINDOWS_BLOCKED_INPUT_MSG.into()))
        );
    }

    #[tokio::test]
    async fn windows_pin_holds_target_and_always_lets_go_on_ok_err_and_pin_failure() {
        for fails in [false, true] {
            let desk = DeskHarness::new(|_, _| {}, |_| false, false);
            desk.pointer
                .driver()
                .record_pins
                .store(true, Ordering::SeqCst);
            let state_ref = Arc::clone(&desk.state);
            let _ = desk
                .pointer
                .borrow(TARGET, fine, move |p| async move {
                    state_ref
                        .lock()
                        .unwrap()
                        .log
                        .push(DeskEvent::Click(p.x, p.y));
                    if fails { Err("blocked".into()) } else { Ok(()) }
                })
                .await;

            assert_eq!(
                desk.log(),
                vec![
                    DeskEvent::Move(500, 300),
                    DeskEvent::Pin(500, 300),
                    DeskEvent::Click(500, 300),
                    DeskEvent::Unpin,
                    DeskEvent::Move(10, 20),
                ]
            );
            assert!(!desk.state.lock().unwrap().pinned);
        }

        // Even if `ClipCursor` (`pin`) itself fails after the initial move, `unpin` and restore run.
        let pin_fail_desk = DeskHarness::new(|_, _| {}, |_| false, false);
        pin_fail_desk
            .pointer
            .driver()
            .record_pins
            .store(true, Ordering::SeqCst);
        pin_fail_desk
            .pointer
            .driver()
            .fail_pin
            .store(true, Ordering::SeqCst);
        let err = pin_fail_desk
            .pointer
            .borrow(TARGET, fine, |_| async { Ok(()) })
            .await;
        assert_eq!(err, Err(PointerError::Driver(TARGET_CHANGED_MSG.into())));
        assert_eq!(
            pin_fail_desk.log(),
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Pin(500, 300),
                DeskEvent::Unpin,
                DeskEvent::Move(10, 20),
            ]
        );
    }

    #[tokio::test]
    async fn late_cursor_position_far_or_near_never_throws_mouse_across_screen() {
        for near_target in [TARGET, ScreenPoint::new(90, 60)] {
            let state = Arc::new(Mutex::new(DeskState {
                at: ScreenPoint::new(10, 20),
                log: Vec::new(),
                waits: 0,
                pinned: false,
            }));
            let driver = MockDriver {
                state: Arc::clone(&state),
                pressing_fn: Box::new(|_| false),
                move_hook: Mutex::new(None),
                record_pins: AtomicBool::new(false),
                fail_pin: AtomicBool::new(false),
            };
            // Simulate stale OS cursor readback always reporting the original home position.
            let pointer = Pointer::with_clock(
                driver,
                || Ok(ScreenPoint::new(10, 20)),
                VirtualClock::immediate(),
            );
            pointer
                .borrow(near_target, fine, |_| async { Ok(()) })
                .await
                .unwrap();

            let last_move = state.lock().unwrap().log.last().cloned();
            assert_eq!(last_move, Some(DeskEvent::Move(10, 20)));
        }
    }

    #[test]
    fn hand_delta_boundary_and_overflow_guards() {
        let home = ScreenPoint::new(100, 100);
        let target = ScreenPoint::new(500, 300);

        // Exact 200 px radius (120^2 + 160^2 = 40,000 = 200^2) is preserved.
        assert_eq!(
            compute_hand_delta(home, target, ScreenPoint::new(620, 460)),
            ScreenDelta::new(120, 160)
        );
        assert_eq!(
            compute_hand_delta(home, target, ScreenPoint::new(700, 300)),
            ScreenDelta::new(200, 0)
        );

        // 200.0025 px (200^2 + 1^2 = 40,001 > 40,000) is rejected as stale/implausible.
        assert_eq!(
            compute_hand_delta(home, target, ScreenPoint::new(700, 301)),
            ScreenDelta::ZERO
        );

        // Exact `now == home` within 200 px is rejected as stale pre-move readback.
        assert_eq!(
            compute_hand_delta(home, ScreenPoint::new(150, 140), home),
            ScreenDelta::ZERO
        );

        // Extreme coordinates never overflow.
        assert_eq!(
            compute_hand_delta(
                ScreenPoint::new(i32::MIN, i32::MIN),
                ScreenPoint::new(i32::MAX, i32::MAX),
                ScreenPoint::new(i32::MIN + 1, i32::MIN + 1),
            ),
            ScreenDelta::ZERO
        );
    }

    #[tokio::test]
    async fn free_waits_for_drag_to_end_and_gives_up_without_touching_mouse() {
        let desk = DeskHarness::new(|_, _| {}, |state| state.waits < 3, false);
        let state_ref = Arc::clone(&desk.state);
        desk.pointer
            .borrow(TARGET, fine, move |p| async move {
                state_ref
                    .lock()
                    .unwrap()
                    .log
                    .push(DeskEvent::Click(p.x, p.y));
                Ok(())
            })
            .await
            .unwrap();
        assert_eq!(desk.waits(), 5);

        let stuck = DeskHarness::new(|_, _| {}, |_| true, false);
        let err: Result<(), PointerError> = stuck
            .pointer
            .borrow(TARGET, fine, |_| async {
                panic!("must not click while drag remains stuck")
            })
            .await;
        assert_eq!(err, Err(PointerError::UserTookControl));
        assert_eq!(stuck.log(), Vec::<DeskEvent>::new());
    }

    #[tokio::test]
    async fn to_screen_mapper_scales_driver_moves_pins_and_restored_point() {
        let state = Arc::new(Mutex::new(DeskState {
            at: ScreenPoint::new(10, 20),
            log: Vec::new(),
            waits: 0,
            pinned: false,
        }));
        let driver = MockDriver {
            state: Arc::clone(&state),
            pressing_fn: Box::new(|_| false),
            move_hook: Mutex::new(Some(Box::new(|screen_pt, st| {
                // Store logical DIP coordinates in `st.at` while logging physical pixels.
                st.at = ScreenPoint::new(screen_pt.x / 2, screen_pt.y / 2);
                st.log.push(DeskEvent::Move(screen_pt.x, screen_pt.y));
                Ok(())
            }))),
            record_pins: AtomicBool::new(true),
            fail_pin: AtomicBool::new(false),
        };
        let cursor_state = Arc::clone(&state);
        let pointer = Pointer::with_clock(
            driver,
            move || Ok(cursor_state.lock().unwrap().at),
            VirtualClock::immediate(),
        )
        .with_to_screen(|pt| ScreenPoint::new(pt.x * 2, pt.y * 2));

        let placed = pointer
            .borrow(ScreenPoint::new(250, 150), fine, |place| async move {
                Ok(place)
            })
            .await
            .unwrap();

        assert_eq!(placed, ScreenPoint::new(500, 300));
        assert_eq!(
            state.lock().unwrap().log,
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Pin(500, 300),
                DeskEvent::Unpin,
                DeskEvent::Move(20, 40),
            ]
        );
    }

    #[tokio::test]
    async fn dropping_borrow_future_mid_await_unpins_and_restores_cursor() {
        let state = Arc::new(Mutex::new(DeskState {
            at: ScreenPoint::new(25, 35),
            log: Vec::new(),
            waits: 0,
            pinned: false,
        }));
        let clock = VirtualClock::timed();
        let driver = MockDriver {
            state: Arc::clone(&state),
            pressing_fn: Box::new(|_| false),
            move_hook: Mutex::new(None),
            record_pins: AtomicBool::new(true),
            fail_pin: AtomicBool::new(false),
        };
        let cursor_state = Arc::clone(&state);
        let pointer =
            Pointer::with_clock(driver, move || Ok(cursor_state.lock().unwrap().at), clock);

        {
            let mut fut = Box::pin(pointer.borrow(TARGET, fine, |_| async { Ok(()) }));
            // Poll once: enters `borrow`, moves to TARGET, pins cursor, and suspends on `15 ms` sleep.
            tokio::select! {
                biased;
                _ = &mut fut => panic!("timed clock should remain pending"),
                _ = std::future::ready(()) => {}
            }
            assert!(state.lock().unwrap().pinned);
            assert_eq!(state.lock().unwrap().at, TARGET);
            // `fut` drops at scope exit!
        }

        let guard = state.lock().unwrap();
        assert!(
            !guard.pinned,
            "RAII BorrowCleanupGuard must release ClipCursor on drop"
        );
        assert_eq!(guard.at, ScreenPoint::new(25, 35));
        assert_eq!(
            guard.log,
            vec![
                DeskEvent::Move(500, 300),
                DeskEvent::Pin(500, 300),
                DeskEvent::Unpin,
                DeskEvent::Move(25, 35),
            ]
        );
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum UnseenEvent {
        Opacity(u8),
        Wait,
        Read,
    }

    #[derive(Clone)]
    struct MockOverlayWin {
        destroyed: Arc<AtomicBool>,
        log: Arc<Mutex<Vec<UnseenEvent>>>,
    }

    impl OverlayWindow for MockOverlayWin {
        fn is_destroyed(&self) -> bool {
            self.destroyed.load(Ordering::SeqCst)
        }

        fn set_opacity(&self, opacity: f32) {
            let pct = (opacity * 100.0).round() as u8;
            self.log.lock().unwrap().push(UnseenEvent::Opacity(pct));
        }
    }

    type UnseenHarness = (
        Unseen<MockOverlayWin, VirtualClock>,
        VirtualClock,
        Arc<Mutex<Vec<UnseenEvent>>>,
        Arc<AtomicBool>,
    );

    fn make_unseen_harness(
        left_out: impl Fn() -> bool + Send + Sync + 'static,
        showing: impl Fn() -> bool + Send + Sync + 'static,
        sleep_mode: VirtualSleepMode,
    ) -> UnseenHarness {
        let log = Arc::new(Mutex::new(Vec::new()));
        let destroyed = Arc::new(AtomicBool::new(false));
        let log_for_clock = Arc::clone(&log);
        let clock = VirtualClock::new(
            sleep_mode,
            Some(Arc::new(move |_| {
                log_for_clock.lock().unwrap().push(UnseenEvent::Wait);
            })),
        );
        let win = MockOverlayWin {
            destroyed: Arc::clone(&destroyed),
            log: Arc::clone(&log),
        };
        let unseen = Unseen::with_clock(win, left_out, showing, clock.clone());
        (unseen, clock, log, destroyed)
    }

    #[tokio::test]
    async fn unseen_fades_pointer_where_windows_cannot_exclude_and_lingers_300ms() {
        // Hidden window neither fades nor waits.
        let (hidden, _, hidden_log, _) =
            make_unseen_harness(|| false, || false, VirtualSleepMode::Immediate);
        let pic: Result<&str, &str> = hidden
            .read(|| async {
                hidden_log.lock().unwrap().push(UnseenEvent::Read);
                Ok("picture")
            })
            .await;
        assert_eq!(pic, Ok("picture"));
        assert_eq!(*hidden_log.lock().unwrap(), vec![UnseenEvent::Read]);

        // Destroyed window neither fades nor waits.
        let (dead, _, dead_log, destroyed_flag) =
            make_unseen_harness(|| false, || true, VirtualSleepMode::Immediate);
        destroyed_flag.store(true, Ordering::SeqCst);
        let _ = dead
            .read(|| async {
                dead_log.lock().unwrap().push(UnseenEvent::Read);
                Ok::<_, &str>("picture")
            })
            .await;
        assert_eq!(*dead_log.lock().unwrap(), vec![UnseenEvent::Read]);

        // Visible Win10 window (`left_out == false`):
        let (unseen, clock, log, _) =
            make_unseen_harness(|| false, || true, VirtualSleepMode::Immediate);
        let read_pic = || {
            let log_ref = Arc::clone(&log);
            async move {
                log_ref.lock().unwrap().push(UnseenEvent::Read);
                Ok::<&str, &str>("picture")
            }
        };

        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![
                UnseenEvent::Opacity(0),
                UnseenEvent::Wait,
                UnseenEvent::Read
            ]
        );

        // A picture 250 ms later does not blink or wait again, and resets the 300 ms linger timer.
        clock.advance_ms(250);
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        clock.advance_ms(250);
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![UnseenEvent::Read]
        );
        clock.advance_ms(50);
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![UnseenEvent::Opacity(100)]
        );

        // Immediate `show()` restores right away (idempotently), cancels linger, and next read waits.
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        unseen.show();
        unseen.show();
        clock.advance_ms(300);
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![
                UnseenEvent::Opacity(0),
                UnseenEvent::Wait,
                UnseenEvent::Read,
                UnseenEvent::Opacity(100),
                UnseenEvent::Opacity(0),
                UnseenEvent::Wait,
                UnseenEvent::Read,
            ]
        );
    }

    #[tokio::test]
    async fn unseen_concurrent_reads_share_fade_and_ignore_mid_flight_show() {
        let (unseen, clock, log, _) =
            make_unseen_harness(|| false, || true, VirtualSleepMode::Timed);

        let mut failed_fut = Box::pin(unseen.read(|| async { Err::<&str, &str>("no screen") }));
        let log_for_ok = Arc::clone(&log);
        let mut ok_fut = Box::pin(unseen.read(|| async move {
            log_for_ok.lock().unwrap().push(UnseenEvent::Read);
            Ok::<&str, &str>("picture")
        }));

        // Poll both futures up to the shared 120 ms `gone` fence.
        tokio::select! {
            biased;
            _ = &mut failed_fut => panic!("must wait for 120 ms pictureLag"),
            _ = std::future::ready(()) => {}
        }
        tokio::select! {
            biased;
            _ = &mut ok_fut => panic!("must wait for 120 ms pictureLag"),
            _ = std::future::ready(()) => {}
        }

        assert_eq!(unseen.active_readers(), 2);
        // `show()` while readers are in flight must never reveal the overlay in a picture.
        unseen.show();
        assert!(unseen.is_faded_out());

        // Advance past the 120 ms picture lag and drive both futures to completion.
        clock.advance_ms(PICTURE_LAG_MS);
        assert_eq!(failed_fut.await, Err("no screen"));
        assert_eq!(unseen.active_readers(), 1);
        assert_eq!(ok_fut.await, Ok("picture"));
        assert_eq!(unseen.active_readers(), 0);

        // Only after 300 ms from the LAST reader finishing does opacity return to 1.0.
        clock.advance_ms(UNSEEN_LINGER_MS);
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![
                UnseenEvent::Opacity(0),
                UnseenEvent::Wait,
                UnseenEvent::Read,
                UnseenEvent::Opacity(100),
            ]
        );
    }

    #[tokio::test]
    async fn unseen_skips_wait_when_windows_excludes_pointer_except_after_leave() {
        let shown = Arc::new(AtomicBool::new(false));
        let shown_left = Arc::clone(&shown);
        let shown_vis = Arc::clone(&shown);
        let (unseen, _, log, _) = make_unseen_harness(
            move || shown_left.load(Ordering::SeqCst),
            move || shown_vis.load(Ordering::SeqCst),
            VirtualSleepMode::Immediate,
        );
        let read_pic = || {
            let log_ref = Arc::clone(&log);
            async move {
                log_ref.lock().unwrap().push(UnseenEvent::Read);
                Ok::<&str, &str>("picture")
            }
        };

        // Initially hidden (`left_out` would refuse on Windows, so it must not be cached!).
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        shown.store(true, Ordering::SeqCst);
        for _ in 0..3 {
            assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        }
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![
                UnseenEvent::Read,
                UnseenEvent::Read,
                UnseenEvent::Read,
                UnseenEvent::Read,
            ]
        );

        // After `leave()`, the next read waits once for `pictureLag`, and later reads do not wait.
        unseen.leave();
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        assert_eq!(unseen.read(read_pic).await, Ok("picture"));
        assert_eq!(
            std::mem::take(&mut *log.lock().unwrap()),
            vec![UnseenEvent::Wait, UnseenEvent::Read, UnseenEvent::Read]
        );
    }

    #[tokio::test]
    async fn unseen_cancelled_read_future_still_decrements_readers_and_restores() {
        let (unseen, clock, log, _) =
            make_unseen_harness(|| false, || true, VirtualSleepMode::Timed);

        {
            let mut fut = Box::pin(unseen.read(|| async { Ok::<_, ()>("picture") }));
            tokio::select! {
                biased;
                _ = &mut fut => panic!("timed clock should suspend"),
                _ = std::future::ready(()) => {}
            }
            assert_eq!(unseen.active_readers(), 1);
            assert!(unseen.is_faded_out());
        }

        assert_eq!(unseen.active_readers(), 0);
        clock.advance_ms(UNSEEN_LINGER_MS);
        assert!(!unseen.is_faded_out());
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                UnseenEvent::Opacity(0),
                UnseenEvent::Wait,
                UnseenEvent::Opacity(100),
            ]
        );
    }

    #[test]
    fn grid_point_hits_exact_pixels_across_negative_and_positive_monitors() {
        // Mirrors OpenSky's `windows-pixels.test.js` multi-monitor virtual desktop sweep.
        let (vx, vy, vw, vh) = (-2560_i64, -720_i64, 4480_i64, 2160_i64);
        for left in [-2560_i32, 0_i32] {
            let width: u32 = if left != 0 { 2560 } else { 1920 };
            let bounds = DisplayBounds::new(left, -720, width, 1440);
            for gx in (0..=1000).step_by(10) {
                for gy in (0..=1000).step_by(10) {
                    let pt = grid_point(bounds, ScreenPoint::new(gx, gy));
                    assert!(
                        bounds.contains(pt),
                        "grid ({gx}, {gy}) escaped monitor bounds {bounds:?} -> {pt:?}"
                    );

                    // Encode into Win32 65536 virtual-desktop coordinates (ceil mapping) and decode back.
                    let norm_x = (((i64::from(pt.x) - vx) * 65_536 + vw - 1) / vw).max(0);
                    let norm_y = (((i64::from(pt.y) - vy) * 65_536 + vh - 1) / vh).max(0);
                    let decoded_x = ((norm_x * vw) / 65_536 + vx) as i32;
                    let decoded_y = ((norm_y * vh) / 65_536 + vy) as i32;
                    assert_eq!(decoded_x, pt.x);
                    assert_eq!(decoded_y, pt.y);
                }
            }

            // Grid 0 is first pixel; Grid 1000 is strictly `extent - 1` (never next monitor's pixel 0).
            assert_eq!(
                grid_point(bounds, ScreenPoint::new(0, 0)),
                ScreenPoint::new(left, -720)
            );
            assert_eq!(
                grid_point(bounds, ScreenPoint::new(1000, 1000)),
                ScreenPoint::new(left + width as i32 - 1, -720 + 1439)
            );
        }

        // Clamped helper keeps out-of-range coordinates inside bounds, and zero-extent is safe.
        let primary = DisplayBounds::new(0, 0, 1920, 1080);
        assert_eq!(
            grid_point_clamped(primary, ScreenPoint::new(-250, 1500)),
            ScreenPoint::new(0, 1079)
        );
        assert_eq!(
            grid_point(
                DisplayBounds::new(100, 200, 0, 0),
                ScreenPoint::new(500, 500)
            ),
            ScreenPoint::new(100, 200)
        );
    }

    #[test]
    fn monitor_bounds_validation_allows_dip_rounding_and_rejects_drift() {
        let actual = DisplayBounds::new(-2560, 0, 2560, 1440);
        // At 150% DPI (`scale = 1.5`), `ceil(1.5) == 2 px` rounding tolerance passes.
        let estimate_ok = DisplayBounds::new(-2560, 0, 2561, 1440);
        assert_eq!(
            validate_monitor_bounds_match(estimate_ok, actual, 1.5),
            Ok(actual)
        );

        // 3 px mismatch at 150% DPI fails closed with `Display changed. Ask again.`.
        let estimate_bad = DisplayBounds::new(-2560, 0, 2563, 1440);
        assert_eq!(
            validate_monitor_bounds_match(estimate_bad, actual, 1.5),
            Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
        );

        // Zero-dimension monitor always fails closed.
        assert_eq!(
            validate_monitor_bounds_match(
                DisplayBounds::new(0, 0, 0, 1080),
                DisplayBounds::new(0, 0, 0, 1080),
                1.0,
            ),
            Err(PointerError::Driver(DISPLAY_CHANGED_MSG.into()))
        );
    }

    #[tokio::test]
    async fn tokio_clock_drives_unseen_linger_timer_end_to_end() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let win = MockOverlayWin {
            destroyed: Arc::new(AtomicBool::new(false)),
            log: Arc::clone(&log),
        };
        let unseen = Unseen::with_timings(win, || false, || true, TokioClock::new(), 5, 15);
        let log_read = Arc::clone(&log);
        let out = unseen
            .read(|| async move {
                log_read.lock().unwrap().push(UnseenEvent::Read);
                Ok::<_, ()>(42)
            })
            .await;
        assert_eq!(out, Ok(42));
        assert!(unseen.is_faded_out());

        tokio::time::sleep(Duration::from_millis(45)).await;
        assert!(!unseen.is_faded_out());
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                UnseenEvent::Opacity(0),
                UnseenEvent::Read,
                UnseenEvent::Opacity(100),
            ]
        );
    }
}
