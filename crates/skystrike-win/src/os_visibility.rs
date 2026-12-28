//! Clean-room pure-Rust port of OpenSky's floating-bar visibility, parking,
//! focus-handoff, display-coverage, and pre-load mail queue (`opensky/app/visibility.js`).
//!
//! Combines:
//! - [`Visibility`]: state machine governing non-activating show (`show_inactive`),
//!   capture/pointer parking (`park`, `review`, `restore`), the `leaving` pre-hide
//!   callback (`> 150 ms` capture-frame visibility threshold), Windows automatic-listening
//!   `show_on_ready`, and compositor focus-handoff tracking (`reveal`, `cancel_focus`,
//!   `returned`).
//! - [`FocusRemap`] & [`FocusHandoffDriver`]: deterministic focus-return state machine
//!   ported from `remap(win, driver)` for compositors that grant keyboard focus even on
//!   non-activating reveals.
//! - [`coverage`]: normalized `[0.0, 1.0]` display coverage `[x, y, width, height]` of a
//!   window over a target display.
//! - [`everywhere`] & [`on_top`]: all-workspace/full-screen visibility and Windows
//!   `PopUpMenu` (`HWND_TOPMOST`) z-order level above the taskbar and full-screen apps.
//! - [`watch_active_window`]: periodic active-window watcher (`200 ms` default) that
//!   yields to user focus and auto-stops when the window is destroyed.
//! - [`let_go`]: focus return to the prior window with the Windows hide ->
//!   `show_inactive` -> re-focus fallback when Windows leaves the bar focused after blur.
//! - [`TrueFocusWindow`] / [`true_focus`]: OS-foreground-verified focus wrapper so
//!   Windows focus refusals (e.g., while Start is open) are never misread as user
//!   takeovers.
//! - [`MailQueue`]: pre-load message buffer that queues messages until `mark_ready()`
//!   (`did-finish-load`), then drains FIFO and forwards directly thereafter.
//! - [`Win32VisibilityWindow`] (`#[cfg(windows)]`): native Win32 `HWND` implementation
//!   backed by `ShowWindow(SW_SHOWNOACTIVATE / SW_HIDE)`, `GetForegroundWindow`,
//!   `SetForegroundWindow`, `GetWindowRect`, `IsWindow`, `IsWindowVisible`, and
//!   `SetWindowPos(HWND_TOPMOST / HWND_NOTOPMOST)`.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

/// Minimum time (ms) the bar must have been visible before hiding for it to be
/// considered present in the latest captured frame (`performance.now() - shown > 150`).
pub const LEAVING_VISIBLE_THRESHOLD_MS: u64 = 150;

/// [`Duration`] equivalent of [`LEAVING_VISIBLE_THRESHOLD_MS`].
pub const LEAVING_VISIBLE_THRESHOLD: Duration = Duration::from_millis(LEAVING_VISIBLE_THRESHOLD_MS);

/// Default polling interval (ms) for [`watch_active_window`].
pub const DEFAULT_ACTIVE_WATCH_INTERVAL_MS: u64 = 200;

/// [`Duration`] equivalent of [`DEFAULT_ACTIVE_WATCH_INTERVAL_MS`].
pub const DEFAULT_ACTIVE_WATCH_INTERVAL: Duration =
    Duration::from_millis(DEFAULT_ACTIVE_WATCH_INTERVAL_MS);

/// Maximum wait (ms) for querying the prior active window before revealing the bar
/// anyway so Stop is never hidden behind a slow helper (`setTimeout(() => reveal(null), 100)`).
pub const REMAP_ACTIVE_QUERY_TIMEOUT_MS: u64 = 100;

/// Watch timeout (ms) after reveal when the compositor reported a quiet window state.
pub const REMAP_WATCH_QUIET_MS: u64 = 80;

/// Default watch timeout (ms) after reveal or focus handoff.
pub const REMAP_WATCH_DEFAULT_MS: u64 = 250;

/// Raw native window handle (Win32 `HWND` cast to `u64`, matching
/// `win.getNativeWindowHandle().readBigUInt64LE()`).
pub type NativeWindowHandle = u64;

/// Target platform selector used for platform-specific visibility rules
/// (`process.platform === "win32"` checks in `visibility.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisibilityPlatform {
    Windows,
    MacOs,
    Linux,
}

impl VisibilityPlatform {
    /// Returns the compile-time host platform.
    #[inline]
    pub const fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Linux
        }
    }

    /// Returns `true` when running with Windows visibility semantics (`win32`).
    #[inline]
    pub const fn is_windows(self) -> bool {
        matches!(self, Self::Windows)
    }
}

/// Z-order level requested by [`on_top`].
///
/// Windows puts standard floating windows behind the taskbar, which full-screen
/// apps push down; `PopUpMenu` keeps the bar above both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AlwaysOnTopLevel {
    /// Above other windows, taskbar, and full-screen surfaces on Windows.
    PopUpMenu,
    /// Standard floating utility-panel level on macOS and Linux.
    Floating,
}

/// Options passed by [`everywhere`] to pin a window across all workspaces and
/// full-screen spaces without altering dock/process visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkspaceVisibilityOptions {
    pub visible_on_full_screen: bool,
    pub skip_transform_process_type: bool,
}

impl WorkspaceVisibilityOptions {
    /// Default options used by [`everywhere`].
    pub const EVERYWHERE: Self = Self {
        visible_on_full_screen: true,
        skip_transform_process_type: true,
    };
}

/// 2D point in screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenPoint {
    pub x: f64,
    pub y: f64,
}

impl ScreenPoint {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Axis-aligned rectangle `(x, y, width, height)` in screen coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl ScreenBounds {
    #[inline]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Half-open containment test matching `visibility.js`'s `park(point)`:
    /// `point.x >= x && point.y >= y && point.x < x + width && point.y < y + height`.
    #[inline]
    pub fn contains_point(&self, point: ScreenPoint) -> bool {
        point.x >= self.x
            && point.y >= self.y
            && point.x < self.x + self.width
            && point.y < self.y + self.height
    }
}

/// Normalized `[0.0, 1.0]` portion of a display covered by a window
/// (`[x, y, width, height]` returned by `coverage()`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedCoverage {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl NormalizedCoverage {
    /// Returns `[x, y, width, height]` matching OpenSky's 4-element tuple format.
    #[inline]
    pub const fn as_array(self) -> [f64; 4] {
        [self.x, self.y, self.width, self.height]
    }
}

/// Lightweight identity of an OS window used during focus handoff (`{ pid, address }`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowRef {
    pub pid: u32,
    pub address: u64,
}

impl WindowRef {
    #[inline]
    pub const fn new(pid: u32, address: u64) -> Self {
        Self { pid, address }
    }
}

/// Returns `true` when `a` is `Some` and has the exact same `pid` and `address` as `b`
/// (`sameWindow` in `visibility.js`).
#[inline]
pub fn same_window(a: Option<&WindowRef>, b: &WindowRef) -> bool {
    matches!(a, Some(lhs) if lhs.pid == b.pid && lhs.address == b.address)
}

/// Abstraction over a floating bar / overlay window controlled by [`Visibility`] and
/// the standalone visibility helpers.
pub trait VisibilityWindow {
    /// Returns `true` if the underlying native window has been destroyed or closed.
    fn is_destroyed(&self) -> bool;

    /// Returns `true` if the window is currently visible.
    fn is_visible(&self) -> bool;

    /// Returns `true` if the window currently holds keyboard focus.
    fn is_focused(&self) -> bool;

    /// Returns the window's current screen bounds.
    fn bounds(&self) -> ScreenBounds;

    /// Returns the raw OS window handle (`HWND` on Windows, `0` if unavailable).
    fn native_handle(&self) -> NativeWindowHandle;

    /// Shows the window without activating it or stealing keyboard focus.
    fn show_inactive(&self);

    /// Hides the window.
    fn hide(&self);

    /// Relinquishes keyboard focus from the window.
    fn blur(&self);

    /// Configures always-on-top z-order at the requested [`AlwaysOnTopLevel`].
    fn set_always_on_top(&self, enabled: bool, level: AlwaysOnTopLevel);

    /// Configures visibility across all workspaces and full-screen spaces.
    fn set_visible_on_all_workspaces(&self, enabled: bool, options: WorkspaceVisibilityOptions);
}

impl<W: VisibilityWindow + ?Sized> VisibilityWindow for &W {
    fn is_destroyed(&self) -> bool {
        (**self).is_destroyed()
    }
    fn is_visible(&self) -> bool {
        (**self).is_visible()
    }
    fn is_focused(&self) -> bool {
        (**self).is_focused()
    }
    fn bounds(&self) -> ScreenBounds {
        (**self).bounds()
    }
    fn native_handle(&self) -> NativeWindowHandle {
        (**self).native_handle()
    }
    fn show_inactive(&self) {
        (**self).show_inactive()
    }
    fn hide(&self) {
        (**self).hide()
    }
    fn blur(&self) {
        (**self).blur()
    }
    fn set_always_on_top(&self, enabled: bool, level: AlwaysOnTopLevel) {
        (**self).set_always_on_top(enabled, level)
    }
    fn set_visible_on_all_workspaces(&self, enabled: bool, options: WorkspaceVisibilityOptions) {
        (**self).set_visible_on_all_workspaces(enabled, options)
    }
}

impl<W: VisibilityWindow + ?Sized> VisibilityWindow for Arc<W> {
    fn is_destroyed(&self) -> bool {
        (**self).is_destroyed()
    }
    fn is_visible(&self) -> bool {
        (**self).is_visible()
    }
    fn is_focused(&self) -> bool {
        (**self).is_focused()
    }
    fn bounds(&self) -> ScreenBounds {
        (**self).bounds()
    }
    fn native_handle(&self) -> NativeWindowHandle {
        (**self).native_handle()
    }
    fn show_inactive(&self) {
        (**self).show_inactive()
    }
    fn hide(&self) {
        (**self).hide()
    }
    fn blur(&self) {
        (**self).blur()
    }
    fn set_always_on_top(&self, enabled: bool, level: AlwaysOnTopLevel) {
        (**self).set_always_on_top(enabled, level)
    }
    fn set_visible_on_all_workspaces(&self, enabled: bool, options: WorkspaceVisibilityOptions) {
        (**self).set_visible_on_all_workspaces(enabled, options)
    }
}

/// Monotonic millisecond clock used by [`Visibility`] to evaluate the `150 ms`
/// `leaving` threshold deterministically in both production and tests.
pub trait VisibilityClock {
    /// Returns monotonic elapsed milliseconds.
    fn now_ms(&self) -> f64;
}

/// Production monotonic clock backed by [`std::time::Instant`].
#[derive(Debug, Clone)]
pub struct MonotonicClock {
    epoch: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }
}

impl VisibilityClock for MonotonicClock {
    #[inline]
    fn now_ms(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64() * 1_000.0
    }
}

/// Input event category inspected during a [`FocusRemap`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemapInputEvent {
    MouseDown,
    KeyDown,
    Other,
}

/// Outcome of a [`FocusRemap`] attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemapResult {
    /// Remap was cancelled, timed out while focused/destroyed, or failed to return focus.
    Failed,
    /// Bar remained unfocused cleanly through the watch window (`true` in JS).
    VerifiedClean,
    /// Focus was handed back and confirmed blurred onto the target window.
    ReturnedTo(WindowRef),
}

/// Outcome of [`Visibility::returned`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReturnedFocus {
    /// No active handoff or focus remained cleanly away from the bar (`true` in JS).
    Clean,
    /// Focus was verified on the specified target window.
    Target(WindowRef),
}

/// Async compositor focus-handoff driver (ported from `driver.hypr` in `visibility.js`).
pub trait FocusHandoffDriver: Send + Sync {
    /// Queries the currently active foreground window, if any.
    fn active_window(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Option<WindowRef>, String>> + Send + '_>>;

    /// Requests that the compositor return keyboard focus to `target`.
    fn release(
        &self,
        target: WindowRef,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + '_>>;

    /// Optional hint that the compositor is quiet so the post-reveal watch can use
    /// [`REMAP_WATCH_QUIET_MS`] (`80 ms`) instead of [`REMAP_WATCH_DEFAULT_MS`] (`250 ms`).
    fn quiet(&self) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + '_>> {
        Box::pin(async { Err("quiet unsupported".to_string()) })
    }
}

/// State machine porting `remap(win, driver)` from `opensky/app/visibility.js`.
///
/// Tracks an in-flight non-activating reveal where a compositor may still grant the
/// bar keyboard focus and need an explicit release + blur confirmation back to the
/// previously focused window.
#[derive(Debug, Clone)]
pub struct FocusRemap {
    own_pid: u32,
    hidden: bool,
    expected: bool,
    target: Option<WindowRef>,
    focused: bool,
    released: bool,
    blurred: bool,
    quiet: bool,
    aborted: bool,
    watch_ms: Option<u64>,
    result: Option<RemapResult>,
}

impl FocusRemap {
    /// Creates a new pending remap attempt in its initial hidden state
    /// (`hidden = true`, `expected = true`, query timeout `100 ms`).
    pub fn new(own_pid: u32) -> Self {
        Self {
            own_pid,
            hidden: true,
            expected: true,
            target: None,
            focused: false,
            released: false,
            blurred: false,
            quiet: false,
            aborted: false,
            watch_ms: Some(REMAP_ACTIVE_QUERY_TIMEOUT_MS),
            result: None,
        }
    }

    /// Returns `true` before the window has been revealed.
    #[inline]
    pub const fn is_hidden(&self) -> bool {
        self.hidden
    }

    /// Returns `true` until the bar receives focus once or the remap finishes.
    /// Used by the caller to ignore expected initial focus events (`handoff.expected`).
    #[inline]
    pub const fn is_expected(&self) -> bool {
        self.expected
    }

    /// Returns `true` once the remap attempt has finished or been cancelled.
    #[inline]
    pub const fn is_finished(&self) -> bool {
        self.aborted
    }

    /// Returns the most recently scheduled watch timeout in milliseconds, if active.
    #[inline]
    pub const fn watch_timeout_ms(&self) -> Option<u64> {
        self.watch_ms
    }

    /// Returns the resolved [`RemapResult`] once finished.
    #[inline]
    pub const fn result(&self) -> Option<RemapResult> {
        self.result
    }

    /// Returns the remembered previous foreground window, if any.
    #[inline]
    pub const fn target(&self) -> Option<WindowRef> {
        self.target
    }

    /// Marks the compositor as quiet before [`Self::reveal`] runs.
    pub fn mark_quiet(&mut self) {
        if !self.aborted {
            self.quiet = true;
        }
    }

    /// Finishes the remap attempt with `result` if not already aborted.
    pub fn finish(&mut self, result: RemapResult) {
        if self.aborted {
            return;
        }
        self.aborted = true;
        self.expected = false;
        self.watch_ms = None;
        self.result = Some(result);
    }

    /// Cancels the remap attempt (`cancel: () => finish(false)`).
    pub fn cancel(&mut self) {
        self.finish(RemapResult::Failed);
    }

    /// Handles a `before-input-event` or `before-mouse-event` on the bar.
    /// Any `MouseDown` or `KeyDown` means the user interacted with the bar, so the
    /// remap aborts with [`RemapResult::Failed`].
    pub fn on_input(&mut self, event: RemapInputEvent) {
        if matches!(event, RemapInputEvent::MouseDown | RemapInputEvent::KeyDown) {
            self.finish(RemapResult::Failed);
        }
    }

    /// Handles a window `blur` event.
    /// A blur by itself only completes the remap after [`Self::on_focus`] has
    /// verified or issued a release.
    pub fn on_blur(&mut self) {
        if self.aborted {
            return;
        }
        self.blurred = true;
        if self.released {
            match self.target {
                Some(target) => self.finish(RemapResult::ReturnedTo(target)),
                None => self.finish(RemapResult::Failed),
            }
        }
    }

    /// Handles expiration of the watch timer.
    /// A timeout can end a clean watch, never approve a pending focus release.
    pub fn on_watch_timeout(&mut self, is_destroyed: bool, is_focused: bool) {
        if self.aborted {
            return;
        }
        if !self.focused && !is_destroyed && !is_focused {
            self.finish(RemapResult::VerifiedClean);
        } else {
            self.finish(RemapResult::Failed);
        }
    }

    /// Reveals the window after the pre-reveal active-window query completes (or
    /// times out with `previous = None`).
    ///
    /// Returns `true` if the window was already focused immediately after
    /// `show_inactive()` and the caller should invoke [`Self::on_focus`].
    pub fn reveal<W: VisibilityWindow>(&mut self, win: &W, previous: Option<WindowRef>) -> bool {
        if self.aborted || win.is_destroyed() {
            self.finish(RemapResult::Failed);
            return false;
        }
        self.target = previous;
        self.hidden = false;
        self.watch_ms = Some(if self.quiet {
            REMAP_WATCH_QUIET_MS
        } else {
            REMAP_WATCH_DEFAULT_MS
        });
        win.show_inactive();
        !self.focused && win.is_focused()
    }

    /// Handles a `focus` event asynchronously, checking the compositor's active
    /// window (re-querying if a blur arrived mid-flight) and calling `driver.release`
    /// if our process still holds focus instead of `target`.
    pub async fn on_focus<W, D>(&mut self, win: &W, driver: &D)
    where
        W: VisibilityWindow,
        D: FocusHandoffDriver + ?Sized,
    {
        if self.aborted {
            return;
        }
        let Some(target) = self.target else {
            self.finish(RemapResult::Failed);
            return;
        };
        if self.focused || target.pid == self.own_pid {
            self.finish(RemapResult::Failed);
            return;
        }

        self.focused = true;
        self.expected = false;
        self.watch_ms = Some(REMAP_WATCH_DEFAULT_MS);

        let active = loop {
            let before = self.blurred;
            let queried = match driver.active_window().await {
                Ok(w) => w,
                Err(_) => {
                    self.finish(RemapResult::Failed);
                    return;
                }
            };
            if self.aborted {
                return;
            }
            if win.is_destroyed() {
                self.finish(RemapResult::Failed);
                return;
            }
            if self.blurred == before {
                break queried;
            }
        };

        if !same_window(active.as_ref(), &target) {
            let active_is_own = matches!(active, Some(a) if a.pid == self.own_pid);
            if self.blurred || !win.is_focused() || !active_is_own {
                self.finish(RemapResult::Failed);
                return;
            }
            if driver.release(target).await.is_err() {
                self.finish(RemapResult::Failed);
                return;
            }
        }

        if self.aborted {
            return;
        }
        self.released = true;
        if self.blurred {
            self.finish(RemapResult::ReturnedTo(target));
        }
    }
}

/// Floating-bar visibility controller ported from `class Visibility` in
/// `opensky/app/visibility.js`.
///
/// Only restores a window that it parked itself; user-initiated hides take priority.
pub struct Visibility<W, L = fn(bool), C = MonotonicClock> {
    win: W,
    leaving: L,
    clock: C,
    shown_ms: f64,
    parked: bool,
    handoff: Option<FocusRemap>,
    use_focus_remap: bool,
    own_pid: u32,
}

impl<W: VisibilityWindow> Visibility<W, fn(bool), MonotonicClock> {
    /// Creates a new [`Visibility`] controller with a no-op `leaving` callback and
    /// the default monotonic clock.
    pub fn new(win: W) -> Self {
        fn noop(_: bool) {}
        Self::with_clock(win, noop as fn(bool), MonotonicClock::new())
    }
}

impl<W, L> Visibility<W, L, MonotonicClock>
where
    W: VisibilityWindow,
    L: FnMut(bool),
{
    /// Creates a new [`Visibility`] controller with a `leaving` callback notified
    /// right before hiding a visible bar (receiving `true` if the bar was shown for
    /// more than [`LEAVING_VISIBLE_THRESHOLD_MS`] `150 ms`).
    pub fn with_leaving(win: W, leaving: L) -> Self {
        Self::with_clock(win, leaving, MonotonicClock::new())
    }
}

impl<W, L, C> Visibility<W, L, C>
where
    W: VisibilityWindow,
    L: FnMut(bool),
    C: VisibilityClock,
{
    /// Creates a [`Visibility`] controller with an explicit clock (useful for
    /// deterministic tests).
    pub fn with_clock(win: W, leaving: L, clock: C) -> Self {
        Self {
            win,
            leaving,
            clock,
            shown_ms: f64::NEG_INFINITY,
            parked: false,
            handoff: None,
            use_focus_remap: false,
            own_pid: std::process::id(),
        }
    }

    /// Enables compositor focus-handoff remapping (equivalent to passing a Hyprland
    /// `driver` in `visibility.js`).
    pub fn enable_focus_remap(&mut self, own_pid: u32) {
        self.use_focus_remap = true;
        self.own_pid = own_pid;
    }

    /// Returns a shared reference to the managed window.
    #[inline]
    pub fn window(&self) -> &W {
        &self.win
    }

    /// Returns a mutable reference to the managed window.
    #[inline]
    pub fn window_mut(&mut self) -> &mut W {
        &mut self.win
    }

    /// Returns `true` if the bar was parked by this controller (not hidden by the user).
    #[inline]
    pub const fn is_parked(&self) -> bool {
        self.parked
    }

    /// Explicitly updates the `parked` flag (mirrors `visibility.parked = ...` in `main.js`).
    #[inline]
    pub fn set_parked(&mut self, parked: bool) {
        self.parked = parked;
    }

    /// Returns `true` if an in-flight focus-remap attempt is currently active.
    #[inline]
    pub const fn has_handoff(&self) -> bool {
        self.handoff.is_some()
    }

    /// Returns `true` if an in-flight focus-remap expects initial focus
    /// (`visibility.handoff?.expected`).
    #[inline]
    pub fn handoff_expected(&self) -> bool {
        self.handoff.as_ref().is_some_and(FocusRemap::is_expected)
    }

    /// Returns a shared reference to the active [`FocusRemap`], if any.
    #[inline]
    pub fn handoff(&self) -> Option<&FocusRemap> {
        self.handoff.as_ref()
    }

    /// Returns a mutable reference to the active [`FocusRemap`], if any.
    #[inline]
    pub fn handoff_mut(&mut self) -> Option<&mut FocusRemap> {
        self.handoff.as_mut()
    }

    /// Hides the window, notifying `leaving(elapsed > 150 ms)` beforehand when the
    /// window is currently visible.
    pub fn hide(&mut self) {
        if self.win.is_visible() {
            let elapsed = self.clock.now_ms() - self.shown_ms;
            (self.leaving)(elapsed > LEAVING_VISIBLE_THRESHOLD_MS as f64);
        }
        self.win.hide();
    }

    /// Records the show timestamp and reveals the window without stealing focus.
    pub fn show(&mut self) {
        self.shown_ms = self.clock.now_ms();
        self.win.show_inactive();
    }

    /// Cancels any active focus-remap handoff. If the handoff had not yet revealed
    /// the bar (`handoff.hidden`), marks `parked = true` so a subsequent `restore`
    /// brings it back.
    pub fn cancel_focus(&mut self) {
        if let Some(mut handoff) = self.handoff.take() {
            if handoff.is_hidden() {
                self.parked = true;
            }
            handoff.cancel();
        }
    }

    /// Reveals the bar. When focus remapping is disabled (including on Windows),
    /// delegates directly to [`Self::show`]; otherwise cancels any prior handoff
    /// and starts a fresh [`FocusRemap`].
    pub fn reveal(&mut self) {
        if !self.use_focus_remap {
            self.show();
            return;
        }
        self.cancel_focus();
        self.handoff = Some(FocusRemap::new(self.own_pid));
    }

    /// Verifies that a focus-remap handoff has returned focus to `expected` (or the
    /// handoff's recorded target) and that our bar is neither destroyed nor focused.
    ///
    /// Mirrors `async returned(signal, expected)` in `visibility.js`.
    pub async fn returned<D>(
        &mut self,
        driver: Option<&D>,
        aborted: bool,
        expected: Option<WindowRef>,
    ) -> Option<ReturnedFocus>
    where
        D: FocusHandoffDriver + ?Sized,
    {
        if aborted {
            return None;
        }
        let result = match self.handoff.as_ref() {
            Some(attempt) => match attempt.result() {
                Some(RemapResult::Failed) | None => return None,
                Some(RemapResult::VerifiedClean) => ReturnedFocus::Clean,
                Some(RemapResult::ReturnedTo(target)) => ReturnedFocus::Target(target),
            },
            None => ReturnedFocus::Clean,
        };

        let target = match expected {
            Some(exp) => ReturnedFocus::Target(exp),
            None => result,
        };

        if let ReturnedFocus::Target(target_win) = target {
            if let ReturnedFocus::Target(result_win) = result
                && !same_window(Some(&result_win), &target_win)
            {
                return None;
            }
            let driver = driver?;
            let current = driver.active_window().await.ok().flatten();
            if !same_window(current.as_ref(), &target_win) {
                return None;
            }
        }

        if aborted || self.win.is_destroyed() || self.win.is_focused() {
            return None;
        }
        self.handoff = None;
        Some(target)
    }

    /// Automatic listening can hand focus back before the first paint on Windows.
    ///
    /// On Windows with `listening == true`, shows the bar inactively if it is not
    /// parked, not destroyed, and not already visible. Otherwise invokes `activate()`.
    pub fn show_on_ready(
        &mut self,
        activate: impl FnOnce(),
        listening: bool,
        platform: VisibilityPlatform,
    ) {
        if !platform.is_windows() || !listening {
            activate();
            return;
        }
        if !self.parked && !self.win.is_destroyed() && !self.win.is_visible() {
            self.win.show_inactive();
        }
    }

    /// Parks (temporarily hides) the bar if it is visible, unfocused, and (when
    /// `point` is `Some`) contains `point` within its bounds.
    ///
    /// Returns `true` if the bar was parked by this call.
    pub fn park(&mut self, point: Option<ScreenPoint>) -> bool {
        if self.handoff.as_ref().is_some_and(FocusRemap::is_hidden) {
            self.cancel_focus();
        }
        if self.win.is_destroyed() || !self.win.is_visible() || self.win.is_focused() {
            return false;
        }
        if let Some(pt) = point
            && !self.win.bounds().contains_point(pt)
        {
            return false;
        }
        self.parked = true;
        self.hide();
        true
    }

    /// Temporarily reveals a bar parked for capture (`visible == true`), or hides it
    /// again (`visible == false`) unless the user has taken focus.
    pub fn review(&mut self, visible: bool) {
        if !self.parked || self.win.is_destroyed() {
            return;
        }
        if visible {
            self.reveal();
        } else if self.handoff.as_ref().is_some_and(FocusRemap::is_hidden) {
            self.cancel_focus();
        } else if !self.win.is_focused() {
            self.hide();
        }
    }

    /// Restores a previously parked bar. Does nothing if the bar was not parked by
    /// this controller (respecting user-initiated hides).
    pub fn restore(&mut self, recover: bool) {
        if !self.parked {
            return;
        }
        self.parked = false;
        if !self.win.is_destroyed() && !self.win.is_visible() {
            if recover {
                self.reveal();
            } else {
                self.show();
            }
        }
    }
}

/// Computes the normalized `[0.0, 1.0]` portion of `display_bounds` covered by
/// `window` (`coverage(window, { bounds })` in `visibility.js`).
///
/// Returns `None` if `window` does not overlap `display_bounds` or if either
/// dimension of `display_bounds` is non-positive or non-finite.
pub fn coverage(window: ScreenBounds, display_bounds: ScreenBounds) -> Option<NormalizedCoverage> {
    fn part(start: f64, size: f64, from: f64, length: f64) -> Option<(f64, f64)> {
        if !length.is_finite()
            || length <= 0.0
            || !start.is_finite()
            || !size.is_finite()
            || !from.is_finite()
        {
            return None;
        }
        // Clamp in screen coordinates before normalizing so computing the
        // overlap span avoids subtracting two already-rounded fractions
        // (e.g. `350.0 / 500.0 - 100.0 / 500.0 == 0.49999999999999994`).
        let low = start.max(from);
        let high = (start + size).min(from + length);
        if high > low {
            let offset = ((low - from) / length).clamp(0.0, 1.0);
            let span = ((high - low) / length).clamp(0.0, 1.0);
            if span > 0.0 {
                Some((offset, span))
            } else {
                None
            }
        } else {
            None
        }
    }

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

/// Shows `win` on every workspace/virtual desktop and over full-screen apps without
/// altering dock/process type (`everywhere(win)` in `visibility.js`).
pub fn everywhere<W: VisibilityWindow + ?Sized>(win: &W) {
    win.set_visible_on_all_workspaces(true, WorkspaceVisibilityOptions::EVERYWHERE);
}

/// Places `win` above other windows (`onTop(win, platform)` in `visibility.js`).
///
/// Uses [`AlwaysOnTopLevel::PopUpMenu`] on Windows so the bar stays above the
/// taskbar and full-screen windows, and [`AlwaysOnTopLevel::Floating`] elsewhere.
pub fn on_top<W: VisibilityWindow + ?Sized>(win: &W, platform: VisibilityPlatform) {
    let level = if platform.is_windows() {
        AlwaysOnTopLevel::PopUpMenu
    } else {
        AlwaysOnTopLevel::Floating
    };
    win.set_always_on_top(true, level);
}

/// Handle returned by [`watch_active_window`]. Dropping or calling [`Self::stop`]
/// cancels the background watcher immediately.
pub struct ActiveWindowWatchHandle {
    stopped: Arc<AtomicBool>,
    notify: Arc<Notify>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl ActiveWindowWatchHandle {
    /// Stops the background active-window watcher.
    pub fn stop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }

    /// Returns `true` if the watcher has stopped (either via [`Self::stop`] or
    /// because the watched window was destroyed).
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

impl Drop for ActiveWindowWatchHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Polls `win` every `interval` (default [`DEFAULT_ACTIVE_WATCH_INTERVAL`], `200 ms`)
/// and invokes `on_active` whenever `win` is not focused (`watchActiveWindow` in
/// `visibility.js`). Stops automatically once `win.is_destroyed()` becomes `true`.
pub fn watch_active_window<W, F>(
    win: W,
    mut on_active: F,
    interval: Duration,
) -> ActiveWindowWatchHandle
where
    W: VisibilityWindow + Send + 'static,
    F: FnMut() + Send + 'static,
{
    let period = if interval.is_zero() {
        DEFAULT_ACTIVE_WATCH_INTERVAL
    } else {
        interval
    };
    let stopped = Arc::new(AtomicBool::new(false));
    let notify = Arc::new(Notify::new());
    let stopped_bg = Arc::clone(&stopped);
    let notify_bg = Arc::clone(&notify);

    let task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(period);
        // Skip the immediate zero-delay first tick to match JS `setInterval`.
        ticker.tick().await;
        loop {
            tokio::select! {
                _ = notify_bg.notified() => break,
                _ = ticker.tick() => {
                    if stopped_bg.load(Ordering::SeqCst) {
                        break;
                    }
                    if win.is_destroyed() {
                        stopped_bg.store(true, Ordering::SeqCst);
                        break;
                    }
                    if !win.is_focused() {
                        on_active();
                    }
                }
            }
        }
    });

    ActiveWindowWatchHandle {
        stopped,
        notify,
        task: Some(task),
    }
}

/// Yields keyboard focus back to `target` (`letGo(win, target, focus, platform)` in
/// `visibility.js`).
///
/// Windows can leave the bar focused even after `blur()` + `focus(target)`, which
/// SkyStrike would otherwise mistake for a user takeover. On Windows, if the bar is
/// still visible and focused after the first pass, this hides it, re-shows it
/// inactively (`SW_SHOWNOACTIVATE`), re-focuses `target`, and returns `true`.
pub fn let_go<W, T, F>(
    win: &W,
    target: Option<T>,
    mut focus: F,
    platform: VisibilityPlatform,
) -> bool
where
    W: VisibilityWindow + ?Sized,
    T: Copy,
    F: FnMut(T),
{
    win.blur();
    if let Some(t) = target {
        focus(t);
    }
    if !platform.is_windows() || !win.is_visible() || !win.is_focused() {
        return false;
    }
    win.hide();
    win.show_inactive();
    if let Some(t) = target {
        focus(t);
    }
    true
}

/// Wrapper that cross-checks `win.is_focused()` against the OS foreground window
/// handle (`trueFocus(win, active)` in `visibility.js`).
///
/// Windows can refuse to give the bar keyboard focus (for example, while Start is
/// open) even while a GUI toolkit reports the window as focused. If no foreground
/// window exists yet (`front == 0`), it is too early to rule out focus so this
/// returns `true`.
pub struct TrueFocusWindow<W, F> {
    inner: W,
    handle: NativeWindowHandle,
    active: F,
}

impl<W, F> TrueFocusWindow<W, F>
where
    W: VisibilityWindow,
    F: Fn() -> NativeWindowHandle,
{
    /// Wraps `win` with an OS foreground-handle query `active`.
    pub fn new(win: W, active: F) -> Self {
        let handle = win.native_handle();
        Self {
            inner: win,
            handle,
            active,
        }
    }

    /// Returns the cached native window handle.
    #[inline]
    pub const fn cached_handle(&self) -> NativeWindowHandle {
        self.handle
    }

    /// Returns a shared reference to the wrapped window.
    #[inline]
    pub fn inner(&self) -> &W {
        &self.inner
    }

    /// Unwraps and returns the inner window.
    #[inline]
    pub fn into_inner(self) -> W {
        self.inner
    }
}

/// Convenience constructor matching `trueFocus(win, active)` in `visibility.js`.
#[inline]
pub fn true_focus<W, F>(win: W, active: F) -> TrueFocusWindow<W, F>
where
    W: VisibilityWindow,
    F: Fn() -> NativeWindowHandle,
{
    TrueFocusWindow::new(win, active)
}

impl<W, F> VisibilityWindow for TrueFocusWindow<W, F>
where
    W: VisibilityWindow,
    F: Fn() -> NativeWindowHandle,
{
    fn is_destroyed(&self) -> bool {
        self.inner.is_destroyed()
    }

    fn is_visible(&self) -> bool {
        self.inner.is_visible()
    }

    fn is_focused(&self) -> bool {
        if !self.inner.is_focused() {
            return false;
        }
        let front = (self.active)();
        front == 0 || front == self.handle
    }

    fn bounds(&self) -> ScreenBounds {
        self.inner.bounds()
    }

    fn native_handle(&self) -> NativeWindowHandle {
        self.handle
    }

    fn show_inactive(&self) {
        self.inner.show_inactive()
    }

    fn hide(&self) {
        self.inner.hide()
    }

    fn blur(&self) {
        self.inner.blur()
    }

    fn set_always_on_top(&self, enabled: bool, level: AlwaysOnTopLevel) {
        self.inner.set_always_on_top(enabled, level)
    }

    fn set_visible_on_all_workspaces(&self, enabled: bool, options: WorkspaceVisibilityOptions) {
        self.inner.set_visible_on_all_workspaces(enabled, options)
    }
}

/// Pre-load message queue ported from `mail(page)` in `visibility.js`.
///
/// A window can be painted and shown before its UI/scripts finish initializing.
/// Messages sent before [`Self::mark_ready`] are buffered in FIFO order and flushed
/// atomically once the UI signals readiness; subsequent calls deliver immediately.
pub struct MailQueue<T, S> {
    state: Mutex<MailState<T, S>>,
}

struct MailState<T, S> {
    waiting: Option<Vec<T>>,
    sender: S,
}

impl<T, S> MailQueue<T, S>
where
    S: FnMut(T),
{
    /// Creates a new [`MailQueue`] in the buffering state (before `did-finish-load`).
    pub fn new(sender: S) -> Self {
        Self {
            state: Mutex::new(MailState {
                waiting: Some(Vec::new()),
                sender,
            }),
        }
    }

    /// Sends `message` immediately if ready, or buffers it until [`Self::mark_ready`].
    pub fn send(&self, message: T) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = guard.waiting.as_mut() {
            queue.push(message);
        } else {
            (guard.sender)(message);
        }
    }

    /// Marks the target as ready (`did-finish-load`), flushing all buffered messages
    /// in FIFO order. Idempotent if called multiple times.
    pub fn mark_ready(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(early) = guard.waiting.take() {
            for message in early {
                (guard.sender)(message);
            }
        }
    }

    /// Returns `true` after [`Self::mark_ready`] has been called.
    pub fn is_ready(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.waiting.is_none()
    }

    /// Returns the number of messages currently buffered waiting for readiness.
    pub fn pending_len(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.waiting.as_ref().map_or(0, Vec::len)
    }
}

/// Convenience constructor matching `mail(page)` in `visibility.js`.
#[inline]
pub fn mail<T, S>(sender: S) -> MailQueue<T, S>
where
    S: FnMut(T),
{
    MailQueue::new(sender)
}

/// Queries the current Win32 foreground window handle as a [`NativeWindowHandle`]
/// (`0` if no foreground window exists, e.g. during focus transitions or on a secure
/// desktop).
#[cfg(windows)]
pub fn windows_foreground_handle() -> NativeWindowHandle {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    // SAFETY: `GetForegroundWindow` has no preconditions.
    let fg = unsafe { GetForegroundWindow() };
    fg.0 as usize as u64
}

/// Attempts to focus the given Win32 window handle via `SetForegroundWindow`.
/// Returns `false` if `handle` is `0` or no longer refers to a valid window.
#[cfg(windows)]
pub fn windows_focus_handle(handle: NativeWindowHandle) -> bool {
    use std::ffi::c_void;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{IsWindow, SetForegroundWindow};

    if handle == 0 {
        return false;
    }
    let hwnd = HWND(handle as usize as *mut c_void);
    // SAFETY: `IsWindow` and `SetForegroundWindow` accept any HWND value.
    unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return false;
        }
        SetForegroundWindow(hwnd).as_bool()
    }
}

/// Native Win32 [`VisibilityWindow`] implementation wrapping an `HWND`.
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Win32VisibilityWindow {
    raw_hwnd: isize,
}

#[cfg(windows)]
impl Win32VisibilityWindow {
    /// Creates a [`Win32VisibilityWindow`] from a raw Win32 `HWND` integer value.
    #[inline]
    pub const fn from_raw(raw_hwnd: isize) -> Self {
        Self { raw_hwnd }
    }

    /// Returns the raw `isize` `HWND` value.
    #[inline]
    pub const fn raw_hwnd(self) -> isize {
        self.raw_hwnd
    }

    #[inline]
    fn as_hwnd(self) -> windows::Win32::Foundation::HWND {
        windows::Win32::Foundation::HWND(self.raw_hwnd as *mut std::ffi::c_void)
    }
}

#[cfg(windows)]
impl VisibilityWindow for Win32VisibilityWindow {
    fn is_destroyed(&self) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::IsWindow;

        if self.raw_hwnd <= 0 {
            return true;
        }
        // SAFETY: `IsWindow` safely validates any HWND value.
        !unsafe { IsWindow(Some(self.as_hwnd())) }.as_bool()
    }

    fn is_visible(&self) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::IsWindowVisible;

        if self.is_destroyed() {
            return false;
        }
        // SAFETY: Validated non-destroyed HWND.
        unsafe { IsWindowVisible(self.as_hwnd()) }.as_bool()
    }

    fn is_focused(&self) -> bool {
        if self.is_destroyed() {
            return false;
        }
        windows_foreground_handle() == self.native_handle()
    }

    fn bounds(&self) -> ScreenBounds {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::UI::WindowsAndMessaging::GetWindowRect;

        if self.is_destroyed() {
            return ScreenBounds::new(0.0, 0.0, 0.0, 0.0);
        }
        let mut rect = RECT::default();
        // SAFETY: `rect` is a valid out-pointer for `GetWindowRect`.
        if unsafe { GetWindowRect(self.as_hwnd(), &mut rect) }.is_ok() {
            ScreenBounds::new(
                f64::from(rect.left),
                f64::from(rect.top),
                f64::from(rect.right - rect.left),
                f64::from(rect.bottom - rect.top),
            )
        } else {
            ScreenBounds::new(0.0, 0.0, 0.0, 0.0)
        }
    }

    fn native_handle(&self) -> NativeWindowHandle {
        if self.raw_hwnd <= 0 {
            0
        } else {
            self.raw_hwnd as usize as u64
        }
    }

    fn show_inactive(&self) {
        use windows::Win32::UI::WindowsAndMessaging::{SW_SHOWNOACTIVATE, ShowWindow};

        if self.is_destroyed() {
            return;
        }
        // SAFETY: `ShowWindow(SW_SHOWNOACTIVATE)` shows without stealing focus.
        let _ = unsafe { ShowWindow(self.as_hwnd(), SW_SHOWNOACTIVATE) };
    }

    fn hide(&self) {
        use windows::Win32::UI::WindowsAndMessaging::{SW_HIDE, ShowWindow};

        if self.is_destroyed() {
            return;
        }
        // SAFETY: `ShowWindow(SW_HIDE)` hides the validated HWND.
        let _ = unsafe { ShowWindow(self.as_hwnd(), SW_HIDE) };
    }

    fn blur(&self) {
        use windows::Win32::UI::WindowsAndMessaging::{
            HWND_BOTTOM, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos,
        };

        if self.is_destroyed() || !self.is_focused() {
            return;
        }
        // SAFETY: Non-activating z-order demotion; caller's `let_go` subsequently
        // focuses the target window and falls back to hide + `SW_SHOWNOACTIVATE`
        // if Windows still retains foreground on this HWND.
        let _ = unsafe {
            SetWindowPos(
                self.as_hwnd(),
                Some(HWND_BOTTOM),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        };
    }

    fn set_always_on_top(&self, enabled: bool, _level: AlwaysOnTopLevel) {
        use windows::Win32::UI::WindowsAndMessaging::{
            HWND_NOTOPMOST, HWND_TOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos,
        };

        if self.is_destroyed() {
            return;
        }
        let insert_after = if enabled {
            HWND_TOPMOST
        } else {
            HWND_NOTOPMOST
        };
        // SAFETY: `SetWindowPos` updates topmost band without moving/activating.
        let _ = unsafe {
            SetWindowPos(
                self.as_hwnd(),
                Some(insert_after),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        };
    }

    fn set_visible_on_all_workspaces(&self, enabled: bool, _options: WorkspaceVisibilityOptions) {
        // On Windows, topmost tool/overlay windows already appear over full-screen
        // surfaces; ensure topmost band when enabled without stealing focus.
        if enabled {
            self.set_always_on_top(true, AlwaysOnTopLevel::PopUpMenu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug, Default)]
    struct MockWindowState {
        destroyed: bool,
        visible: bool,
        focused: bool,
        bounds: ScreenBounds,
        handle: NativeWindowHandle,
        always_on_top: Option<(bool, AlwaysOnTopLevel)>,
        all_workspaces: Option<(bool, WorkspaceVisibilityOptions)>,
        events: Vec<&'static str>,
        blur_clears_focus: bool,
    }

    impl Default for ScreenBounds {
        fn default() -> Self {
            Self::new(0.0, 0.0, 0.0, 0.0)
        }
    }

    #[derive(Clone)]
    struct MockWindow {
        state: Arc<Mutex<MockWindowState>>,
    }

    impl MockWindow {
        fn new(handle: NativeWindowHandle, bounds: ScreenBounds) -> Self {
            Self {
                state: Arc::new(Mutex::new(MockWindowState {
                    bounds,
                    handle,
                    blur_clears_focus: true,
                    ..Default::default()
                })),
            }
        }

        fn set_visible(&self, visible: bool) {
            self.state.lock().unwrap().visible = visible;
        }

        fn set_focused(&self, focused: bool) {
            self.state.lock().unwrap().focused = focused;
        }

        fn set_destroyed(&self, destroyed: bool) {
            self.state.lock().unwrap().destroyed = destroyed;
        }

        fn set_blur_clears_focus(&self, clears: bool) {
            self.state.lock().unwrap().blur_clears_focus = clears;
        }

        fn events(&self) -> Vec<&'static str> {
            self.state.lock().unwrap().events.clone()
        }
    }

    impl VisibilityWindow for MockWindow {
        fn is_destroyed(&self) -> bool {
            self.state.lock().unwrap().destroyed
        }

        fn is_visible(&self) -> bool {
            self.state.lock().unwrap().visible
        }

        fn is_focused(&self) -> bool {
            self.state.lock().unwrap().focused
        }

        fn bounds(&self) -> ScreenBounds {
            self.state.lock().unwrap().bounds
        }

        fn native_handle(&self) -> NativeWindowHandle {
            self.state.lock().unwrap().handle
        }

        fn show_inactive(&self) {
            let mut s = self.state.lock().unwrap();
            s.visible = true;
            s.events.push("show_inactive");
        }

        fn hide(&self) {
            let mut s = self.state.lock().unwrap();
            s.visible = false;
            s.focused = false;
            s.events.push("hide");
        }

        fn blur(&self) {
            let mut s = self.state.lock().unwrap();
            if s.blur_clears_focus {
                s.focused = false;
            }
            s.events.push("blur");
        }

        fn set_always_on_top(&self, enabled: bool, level: AlwaysOnTopLevel) {
            let mut s = self.state.lock().unwrap();
            s.always_on_top = Some((enabled, level));
            s.events.push("set_always_on_top");
        }

        fn set_visible_on_all_workspaces(
            &self,
            enabled: bool,
            options: WorkspaceVisibilityOptions,
        ) {
            let mut s = self.state.lock().unwrap();
            s.all_workspaces = Some((enabled, options));
            s.events.push("set_visible_on_all_workspaces");
        }
    }

    #[derive(Clone)]
    struct FakeClock {
        now: Arc<Mutex<f64>>,
    }

    impl FakeClock {
        fn new(start_ms: f64) -> Self {
            Self {
                now: Arc::new(Mutex::new(start_ms)),
            }
        }

        fn advance(&self, delta_ms: f64) {
            *self.now.lock().unwrap() += delta_ms;
        }
    }

    impl VisibilityClock for FakeClock {
        fn now_ms(&self) -> f64 {
            *self.now.lock().unwrap()
        }
    }

    struct MockDriver {
        active: Mutex<Option<WindowRef>>,
        released: Mutex<Vec<WindowRef>>,
    }

    impl MockDriver {
        fn new(active: Option<WindowRef>) -> Self {
            Self {
                active: Mutex::new(active),
                released: Mutex::new(Vec::new()),
            }
        }

        fn set_active(&self, active: Option<WindowRef>) {
            *self.active.lock().unwrap() = active;
        }

        fn released(&self) -> Vec<WindowRef> {
            self.released.lock().unwrap().clone()
        }
    }

    impl FocusHandoffDriver for MockDriver {
        fn active_window(
            &self,
        ) -> Pin<Box<dyn Future<Output = Result<Option<WindowRef>, String>> + Send + '_>> {
            let current = *self.active.lock().unwrap();
            Box::pin(async move { Ok(current) })
        }

        fn release(
            &self,
            target: WindowRef,
        ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + '_>> {
            self.released.lock().unwrap().push(target);
            *self.active.lock().unwrap() = Some(target);
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn same_window_matches_pid_and_address() {
        let a = WindowRef::new(42, 0x1000);
        let b = WindowRef::new(42, 0x1000);
        let diff_pid = WindowRef::new(43, 0x1000);
        let diff_addr = WindowRef::new(42, 0x2000);

        assert!(same_window(Some(&a), &b));
        assert!(!same_window(None, &b));
        assert!(!same_window(Some(&diff_pid), &b));
        assert!(!same_window(Some(&diff_addr), &b));
    }

    #[test]
    fn coverage_computes_normalized_overlap_and_rejects_disjoint() {
        let display = ScreenBounds::new(0.0, 0.0, 1000.0, 500.0);

        let inside = ScreenBounds::new(250.0, 100.0, 500.0, 250.0);
        let cov = coverage(inside, display).expect("overlap expected");
        assert_eq!(cov.as_array(), [0.25, 0.2, 0.5, 0.5]);

        // Partially overhanging display edges clamps to [0, 1].
        let overhanging = ScreenBounds::new(-100.0, 250.0, 300.0, 400.0);
        let cov2 = coverage(overhanging, display).expect("partial overlap expected");
        assert_eq!(cov2.as_array(), [0.0, 0.5, 0.2, 0.5]);

        // Negative-origin secondary monitor.
        let left_display = ScreenBounds::new(-1920.0, 0.0, 1920.0, 1080.0);
        let bar = ScreenBounds::new(-960.0, 540.0, 960.0, 540.0);
        let cov3 = coverage(bar, left_display).expect("secondary monitor overlap");
        assert_eq!(cov3.as_array(), [0.5, 0.5, 0.5, 0.5]);

        // Completely disjoint or zero-size display returns None.
        let disjoint = ScreenBounds::new(1000.0, 0.0, 100.0, 100.0);
        assert_eq!(coverage(disjoint, display), None);
        assert_eq!(
            coverage(inside, ScreenBounds::new(0.0, 0.0, 0.0, 500.0)),
            None
        );
    }

    #[test]
    fn everywhere_and_on_top_apply_platform_levels() {
        let win = MockWindow::new(1, ScreenBounds::new(0.0, 0.0, 400.0, 60.0));
        everywhere(&win);
        assert_eq!(
            win.state.lock().unwrap().all_workspaces,
            Some((true, WorkspaceVisibilityOptions::EVERYWHERE))
        );

        on_top(&win, VisibilityPlatform::Windows);
        assert_eq!(
            win.state.lock().unwrap().always_on_top,
            Some((true, AlwaysOnTopLevel::PopUpMenu))
        );

        on_top(&win, VisibilityPlatform::MacOs);
        assert_eq!(
            win.state.lock().unwrap().always_on_top,
            Some((true, AlwaysOnTopLevel::Floating))
        );

        on_top(&win, VisibilityPlatform::Linux);
        assert_eq!(
            win.state.lock().unwrap().always_on_top,
            Some((true, AlwaysOnTopLevel::Floating))
        );
    }

    #[test]
    fn let_go_runs_windows_hide_reshow_fallback_when_focus_sticks() {
        let win = MockWindow::new(100, ScreenBounds::new(0.0, 0.0, 300.0, 50.0));
        win.set_visible(true);
        win.set_focused(true);
        win.set_blur_clears_focus(false);

        let focused_targets = RefCell::new(Vec::new());
        let forced = let_go(
            &win,
            Some(999u64),
            |t| focused_targets.borrow_mut().push(t),
            VisibilityPlatform::Windows,
        );
        assert!(forced);
        assert_eq!(*focused_targets.borrow(), vec![999, 999]);
        assert_eq!(win.events(), vec!["blur", "hide", "show_inactive"]);
        assert!(win.is_visible());
        assert!(!win.is_focused());
    }

    #[test]
    fn let_go_returns_false_when_blur_succeeds_or_non_windows() {
        let win = MockWindow::new(100, ScreenBounds::new(0.0, 0.0, 300.0, 50.0));
        win.set_visible(true);
        win.set_focused(true);
        win.set_blur_clears_focus(true);

        let calls = Cell::new(0);
        let forced = let_go(
            &win,
            Some(77u64),
            |_| calls.set(calls.get() + 1),
            VisibilityPlatform::Windows,
        );
        assert!(!forced);
        assert_eq!(calls.get(), 1);
        assert_eq!(win.events(), vec!["blur"]);

        // Non-Windows never runs the hide/show_inactive bounce even if still focused.
        let win_mac = MockWindow::new(101, ScreenBounds::new(0.0, 0.0, 300.0, 50.0));
        win_mac.set_visible(true);
        win_mac.set_focused(true);
        win_mac.set_blur_clears_focus(false);
        assert!(!let_go(
            &win_mac,
            Some(77u64),
            |_| {},
            VisibilityPlatform::MacOs,
        ));
        assert_eq!(win_mac.events(), vec!["blur"]);
    }

    #[test]
    fn true_focus_verifies_os_foreground_handle() {
        let win = MockWindow::new(0xABCD, ScreenBounds::new(0.0, 0.0, 300.0, 50.0));
        let front = Arc::new(Mutex::new(0u64));
        let front_q = Arc::clone(&front);
        let wrapped = true_focus(win.clone(), move || *front_q.lock().unwrap());

        // Inner reports unfocused -> false regardless of OS foreground.
        win.set_focused(false);
        *front.lock().unwrap() = 0xABCD;
        assert!(!wrapped.is_focused());

        // Inner focused + OS foreground == 0 (transition / no window in front) -> true.
        win.set_focused(true);
        *front.lock().unwrap() = 0;
        assert!(wrapped.is_focused());

        // Inner focused + OS foreground matches our handle -> true.
        *front.lock().unwrap() = 0xABCD;
        assert!(wrapped.is_focused());

        // Inner focused + OS foreground is Start menu / another window -> false.
        *front.lock().unwrap() = 0x9999;
        assert!(!wrapped.is_focused());
    }

    #[test]
    fn mail_queue_buffers_until_ready_and_flushes_fifo() {
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let delivered_sink = Arc::clone(&delivered);
        let queue = mail(move |msg: &'static str| {
            delivered_sink.lock().unwrap().push(msg);
        });

        assert!(!queue.is_ready());
        queue.send("first");
        queue.send("second");
        assert_eq!(queue.pending_len(), 2);
        assert!(delivered.lock().unwrap().is_empty());

        queue.mark_ready();
        assert!(queue.is_ready());
        assert_eq!(queue.pending_len(), 0);
        assert_eq!(*delivered.lock().unwrap(), vec!["first", "second"]);

        // Idempotent second mark_ready + direct delivery afterwards.
        queue.mark_ready();
        queue.send("third");
        assert_eq!(*delivered.lock().unwrap(), vec!["first", "second", "third"]);
    }

    #[test]
    fn visibility_leaving_threshold_and_hide_semantics() {
        let win = MockWindow::new(1, ScreenBounds::new(10.0, 20.0, 200.0, 50.0));
        win.set_visible(true);
        let clock = FakeClock::new(100.0);
        let leaving_calls = Arc::new(Mutex::new(Vec::new()));
        let lc = Arc::clone(&leaving_calls);

        let mut vis = Visibility::with_clock(
            win.clone(),
            move |long_enough| lc.lock().unwrap().push(long_enough),
            clock.clone(),
        );

        // Before `show()` is ever called, `shown_ms == -Infinity`, so `elapsed > 150` is true.
        vis.hide();
        assert_eq!(*leaving_calls.lock().unwrap(), vec![true]);

        // Hiding an already-hidden window does not invoke `leaving`.
        vis.hide();
        assert_eq!(*leaving_calls.lock().unwrap(), vec![true]);

        // Show, advance 150 ms (not strictly greater than 150) -> leaving(false).
        vis.show();
        clock.advance(150.0);
        vis.hide();
        assert_eq!(*leaving_calls.lock().unwrap(), vec![true, false]);

        // Show, advance 151 ms -> leaving(true).
        vis.show();
        clock.advance(151.0);
        vis.hide();
        assert_eq!(*leaving_calls.lock().unwrap(), vec![true, false, true]);
    }

    #[test]
    fn visibility_show_on_ready_respects_windows_listening_rule() {
        let win = MockWindow::new(1, ScreenBounds::new(0.0, 0.0, 200.0, 40.0));
        let mut vis = Visibility::new(win.clone());

        // Non-Windows always calls activate.
        let activated = Cell::new(0);
        vis.show_on_ready(
            || activated.set(activated.get() + 1),
            true,
            VisibilityPlatform::MacOs,
        );
        assert_eq!(activated.get(), 1);
        assert!(!win.is_visible());

        // Windows + not listening calls activate.
        vis.show_on_ready(
            || activated.set(activated.get() + 1),
            false,
            VisibilityPlatform::Windows,
        );
        assert_eq!(activated.get(), 2);
        assert!(!win.is_visible());

        // Windows + listening shows inactively without calling activate.
        vis.show_on_ready(
            || activated.set(activated.get() + 1),
            true,
            VisibilityPlatform::Windows,
        );
        assert_eq!(activated.get(), 2);
        assert!(win.is_visible());
        assert_eq!(win.events(), vec!["show_inactive"]);
    }

    #[test]
    fn visibility_park_review_and_restore_lifecycle() {
        let win = MockWindow::new(1, ScreenBounds::new(100.0, 200.0, 300.0, 50.0));
        win.set_visible(true);
        let mut vis = Visibility::new(win.clone());

        // Point outside bounds (including exclusive right/bottom edge) does not park.
        assert!(!vis.park(Some(ScreenPoint::new(99.0, 225.0))));
        assert!(!vis.park(Some(ScreenPoint::new(400.0, 225.0))));
        assert!(!vis.park(Some(ScreenPoint::new(200.0, 250.0))));
        assert!(!vis.is_parked());
        assert!(win.is_visible());

        // Point inside bounds parks and hides.
        assert!(vis.park(Some(ScreenPoint::new(100.0, 200.0))));
        assert!(vis.is_parked());
        assert!(!win.is_visible());

        // Review(true) reveals parked bar; review(false) hides if unfocused.
        vis.review(true);
        assert!(win.is_visible());
        vis.review(false);
        assert!(!win.is_visible());

        // If user takes focus during review, review(false) leaves it visible.
        vis.review(true);
        win.set_focused(true);
        vis.review(false);
        assert!(win.is_visible());

        // Restore clears parked and shows if hidden.
        win.set_focused(false);
        vis.hide();
        vis.restore(true);
        assert!(!vis.is_parked());
        assert!(win.is_visible());

        // User-initiated hide (not parked) is never undone by restore().
        vis.hide();
        assert!(!vis.is_parked());
        vis.restore(true);
        assert!(!win.is_visible());
    }

    #[tokio::test]
    async fn focus_remap_and_returned_verify_release_and_blur() {
        let target = WindowRef::new(500, 0xCAFE);
        let own_pid = 1234;
        let win = MockWindow::new(0x1111, ScreenBounds::new(0.0, 0.0, 200.0, 40.0));
        let driver = MockDriver::new(Some(WindowRef::new(own_pid, 0x1111)));

        let mut vis = Visibility::new(win.clone());
        vis.enable_focus_remap(own_pid);
        vis.reveal();
        assert!(vis.has_handoff());
        assert!(vis.handoff_expected());

        // Reveal grants focus immediately in this simulated compositor.
        win.set_focused(true);
        let needs_focus = {
            let handoff = vis.handoff_mut().unwrap();
            handoff.mark_quiet();
            let nf = handoff.reveal(&win, Some(target));
            assert_eq!(handoff.watch_timeout_ms(), Some(REMAP_WATCH_QUIET_MS));
            nf
        };
        assert!(needs_focus);

        // Handle focus -> driver.release(target) -> blur confirms return.
        {
            let handoff = vis.handoff_mut().unwrap();
            handoff.on_focus(&win, &driver).await;
            assert!(!handoff.is_expected());
            assert_eq!(driver.released(), vec![target]);
            assert!(!handoff.is_finished());

            win.set_focused(false);
            handoff.on_blur();
            assert_eq!(handoff.result(), Some(RemapResult::ReturnedTo(target)));
        }

        let returned = vis.returned(Some(&driver), false, None).await;
        assert_eq!(returned, Some(ReturnedFocus::Target(target)));
        assert!(!vis.has_handoff());

        // When active window changed away from expected target, returned() yields None.
        driver.set_active(Some(WindowRef::new(999, 0xDEAD)));
        let mismatched = vis.returned(Some(&driver), false, Some(target)).await;
        assert_eq!(mismatched, None);
    }

    #[test]
    fn focus_remap_cancels_on_user_input_and_clean_timeout() {
        let win = MockWindow::new(0x1111, ScreenBounds::new(0.0, 0.0, 200.0, 40.0));
        let mut remap = FocusRemap::new(1234);
        assert!(!remap.reveal(&win, None));
        assert_eq!(remap.watch_timeout_ms(), Some(REMAP_WATCH_DEFAULT_MS));
        remap.on_watch_timeout(false, false);
        assert_eq!(remap.result(), Some(RemapResult::VerifiedClean));

        let mut remap_input = FocusRemap::new(1234);
        remap_input.reveal(&win, None);
        remap_input.on_input(RemapInputEvent::KeyDown);
        assert_eq!(remap_input.result(), Some(RemapResult::Failed));

        // cancel_focus while still hidden marks Visibility::parked = true.
        let mut vis = Visibility::new(win);
        vis.enable_focus_remap(1234);
        vis.reveal();
        assert!(!vis.is_parked());
        vis.cancel_focus();
        assert!(vis.is_parked());
        assert!(!vis.has_handoff());
    }

    #[tokio::test]
    async fn watch_active_window_fires_when_unfocused_and_stops_when_destroyed() {
        let win = MockWindow::new(1, ScreenBounds::new(0.0, 0.0, 100.0, 30.0));
        win.set_focused(false);

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let mut handle = watch_active_window(
            win.clone(),
            move || {
                hits_cb.fetch_add(1, Ordering::SeqCst);
            },
            Duration::from_millis(10),
        );

        tokio::time::sleep(Duration::from_millis(45)).await;
        let count_unfocused = hits.load(Ordering::SeqCst);
        assert!(
            count_unfocused >= 1,
            "expected at least one unfocused tick, got {count_unfocused}"
        );

        win.set_destroyed(true);
        tokio::time::sleep(Duration::from_millis(35)).await;
        assert!(handle.is_stopped());
        handle.stop();
    }
}
