//! OpenSky-derived Windows user idle and active-drag detector.
//!
//! Combines:
//! - [`IdleTracker`]: monotonic idle-since tracker ported from OpenSky's `idle.js`.
//!   Uses millisecond-precision `GetLastInputInfo` + `GetTickCount` on Windows when
//!   available, and falls back to coarse whole-second polling with monotonic upper-bound
//!   narrowing (`by` / `at`) when only rounded-down seconds are reported.
//! - [`windows_idle_ms`] / [`windows_idle_duration`]: wrapping-safe 32-bit tick query
//!   via `GetLastInputInfo` and `GetTickCount`.
//! - [`MousePressCounter`] & [`ActiveDragDetector`]: `GetAsyncKeyState`-based physical
//!   mouse button press counter, active-drag threshold tracker (`SM_CXDRAG` / `SM_CYDRAG`),
//!   and release waiter (`wait_for_drag_release`) so automation never clicks mid-drag.
//! - [`MovementWatcher`]: logical/pixel pointer takeover and controller-drift watcher.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::WinError;

/// Maximum number of 10 ms polls when narrowing a whole-second idle timer (`idle.js`).
pub const COARSE_IDLE_MAX_POLLS: usize = 110;
/// Poll interval between coarse whole-second idle samples (`idle.js`).
pub const COARSE_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(10);
/// Whole-second truncation slack in milliseconds (`idle.js`).
pub const COARSE_IDLE_ROUNDING_MS: i64 = 1_000;

/// Maximum number of 50 ms polls while waiting for an active mouse drag to finish (`pointer.js`).
pub const DRAG_WAIT_MAX_POLLS: usize = 100;
/// Poll interval while waiting for held mouse buttons to release (`pointer.js`).
pub const DRAG_WAIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Minimum rest duration before taking a shared pointer (`main.js`).
pub const POINTER_REST_MIN_IDLE_MS: u64 = 250;
/// Maximum wait before giving up on a moving pointer (`main.js`).
pub const POINTER_REST_TIMEOUT_MS: u64 = 5_000;
/// Poll interval while waiting for the pointer to come to rest (`main.js`).
pub const POINTER_REST_POLL_INTERVAL: Duration = Duration::from_millis(40);

/// Default Windows drag threshold in pixels when `GetSystemMetrics(SM_CXDRAG/CYDRAG)` is unavailable.
pub const DEFAULT_DRAG_THRESHOLD_PX: i32 = 4;

/// Virtual-key codes monitored for mouse-button holds and press counting (`input-guard.js`).
pub const MOUSE_BUTTON_VKS: [u16; 5] = [
    MouseButton::Left.virtual_key(),
    MouseButton::Right.virtual_key(),
    MouseButton::Middle.virtual_key(),
    MouseButton::X1.virtual_key(),
    MouseButton::X2.virtual_key(),
];

/// Primary mouse buttons checked to detect an active user drag (`native.js`).
pub const PRIMARY_MOUSE_BUTTONS: [MouseButton; 3] =
    [MouseButton::Left, MouseButton::Right, MouseButton::Middle];

/// Abstraction over OS clock and user-idle reporting for [`IdleTracker`].
pub trait IdleSource: Send + Sync {
    /// Current monotonic timestamp in milliseconds.
    fn now_ms(&self) -> i64;

    /// Exact milliseconds elapsed since the last user input event, if supported.
    fn exact_idle_ms(&self) -> Option<u64>;

    /// Coarse whole-second idle time rounded down, used when [`Self::exact_idle_ms`] returns `None`.
    fn coarse_idle_secs(&self) -> u64;
}

/// Live Windows [`IdleSource`] backed by `GetLastInputInfo` and `GetTickCount`.
#[derive(Debug, Clone)]
pub struct WindowsIdleSource {
    epoch: Instant,
}

impl Default for WindowsIdleSource {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsIdleSource {
    /// Creates a live Windows idle source anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }
}

impl IdleSource for WindowsIdleSource {
    fn now_ms(&self) -> i64 {
        let ms = self.epoch.elapsed().as_millis();
        ms.min(i64::MAX as u128) as i64
    }

    fn exact_idle_ms(&self) -> Option<u64> {
        windows_idle_ms().ok()
    }

    fn coarse_idle_secs(&self) -> u64 {
        windows_idle_ms().map(|ms| ms / 1_000).unwrap_or(0)
    }
}

/// Queries milliseconds elapsed since the last Windows mouse or keyboard input event
/// using `GetLastInputInfo` and `GetTickCount`.
#[cfg(windows)]
pub fn windows_idle_ms() -> Result<u64, WinError> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};

    let mut info = LASTINPUTINFO {
        cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32,
        dwTime: 0,
    };
    let ok = unsafe { GetLastInputInfo(&mut info) }.as_bool();
    if !ok {
        return Err(WinError::Os(
            "GetLastInputInfo failed (session may be disconnected or isolated)".to_string(),
        ));
    }
    let now_tick = get_tick_count_ms()?;
    Ok(u64::from(now_tick.wrapping_sub(info.dwTime)))
}

/// Queries milliseconds elapsed since the last Windows input event.
#[cfg(not(windows))]
pub fn windows_idle_ms() -> Result<u64, WinError> {
    Err(WinError::Os(
        "GetLastInputInfo is only available on Windows".to_string(),
    ))
}

/// Queries the duration elapsed since the last Windows mouse or keyboard input event.
pub fn windows_idle_duration() -> Result<Duration, WinError> {
    windows_idle_ms().map(Duration::from_millis)
}

#[cfg(windows)]
fn get_tick_count_ms() -> Result<u32, WinError> {
    use std::sync::OnceLock;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows::core::{s, w};

    type GetTickCountFn = unsafe extern "system" fn() -> u32;
    static GET_TICK_COUNT: OnceLock<Option<GetTickCountFn>> = OnceLock::new();

    let func = *GET_TICK_COUNT.get_or_init(|| unsafe {
        let hmod = GetModuleHandleW(w!("kernel32.dll")).ok()?;
        let proc = GetProcAddress(hmod, s!("GetTickCount"))?;
        Some(std::mem::transmute::<
            unsafe extern "system" fn() -> isize,
            GetTickCountFn,
        >(proc))
    });

    match func {
        Some(f) => Ok(unsafe { f() }),
        None => Err(WinError::Os(
            "failed to resolve kernel32!GetTickCount".to_string(),
        )),
    }
}

/// Monotonic user-idle detector ported from OpenSky's `idle.js`.
///
/// Tracks the tightest known upper bound (`by_ms`) on the timestamp of the last input
/// event as of sample time `at_ms`. When exact millisecond idle data is unavailable,
/// consecutive whole-second samples narrow that bound across second boundaries without
/// waiting again once a quiet period has already been established.
#[derive(Debug, Clone)]
pub struct IdleTracker<S: IdleSource = WindowsIdleSource> {
    source: S,
    /// Upper bound on when the last input occurred (as of `at_ms`).
    by_ms: i64,
    /// Timestamp (`from`) of the most recent coarse sample.
    at_ms: i64,
}

impl IdleTracker<WindowsIdleSource> {
    /// Creates an [`IdleTracker`] backed by live Windows `GetLastInputInfo` queries.
    pub fn for_windows() -> Self {
        Self::new(WindowsIdleSource::new())
    }
}

impl<S: IdleSource> IdleTracker<S> {
    /// Creates a new [`IdleTracker`] with the given [`IdleSource`].
    pub fn new(source: S) -> Self {
        Self {
            source,
            by_ms: i64::MAX,
            at_ms: i64::MIN,
        }
    }

    /// Returns a reference to the underlying [`IdleSource`].
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Returns a mutable reference to the underlying [`IdleSource`].
    pub fn source_mut(&mut self) -> &mut S {
        &mut self.source
    }

    /// Returns the source's current monotonic timestamp in milliseconds.
    pub fn now_ms(&self) -> i64 {
        self.source.now_ms()
    }

    /// Clears cached monotonic bounds so the next coarse query starts fresh.
    pub fn reset(&mut self) {
        self.by_ms = i64::MAX;
        self.at_ms = i64::MIN;
    }

    /// Synchronous, non-waiting check (`patient = false`):
    /// returns `Some(true)` if untouched since `since_ms`, `Some(false)` if input occurred
    /// after `since_ms`, or `None` if an exact millisecond source is unavailable.
    pub fn check_idle_since_immediate(&mut self, since_ms: i64) -> Option<bool> {
        let ago_ms = self.source.exact_idle_ms()?;
        let ago = ago_ms.min(i64::MAX as u64) as i64;
        Some(self.source.now_ms().saturating_sub(ago) <= since_ms)
    }

    /// Checks whether the user has been idle (no mouse or keyboard input) since `since_ms`.
    ///
    /// - Returns `Ok(Some(true))` when no input occurred after `since_ms`.
    /// - Returns `Ok(Some(false))` when input occurred after `since_ms` (or resolution timed out).
    /// - Returns `Ok(None)` when `patient` is `false` and only coarse whole-second data exists.
    /// - Returns `Err(WinError::Aborted(_))` if `abort` becomes `true`.
    pub async fn is_idle_since(
        &mut self,
        since_ms: i64,
        patient: bool,
        abort: Option<&AtomicBool>,
    ) -> Result<Option<bool>, WinError> {
        self.is_idle_since_with_delay(since_ms, patient, abort, |d| tokio::time::sleep(d))
            .await
    }

    /// Variant of [`Self::is_idle_since`] with an injectable async delay for deterministic testing.
    pub async fn is_idle_since_with_delay<F, Fut>(
        &mut self,
        since_ms: i64,
        patient: bool,
        abort: Option<&AtomicBool>,
        mut delay: F,
    ) -> Result<Option<bool>, WinError>
    where
        F: FnMut(Duration) -> Fut,
        Fut: Future<Output = ()>,
    {
        check_not_aborted(abort)?;
        let exact = self.source.exact_idle_ms();
        check_not_aborted(abort)?;
        if let Some(ago_ms) = exact {
            let ago = ago_ms.min(i64::MAX as u64) as i64;
            return Ok(Some(self.source.now_ms().saturating_sub(ago) <= since_ms));
        }

        // `None` means it would take up to ~1s of whole-second polling to find out.
        if !patient {
            return Ok(None);
        }

        for i in 0..COARSE_IDLE_MAX_POLLS {
            if i > 0 {
                delay(COARSE_IDLE_POLL_INTERVAL).await;
            }
            check_not_aborted(abort)?;

            let from = self.source.now_ms();
            let idle_secs = self.source.coarse_idle_secs();
            let idle_ms = (idle_secs.min((i64::MAX / 1_000) as u64) as i64) * 1_000;
            let latest = self.source.now_ms().saturating_sub(idle_ms);

            // Without any use since the last answer, that bound still holds.
            self.by_ms = if latest <= self.at_ms {
                self.by_ms.min(latest)
            } else {
                latest
            };
            self.at_ms = from;

            if self.by_ms <= since_ms {
                return Ok(Some(true));
            }
            // Coarse seconds are rounded down, so true idle < idle_ms + 1000.
            // If that lower bound on last use is already >= since_ms, someone acted.
            if from
                .saturating_sub(idle_ms)
                .saturating_sub(COARSE_IDLE_ROUNDING_MS)
                >= since_ms
            {
                return Ok(Some(false));
            }
        }

        Ok(Some(false))
    }
}

fn check_not_aborted(abort: Option<&AtomicBool>) -> Result<(), WinError> {
    if abort.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(WinError::Aborted("idle detection aborted".to_string()));
    }
    Ok(())
}

/// 2D screen point in pixels or logical coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    /// Creates a new [`Point`].
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Euclidean distance between two points.
    pub fn distance_to(self, other: Self) -> f64 {
        let dx = f64::from(self.x - other.x);
        let dy = f64::from(self.y - other.y);
        dx.hypot(dy)
    }
}

/// Mouse buttons monitored by Windows `GetAsyncKeyState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MouseButton {
    Left = 0,
    Right = 1,
    Middle = 2,
    X1 = 3,
    X2 = 4,
}

impl MouseButton {
    /// All five Windows mouse buttons in `[L, R, M, X1, X2]` order.
    pub const ALL: [Self; 5] = [Self::Left, Self::Right, Self::Middle, Self::X1, Self::X2];

    /// Corresponding Windows virtual-key code (`VK_LBUTTON`..=`VK_XBUTTON2`).
    pub const fn virtual_key(self) -> u16 {
        match self {
            Self::Left => 0x01,
            Self::Right => 0x02,
            Self::Middle => 0x04,
            Self::X1 => 0x05,
            Self::X2 => 0x06,
        }
    }
}

/// Snapshot of currently held Windows mouse buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MouseButtonsDown {
    pub left: bool,
    pub right: bool,
    pub middle: bool,
    pub x1: bool,
    pub x2: bool,
}

impl MouseButtonsDown {
    /// Returns `true` if any primary button (`Left`, `Right`, or `Middle`) is held down.
    pub const fn any_primary(self) -> bool {
        self.left || self.right || self.middle
    }

    /// Returns `true` if any of the five mouse buttons is held down.
    pub const fn any(self) -> bool {
        self.left || self.right || self.middle || self.x1 || self.x2
    }

    /// Number of currently held mouse buttons.
    pub const fn count(self) -> usize {
        self.left as usize
            + self.right as usize
            + self.middle as usize
            + self.x1 as usize
            + self.x2 as usize
    }

    /// Compact 5-bit mask (`bit 0 = Left .. bit 4 = X2`).
    pub const fn as_mask(self) -> u8 {
        (self.left as u8)
            | ((self.right as u8) << 1)
            | ((self.middle as u8) << 2)
            | ((self.x1 as u8) << 3)
            | ((self.x2 as u8) << 4)
    }

    /// Returns whether a specific [`MouseButton`] is held down.
    pub const fn contains(self, button: MouseButton) -> bool {
        match button {
            MouseButton::Left => self.left,
            MouseButton::Right => self.right,
            MouseButton::Middle => self.middle,
            MouseButton::X1 => self.x1,
            MouseButton::X2 => self.x2,
        }
    }
}

/// Abstraction over Windows key-state, cursor position, and drag metric queries.
pub trait KeyStateReader: Send + Sync {
    /// Reads `GetAsyncKeyState(vk)` semantics:
    /// - bit 15 (`state < 0`) indicates the key/button is currently down;
    /// - bit 0 (`state & 1 != 0`) indicates it was pressed since the previous query.
    fn async_key_state(&self, vk: u16) -> i16;

    /// Reads the current physical cursor position in screen pixels (`GetCursorPos`).
    fn cursor_pos(&self) -> Result<Point, WinError>;

    /// Reads `(cx_drag, cy_drag)` system drag thresholds in pixels (`SM_CXDRAG`, `SM_CYDRAG`).
    fn drag_thresholds(&self) -> (i32, i32);

    /// Returns `true` if Windows primary/secondary mouse buttons are swapped (`SM_SWAPBUTTON`).
    fn buttons_swapped(&self) -> bool;
}

/// Live Windows [`KeyStateReader`] using `user32.dll` (`GetAsyncKeyState`, `GetCursorPos`, `GetSystemMetrics`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WindowsKeyReader;

impl KeyStateReader for WindowsKeyReader {
    fn async_key_state(&self, vk: u16) -> i16 {
        #[cfg(windows)]
        {
            use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
            unsafe { GetAsyncKeyState(i32::from(vk)) }
        }
        #[cfg(not(windows))]
        {
            let _ = vk;
            0
        }
    }

    fn cursor_pos(&self) -> Result<Point, WinError> {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::POINT;
            use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

            let mut pt = POINT::default();
            unsafe { GetCursorPos(&mut pt) }
                .map_err(|e| WinError::Os(format!("GetCursorPos failed: {e}")))?;
            Ok(Point::new(pt.x, pt.y))
        }
        #[cfg(not(windows))]
        {
            Err(WinError::Os(
                "GetCursorPos is only available on Windows".to_string(),
            ))
        }
    }

    fn drag_thresholds(&self) -> (i32, i32) {
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXDRAG, SM_CYDRAG};
            let cx = unsafe { GetSystemMetrics(SM_CXDRAG) }.max(1);
            let cy = unsafe { GetSystemMetrics(SM_CYDRAG) }.max(1);
            (cx, cy)
        }
        #[cfg(not(windows))]
        {
            (DEFAULT_DRAG_THRESHOLD_PX, DEFAULT_DRAG_THRESHOLD_PX)
        }
    }

    fn buttons_swapped(&self) -> bool {
        #[cfg(windows)]
        {
            use windows::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_SWAPBUTTON};
            unsafe { GetSystemMetrics(SM_SWAPBUTTON) != 0 }
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
}

/// Counts mouse-button press transitions across polls, matching OpenSky's `countPresses`.
///
/// Windows sets bit 0 of `GetAsyncKeyState` if a button went down since the previous query
/// (even if released again before this poll), and sets bit 15 (`< 0`) while held down.
#[derive(Debug, Clone)]
pub struct MousePressCounter<R: KeyStateReader = WindowsKeyReader> {
    reader: R,
    down: [bool; 5],
    total_presses: u64,
}

impl MousePressCounter<WindowsKeyReader> {
    /// Creates a [`MousePressCounter`] backed by live Windows `GetAsyncKeyState` queries.
    pub fn for_windows() -> Self {
        Self::new(WindowsKeyReader)
    }
}

impl<R: KeyStateReader> MousePressCounter<R> {
    /// Creates a [`MousePressCounter`] with the supplied [`KeyStateReader`].
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            down: [false; 5],
            total_presses: 0,
        }
    }

    /// Returns a reference to the underlying [`KeyStateReader`].
    pub fn reader(&self) -> &R {
        &self.reader
    }

    /// Returns a mutable reference to the underlying [`KeyStateReader`].
    pub fn reader_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Polls a single [`MouseButton`] and updates the press counter and held state.
    /// Returns the raw `GetAsyncKeyState` bitfield (`< 0` means currently down).
    pub fn poll_button(&mut self, button: MouseButton) -> i16 {
        let state = self.reader.async_key_state(button.virtual_key());
        let idx = button as usize;
        let is_down = state < 0;
        let pressed_since_last = (state & 1) != 0;
        if pressed_since_last || (is_down && !self.down[idx]) {
            self.total_presses = self.total_presses.saturating_add(1);
        }
        self.down[idx] = is_down;
        state
    }

    /// Polls all five mouse buttons and returns which ones are currently held down.
    pub fn poll_all(&mut self) -> MouseButtonsDown {
        for button in MouseButton::ALL {
            self.poll_button(button);
        }
        self.current_down()
    }

    /// Polls all five mouse buttons and returns the cumulative press count (`held.clicks()`).
    pub fn clicks(&mut self) -> u64 {
        self.poll_all();
        self.total_presses
    }

    /// Polls `[Left, Right, Middle]` and returns `true` if any primary button is currently held
    /// (`driver.pressing()` in `native.js`).
    pub fn is_pressing(&mut self) -> bool {
        let mut any = false;
        for button in PRIMARY_MOUSE_BUTTONS {
            if self.poll_button(button) < 0 {
                any = true;
            }
        }
        any
    }

    /// Polls all five mouse buttons and returns `true` if any button is currently held.
    pub fn is_any_button_down(&mut self) -> bool {
        self.poll_all().any()
    }

    /// Returns the cumulative press count observed so far without polling again.
    pub fn total_presses(&self) -> u64 {
        self.total_presses
    }

    /// Returns the cached held-button flags from the most recent poll.
    pub const fn current_down(&self) -> MouseButtonsDown {
        MouseButtonsDown {
            left: self.down[0],
            right: self.down[1],
            middle: self.down[2],
            x1: self.down[3],
            x2: self.down[4],
        }
    }
}

/// Snapshot emitted by [`ActiveDragDetector::sample`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveDragSnapshot {
    /// Mouse buttons currently held down.
    pub buttons_down: MouseButtonsDown,
    /// Current screen cursor position in pixels, if readable.
    pub cursor: Option<Point>,
    /// Cursor position where the current button hold began, if a button is held.
    pub drag_origin: Option<Point>,
    /// Whether the cursor moved at least `(SM_CXDRAG, SM_CYDRAG)` while a button stayed held.
    pub exceeded_threshold: bool,
    /// Whether Windows mouse buttons are swapped (`SM_SWAPBUTTON`).
    pub swapped: bool,
    /// Cumulative mouse-button press count recorded by the detector.
    pub total_presses: u64,
}

impl ActiveDragSnapshot {
    /// Returns `true` if a primary mouse button is currently down (OpenSky's `pressing()` gate).
    pub const fn is_pressing(&self) -> bool {
        self.buttons_down.any_primary()
    }

    /// Returns `true` if any mouse button is down and the cursor exceeded the OS drag threshold.
    pub const fn is_active_drag(&self) -> bool {
        self.buttons_down.any() && self.exceeded_threshold
    }

    /// Returns `true` if any mouse button is held or an active drag is underway.
    pub const fn is_pressing_or_dragging(&self) -> bool {
        self.buttons_down.any()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DragSession {
    origin: Option<Point>,
    exceeded_threshold: bool,
}

/// Windows active-drag and held-mouse-button detector.
///
/// Tracks physical mouse button holds via `GetAsyncKeyState`, records where a hold began
/// via `GetCursorPos`, detects when movement crosses Windows' `SM_CXDRAG`/`SM_CYDRAG`
/// drag threshold, and provides [`Self::wait_for_drag_release`] matching OpenSky's `Pointer.free()`.
#[derive(Debug, Clone)]
pub struct ActiveDragDetector<R: KeyStateReader = WindowsKeyReader> {
    counter: MousePressCounter<R>,
    session: Option<DragSession>,
}

impl ActiveDragDetector<WindowsKeyReader> {
    /// Creates an [`ActiveDragDetector`] backed by live Windows APIs.
    pub fn for_windows() -> Self {
        Self::new(WindowsKeyReader)
    }
}

impl<R: KeyStateReader> ActiveDragDetector<R> {
    /// Creates a new [`ActiveDragDetector`] using the provided [`KeyStateReader`].
    pub fn new(reader: R) -> Self {
        Self {
            counter: MousePressCounter::new(reader),
            session: None,
        }
    }

    /// Returns a reference to the underlying [`MousePressCounter`].
    pub fn counter(&self) -> &MousePressCounter<R> {
        &self.counter
    }

    /// Returns a mutable reference to the underlying [`MousePressCounter`].
    pub fn counter_mut(&mut self) -> &mut MousePressCounter<R> {
        &mut self.counter
    }

    /// Clears any latched drag-origin tracking (does not reset cumulative press counts).
    pub fn reset_drag_session(&mut self) {
        self.session = None;
    }

    /// Samples current mouse buttons, cursor position, and Windows drag thresholds.
    pub fn sample(&mut self) -> ActiveDragSnapshot {
        let buttons_down = self.counter.poll_all();
        let cursor = self.counter.reader().cursor_pos().ok();
        let (cx_drag, cy_drag) = self.counter.reader().drag_thresholds();
        let swapped = self.counter.reader().buttons_swapped();

        if buttons_down.any() {
            let session = self.session.get_or_insert(DragSession {
                origin: cursor,
                exceeded_threshold: false,
            });
            if session.origin.is_none() {
                session.origin = cursor;
            }
            if !session.exceeded_threshold
                && let (Some(origin), Some(now)) = (session.origin, cursor)
            {
                let dx = (now.x - origin.x).abs();
                let dy = (now.y - origin.y).abs();
                if dx >= cx_drag.max(1) || dy >= cy_drag.max(1) {
                    session.exceeded_threshold = true;
                }
            }
        } else {
            self.session = None;
        }

        let (drag_origin, exceeded_threshold) = match self.session {
            Some(s) => (s.origin, s.exceeded_threshold),
            None => (None, false),
        };

        ActiveDragSnapshot {
            buttons_down,
            cursor,
            drag_origin,
            exceeded_threshold,
            swapped,
            total_presses: self.counter.total_presses(),
        }
    }

    /// Returns `true` if a primary mouse button is currently held down.
    pub fn is_pressing(&mut self) -> bool {
        self.counter.is_pressing()
    }

    /// Returns `true` if a mouse button is currently held AND the cursor moved past the drag threshold.
    pub fn is_actively_dragging(&mut self) -> bool {
        self.sample().is_active_drag()
    }

    /// Waits up to 5 seconds (`100 × 50 ms`) for all primary mouse buttons to be released
    /// so SkyStrike never clicks or hijacks the pointer mid-drag (`Pointer.free` in `pointer.js`).
    pub async fn wait_for_drag_release(
        &mut self,
        abort: Option<&AtomicBool>,
    ) -> Result<(), WinError> {
        self.wait_for_drag_release_with_delay(abort, |d| tokio::time::sleep(d))
            .await
    }

    /// Variant of [`Self::wait_for_drag_release`] with an injectable async delay for testing.
    pub async fn wait_for_drag_release_with_delay<F, Fut>(
        &mut self,
        abort: Option<&AtomicBool>,
        mut delay: F,
    ) -> Result<(), WinError>
    where
        F: FnMut(Duration) -> Fut,
        Fut: Future<Output = ()>,
    {
        for _ in 0..DRAG_WAIT_MAX_POLLS {
            check_not_aborted(abort)?;
            if !self.counter.is_pressing() {
                return Ok(());
            }
            delay(DRAG_WAIT_POLL_INTERVAL).await;
        }
        check_not_aborted(abort)?;
        Err(WinError::Os("Paused · You took control".to_string()))
    }
}

/// Pointer-takeover sensitivity profile ported from OpenSky's `input-guard.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerSensitivity {
    Sensitive,
    #[default]
    Standard,
    Controller,
}

impl PointerSensitivity {
    /// Parses a profile name, defaulting to [`Self::Standard`] on Windows.
    pub fn from_str_or_default(value: Option<&str>) -> Self {
        match value {
            Some("sensitive") => Self::Sensitive,
            Some("standard") => Self::Standard,
            Some("controller") => Self::Controller,
            _ => Self::Standard,
        }
    }

    /// Action displacement tolerance in logical/screen pixels.
    pub const fn action_limit_px(self) -> f64 {
        match self {
            Self::Sensitive => 5.0,
            Self::Standard => 10.0,
            Self::Controller => 16.0,
        }
    }

    /// Watch movement threshold in pixels (`max(6, limit)` in `input-guard.js`).
    pub const fn watch_limit_px(self) -> f64 {
        let limit = self.action_limit_px();
        if limit > 6.0 { limit } else { 6.0 }
    }
}

/// Returns `true` if `current` moved further from `expected` than the configured tolerance.
pub fn moved_during_action(mode: PointerSensitivity, expected: Point, current: Point) -> bool {
    expected.distance_to(current) > mode.action_limit_px()
}

/// Tracks whether the user moved the pointer during a wait (`watchMovement` in `input-guard.js`).
///
/// Only [`PointerSensitivity::Controller`] follows slow stick drift (up to `25 px/s`,
/// capped at `150 ms` per step and `64 px` total from `origin`).
#[derive(Debug, Clone, Copy)]
pub struct MovementWatcher {
    mode: PointerSensitivity,
    origin: Option<(f64, f64)>,
    anchor: Option<(f64, f64)>,
    previous_ms: i64,
}

impl MovementWatcher {
    /// Creates a new [`MovementWatcher`] for the given sensitivity profile.
    pub const fn new(mode: PointerSensitivity) -> Self {
        Self {
            mode,
            origin: None,
            anchor: None,
            previous_ms: 0,
        }
    }

    /// Resets the watcher so the next observed point establishes a fresh origin.
    pub fn reset(&mut self) {
        self.origin = None;
        self.anchor = None;
        self.previous_ms = 0;
    }

    /// Evaluates a new pointer sample at `now_ms`. Returns `true` if takeover movement occurred.
    pub fn observe(&mut self, point: Point, now_ms: i64) -> bool {
        let px = f64::from(point.x);
        let py = f64::from(point.y);
        let (Some((ox, oy)), Some((ax, ay))) = (self.origin, self.anchor) else {
            self.origin = Some((px, py));
            self.anchor = Some((px, py));
            self.previous_ms = now_ms;
            return false;
        };

        let offset = (px - ax).hypot(py - ay);
        if offset > self.mode.watch_limit_px() {
            return true;
        }

        if self.mode == PointerSensitivity::Controller {
            if (px - ox).hypot(py - oy) > 64.0 {
                return true;
            }
            // Allow up to 25 px/s of slow stick drift (`min(150, max(0, dt)) / 40`).
            let dt = (now_ms - self.previous_ms).clamp(0, 150) as f64;
            let allowance = dt / 40.0;
            self.previous_ms = now_ms;
            let fraction = if offset > 0.0 {
                (allowance / offset).min(1.0)
            } else {
                0.0
            };
            self.anchor = Some((ax + (px - ax) * fraction, ay + (py - ay) * fraction));
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    type OnWaitCallback = Box<dyn FnMut(&mut MockIdleState) + Send>;

    struct MockIdleState {
        time_ms: i64,
        used_ms: i64,
        exact_ago_ms: Option<u64>,
        force_zero_seconds: bool,
        waited_ms: u64,
        on_wait: Option<OnWaitCallback>,
    }

    impl std::fmt::Debug for MockIdleState {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockIdleState")
                .field("time_ms", &self.time_ms)
                .field("used_ms", &self.used_ms)
                .field("exact_ago_ms", &self.exact_ago_ms)
                .field("force_zero_seconds", &self.force_zero_seconds)
                .field("waited_ms", &self.waited_ms)
                .field("on_wait", &self.on_wait.as_ref().map(|_| "<cb>"))
                .finish()
        }
    }

    impl MockIdleState {
        fn new() -> Arc<Mutex<Self>> {
            Arc::new(Mutex::new(Self {
                time_ms: 5_000,
                used_ms: 0,
                exact_ago_ms: None,
                force_zero_seconds: false,
                waited_ms: 0,
                on_wait: None,
            }))
        }
    }

    struct MockIdleSource(Arc<Mutex<MockIdleState>>);

    impl IdleSource for MockIdleSource {
        fn now_ms(&self) -> i64 {
            self.0.lock().unwrap().time_ms
        }

        fn exact_idle_ms(&self) -> Option<u64> {
            self.0.lock().unwrap().exact_ago_ms
        }

        fn coarse_idle_secs(&self) -> u64 {
            let s = self.0.lock().unwrap();
            if s.force_zero_seconds {
                return 0;
            }
            ((s.time_ms - s.used_ms).max(0) as u64) / 1_000
        }
    }

    async fn mock_delay(state: &Arc<Mutex<MockIdleState>>, d: Duration, extra_ms: i64) {
        let mut s = state.lock().unwrap();
        let step = d.as_millis() as i64 + extra_ms;
        s.time_ms += step;
        s.waited_ms += step as u64;
        if let Some(mut cb) = s.on_wait.take() {
            cb(&mut s);
            s.on_wait = Some(cb);
        }
    }

    #[tokio::test]
    async fn idle_since_waits_for_next_whole_second_once() {
        for later in (20..1_000).step_by(37) {
            let state = MockIdleState::new();
            let done;
            {
                let mut s = state.lock().unwrap();
                s.used_ms = s.time_ms;
                done = s.time_ms + 15;
                s.time_ms += later;
            }
            let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));
            let res = tracker
                .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 1))
                .await
                .unwrap();
            assert_eq!(res, Some(true), "later={later}");
            let waited = state.lock().unwrap().waited_ms;
            assert!(waited < 1_010, "waited={waited}");

            // Asking again right away needs no wait, even across another fractional second.
            state.lock().unwrap().time_ms += 130;
            let res2 = tracker
                .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 1))
                .await
                .unwrap();
            assert_eq!(res2, Some(true));
            assert_eq!(state.lock().unwrap().waited_ms, waited);
        }
    }

    #[tokio::test]
    async fn idle_since_detects_any_use_after_since_during_or_after_wait() {
        for later in (20..3_000).step_by(37) {
            for ago in (1..(later - 16)).step_by(53) {
                let state = MockIdleState::new();
                let done;
                {
                    let mut s = state.lock().unwrap();
                    s.used_ms = s.time_ms;
                    done = s.time_ms + 15;
                    s.time_ms += later;
                    s.used_ms = s.time_ms - ago;
                }
                let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));
                let res = tracker
                    .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 1))
                    .await
                    .unwrap();
                assert_eq!(res, Some(false), "later={later} ago={ago}");
            }
        }

        // Input occurring mid-wait invalidates the quiet period.
        let state = MockIdleState::new();
        let done;
        {
            let mut s = state.lock().unwrap();
            s.used_ms = s.time_ms;
            done = s.time_ms + 15;
            s.time_ms += 400;
            s.on_wait = Some(Box::new(|st| {
                if st.waited_ms > 300 && st.waited_ms < 312 {
                    st.used_ms = st.time_ms;
                }
            }));
        }
        let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));
        let res = tracker
            .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 1))
            .await
            .unwrap();
        assert_eq!(res, Some(false));

        // Input occurring right after an already-confirmed idle state also returns false.
        let sure = MockIdleState::new();
        let then;
        {
            let mut s = sure.lock().unwrap();
            s.used_ms = s.time_ms;
            then = s.time_ms + 15;
        }
        let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&sure)));
        assert_eq!(
            tracker
                .is_idle_since_with_delay(then, true, None, |d| mock_delay(&sure, d, 1))
                .await
                .unwrap(),
            Some(true)
        );
        {
            let mut s = sure.lock().unwrap();
            s.time_ms += 50;
            s.used_ms = s.time_ms;
            s.time_ms += 50;
        }
        assert_eq!(
            tracker
                .is_idle_since_with_delay(then, true, None, |d| mock_delay(&sure, d, 1))
                .await
                .unwrap(),
            Some(false)
        );
    }

    #[tokio::test]
    async fn idle_since_does_not_wait_when_recent_input_is_certain() {
        let state = MockIdleState::new();
        let done;
        {
            let mut s = state.lock().unwrap();
            done = s.time_ms;
            s.time_ms += 2_500;
            s.used_ms = s.time_ms - 100;
        }
        let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));
        let res = tracker
            .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 1))
            .await
            .unwrap();
        assert_eq!(res, Some(false));
        assert_eq!(state.lock().unwrap().waited_ms, 0);
    }

    #[tokio::test]
    async fn idle_since_exact_source_and_impatient_none() {
        let state = MockIdleState::new();
        state.lock().unwrap().exact_ago_ms = Some(30);
        let now = state.lock().unwrap().time_ms;
        let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));

        assert_eq!(
            tracker
                .is_idle_since_with_delay(now - 30, true, None, |d| mock_delay(&state, d, 0))
                .await
                .unwrap(),
            Some(true)
        );
        assert_eq!(
            tracker
                .is_idle_since_with_delay(now - 31, true, None, |d| mock_delay(&state, d, 0))
                .await
                .unwrap(),
            Some(false)
        );

        let done;
        {
            let mut s = state.lock().unwrap();
            s.exact_ago_ms = None;
            s.used_ms = s.time_ms;
            done = s.time_ms + 15;
            s.time_ms += 300;
        }
        assert_eq!(
            tracker
                .is_idle_since_with_delay(done, false, None, |d| mock_delay(&state, d, 0))
                .await
                .unwrap(),
            None
        );
        assert_eq!(state.lock().unwrap().time_ms, done + 285);
        assert_eq!(
            tracker
                .is_idle_since_with_delay(done, true, None, |d| mock_delay(&state, d, 0))
                .await
                .unwrap(),
            Some(true)
        );
    }

    #[tokio::test]
    async fn idle_since_handles_unresponsive_coarse_clock_and_abort() {
        let state = MockIdleState::new();
        state.lock().unwrap().force_zero_seconds = true;
        let since = state.lock().unwrap().time_ms - 5;
        let mut tracker = IdleTracker::new(MockIdleSource(Arc::clone(&state)));
        assert_eq!(
            tracker
                .is_idle_since_with_delay(since, true, None, |d| mock_delay(&state, d, 0))
                .await
                .unwrap(),
            Some(false)
        );

        let abort = AtomicBool::new(false);
        let state2 = MockIdleState::new();
        state2.lock().unwrap().force_zero_seconds = true;
        let since2 = state2.lock().unwrap().time_ms - 5;
        let mut tracker2 = IdleTracker::new(MockIdleSource(Arc::clone(&state2)));
        let err = tracker2
            .is_idle_since_with_delay(since2, true, Some(&abort), |_| async {
                abort.store(true, Ordering::Release);
            })
            .await
            .unwrap_err();
        assert!(matches!(err, WinError::Aborted(_)));
    }

    struct MockKeyState {
        states: [i16; 7],
        cursor: Point,
        drag_threshold: (i32, i32),
        swapped: bool,
    }

    struct MockKeyReader(Arc<Mutex<MockKeyState>>);

    impl MockKeyReader {
        fn new() -> (Arc<Mutex<MockKeyState>>, Self) {
            let state = Arc::new(Mutex::new(MockKeyState {
                states: [0; 7],
                cursor: Point::new(100, 100),
                drag_threshold: (4, 4),
                swapped: false,
            }));
            (Arc::clone(&state), Self(state))
        }
    }

    impl KeyStateReader for MockKeyReader {
        fn async_key_state(&self, vk: u16) -> i16 {
            let mut s = self.0.lock().unwrap();
            let idx = usize::from(vk);
            if idx >= s.states.len() {
                return 0;
            }
            let v = s.states[idx];
            // Simulate Windows clearing bit 0 after it is read.
            s.states[idx] &= !1;
            v
        }

        fn cursor_pos(&self) -> Result<Point, WinError> {
            Ok(self.0.lock().unwrap().cursor)
        }

        fn drag_thresholds(&self) -> (i32, i32) {
            self.0.lock().unwrap().drag_threshold
        }

        fn buttons_swapped(&self) -> bool {
            self.0.lock().unwrap().swapped
        }
    }

    #[test]
    fn mouse_press_counter_tracks_held_and_transient_presses() {
        let (state, reader) = MockKeyReader::new();
        let mut counter = MousePressCounter::new(reader);

        assert!(!counter.is_pressing());
        assert_eq!(counter.clicks(), 0);

        // Left button pressed and still held (bit 15 + bit 0).
        state.lock().unwrap().states[1] = i16::MIN | 1;
        assert!(counter.is_pressing());
        assert_eq!(counter.total_presses(), 1);

        // Staying held on subsequent poll does not increment again.
        assert!(counter.is_pressing());
        assert_eq!(counter.total_presses(), 1);

        // Release left, then transient X1 tap between polls (only bit 0 set).
        {
            let mut s = state.lock().unwrap();
            s.states[1] = 0;
            s.states[5] = 1;
        }
        assert!(!counter.is_pressing());
        assert_eq!(counter.clicks(), 2);
        assert!(!counter.is_any_button_down());
    }

    #[test]
    fn active_drag_detector_tracks_origin_and_threshold() {
        let (state, reader) = MockKeyReader::new();
        let mut detector = ActiveDragDetector::new(reader);

        let snap0 = detector.sample();
        assert!(!snap0.is_pressing_or_dragging());
        assert!(!snap0.is_active_drag());
        assert_eq!(snap0.drag_origin, None);

        // Button pressed at (100, 100); not yet moved past 4px threshold.
        {
            let mut s = state.lock().unwrap();
            s.states[1] = i16::MIN;
            s.cursor = Point::new(100, 100);
        }
        let snap1 = detector.sample();
        assert!(snap1.is_pressing());
        assert!(!snap1.is_active_drag());
        assert_eq!(snap1.drag_origin, Some(Point::new(100, 100)));

        // Small jitter (< 4px) keeps exceeded_threshold = false.
        state.lock().unwrap().cursor = Point::new(103, 102);
        let snap2 = detector.sample();
        assert!(!snap2.is_active_drag());

        // Crossing SM_CXDRAG (>= 4px) flips active drag on.
        state.lock().unwrap().cursor = Point::new(104, 102);
        let snap3 = detector.sample();
        assert!(snap3.is_active_drag());
        assert_eq!(snap3.drag_origin, Some(Point::new(100, 100)));

        // Releasing clears the drag session.
        state.lock().unwrap().states[1] = 0;
        let snap4 = detector.sample();
        assert!(!snap4.is_pressing_or_dragging());
        assert!(!snap4.is_active_drag());
        assert_eq!(snap4.drag_origin, None);
    }

    #[tokio::test]
    async fn wait_for_drag_release_waits_and_times_out() {
        let (state, reader) = MockKeyReader::new();
        state.lock().unwrap().states[1] = i16::MIN;
        let mut detector = ActiveDragDetector::new(reader);
        let mut waits = 0usize;
        detector
            .wait_for_drag_release_with_delay(None, |_| {
                waits += 1;
                if waits == 3 {
                    state.lock().unwrap().states[1] = 0;
                }
                async {}
            })
            .await
            .unwrap();
        assert_eq!(waits, 3);

        // Held forever -> times out after DRAG_WAIT_MAX_POLLS.
        let (stuck_state, stuck_reader) = MockKeyReader::new();
        stuck_state.lock().unwrap().states[2] = i16::MIN;
        let mut stuck = ActiveDragDetector::new(stuck_reader);
        let mut stuck_waits = 0usize;
        let err = stuck
            .wait_for_drag_release_with_delay(None, |_| {
                stuck_waits += 1;
                async {}
            })
            .await
            .unwrap_err();
        assert_eq!(stuck_waits, DRAG_WAIT_MAX_POLLS);
        assert!(err.to_string().contains("You took control"));
    }

    #[test]
    fn movement_watcher_handles_standard_and_controller_drift() {
        let mut std_watch = MovementWatcher::new(PointerSensitivity::Standard);
        assert!(!std_watch.observe(Point::new(100, 100), 0));
        assert!(!std_watch.observe(Point::new(106, 108), 50)); // distance = 10 <= 10
        assert!(std_watch.observe(Point::new(111, 100), 100)); // distance = 11 > 10

        // Controller follows slow drift (<= 25 px/s), rejects fast or >64px total drift.
        let mut ctrl = MovementWatcher::new(PointerSensitivity::Controller);
        assert!(!ctrl.observe(Point::new(0, 0), 0));
        // Over 10 iterations of 120 ms each, move 3 px/step -> 25 px/s.
        // Without anchor tracking, 30 px would exceed watch_limit_px (16 px).
        for step in 1..=10 {
            assert!(
                !ctrl.observe(Point::new(step * 3, 0), i64::from(step) * 120),
                "step={step}"
            );
        }
        // Crossing 64 px from origin triggers takeover even if slow.
        for step in 11..=22 {
            let tripped = ctrl.observe(Point::new(step * 3, 0), i64::from(step) * 120);
            if step * 3 > 64 {
                assert!(tripped);
                break;
            }
            assert!(!tripped);
        }

        assert!(!moved_during_action(
            PointerSensitivity::Sensitive,
            Point::new(10, 10),
            Point::new(13, 14)
        ));
        assert!(moved_during_action(
            PointerSensitivity::Sensitive,
            Point::new(10, 10),
            Point::new(14, 14)
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_idle_and_drag_queries_succeed() {
        let idle = windows_idle_duration().expect("GetLastInputInfo should succeed");
        assert!(idle < Duration::from_secs(60 * 60 * 24 * 49));
        let mut detector = ActiveDragDetector::for_windows();
        let snap = detector.sample();
        assert!(snap.cursor.is_some());
    }
}
