//! Single-window scoped sharing lock (`window-only` mode).
//!
//! A setting can outlive the app, but a grant to one native window cannot.
//! Targets are never resolved by window title, source enumeration order, or a
//! screen crop: every read, source lookup, and accessibility snapshot re-verifies
//! the exact foreground window identity, frame, and display geometry against
//! the active session token.

use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::types::{ActionCommand, MouseButton};

/// Error message returned when the pinned window grant is missing, stale, or lost.
pub const LOST_WINDOW_MESSAGE: &str =
    "Focus the window, open the bar with your shortcut and type “use this window”.";

/// Error message returned when an action batch contains an operation disallowed in one-window mode.
pub const UNSUPPORTED_ACTION_MESSAGE: &str =
    "One window only allows typing, navigation keys and verified buttons.";

/// Maximum safe integer window ID matching JavaScript's `Number.MAX_SAFE_INTEGER` (`2^53 - 1`).
pub const MAX_SAFE_WINDOW_ID: i64 = (1_i64 << 53) - 1;

/// Maximum UTF-16 code units accepted by a single macOS keyboard event.
pub const MAC_MAX_UTF16_UNITS_PER_EVENT: usize = 20;

/// Errors produced by single-window scoped sharing checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WindowOnlyError {
    /// No window is pinned, one-window mode is inactive, focus moved, or the
    /// pinned window's identity/geometry/display changed.
    #[error("{}", LOST_WINDOW_MESSAGE)]
    LostWindow,
    /// A batch contained an action outside the allowed typing, navigation key,
    /// overlay, wait, or verified click subset.
    #[error("{}", UNSUPPORTED_ACTION_MESSAGE)]
    UnsupportedAction,
}

/// Floating-point screen rectangle matching OpenSky's `{ x, y, width, height }` contract.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl WindowRect {
    /// Constructs a new `WindowRect`.
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` if all four coordinates are finite numbers (neither `NaN` nor `±∞`).
    pub fn is_finite(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
    }

    /// Returns `true` if both rectangles are finite and have identical coordinates.
    pub fn same_rect(&self, other: &Self) -> bool {
        self.is_finite()
            && other.is_finite()
            && self.x == other.x
            && self.y == other.y
            && self.width == other.width
            && self.height == other.height
    }
}

/// Exact coordinate equality check for two optional rectangles.
pub fn same_rect(a: Option<&WindowRect>, b: Option<&WindowRect>) -> bool {
    match (a, b) {
        (Some(left), Some(right)) => left.same_rect(right),
        _ => false,
    }
}

/// Window server entry used on macOS to uniquely resolve a foreground window number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NativeWindowEntry {
    pub id: i64,
    pub pid: u32,
    pub layer: i32,
    pub frame: WindowRect,
}

/// Resolves the unique onscreen (`layer == 0`) window number for `pid` and `frame`.
///
/// Returns `None` if zero or multiple windows match, or if the matched window ID
/// is not a positive safe integer.
pub fn window_number(
    windows: &[NativeWindowEntry],
    pid: u32,
    frame: &WindowRect,
) -> Option<String> {
    if !frame.is_finite() {
        return None;
    }
    let mut matched: Option<i64> = None;
    for entry in windows {
        if entry.pid == pid && entry.layer == 0 && entry.frame.same_rect(frame) {
            if matched.is_some() {
                return None;
            }
            matched = Some(entry.id);
        }
    }
    matched
        .filter(|&id| id > 0 && id <= MAX_SAFE_WINDOW_ID)
        .map(|id| id.to_string())
}

/// Display metadata associated with a pinned window target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    pub id: i64,
    pub bounds: WindowRect,
    pub scale_factor: f64,
    #[serde(default)]
    pub rotation: i32,
}

/// Foreground window identity and geometry snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowTarget {
    /// Positive decimal window ID (`/^[1-9]\d{0,19}$/`).
    pub id: String,
    /// Opaque foreground window identity token.
    pub token: String,
    /// Owning process ID (populated on macOS where accessibility workers use separate tokens).
    #[serde(default)]
    pub pid: Option<u32>,
    /// Window frame in screen coordinates.
    pub frame: WindowRect,
    /// Display hosting the window.
    pub display: DisplayInfo,
}

/// Desktop capture source entry returned by the platform enumerator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureSource {
    pub id: String,
    #[serde(default)]
    pub name: String,
}

/// Accessibility snapshot metadata checked against the pinned window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotTarget {
    /// Owning process ID reported by the macOS accessibility worker.
    #[serde(default)]
    pub owner: Option<u32>,
    /// Window frame reported by the macOS accessibility worker.
    #[serde(default)]
    pub frame: Option<WindowRect>,
    /// Opaque window token reported by the Windows/Linux accessibility worker.
    #[serde(default)]
    pub window: Option<String>,
}

/// A single step in an OpenSky action batch validated by [`scoped_batch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopedStep {
    pub action: String,
    #[serde(default)]
    pub x: Option<f64>,
    #[serde(default)]
    pub y: Option<f64>,
    #[serde(default)]
    pub text: Option<String>,
}

impl ScopedStep {
    /// Creates an action step with no coordinates or text payload.
    pub fn action(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            x: None,
            y: None,
            text: None,
        }
    }

    /// Creates a `click` step at `(x, y)`.
    pub fn click(x: f64, y: f64) -> Self {
        Self {
            action: "click".to_string(),
            x: Some(x),
            y: Some(y),
            text: None,
        }
    }

    /// Creates a `type` step with the given text.
    pub fn type_text(text: impl Into<String>) -> Self {
        Self {
            action: "type".to_string(),
            x: None,
            y: None,
            text: Some(text.into()),
        }
    }

    /// Creates a `press` step with the given key chord.
    pub fn press(key: impl Into<String>) -> Self {
        Self {
            action: "press".to_string(),
            x: None,
            y: None,
            text: Some(key.into()),
        }
    }
}

/// Returns `true` if `id` matches `/^[1-9]\d{0,19}$/`.
pub fn is_valid_window_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 20
        && matches!(bytes[0], b'1'..=b'9')
        && bytes[1..].iter().all(u8::is_ascii_digit)
}

/// Returns `true` if `key` is an allowed navigation key in one-window mode.
pub fn is_allowed_scoped_key(key: &str) -> bool {
    key.eq_ignore_ascii_case("tab")
        || key.eq_ignore_ascii_case("shift+tab")
        || key.eq_ignore_ascii_case("left")
        || key.eq_ignore_ascii_case("right")
        || key.eq_ignore_ascii_case("up")
        || key.eq_ignore_ascii_case("down")
        || key.eq_ignore_ascii_case("home")
        || key.eq_ignore_ascii_case("end")
        || key.eq_ignore_ascii_case("pageup")
        || key.eq_ignore_ascii_case("pagedown")
        || key.eq_ignore_ascii_case("enter")
        || key.eq_ignore_ascii_case("escape")
}

/// Validates an entire action batch for one-window mode.
///
/// Rejects the whole batch with [`WindowOnlyError::UnsupportedAction`] if any step
/// attempts app launch, global shortcuts, pointer movement/scrolling, control
/// characters in typed text, or data export.
pub fn scoped_batch(steps: &[ScopedStep]) -> Result<(), WindowOnlyError> {
    for step in steps {
        match step.action.as_str() {
            "label" | "line" | "box" | "wait" => continue,
            "click" if step.x.is_some_and(f64::is_finite) && step.y.is_some_and(f64::is_finite) => {
                continue;
            }
            "type"
                if step
                    .text
                    .as_deref()
                    .is_some_and(|text| !text.chars().any(char::is_control)) =>
            {
                continue;
            }
            "press" if step.text.as_deref().is_some_and(is_allowed_scoped_key) => {
                continue;
            }
            _ => return Err(WindowOnlyError::UnsupportedAction),
        }
    }
    Ok(())
}

/// Validates a slice of SkyStrike [`ActionCommand`]s against the one-window policy.
///
/// Allows only `Wait`, verified single left `Click`, `Type` without Unicode control
/// characters (`\p{Cc}`), and `Press` with an allowed navigation key.
pub fn validate_scoped_commands(commands: &[ActionCommand]) -> Result<(), WindowOnlyError> {
    for command in commands {
        match command {
            ActionCommand::Wait { .. } => continue,
            ActionCommand::Click {
                button: MouseButton::Left,
                count: 1,
                ..
            } => continue,
            ActionCommand::Type { text } if !text.chars().any(char::is_control) => continue,
            ActionCommand::Press { combo } if is_allowed_scoped_key(combo) => continue,
            _ => return Err(WindowOnlyError::UnsupportedAction),
        }
    }
    Ok(())
}

/// Splits text into individually verified keyboard driver chunks for one-window mode.
///
/// - When `mac` is `false` (X11 / Windows): yields one Unicode scalar value per event.
/// - When `mac` is `true` (macOS): yields extended grapheme clusters up to
///   [`MAC_MAX_UTF16_UNITS_PER_EVENT`] (20) UTF-16 code units; clusters exceeding 20
///   UTF-16 units fall back to one Unicode scalar value per event.
pub fn scoped_text(text: &str, mac: bool) -> Vec<String> {
    if !mac {
        return text.chars().map(|ch| ch.to_string()).collect();
    }

    let mut chunks = Vec::new();
    for segment in split_grapheme_clusters(text) {
        if segment.encode_utf16().count() <= MAC_MAX_UTF16_UNITS_PER_EVENT {
            chunks.push(segment.to_string());
        } else {
            for ch in segment.chars() {
                chunks.push(ch.to_string());
            }
        }
    }
    chunks
}

/// Platform provider queried by [`WindowOnly`] on every verification step.
pub trait WindowOnlyProvider {
    /// Returns `true` when one-window mode is currently enabled.
    fn is_enabled(&self) -> bool;

    /// Returns the currently focused native window, if any.
    fn foreground(&self) -> Option<WindowTarget>;

    /// Enumerates currently available capture sources.
    fn sources(&self) -> Vec<CaptureSource>;
}

/// Closure-backed implementation of [`WindowOnlyProvider`].
pub struct FnWindowOnlyProvider<E, F, S> {
    enabled: E,
    foreground: F,
    sources: S,
}

impl<E, F, S> WindowOnlyProvider for FnWindowOnlyProvider<E, F, S>
where
    E: Fn() -> bool,
    F: Fn() -> Option<WindowTarget>,
    S: Fn() -> Vec<CaptureSource>,
{
    fn is_enabled(&self) -> bool {
        (self.enabled)()
    }

    fn foreground(&self) -> Option<WindowTarget> {
        (self.foreground)()
    }

    fn sources(&self) -> Vec<CaptureSource> {
        (self.sources)()
    }
}

#[derive(Debug, Default)]
struct WindowOnlyState {
    pin: Option<WindowTarget>,
    session: u64,
}

/// Single-window scoped sharing lock.
///
/// All mutating and verifying methods take `&self` and release the internal
/// mutex before calling into [`WindowOnlyProvider`] or user read callbacks.
/// Calling [`WindowOnly::clear`] reentrantly or concurrently advances the
/// monotonic session token so any in-flight `select`, `source`, or `read`
/// fails closed with [`WindowOnlyError::LostWindow`].
pub struct WindowOnly<P> {
    provider: P,
    state: Mutex<WindowOnlyState>,
}

impl<E, F, S> WindowOnly<FnWindowOnlyProvider<E, F, S>>
where
    E: Fn() -> bool,
    F: Fn() -> Option<WindowTarget>,
    S: Fn() -> Vec<CaptureSource>,
{
    /// Constructs a [`WindowOnly`] lock from three provider closures.
    pub fn from_closures(enabled: E, foreground: F, sources: S) -> Self {
        Self::new(FnWindowOnlyProvider {
            enabled,
            foreground,
            sources,
        })
    }
}

impl<P: WindowOnlyProvider> WindowOnly<P> {
    /// Creates a new unlocked [`WindowOnly`] guard backed by `provider`.
    pub fn new(provider: P) -> Self {
        let guard = Self {
            provider,
            state: Mutex::new(WindowOnlyState::default()),
        };
        guard.clear();
        guard
    }

    /// Returns `true` if one-window mode is currently enabled.
    pub fn active(&self) -> bool {
        self.provider.is_enabled()
    }

    /// Returns a reference to the underlying provider.
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// Revokes the pinned window grant and rotates the session token.
    pub fn clear(&self) {
        let mut state = self.lock_state();
        state.pin = None;
        state.session = state.session.wrapping_add(1);
    }

    /// Returns the pinned window's display metadata if one-window mode is active and pinned.
    pub fn display(&self) -> Result<DisplayInfo, WindowOnlyError> {
        if !self.active() {
            return Err(WindowOnlyError::LostWindow);
        }
        let state = self.lock_state();
        state
            .pin
            .as_ref()
            .map(|pin| pin.display.clone())
            .ok_or(WindowOnlyError::LostWindow)
    }

    /// Pins the currently focused window if its token matches `intended` and its
    /// exact capture source is uniquely present.
    ///
    /// Clears any prior grant immediately and publishes the new grant only after
    /// source verification and foreground re-check succeed on the same session.
    pub fn select(&self, intended: Option<&str>) -> Result<(), WindowOnlyError> {
        self.clear();
        let session = self.current_session();
        let intended = intended.filter(|token| !token.is_empty());
        require_window(self.active() && intended.is_some())?;

        let target = self
            .provider
            .foreground()
            .ok_or(WindowOnlyError::LostWindow)?;

        require_window(
            self.current_session() == session
                && self.active()
                && !target.token.is_empty()
                && is_valid_window_id(&target.id)
                && target.frame.is_finite()
                && target.frame.width > 0.0
                && target.frame.height > 0.0
                && target.display.bounds.is_finite()
                && target.display.scale_factor.is_finite(),
        )?;
        require_window(intended == Some(target.token.as_str()))?;

        // Publish the grant only after checking the exact source and re-reading
        // the foreground. A pending selection cannot serve a screen request.
        self.find(&target, session)?;

        let mut state = self.lock_state();
        require_window(state.session == session && self.active())?;
        state.pin = Some(target);
        Ok(())
    }

    /// Re-reads the foreground window and verifies it still matches `target` on `session`.
    pub fn check(&self, target: &WindowTarget, session: u64) -> Result<(), WindowOnlyError> {
        let now = self.provider.foreground();
        let Some(now) = now else {
            return Err(WindowOnlyError::LostWindow);
        };
        require_window(
            self.current_session() == session
                && self.active()
                && target.id == now.id
                && target.token == now.token
                && target.frame.same_rect(&now.frame)
                && target.display.id == now.display.id
                && target.display.scale_factor.is_finite()
                && target.display.scale_factor == now.display.scale_factor
                && target.display.rotation == now.display.rotation
                && target.display.bounds.same_rect(&now.display.bounds),
        )
    }

    /// Verifies that one-window mode is active, a window is pinned, and the live
    /// foreground window still matches the pin without a session change.
    pub fn verify(&self) -> Result<WindowTarget, WindowOnlyError> {
        self.verify_with_session().map(|(_, pin)| pin)
    }

    /// Finds the unique capture source `window:<id>:0` for `target` and re-checks focus.
    pub fn find(
        &self,
        target: &WindowTarget,
        session: u64,
    ) -> Result<CaptureSource, WindowOnlyError> {
        let expected_id = format!("window:{}:0", target.id);
        let list = self.provider.sources();
        let mut matched: Option<CaptureSource> = None;
        for source in list {
            if source.id == expected_id {
                if matched.is_some() {
                    return Err(WindowOnlyError::LostWindow);
                }
                matched = Some(source);
            }
        }
        let source = matched.ok_or(WindowOnlyError::LostWindow)?;
        self.check(target, session)?;
        Ok(source)
    }

    /// Verifies the pinned window and returns its unique capture source.
    pub fn source(&self) -> Result<CaptureSource, WindowOnlyError> {
        let (session, pin) = self.verify_with_session()?;
        self.find(&pin, session)
    }

    /// Executes `read_fn` bracketed by foreground and session verification.
    ///
    /// If one-window mode is disabled, the pin is cleared, or focus changes while
    /// `read_fn` is running, the result is discarded and [`WindowOnlyError::LostWindow`]
    /// is returned.
    pub fn read<T>(&self, read_fn: impl FnOnce() -> T) -> Result<T, WindowOnlyError> {
        let (session, pin) = self.verify_with_session()?;
        let result = read_fn();
        {
            let state = self.lock_state();
            require_window(
                state.session == session && state.pin.as_ref() == Some(&pin) && self.active(),
            )?;
        }
        let (after_session, after_pin) = self.verify_with_session()?;
        require_window(after_session == session && after_pin == pin)?;
        Ok(result)
    }

    /// Verifies the pinned window and checks whether an accessibility snapshot belongs to it.
    ///
    /// On macOS (`pin.pid` is `Some(pid)` with `pid > 0`), separate accessibility workers
    /// produce unrelated opaque tokens, so ownership is verified by matching the process ID
    /// and exact window frame already proved unique by the window server.
    pub fn snapshot(&self, found: Option<&SnapshotTarget>) -> Result<bool, WindowOnlyError> {
        let pin = self.verify()?;
        let Some(found) = found else {
            return Ok(false);
        };
        if let Some(pid) = pin.pid.filter(|&p| p != 0) {
            Ok(found.owner == Some(pid)
                && found
                    .frame
                    .as_ref()
                    .is_some_and(|frame| pin.frame.same_rect(frame)))
        } else {
            Ok(found.window.as_deref() == Some(pin.token.as_str()))
        }
    }

    fn verify_with_session(&self) -> Result<(u64, WindowTarget), WindowOnlyError> {
        let (session, pin) = {
            let state = self.lock_state();
            (state.session, state.pin.clone())
        };
        let pin = pin.ok_or(WindowOnlyError::LostWindow)?;
        require_window(self.active())?;
        self.check(&pin, session)?;
        let state = self.lock_state();
        require_window(
            state.session == session && state.pin.as_ref() == Some(&pin) && self.active(),
        )?;
        Ok((session, pin))
    }

    fn current_session(&self) -> u64 {
        self.lock_state().session
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, WindowOnlyState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn require_window(ok: bool) -> Result<(), WindowOnlyError> {
    if ok {
        Ok(())
    } else {
        Err(WindowOnlyError::LostWindow)
    }
}

/// Splits `text` into extended grapheme clusters in pure Rust (handling CRLF,
/// ZWJ emoji sequences, combining marks, variation selectors, skin tone modifiers,
/// tag sequences, keycaps, regional indicator flag pairs, and Hangul Jamo).
fn split_grapheme_clusters(text: &str) -> Vec<&str> {
    let mut clusters = Vec::new();
    let mut indices = text.char_indices().peekable();

    while let Some((start, first)) = indices.next() {
        let mut end = start + first.len_utf8();

        // CRLF stays together as a single grapheme cluster.
        if first == '\r' {
            if let Some(&(next_idx, '\n')) = indices.peek() {
                indices.next();
                end = next_idx + '\n'.len_utf8();
            }
            clusters.push(&text[start..end]);
            continue;
        }

        // Regional indicator pairs (e.g. country flags) consume at most one partner
        // plus any trailing extenders.
        let mut consumed_ri_pair = false;
        let mut prev_was_ri = is_regional_indicator(first);
        let mut prev_was_zwj = first == '\u{200D}';
        let mut prev_char = first;

        while let Some(&(next_idx, next_ch)) = indices.peek() {
            let join =
                (prev_was_zwj && !next_ch.is_control() && next_ch != '\r' && next_ch != '\n')
                    || next_ch == '\u{200D}'
                    || is_grapheme_extend(next_ch)
                    || if prev_was_ri && !consumed_ri_pair && is_regional_indicator(next_ch) {
                        consumed_ri_pair = true;
                        true
                    } else {
                        is_hangul_join(prev_char, next_ch)
                    };

            if !join {
                break;
            }

            indices.next();
            end = next_idx + next_ch.len_utf8();
            prev_was_zwj = next_ch == '\u{200D}';
            prev_was_ri = false;
            prev_char = next_ch;
        }

        clusters.push(&text[start..end]);
    }

    clusters
}

fn is_regional_indicator(ch: char) -> bool {
    matches!(ch as u32, 0x1F1E6..=0x1F1FF)
}

fn is_grapheme_extend(ch: char) -> bool {
    matches!(
        ch as u32,
        // Combining Diacritical Marks & Extended/Supplement/Symbols/Half Marks
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF // includes Combining Enclosing Keycap U+20E3
            | 0xFE00..=0xFE0F // Variation Selectors
            | 0xFE20..=0xFE2F // Combining Half Marks
            | 0x1F3FB..=0x1F3FF // Emoji Fitzpatrick skin tone modifiers
            | 0xE0020..=0xE007F // Tag characters (subdivision flags)
            | 0xE0100..=0xE01EF // Variation Selectors Supplement
    )
}

fn is_hangul_join(prev: char, next: char) -> bool {
    let p = prev as u32;
    let n = next as u32;
    let is_l = |c: u32| matches!(c, 0x1100..=0x115F | 0xA960..=0xA97C);
    let is_v = |c: u32| matches!(c, 0x1160..=0x11A7 | 0xD7B0..=0xD7C6);
    let is_t = |c: u32| matches!(c, 0x11A8..=0x11FF | 0xD7CB..=0xD7FB);
    let is_syllable = |c: u32| matches!(c, 0xAC00..=0xD7A3);
    let is_lv = |c: u32| is_syllable(c) && (c - 0xAC00) % 28 == 0;
    let is_lvt = |c: u32| is_syllable(c) && (c - 0xAC00) % 28 != 0;

    (is_l(p) && (is_l(n) || is_v(n) || is_syllable(n)))
        || ((is_lv(p) || is_v(p)) && (is_v(n) || is_t(n)))
        || ((is_lvt(p) || is_t(p)) && is_t(n))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    fn sample_frame() -> WindowRect {
        WindowRect::new(-900.0, 5.0, 600.0, 400.0)
    }

    fn sample_source() -> CaptureSource {
        CaptureSource {
            id: "window:44:0".to_string(),
            name: "private".to_string(),
        }
    }

    fn sample_target() -> WindowTarget {
        let frame = sample_frame();
        WindowTarget {
            id: "44".to_string(),
            token: "application/window".to_string(),
            pid: None,
            frame,
            display: DisplayInfo {
                id: 8,
                bounds: frame,
                scale_factor: 1.5,
                rotation: 0,
            },
        }
    }

    type OnSourcesHook = Box<dyn FnMut(&mut MockState)>;
    type TargetMutation = Box<dyn Fn(&mut Option<WindowTarget>)>;
    type ClearHookCell = Rc<RefCell<Option<Box<dyn Fn()>>>>;

    struct MockState {
        enabled: bool,
        target: Option<WindowTarget>,
        sources: Vec<CaptureSource>,
        on_sources: Option<OnSourcesHook>,
    }

    struct MockProvider {
        state: Rc<RefCell<MockState>>,
    }

    impl WindowOnlyProvider for MockProvider {
        fn is_enabled(&self) -> bool {
            self.state.borrow().enabled
        }

        fn foreground(&self) -> Option<WindowTarget> {
            self.state.borrow().target.clone()
        }

        fn sources(&self) -> Vec<CaptureSource> {
            let mut hook = self.state.borrow_mut().on_sources.take();
            if let Some(ref mut cb) = hook {
                let mut state = self.state.borrow_mut();
                cb(&mut state);
            }
            self.state.borrow().sources.clone()
        }
    }

    fn fixture() -> (WindowOnly<MockProvider>, Rc<RefCell<MockState>>) {
        let state = Rc::new(RefCell::new(MockState {
            enabled: true,
            target: Some(sample_target()),
            sources: vec![sample_source()],
            on_sources: None,
        }));
        let scope = WindowOnly::new(MockProvider {
            state: Rc::clone(&state),
        });
        (scope, state)
    }

    #[test]
    fn one_window_mode_stays_locked_when_no_window_is_selected() {
        let (scope, _state) = fixture();
        assert_eq!(scope.display(), Err(WindowOnlyError::LostWindow));
        assert_eq!(scope.source(), Err(WindowOnlyError::LostWindow));
        assert_eq!(scope.verify(), Err(WindowOnlyError::LostWindow));
        assert_eq!(scope.select(None), Err(WindowOnlyError::LostWindow));
        assert_eq!(scope.select(Some("")), Err(WindowOnlyError::LostWindow));
        assert_eq!(
            scope.select(Some("old window")),
            Err(WindowOnlyError::LostWindow)
        );

        scope
            .select(Some("application/window"))
            .expect("exact token should pin");
        assert_eq!(scope.display().unwrap().bounds, sample_frame());
        assert_eq!(scope.source().unwrap(), sample_source());

        scope.clear();
        assert!(scope.active());
        assert_eq!(scope.verify(), Err(WindowOnlyError::LostWindow));
    }

    #[test]
    fn different_owner_window_scale_position_rotation_or_missing_focus_invalidates_capture() {
        let mutations: Vec<TargetMutation> = vec![
            Box::new(|t| {
                t.as_mut().unwrap().id = "45".to_string();
            }),
            Box::new(|t| {
                t.as_mut().unwrap().token = "reused".to_string();
            }),
            Box::new(|t| {
                t.as_mut().unwrap().frame.x = 0.0;
            }),
            Box::new(|t| {
                t.as_mut().unwrap().display.scale_factor = 1.0;
            }),
            Box::new(|t| {
                t.as_mut().unwrap().display.rotation = 90;
            }),
            Box::new(|t| {
                t.as_mut().unwrap().display.id = 9;
            }),
            Box::new(|t| {
                t.as_mut().unwrap().display.bounds.width = 599.0;
            }),
            Box::new(|t| {
                *t = None;
            }),
        ];

        for mutate in mutations {
            let (scope, state) = fixture();
            scope.select(Some("application/window")).unwrap();
            mutate(&mut state.borrow_mut().target);
            assert_eq!(scope.verify(), Err(WindowOnlyError::LostWindow));
        }
    }

    #[test]
    fn never_use_title_own_app_screen_or_ambiguous_window() {
        let bad_lists = vec![
            vec![],
            vec![CaptureSource {
                id: "screen:44:0".to_string(),
                name: "screen".to_string(),
            }],
            vec![CaptureSource {
                id: "window:45:0".to_string(),
                name: "private".to_string(),
            }],
            vec![CaptureSource {
                id: "window:44:1".to_string(),
                name: "private".to_string(),
            }],
            vec![sample_source(), sample_source()],
        ];

        for sources in bad_lists {
            let (scope, state) = fixture();
            state.borrow_mut().sources = sources;
            assert_eq!(
                scope.select(Some("application/window")),
                Err(WindowOnlyError::LostWindow)
            );
            assert_eq!(scope.display(), Err(WindowOnlyError::LostWindow));
        }
    }

    #[test]
    fn recheck_focus_after_enumeration_and_drop_late_result_after_clear() {
        // Case 1: clear() runs during sources() enumeration while select() is in flight.
        let state = Rc::new(RefCell::new(MockState {
            enabled: true,
            target: Some(sample_target()),
            sources: vec![sample_source()],
            on_sources: None,
        }));
        let clear_hook: ClearHookCell = Rc::new(RefCell::new(None));
        let clear_hook_for_provider = Rc::clone(&clear_hook);
        let state_for_enabled = Rc::clone(&state);
        let state_for_fg = Rc::clone(&state);
        let state_for_sources = Rc::clone(&state);

        let scope = Rc::new(WindowOnly::from_closures(
            move || state_for_enabled.borrow().enabled,
            move || state_for_fg.borrow().target.clone(),
            move || {
                if let Some(cb) = clear_hook_for_provider.borrow_mut().take() {
                    cb();
                }
                state_for_sources.borrow().sources.clone()
            },
        ));

        let scope_to_clear = Rc::clone(&scope);
        *clear_hook.borrow_mut() = Some(Box::new(move || {
            scope_to_clear.clear();
        }));

        assert_eq!(
            scope.select(Some("application/window")),
            Err(WindowOnlyError::LostWindow)
        );
        assert_eq!(scope.display(), Err(WindowOnlyError::LostWindow));

        // Case 2: focus disappears during sources() enumeration on source().
        scope.select(Some("application/window")).unwrap();
        let state_to_clear_fg = Rc::clone(&state);
        *clear_hook.borrow_mut() = Some(Box::new(move || {
            state_to_clear_fg.borrow_mut().target = None;
        }));
        assert_eq!(scope.source(), Err(WindowOnlyError::LostWindow));
    }

    #[test]
    fn read_spanning_pin_or_mode_change_cannot_deliver_content() {
        let (scope, state) = fixture();
        scope.select(Some("application/window")).unwrap();

        // Mode disabled during read.
        let res = scope.read(|| {
            state.borrow_mut().enabled = false;
            "private frame"
        });
        assert_eq!(res, Err(WindowOnlyError::LostWindow));
        state.borrow_mut().enabled = true;

        // Pin cleared during read.
        let res = scope.read(|| {
            scope.clear();
            "private frame"
        });
        assert_eq!(res, Err(WindowOnlyError::LostWindow));

        // Healthy read delivers content.
        scope.select(Some("application/window")).unwrap();
        let ok = scope.read(|| "private frame").unwrap();
        assert_eq!(ok, "private frame");
    }

    #[test]
    fn macos_requires_one_matching_onscreen_window_from_foreground_process() {
        let frame = sample_frame();
        let matched = NativeWindowEntry {
            id: 44,
            pid: 12,
            layer: 0,
            frame,
        };
        let other_layer = NativeWindowEntry {
            layer: 1,
            ..matched
        };

        assert_eq!(
            window_number(&[matched, other_layer], 12, &frame),
            Some("44".to_string())
        );

        let rejected = vec![
            vec![matched, matched],
            vec![NativeWindowEntry { pid: 9, ..matched }],
            vec![NativeWindowEntry {
                frame: WindowRect { x: 0.0, ..frame },
                ..matched
            }],
            vec![NativeWindowEntry { id: 0, ..matched }],
            vec![NativeWindowEntry { id: -5, ..matched }],
            vec![NativeWindowEntry {
                id: MAX_SAFE_WINDOW_ID + 1,
                ..matched
            }],
            vec![],
        ];
        for windows in rejected {
            assert_eq!(window_number(&windows, 12, &frame), None);
        }
    }

    #[test]
    fn reject_whole_scoped_batch_for_disallowed_actions() {
        let good = vec![
            ScopedStep::action("label"),
            ScopedStep::action("line"),
            ScopedStep::action("box"),
            ScopedStep::action("wait"),
            ScopedStep::click(1.0, 2.0),
            ScopedStep::press("tab"),
            ScopedStep::press("Shift+Tab"),
            ScopedStep::press("PageDown"),
            ScopedStep::type_text("sample"),
        ];
        assert_eq!(scoped_batch(&good), Ok(()));

        let bad_steps = vec![
            ScopedStep::action("move"),
            ScopedStep::action("scroll"),
            ScopedStep::press("primary+tab"),
            ScopedStep::action("click"),
            ScopedStep::click(f64::NAN, 2.0),
            ScopedStep::click(1.0, f64::INFINITY),
            ScopedStep::action("open"),
            ScopedStep::type_text("a\nb"),
            ScopedStep::type_text("a\tb"),
            ScopedStep::type_text("a\u{007f}b"),
            ScopedStep::action("copy_region"),
            ScopedStep::action("record"),
            ScopedStep::action("double_click"),
        ];

        for step in bad_steps {
            let mut batch = good.clone();
            batch.push(step);
            assert_eq!(
                scoped_batch(&batch),
                Err(WindowOnlyError::UnsupportedAction)
            );
        }
    }

    #[test]
    fn validate_scoped_commands_matches_one_window_policy() {
        let allowed = vec![
            ActionCommand::Wait { ms: 200 },
            ActionCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 1,
            },
            ActionCommand::Type {
                text: "hello world".to_string(),
            },
            ActionCommand::Press {
                combo: "Enter".to_string(),
            },
        ];
        assert_eq!(validate_scoped_commands(&allowed), Ok(()));

        let disallowed = vec![
            ActionCommand::DoubleClick { x: 10, y: 20 },
            ActionCommand::RightClick { x: 10, y: 20 },
            ActionCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Right,
                count: 1,
            },
            ActionCommand::Click {
                x: 10,
                y: 20,
                button: MouseButton::Left,
                count: 2,
            },
            ActionCommand::Move { x: 1, y: 2 },
            ActionCommand::Scroll {
                x: None,
                y: None,
                dx: 0,
                dy: -120,
            },
            ActionCommand::Type {
                text: "line1\nline2".to_string(),
            },
            ActionCommand::Press {
                combo: "ctrl+c".to_string(),
            },
            ActionCommand::LaunchApp {
                target: "calc.exe".to_string(),
            },
            ActionCommand::ClipboardRead,
        ];
        for cmd in disallowed {
            assert_eq!(
                validate_scoped_commands(&[cmd]),
                Err(WindowOnlyError::UnsupportedAction)
            );
        }
    }

    #[test]
    fn keyboard_input_in_pinned_window_is_split_into_individually_checked_events() {
        assert_eq!(scoped_text("A💙Z", false), vec!["A", "💙", "Z"]);
        assert_eq!(scoped_text("A👩‍💻Z", true), vec!["A", "👩‍💻", "Z"]);
        assert_eq!(scoped_text("🇺🇸🇯🇵", true), vec!["🇺🇸", "🇯🇵"]);
        assert_eq!(scoped_text("a\r\nb", true), vec!["a", "\r\n", "b"]);

        // Grapheme cluster exceeding 20 UTF-16 code units falls back to per-char events.
        let long_cluster = format!("e{}", "\u{0301}".repeat(25));
        let chunks = scoped_text(&long_cluster, true);
        assert_eq!(chunks.len(), 26);
        assert_eq!(chunks[0], "e");
        assert_eq!(chunks[25], "\u{0301}");
    }

    #[test]
    fn snapshot_matches_token_on_windows_and_pid_plus_frame_on_macos() {
        let (scope, state) = fixture();
        scope.select(Some("application/window")).unwrap();

        assert_eq!(scope.snapshot(None), Ok(false));
        assert_eq!(
            scope.snapshot(Some(&SnapshotTarget {
                owner: None,
                frame: None,
                window: Some("application/window".to_string()),
            })),
            Ok(true)
        );
        assert_eq!(
            scope.snapshot(Some(&SnapshotTarget {
                owner: None,
                frame: None,
                window: Some("other/window".to_string()),
            })),
            Ok(false)
        );

        // macOS mode: pid is set, so opaque token is ignored in favor of pid + exact frame.
        state.borrow_mut().target.as_mut().unwrap().pid = Some(1234);
        scope.select(Some("application/window")).unwrap();

        assert_eq!(
            scope.snapshot(Some(&SnapshotTarget {
                owner: Some(1234),
                frame: Some(sample_frame()),
                window: Some("unrelated-ax-worker-token".to_string()),
            })),
            Ok(true)
        );
        assert_eq!(
            scope.snapshot(Some(&SnapshotTarget {
                owner: Some(9999),
                frame: Some(sample_frame()),
                window: Some("application/window".to_string()),
            })),
            Ok(false)
        );
        assert_eq!(
            scope.snapshot(Some(&SnapshotTarget {
                owner: Some(1234),
                frame: Some(WindowRect {
                    x: 0.0,
                    ..sample_frame()
                }),
                window: None,
            })),
            Ok(false)
        );
    }

    #[test]
    fn window_id_and_rect_validation_edges() {
        assert!(is_valid_window_id("1"));
        assert!(is_valid_window_id("44"));
        assert!(is_valid_window_id("12345678901234567890"));
        assert!(!is_valid_window_id(""));
        assert!(!is_valid_window_id("0"));
        assert!(!is_valid_window_id("044"));
        assert!(!is_valid_window_id("44a"));
        assert!(!is_valid_window_id("123456789012345678901"));

        let r = sample_frame();
        assert!(same_rect(Some(&r), Some(&r)));
        assert!(!same_rect(Some(&r), None));
        assert!(!same_rect(
            Some(&WindowRect::new(f64::NAN, 0.0, 10.0, 10.0)),
            Some(&WindowRect::new(f64::NAN, 0.0, 10.0, 10.0))
        ));

        // Zero-width window cannot be selected.
        let (scope, state) = fixture();
        state.borrow_mut().target.as_mut().unwrap().frame.width = 0.0;
        assert_eq!(
            scope.select(Some("application/window")),
            Err(WindowOnlyError::LostWindow)
        );
    }
}
