//! Work-screen selection, capture-source resolution, and session-scoped share delivery.
//!
//! Without an explicit user choice, the shared screen follows the display holding
//! the active window (falling back to the primary display). An explicit display
//! choice lasts only for the lifetime of the current run and is never persisted
//! across restarts, because display IDs can refer to different physical screens
//! on another day.
//!
//! Capture-source matching handles:
//! - Direct `display_id` matching when the platform provides unique display IDs.
//! - Windows non-DirectX fallback where sources are unnamed (`screen:<index>:0`)
//!   and resolved by a platform-provided display index callback.
//! - X11 56-bit EDID display IDs whose capture sources carry only the low 32 bits
//!   and whose JS-rounded 56-bit representation can collide with another display,
//!   resolved via iterative unique-pairing elimination.
//! - Session-versioned share requests (`ShareController`) so concurrent speech or
//!   unrelated requests do not cancel an in-flight lookup, while stop/display
//!   changes immediately invalidate it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Error message surfaced when a chosen screen is missing, disconnected, or invalid.
pub const MISSING_SCREEN_MESSAGE: &str = "Choose a screen in Settings → More.";

/// Maximum safe integer display ID matching JavaScript's `Number.MAX_SAFE_INTEGER` (`2^53 - 1`).
pub const MAX_SAFE_DISPLAY_ID: i64 = (1_i64 << 53) - 1;

/// Minimum X11 56-bit EDID display ID (`2^40`).
pub const MIN_X11_EDID_ID: i64 = 1_i64 << 40;

/// Maximum X11 56-bit EDID display ID (`2^56`).
pub const MAX_X11_EDID_ID: i64 = 1_i64 << 56;

const TWO_POW_32: f64 = 4_294_967_296.0;

/// Errors returned by [`WorkScreen`] selection and resolution operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShareError {
    /// The requested or previously chosen display is unavailable or disconnected.
    #[error("{}", MISSING_SCREEN_MESSAGE)]
    MissingScreen,
}

/// Rectangular display bounds in screen coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DisplayBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl DisplayBounds {
    /// Constructs a new [`DisplayBounds`].
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Metadata describing a connected display.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenDisplay {
    pub id: i64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub bounds: DisplayBounds,
}

impl ScreenDisplay {
    /// Creates a [`ScreenDisplay`] with the given ID and default empty label and zero bounds.
    pub fn with_id(id: i64) -> Self {
        Self {
            id,
            label: String::new(),
            bounds: DisplayBounds::default(),
        }
    }

    /// Creates a [`ScreenDisplay`] with the given ID, label, and bounds.
    pub fn new(id: i64, label: impl Into<String>, bounds: DisplayBounds) -> Self {
        Self {
            id,
            label: label.into(),
            bounds,
        }
    }
}

/// Desktop capture source reported by the platform enumerator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureSource {
    pub id: String,
    #[serde(default)]
    pub display_id: String,
    #[serde(default)]
    pub name: String,
}

impl CaptureSource {
    /// Constructs a new [`CaptureSource`].
    pub fn new(
        id: impl Into<String>,
        display_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            display_id: display_id.into(),
            name: name.into(),
        }
    }
}

/// User-selectable screen target for [`WorkScreen::choose`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreenChoice {
    /// Automatically follow the display containing the active window.
    Auto,
    /// Pin to a specific display ID for the current run.
    Display(i64),
}

impl From<i64> for ScreenChoice {
    fn from(id: i64) -> Self {
        Self::Display(id)
    }
}

/// Option entry returned by [`WorkScreen::options`] for rendering screen settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScreenOption {
    /// Automatic display-following mode.
    Auto { selected: bool },
    /// Concrete connected display entry.
    Display {
        id: i64,
        main: bool,
        label: String,
        width: f64,
        height: f64,
        selected: bool,
    },
}

impl ScreenOption {
    /// Returns the [`ScreenChoice`] corresponding to this option.
    pub fn choice(&self) -> ScreenChoice {
        match *self {
            Self::Auto { .. } => ScreenChoice::Auto,
            Self::Display { id, .. } => ScreenChoice::Display(id),
        }
    }

    /// Returns `true` if this option is currently selected.
    pub fn is_selected(&self) -> bool {
        match *self {
            Self::Auto { selected } | Self::Display { selected, .. } => selected,
        }
    }

    /// Returns `true` if this option is [`ScreenOption::Auto`].
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto { .. })
    }

    /// Returns the numeric display ID if this is a [`ScreenOption::Display`] entry.
    pub fn display_id(&self) -> Option<i64> {
        match *self {
            Self::Auto { .. } => None,
            Self::Display { id, .. } => Some(id),
        }
    }
}

/// Configuration options for [`WorkScreen`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkScreenOptions {
    /// Enable X11 56-bit EDID / 32-bit capture-source matching and pairing.
    pub x11: bool,
}

/// Platform display provider queried by [`WorkScreen`].
pub trait ScreenProvider {
    /// Returns the system primary display.
    fn primary_display(&self) -> ScreenDisplay;

    /// Returns all currently active displays.
    fn all_displays(&self) -> Vec<ScreenDisplay> {
        Vec::new()
    }
}

/// Closure-backed implementation of [`ScreenProvider`].
pub struct FnScreenProvider<P, A> {
    primary: P,
    all: A,
}

impl<P, A> ScreenProvider for FnScreenProvider<P, A>
where
    P: Fn() -> ScreenDisplay,
    A: Fn() -> Vec<ScreenDisplay>,
{
    fn primary_display(&self) -> ScreenDisplay {
        (self.primary)()
    }

    fn all_displays(&self) -> Vec<ScreenDisplay> {
        (self.all)()
    }
}

/// Stateful screen selector and capture-source resolver for a single run.
pub struct WorkScreen<P> {
    screen: P,
    x11: bool,
    id: Option<i64>,
    followed: Option<i64>,
    disconnected: bool,
}

impl<P, A> WorkScreen<FnScreenProvider<P, A>>
where
    P: Fn() -> ScreenDisplay,
    A: Fn() -> Vec<ScreenDisplay>,
{
    /// Creates a [`WorkScreen`] backed by closures for primary and full display queries.
    pub fn from_closures(primary: P, all: A, options: WorkScreenOptions) -> Self {
        Self::with_options(FnScreenProvider { primary, all }, options)
    }
}

impl<P: ScreenProvider> WorkScreen<P> {
    /// Creates a new [`WorkScreen`] with default options (`x11: false`).
    pub fn new(screen: P) -> Self {
        Self::with_options(screen, WorkScreenOptions::default())
    }

    /// Creates a new [`WorkScreen`] with explicit [`WorkScreenOptions`].
    pub fn with_options(screen: P, options: WorkScreenOptions) -> Self {
        Self {
            screen,
            x11: options.x11,
            id: None,
            followed: None,
            disconnected: false,
        }
    }

    /// Returns a reference to the underlying [`ScreenProvider`].
    pub fn provider(&self) -> &P {
        &self.screen
    }

    /// Returns `true` when no explicit display is pinned (automatic follow mode).
    pub fn automatic(&self) -> bool {
        self.id.is_none()
    }

    /// Returns `true` when X11 56-bit EDID matching is enabled.
    pub fn is_x11(&self) -> bool {
        self.x11
    }

    /// Returns all currently connected displays from the provider.
    pub fn all(&self) -> Vec<ScreenDisplay> {
        self.screen.all_displays()
    }

    /// Returns the list of selectable screen options for Settings UI.
    ///
    /// Returns an empty list when fewer than two displays are connected and the
    /// selector is already in automatic mode. Primary displays sort ahead of
    /// secondary displays while preserving provider order among ties.
    pub fn options(&self) -> Vec<ScreenOption> {
        let displays = self.all();
        if displays.len() < 2 && self.automatic() {
            return Vec::new();
        }
        let main_id = self.screen.primary_display().id;

        let mut display_entries: Vec<(bool, ScreenOption)> = displays
            .iter()
            .filter(|d| self.unique_in(d.id, &displays).is_some())
            .map(|d| {
                let is_main = d.id == main_id;
                let opt = ScreenOption::Display {
                    id: d.id,
                    main: is_main,
                    label: d.label.clone(),
                    width: d.bounds.width,
                    height: d.bounds.height,
                    selected: !self.disconnected && self.id == Some(d.id),
                };
                (is_main, opt)
            })
            .collect();

        display_entries.sort_by_key(|a| std::cmp::Reverse(a.0));

        let mut out = Vec::with_capacity(display_entries.len() + 1);
        out.push(ScreenOption::Auto {
            selected: self.automatic(),
        });
        out.extend(display_entries.into_iter().map(|(_, opt)| opt));
        out
    }

    /// Returns the uniquely matching display for `id` across all connected displays.
    pub fn unique(&self, id: i64) -> Option<ScreenDisplay> {
        let displays = self.all();
        self.unique_in(id, &displays)
    }

    /// Returns the uniquely matching display for `id` within `displays`.
    ///
    /// Rejects sentinel IDs (`-1`, `-10`), unsafe integers when not in X11 mode,
    /// and any ID that appears zero or multiple times.
    pub fn unique_in(&self, id: i64, displays: &[ScreenDisplay]) -> Option<ScreenDisplay> {
        if (!self.x11 && !is_safe_display_id(id)) || id == -1 || id == -10 {
            return None;
        }
        let mut matched: Option<&ScreenDisplay> = None;
        for display in displays {
            if display.id == id {
                if matched.is_some() {
                    return None;
                }
                matched = Some(display);
            }
        }
        matched.cloned()
    }

    /// Pins a specific display or switches back to [`ScreenChoice::Auto`].
    ///
    /// Fails with [`ShareError::MissingScreen`] if `choice` is not currently
    /// offered by [`WorkScreen::options`].
    pub fn choose(&mut self, choice: ScreenChoice) -> Result<(), ShareError> {
        if !self.options().iter().any(|opt| opt.choice() == choice) {
            return Err(ShareError::MissingScreen);
        }
        self.id = match choice {
            ScreenChoice::Auto => None,
            ScreenChoice::Display(id) => Some(id),
        };
        self.followed = None;
        self.disconnected = false;
        Ok(())
    }

    /// Updates the automatically followed display unless the user pinned one.
    ///
    /// Returns `true` if the active display actually changed, or `false` if a
    /// screen is explicitly pinned, `id` is not uniquely connected, or `id` is
    /// already the active display.
    pub fn follow(&mut self, id: i64) -> bool {
        if !self.automatic() {
            return false;
        }
        let displays = self.all();
        if self.unique_in(id, &displays).is_none() {
            return false;
        }
        if self.display().is_ok_and(|current| current.id == id) {
            return false;
        }
        self.followed = Some(id);
        true
    }

    /// Records that display `id` was disconnected.
    ///
    /// If `id` was explicitly chosen, marks it disconnected so a newly plugged
    /// display that reuses the same ID is never shared unasked. If `id` was
    /// only being followed automatically, clears the followed hint.
    pub fn removed(&mut self, id: i64) {
        if self.id == Some(id) {
            self.disconnected = true;
        }
        if self.followed == Some(id) {
            self.followed = None;
        }
    }

    /// Returns the currently active display.
    ///
    /// In automatic mode, returns the uniquely connected followed display or
    /// falls back to the primary display. When pinned, fails closed with
    /// [`ShareError::MissingScreen`] if the display is disconnected or absent.
    pub fn display(&self) -> Result<ScreenDisplay, ShareError> {
        if self.automatic() {
            let displays = self.all();
            let followed = self.followed.and_then(|id| self.unique_in(id, &displays));
            return Ok(followed.unwrap_or_else(|| self.screen.primary_display()));
        }
        let Some(id) = self.id else {
            return Err(ShareError::MissingScreen);
        };
        if self.disconnected {
            return Err(ShareError::MissingScreen);
        }
        let displays = self.all();
        self.unique_in(id, &displays)
            .ok_or(ShareError::MissingScreen)
    }

    /// Resolves the capture source for the active display without a Windows
    /// display-number fallback.
    pub fn source(&self, sources: &[CaptureSource]) -> Result<Option<CaptureSource>, ShareError> {
        self.resolve_source(sources, None::<fn(&ScreenDisplay) -> Option<u64>>)
    }

    /// Resolves the capture source for the active display, using `number` on
    /// Windows when capture sources omit `display_id` (non-DirectX capture).
    pub fn source_with_number<F>(
        &self,
        sources: &[CaptureSource],
        number: F,
    ) -> Result<Option<CaptureSource>, ShareError>
    where
        F: FnOnce(&ScreenDisplay) -> Option<u64>,
    {
        self.resolve_source(sources, Some(number))
    }

    fn resolve_source<F>(
        &self,
        sources: &[CaptureSource],
        number: Option<F>,
    ) -> Result<Option<CaptureSource>, ShareError>
    where
        F: FnOnce(&ScreenDisplay) -> Option<u64>,
    {
        let display = self.display()?;
        let id = display.id;
        let displays = self.all();

        if sources.len() == 1
            && sources[0].display_id.is_empty()
            && (displays.len() > 1 || id != self.screen.primary_display().id)
        {
            return Ok(None);
        }

        if self.x11 {
            // Several different displays can share the same low 32 bits. Require
            // a unique match in both directions, including exact IDs.
            let matches = |source: &CaptureSource, disp: &ScreenDisplay| {
                source.display_id == disp.id.to_string() || x11_source(source, disp.id)
            };
            let found: Vec<&CaptureSource> =
                sources.iter().filter(|s| matches(s, &display)).collect();
            if !found.is_empty() {
                if sources.len() != displays.len() {
                    return Ok(None);
                }
                let owners: Vec<&ScreenDisplay> =
                    displays.iter().filter(|d| matches(found[0], d)).collect();
                if found.len() == 1 && owners.len() == 1 {
                    return Ok(if owners[0].id == id {
                        Some(found[0].clone())
                    } else {
                        None
                    });
                }
                return Ok(pair_x11(&displays, sources, id));
            }
        }

        let matched = match number {
            Some(callback) if sources.len() == displays.len() => {
                primary_source_with_number(sources, id, || callback(&display))
            }
            _ => primary_source(sources, id),
        };
        Ok(matched)
    }
}

/// Returns `true` if `id` is within JavaScript's safe integer range `[-(2^53 - 1), 2^53 - 1]`.
pub fn is_safe_display_id(id: i64) -> bool {
    (-MAX_SAFE_DISPLAY_ID..=MAX_SAFE_DISPLAY_ID).contains(&id)
}

/// Checks whether an X11 capture source with a 32-bit `display_id` matches a
/// 56-bit EDID display ID (rebuilding the high bits so IEEE-754 rounding matches).
pub fn x11_source(source: &CaptureSource, id: i64) -> bool {
    if !(MIN_X11_EDID_ID..=MAX_X11_EDID_ID).contains(&id) {
        return false;
    }
    if !is_x11_screen_source_id(&source.id) {
        return false;
    }
    let Some(low) = parse_x11_low_display_id(&source.display_id) else {
        return false;
    };
    let id_f = id as f64;
    let low_f = f64::from(low);
    // A 56-bit ID can round up into the next group of 2^32. Subtract the
    // unrounded low part first to recover the original high bits.
    let high = ((id_f - low_f) / TWO_POW_32).round();
    high * TWO_POW_32 + low_f == id_f
}

/// Pairs X11 displays with capture sources by iteratively taking any display
/// that has only a single fitting source left.
///
/// Returns `None` if no unique complete pairing exists.
fn pair_x11(
    displays: &[ScreenDisplay],
    sources: &[CaptureSource],
    target_id: i64,
) -> Option<CaptureSource> {
    let fits = |source: &CaptureSource, display: &ScreenDisplay| {
        (display.id <= i64::from(u32::MAX) && source.display_id == display.id.to_string())
            || x11_source(source, display.id)
    };

    let mut remaining_displays: Vec<&ScreenDisplay> = displays.iter().collect();
    let mut remaining_sources: Vec<&CaptureSource> = sources.iter().collect();
    let mut found: Option<&CaptureSource> = None;

    while !remaining_displays.is_empty() {
        let sure_idx = remaining_displays
            .iter()
            .position(|d| remaining_sources.iter().filter(|s| fits(s, d)).count() == 1)?;
        let sure = remaining_displays[sure_idx];
        let source_idx = remaining_sources.iter().position(|s| fits(s, sure))?;
        let source = remaining_sources[source_idx];
        if sure.id == target_id {
            found = Some(source);
        }
        remaining_displays.remove(sure_idx);
        remaining_sources.remove(source_idx);
    }

    found.cloned()
}

/// Selects the unique capture source matching `display_id` without a Windows
/// display-number fallback.
pub fn primary_source(sources: &[CaptureSource], display_id: i64) -> Option<CaptureSource> {
    primary_source_impl(sources, display_id, None::<fn() -> Option<u64>>)
}

/// Selects the unique capture source matching `display_id`, falling back to
/// `number()` on Windows when sources omit `display_id` and carry
/// `screen:<index>:0` identifiers.
pub fn primary_source_with_number<F>(
    sources: &[CaptureSource],
    display_id: i64,
    number: F,
) -> Option<CaptureSource>
where
    F: FnOnce() -> Option<u64>,
{
    primary_source_impl(sources, display_id, Some(number))
}

fn primary_source_impl<F>(
    sources: &[CaptureSource],
    display_id: i64,
    number: Option<F>,
) -> Option<CaptureSource>
where
    F: FnOnce() -> Option<u64>,
{
    let id_str = display_id.to_string();
    let named: Vec<&CaptureSource> = sources.iter().filter(|s| s.display_id == id_str).collect();
    if !named.is_empty() {
        return (named.len() == 1).then(|| named[0].clone());
    }
    if sources.len() <= 1 {
        return sources.first().filter(|s| s.display_id.is_empty()).cloned();
    }
    let number = number?;
    if sources.iter().any(|s| !s.display_id.is_empty()) {
        return None;
    }

    // Check the whole enumeration before selecting one. Filtering for an exact
    // ID first could hide a second claim such as `screen:0:1`.
    let mut screens: HashMap<u64, &CaptureSource> = HashMap::with_capacity(sources.len());
    for source in sources {
        let index = parse_windows_screen_index(&source.id)?;
        if screens.insert(index, source).is_some() {
            return None;
        }
    }
    let target_index = number()?;
    screens.get(&target_index).copied().cloned()
}

/// Video share payload delivered to a share request callback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShareAnswer<T> {
    pub video: T,
}

/// Session-versioned share request controller (clean-room port of `createShare`).
///
/// Finding capture sources can take a moment. Concurrent speech or unrelated
/// requests do not withdraw an in-flight share; calling [`ShareController::end`]
/// (on Stop or display change) advances the session counter so any in-flight
/// request resolves to `None`.
pub struct ShareController<F> {
    find: F,
    session: AtomicU64,
}

impl<F> ShareController<F> {
    /// Creates a new [`ShareController`] using `find` to resolve the share target.
    pub fn new(find: F) -> Self {
        Self {
            find,
            session: AtomicU64::new(0),
        }
    }

    /// Invalidates all in-flight share requests by advancing the session counter.
    pub fn end(&self) {
        self.session.fetch_add(1, Ordering::AcqRel);
    }

    /// Returns the current monotonic session token.
    pub fn session(&self) -> u64 {
        self.session.load(Ordering::Acquire)
    }

    /// Begins a deferred share request tied to the current session token.
    ///
    /// Call [`ShareTicket::resolve`] once the asynchronous lookup completes.
    pub fn begin(&self) -> ShareTicket<'_> {
        ShareTicket {
            session: &self.session,
            mine: self.session.load(Ordering::Acquire),
        }
    }

    /// Executes `find` and delivers exactly one answer to `callback`.
    ///
    /// Errors from `find` or session invalidation via [`ShareController::end`]
    /// while `find` runs result in `None` being delivered to `callback`.
    pub fn answer<T, E, C>(&self, callback: C)
    where
        F: Fn() -> Result<Option<T>, E>,
        C: FnOnce(Option<ShareAnswer<T>>),
    {
        let ticket = self.begin();
        let found = (self.find)();
        ticket.resolve(found, callback);
    }

    /// Executes `find` and delivers exactly one answer to a fallible `callback`,
    /// swallowing callback errors (mirroring Electron's closed-window callback throw).
    pub fn answer_fallible<T, E, CE, C>(&self, callback: C)
    where
        F: Fn() -> Result<Option<T>, E>,
        C: FnOnce(Option<ShareAnswer<T>>) -> Result<(), CE>,
    {
        let ticket = self.begin();
        let found = (self.find)();
        ticket.resolve_fallible(found, callback);
    }
}

/// Deferred share request handle bound to a single [`ShareController`] session.
pub struct ShareTicket<'a> {
    session: &'a AtomicU64,
    mine: u64,
}

impl ShareTicket<'_> {
    /// Returns `true` if [`ShareController::end`] has not been called since this
    /// ticket was created.
    pub fn is_current(&self) -> bool {
        self.session.load(Ordering::Acquire) == self.mine
    }

    /// Completes this request and invokes `callback` exactly once.
    pub fn resolve<T, E, C>(self, found: Result<Option<T>, E>, callback: C)
    where
        C: FnOnce(Option<ShareAnswer<T>>),
    {
        let answer = match found {
            Ok(Some(video)) if self.is_current() => Some(ShareAnswer { video }),
            _ => None,
        };
        callback(answer);
    }

    /// Completes this request and invokes a fallible `callback` exactly once,
    /// ignoring any error returned by `callback`.
    pub fn resolve_fallible<T, E, CE, C>(self, found: Result<Option<T>, E>, callback: C)
    where
        C: FnOnce(Option<ShareAnswer<T>>) -> Result<(), CE>,
    {
        let answer = match found {
            Ok(Some(video)) if self.is_current() => Some(ShareAnswer { video }),
            _ => None,
        };
        let _ = callback(answer);
    }
}

fn is_x11_screen_source_id(id: &str) -> bool {
    let Some(rest) = id.strip_prefix("screen:") else {
        return false;
    };
    let Some(digits) = rest.strip_suffix(":0") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn parse_x11_low_display_id(display_id: &str) -> Option<u32> {
    let bytes = display_id.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 10
        || !matches!(bytes[0], b'1'..=b'9')
        || !bytes[1..].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    display_id.parse::<u32>().ok()
}

fn parse_windows_screen_index(id: &str) -> Option<u64> {
    let rest = id.strip_prefix("screen:")?;
    let digits = rest.strip_suffix(":0")?;
    let bytes = digits.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let index = digits.parse::<u64>().ok()?;
    (index <= MAX_SAFE_DISPLAY_ID as u64).then_some(index)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    fn source(id: &str, display_id: &str) -> CaptureSource {
        CaptureSource::new(id, display_id, id)
    }

    fn unnamed(id: &str) -> CaptureSource {
        source(id, "")
    }

    fn js_rounded_id(raw: u64) -> i64 {
        (raw as f64) as i64
    }

    struct MockScreen {
        primary: Rc<RefCell<ScreenDisplay>>,
        displays: Rc<RefCell<Vec<ScreenDisplay>>>,
    }

    type MockScreenPair = (
        MockScreen,
        Rc<RefCell<ScreenDisplay>>,
        Rc<RefCell<Vec<ScreenDisplay>>>,
    );

    impl MockScreen {
        fn new(primary: ScreenDisplay, displays: Vec<ScreenDisplay>) -> MockScreenPair {
            let p = Rc::new(RefCell::new(primary));
            let d = Rc::new(RefCell::new(displays));
            (
                Self {
                    primary: Rc::clone(&p),
                    displays: Rc::clone(&d),
                },
                p,
                d,
            )
        }
    }

    impl ScreenProvider for MockScreen {
        fn primary_display(&self) -> ScreenDisplay {
            self.primary.borrow().clone()
        }

        fn all_displays(&self) -> Vec<ScreenDisplay> {
            self.displays.borrow().clone()
        }
    }

    #[test]
    fn main_screen_is_shared_when_windows_omits_display_id() {
        let screens = [unnamed("screen:0:0"), unnamed("screen:1:0")];
        assert_eq!(
            primary_source_with_number(&screens, 42, || Some(1)),
            Some(screens[1].clone())
        );
        assert_eq!(
            primary_source_with_number(&screens, 42, || Some(0)),
            Some(screens[0].clone())
        );
        let ten = [unnamed("screen:10:0"), unnamed("screen:1:0")];
        assert_eq!(
            primary_source_with_number(&ten, 42, || Some(1)),
            Some(ten[1].clone())
        );
    }

    #[test]
    fn named_screen_wins_and_single_unnamed_screen_needs_no_callback() {
        let named = [source("screen:0:0", "7"), source("screen:1:0", "42")];
        assert_eq!(
            primary_source_with_number(&named, 42, || panic!("no need to ask Windows")),
            Some(named[1].clone())
        );
        let only = [unnamed("screen:0:0")];
        assert_eq!(
            primary_source_with_number(&only, 42, || panic!("no need to ask Windows")),
            Some(only[0].clone())
        );
    }

    #[test]
    fn shares_nothing_when_primary_screen_is_ambiguous() {
        let screens = [unnamed("screen:0:0"), unnamed("screen:1:0")];
        assert_eq!(primary_source_with_number(&screens, 42, || None), None);
        assert_eq!(primary_source_with_number(&screens, 42, || Some(2)), None);
        assert_eq!(primary_source(&screens, 42), None);
        assert_eq!(primary_source_with_number(&[], 42, || Some(0)), None);

        let partly = [source("screen:0:0", "7"), unnamed("screen:1:0")];
        assert_eq!(primary_source_with_number(&partly, 42, || Some(1)), None);

        let twice = [unnamed("screen:1:0"), unnamed("screen:1:0")];
        assert_eq!(primary_source_with_number(&twice, 42, || Some(1)), None);

        // A lone mismatched source is never the chosen display.
        assert_eq!(primary_source(&[source("screen:1:0", "7")], 42), None);
    }

    #[test]
    fn unnamed_windows_sources_need_distinct_numbers_for_every_active_display() {
        let main = ScreenDisplay::new(1, "", DisplayBounds::new(0.0, 0.0, 1920.0, 1080.0));
        let other = ScreenDisplay::new(2, "", DisplayBounds::new(1920.0, 0.0, 1920.0, 1080.0));
        let (mock, _, _) = MockScreen::new(main.clone(), vec![main.clone(), other.clone()]);
        let mut work = WorkScreen::new(mock);

        let first = unnamed("screen:0:0");
        let second = unnamed("screen:1:0");

        for display in [&main, &other] {
            if display.id == other.id {
                work.choose(ScreenChoice::Display(other.id)).unwrap();
            }
            assert_eq!(
                work.source_with_number(&[second.clone(), first.clone()], |_| Some(0)),
                Ok(Some(first.clone()))
            );
            for conflicting in [
                unnamed("screen:0:1"),
                unnamed("screen:00:0"),
                unnamed("screen:1:extra"),
                unnamed("window:1:0"),
            ] {
                assert_eq!(
                    work.source_with_number(&[first.clone(), conflicting], |_| Some(0)),
                    Ok(None)
                );
            }
            assert_eq!(
                work.source_with_number(
                    &[first.clone(), second.clone(), unnamed("screen:2:0")],
                    |_| Some(0)
                ),
                Ok(None)
            );
        }

        // Duplicate non-selected numbers make the enumeration ambiguous.
        assert_eq!(
            primary_source_with_number(
                &[first.clone(), second.clone(), second.clone()],
                main.id,
                || Some(0)
            ),
            None
        );
    }

    #[test]
    fn chosen_screen_persists_for_run_and_fails_closed_when_removed() {
        let main = ScreenDisplay::new(5, "", DisplayBounds::new(0.0, 0.0, 1000.0, 700.0));
        let editor = ScreenDisplay::new(8, "", DisplayBounds::new(-1000.0, 0.0, 1000.0, 700.0));
        let (mock, _, displays) = MockScreen::new(main.clone(), vec![editor.clone(), main.clone()]);
        let mut work = WorkScreen::new(mock);
        let sources = [source("screen:0:0", "5"), source("screen:1:0", "8")];

        assert_eq!(work.display(), Ok(main.clone()));
        assert_eq!(work.source(&sources), Ok(Some(sources[0].clone())));

        let opt_summary: Vec<(ScreenChoice, bool)> = work
            .options()
            .into_iter()
            .map(|o| (o.choice(), o.is_selected()))
            .collect();
        assert_eq!(
            opt_summary,
            vec![
                (ScreenChoice::Auto, true),
                (ScreenChoice::Display(5), false),
                (ScreenChoice::Display(8), false),
            ]
        );

        assert_eq!(
            work.choose(ScreenChoice::Display(1234)),
            Err(ShareError::MissingScreen)
        );
        work.choose(ScreenChoice::Display(8)).unwrap();
        displays.borrow_mut().reverse();
        assert!(!work.follow(5), "a chosen screen stays pinned");
        assert_eq!(work.display(), Ok(editor.clone()));
        assert_eq!(work.source(&sources), Ok(Some(sources[1].clone())));

        for other in [
            vec![sources[0].clone()],
            vec![sources[1].clone(), sources[1].clone()],
            vec![unnamed("screen:0:0")],
        ] {
            assert_eq!(work.source(&other), Ok(None));
        }

        // Removing the chosen display locks it out even if the ID is reused later.
        *displays.borrow_mut() = vec![main.clone()];
        work.removed(editor.id);
        assert_eq!(work.display(), Err(ShareError::MissingScreen));
        assert_eq!(work.source(&sources), Err(ShareError::MissingScreen));
        let remaining_choices: Vec<ScreenChoice> =
            work.options().into_iter().map(|o| o.choice()).collect();
        assert_eq!(
            remaining_choices,
            vec![ScreenChoice::Auto, ScreenChoice::Display(5)]
        );

        let mut replacement = editor.clone();
        replacement.label = "A different screen".to_string();
        displays.borrow_mut().push(replacement);
        assert_eq!(work.display(), Err(ShareError::MissingScreen));
        assert!(!work.options().iter().any(ScreenOption::is_selected));

        displays.borrow_mut().pop();
        work.choose(ScreenChoice::Display(5)).unwrap();
        assert_eq!(work.display(), Ok(main.clone()));
        assert!(!work.automatic());

        work.choose(ScreenChoice::Auto).unwrap();
        assert!(work.options().is_empty());
    }

    #[test]
    fn automatic_mode_follows_active_window_and_recovers_on_unplug() {
        let main = ScreenDisplay::new(5, "", DisplayBounds::new(0.0, 0.0, 1000.0, 700.0));
        let other = ScreenDisplay::new(8, "", DisplayBounds::new(1000.0, 0.0, 1000.0, 700.0));
        let (mock, _, displays) = MockScreen::new(main.clone(), vec![main.clone(), other.clone()]);
        let mut work = WorkScreen::new(mock);
        let sources = [source("screen:0:0", "5"), source("screen:1:0", "8")];

        assert!(work.automatic());
        assert!(work.follow(8));
        assert!(!work.follow(8), "following same display reports no change");
        assert_eq!(work.display(), Ok(other.clone()));
        assert_eq!(work.source(&sources), Ok(Some(sources[1].clone())));

        let selected = work
            .options()
            .into_iter()
            .find(ScreenOption::is_selected)
            .unwrap();
        assert_eq!(selected.choice(), ScreenChoice::Auto);

        for invalid in [1234, -1, -10] {
            assert!(!work.follow(invalid));
        }
        assert_eq!(work.display(), Ok(other.clone()));

        let unnamed_sources = [unnamed("screen:0:0"), unnamed("screen:1:0")];
        assert_eq!(
            work.source_with_number(&unnamed_sources, |d| Some(if d.id == other.id {
                1
            } else {
                0
            })),
            Ok(Some(unnamed_sources[1].clone()))
        );
        assert_eq!(
            work.source_with_number(&unnamed_sources, |_| None),
            Ok(None)
        );
        assert_eq!(work.source(&[unnamed("screen:0:0")]), Ok(None));

        // Unplugging the followed display falls back to primary.
        *displays.borrow_mut() = vec![main.clone()];
        work.removed(8);
        assert_eq!(work.display(), Ok(main.clone()));
        assert!(work.options().is_empty());

        // Returning to automatic forgets an explicit choice.
        *displays.borrow_mut() = vec![main.clone(), other.clone()];
        work.choose(ScreenChoice::Display(8)).unwrap();
        assert!(!work.automatic());
        work.choose(ScreenChoice::Auto).unwrap();
        assert!(work.automatic());
        assert_eq!(work.display(), Ok(main));
    }

    #[test]
    fn x11_matches_32bit_capture_id_to_active_output() {
        for manufacturer in [0x1234_u64, 0x4c2d_u64] {
            let raw = (manufacturer << 40) | (0x1234_5678_u64 << 8) | 0x43_u64;
            let display = ScreenDisplay::with_id(js_rounded_id(raw));
            let (mock, _, displays) = MockScreen::new(display.clone(), vec![display.clone()]);
            let compact = (raw as u32).to_string();
            let monitor = source("screen:315:0", &compact);

            let mut work = WorkScreen::with_options(mock, WorkScreenOptions { x11: true });
            assert_eq!(
                work.source(std::slice::from_ref(&monitor)),
                Ok(Some(monitor.clone()))
            );

            // Without x11 enabled, 32-bit compact display_id must not match 56-bit display ID.
            let non_x11 = WorkScreen::from_closures(
                || display.clone(),
                || vec![display.clone()],
                WorkScreenOptions { x11: false },
            );
            assert_eq!(non_x11.source(std::slice::from_ref(&monitor)), Ok(None));

            for bad in [
                source("screen:315:0", &(raw as u32 + 256).to_string()),
                source("screen:315:0", &format!("0{compact}")),
                source("window:315:0", &compact),
                source("screen:315:0", "4294967296"),
            ] {
                assert_eq!(work.source(&[bad]), Ok(None));
            }
            assert_eq!(work.source(&[monitor.clone(), monitor.clone()]), Ok(None));

            *displays.borrow_mut() = vec![ScreenDisplay::with_id(7)];
            assert_eq!(work.source(std::slice::from_ref(&monitor)), Ok(None));

            // Multi-screen X11 matching.
            let second_raw = raw + (0x55_u64 << 8);
            let second = ScreenDisplay::with_id(js_rounded_id(second_raw));
            let other = source("screen:316:0", &(second_raw as u32).to_string());
            *displays.borrow_mut() = vec![display.clone(), second.clone()];
            assert_eq!(
                work.source(std::slice::from_ref(&monitor)),
                Ok(None),
                "an incomplete source list is unsafe"
            );
            assert_eq!(
                work.source(&[other.clone(), monitor.clone()]),
                Ok(Some(monitor.clone()))
            );
            assert!(work.follow(second.id));
            assert_eq!(
                work.source(&[other.clone(), monitor.clone()]),
                Ok(Some(other.clone()))
            );
            assert_eq!(work.source(std::slice::from_ref(&monitor)), Ok(None));

            // Two displays with the same low 32 bits from different makers collide.
            let twin = ScreenDisplay::with_id(display.id + (1_i64 << 40));
            *displays.borrow_mut() = vec![display.clone(), second.clone(), twin.clone()];
            assert!(work.follow(display.id));
            assert_eq!(work.source(&[other.clone(), monitor.clone()]), Ok(None));
            assert_eq!(
                work.source(&[other, monitor, source("screen:317:0", &twin.id.to_string()),]),
                Ok(None),
                "two displays claim the same short ID"
            );
        }
    }

    #[test]
    fn x11_disambiguates_two_screens_when_rounded_id_fits_both() {
        let full = (0x48f4_u64 << 40) | 65_u64;
        let main = ScreenDisplay::with_id(js_rounded_id(full));
        let second = ScreenDisplay::with_id(64);
        assert_eq!(main.id & 0xffff_ffff, 64);

        let main_screen = source("screen:370:0", "65");
        let second_screen = source("screen:369:0", "64");

        for disp_order in [
            vec![main.clone(), second.clone()],
            vec![second.clone(), main.clone()],
        ] {
            for src_order in [
                vec![main_screen.clone(), second_screen.clone()],
                vec![second_screen.clone(), main_screen.clone()],
            ] {
                let main_ref = main.clone();
                let disp_ref = disp_order.clone();
                let mut work = WorkScreen::from_closures(
                    move || main_ref.clone(),
                    move || disp_ref.clone(),
                    WorkScreenOptions { x11: true },
                );
                assert_eq!(work.source(&src_order), Ok(Some(main_screen.clone())));
                assert!(work.follow(second.id));
                assert_eq!(work.source(&src_order), Ok(Some(second_screen.clone())));

                for invalid_sources in [
                    vec![second_screen.clone()],
                    vec![second_screen.clone(), second_screen.clone()],
                    vec![second_screen.clone(), source("screen:371:0", "64")],
                    vec![second_screen.clone(), source("screen:370:0", "70")],
                    vec![
                        src_order[0].clone(),
                        src_order[1].clone(),
                        source("screen:371:0", "70"),
                    ],
                ] {
                    for id in [main.id, second.id] {
                        work.follow(id);
                        assert_eq!(work.source(&invalid_sources), Ok(None));
                    }
                }
            }
        }

        // Ambiguous twin pairing returns None, while a third unambiguous display still resolves.
        let twin = ScreenDisplay::with_id(main.id + (1_i64 << 40));
        let third = ScreenDisplay::with_id(7);
        let (mock, _, displays) = MockScreen::new(main.clone(), vec![main.clone(), twin.clone()]);
        let mut unclear = WorkScreen::with_options(mock, WorkScreenOptions { x11: true });
        assert_eq!(
            unclear.source(&[main_screen.clone(), second_screen.clone()]),
            Ok(None)
        );

        displays.borrow_mut().push(third.clone());
        let sources = [main_screen, second_screen, source("screen:372:0", "7")];
        assert_eq!(unclear.source(&sources), Ok(None));
        assert!(unclear.follow(third.id));
        assert_eq!(unclear.source(&sources), Ok(Some(sources[2].clone())));
    }

    #[test]
    fn large_x11_display_id_rounds_across_32bit_boundary() {
        let raw = (0x4c2d_u64 << 40) | 0xffff_ffff_u64;
        let display = ScreenDisplay::with_id(js_rounded_id(raw));
        let desktop = WorkScreen::from_closures(
            || display.clone(),
            || vec![display.clone()],
            WorkScreenOptions { x11: true },
        );
        let compact = source("screen:255:0", "4294967295");
        assert_eq!(
            desktop.source(std::slice::from_ref(&compact)),
            Ok(Some(compact))
        );
        assert_eq!(
            desktop.source(&[source("screen:255:0", "4294967280")]),
            Ok(None)
        );
    }

    #[test]
    fn share_controller_cancels_in_flight_request_on_end() {
        let controller = ShareController::new(|| Ok::<_, ()>(Some("screen")));
        let mut answers = Vec::new();
        controller.answer(|ans| answers.push(ans));
        assert_eq!(answers, vec![Some(ShareAnswer { video: "screen" })]);

        // Deferred request invalidated by `end()` resolves to None.
        let ticket = controller.begin();
        controller.end();
        let mut late_answers = Vec::new();
        ticket.resolve(Ok::<_, ()>(Some("screen")), |ans| late_answers.push(ans));
        assert_eq!(late_answers, vec![None]);
    }

    #[test]
    fn share_controller_delivers_exactly_one_answer_on_failure_or_callback_error() {
        let none_ctrl = ShareController::new(|| Ok::<Option<&str>, ()>(None));
        let mut answers = Vec::new();
        none_ctrl.answer(|ans| answers.push(ans));
        assert_eq!(answers, vec![None]);

        let err_ctrl = ShareController::new(|| Err::<Option<&str>, _>("no screens"));
        let mut err_answers = Vec::new();
        err_ctrl.answer(|ans| err_answers.push(ans));
        assert_eq!(err_answers, vec![None]);

        let ok_ctrl = ShareController::new(|| Ok::<_, ()>(Some("screen")));
        let mut calls = 0_usize;
        ok_ctrl.answer_fallible(|ans| {
            calls += 1;
            assert_eq!(ans, Some(ShareAnswer { video: "screen" }));
            Err::<(), _>("window closed")
        });
        assert_eq!(calls, 1);
    }
}
