//! Target window binding, focus-drift detection, and foreground lock verification.
//!
//! Clean-room Rust port of Freefall's `planned_window.py` (public #3172) and its
//! companion foreground-lock verification rules (`_refocus_bound`, `_still_in_front`,
//! and `bring_window_to_front` semantics).
//!
//! # Lifecycle & Invariants
//!
//! When a terminal confirmation prompt opens, the desktop may have drifted since the
//! planner's last click (e.g. the terminal, Start-menu search, or another app's flyout
//! came forward). [`PlannedWindow`] tracks the top-level window `(window_id, pid)` that
//! the last approved left click landed on and keeps that binding **only while proven**:
//!
//! 1. **Click binding (`clicked`)**: An approved coordinate left click records the
//!    top-level window under the cursor with `seen = false` (not yet proven).
//! 2. **Foreground proof (`look`)**: Before each keyboard line is dispatched, the
//!    actual foreground window is inspected. If it matches the bound window, `seen`
//!    becomes `true`. If focus drifted anywhere else (or is unreadable), the binding
//!    is dropped immediately.
//! 3. **Command continuity (`ran` / `keeps_window`)**: Every subsequent command must
//!    be proven to stay inside the window (single-line text without `\n`/`\r`,
//!    caret/selection/Tab keys, platform-specific in-window shortcuts `A/C/X/V/Z/L`,
//!    pointer move/scroll, or non-acting observation commands). Any command that may
//!    raise another window (`Return`, `Escape`, `Win`, `Alt+Tab`, `LaunchApp`, `Drag`,
//!    `RightClick`, etc.) drops the binding until the next left click.
//! 4. **Prompt binding (`at_prompt`)**: When a confirmation prompt opens with `front`
//!    in the foreground:
//!    - Unproven (`window == None` or `!seen`) or unreadable `front` -> `None` (caller's
//!      prompt-time record stands).
//!    - Same process as the planned window showing a transient surface (`search`,
//!      `menu`, `popup`) -> `None` (the keyboard line may target that menu/popup).
//!    - Same process, normal window, different `window_id` -> `Some(Binding { replaced: true })`
//!      (another window/dialog of the planned app replaced it; must be refused).
//!    - Planned window itself, or any other process (terminal, Start-menu search,
//!      other app flyout) -> `Some(Binding { replaced: false })`.
//! 5. **Foreground lock verification (`verify_bound_refocus`, `ForegroundLock`)**:
//!    Before dispatching keyboard input to a bound window, verifies the terminal PID
//!    is known, the bound window is not the terminal, was not replaced, is still alive,
//!    and no unexpected third app took foreground. Right before key injection,
//!    [`ForegroundLock::verify_still_in_front`] re-verifies the exact window (and
//!    optional [`WindowIdentity::creation_time_100ns`] to guard against HWND/PID reuse).

use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::{ActionCommand, MouseButton, WindowIdentity, WindowInfo};

/// Default timeout while polling for an activated window to read back as foreground.
pub const REFOCUS_TIMEOUT: Duration = Duration::from_secs(1);

/// Default poll interval while waiting for foreground activation readback.
pub const REFOCUS_POLL: Duration = Duration::from_millis(50);

/// Refusal message when the bound planned window belongs to the terminal answering the prompt.
pub const PLANNED_IS_TERMINAL: &str = "the last click landed on the terminal the prompt was answered in, not on the app; \
     nothing was typed. Bring the app to the front first, then send the line";

/// Refusal message when the bound planned window closed before keyboard dispatch.
pub const PLANNED_CLOSED: &str = "the window this line was planned for closed; nothing was typed";

/// Refusal message when another window of the planned app replaced the bound window.
pub const PLANNED_REPLACED: &str = "another window of the app came to the front in place of the window this line was planned for; \
     nothing was typed";

/// Fallback refusal message when the bound target could not be locked in front.
pub const TARGET_NOT_IN_FRONT: &str =
    "the target window could not be brought to the front; nothing was typed";

/// Keys that move the caret/selection or move focus inside a window (`Tab`).
/// None of these open or activate another top-level window.
pub const IN_WINDOW_KEYS: &[&str] = &[
    "delete",
    "forwarddelete",
    "left",
    "right",
    "up",
    "down",
    "home",
    "end",
    "tab",
];

/// Single-letter shortcuts that stay inside the active window: select all, copy,
/// cut, paste, undo, and browser address bar. Valid only with the platform's primary
/// shortcut modifier (`cmd` on macOS, `control` elsewhere; on Windows `cmd` is Win).
pub const IN_WINDOW_SHORTCUTS: &[&str] = &["a", "c", "x", "v", "z", "l"];

/// Non-acting Freefall DSL verbs that cannot activate or raise another window.
pub const NON_ACTING_VERBS: &[&str] = &[
    "wait", "say", "note", "answer", "done", "inspect", "task", "point", "el_point",
];

/// Top-level window identity `(window_id, pid)` matching Freefall's `Window = (int, int)`.
///
/// On Windows, `window_id` stores the top-level `HWND` as `isize`. On macOS, it stores
/// the window number / accessibility window identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowRef {
    pub window_id: isize,
    pub pid: u32,
}

/// Alias matching Freefall's `Window` type name.
pub type Window = WindowRef;

impl WindowRef {
    #[must_use]
    pub const fn new(window_id: isize, pid: u32) -> Self {
        Self { window_id, pid }
    }

    /// Returns `true` if `other` belongs to the same OS process (`pid`).
    #[must_use]
    pub const fn same_process(self, other: Self) -> bool {
        self.pid == other.pid
    }
}

impl From<(isize, u32)> for WindowRef {
    fn from((window_id, pid): (isize, u32)) -> Self {
        Self { window_id, pid }
    }
}

impl From<WindowIdentity> for WindowRef {
    fn from(id: WindowIdentity) -> Self {
        Self {
            window_id: id.hwnd,
            pid: id.pid,
        }
    }
}

impl From<&WindowIdentity> for WindowRef {
    fn from(id: &WindowIdentity) -> Self {
        Self {
            window_id: id.hwnd,
            pid: id.pid,
        }
    }
}

impl From<&WindowInfo> for WindowRef {
    fn from(info: &WindowInfo) -> Self {
        Self {
            window_id: info.hwnd,
            pid: info.pid,
        }
    }
}

/// Target operating system governing which modifier acts as the in-window shortcut key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    #[default]
    Windows,
    MacOs,
    Linux,
}

impl Platform {
    /// Parses a Freefall platform string (`"macos"`, `"darwin"`, `"windows"`, `"win32"`, `"linux"`).
    /// Unknown values default to [`Platform::Windows`] (using `control` as the shortcut modifier).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("macos")
            || s.eq_ignore_ascii_case("darwin")
            || s.eq_ignore_ascii_case("osx")
            || s.eq_ignore_ascii_case("mac")
        {
            Self::MacOs
        } else if s.eq_ignore_ascii_case("linux")
            || s.eq_ignore_ascii_case("x11")
            || s.eq_ignore_ascii_case("wayland")
        {
            Self::Linux
        } else {
            Self::Windows
        }
    }

    /// Returns the canonical primary shortcut modifier for this platform.
    ///
    /// Mirrors Freefall's `mod = "cmd" if platform == "macos" else "control"`.
    #[must_use]
    pub const fn shortcut_modifier(self) -> &'static str {
        match self {
            Self::MacOs => "cmd",
            Self::Windows | Self::Linux => "control",
        }
    }
}

/// Short-lived OS or application surface in the foreground that closes when focus moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransientSurfaceKind {
    /// Start-menu search, Spotlight, or an in-app search overlay.
    Search,
    /// Context menu, dropdown menu, or Control Center menu.
    Menu,
    /// System flyout or transient popup (clock, network, Action Center, notifications).
    Popup,
}

impl TransientSurfaceKind {
    /// Parses `"search"`, `"menu"`, or `"popup"` (case-insensitive); returns `None` otherwise.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("search") {
            Some(Self::Search)
        } else if s.eq_ignore_ascii_case("menu") {
            Some(Self::Menu)
        } else if s.eq_ignore_ascii_case("popup") {
            Some(Self::Popup)
        } else {
            None
        }
    }

    /// Canonical Freefall string representation (`"search"`, `"menu"`, `"popup"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Menu => "menu",
            Self::Popup => "popup",
        }
    }

    /// Human-readable noun matching Freefall's `TARGET_CLOSED_NAMES`.
    #[must_use]
    pub const fn closed_noun(self) -> &'static str {
        match self {
            Self::Search => "Start-menu or app search",
            Self::Menu => "menu",
            Self::Popup => "popup",
        }
    }
}

/// Classifies known Windows transient shell executables (case-insensitive, basename or path).
///
/// Mirrors Freefall's `WINDOWS_TRANSIENT_EXES`.
#[must_use]
pub fn classify_transient_executable(exe_name: &str) -> Option<TransientSurfaceKind> {
    let base = exe_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_name)
        .trim();
    if base.eq_ignore_ascii_case("searchhost.exe")
        || base.eq_ignore_ascii_case("searchapp.exe")
        || base.eq_ignore_ascii_case("searchui.exe")
        || base.eq_ignore_ascii_case("startmenuexperiencehost.exe")
    {
        Some(TransientSurfaceKind::Search)
    } else if base.eq_ignore_ascii_case("shellexperiencehost.exe") {
        Some(TransientSurfaceKind::Popup)
    } else {
        None
    }
}

/// Classifies known macOS transient bundle identifiers (case-insensitive).
///
/// Mirrors Freefall's `MAC_TRANSIENT_BUNDLES`.
#[must_use]
pub fn classify_transient_bundle(bundle_id: &str) -> Option<TransientSurfaceKind> {
    let s = bundle_id.trim();
    if s.eq_ignore_ascii_case("com.apple.spotlight") {
        Some(TransientSurfaceKind::Search)
    } else if s.eq_ignore_ascii_case("com.apple.controlcenter") {
        Some(TransientSurfaceKind::Menu)
    } else if s.eq_ignore_ascii_case("com.apple.notificationcenterui") {
        Some(TransientSurfaceKind::Popup)
    } else {
        None
    }
}

/// What a confirmation prompt binds its keyboard line to: the proven planned window,
/// or a refusal marker (`replaced == true`) when another window of the planned app
/// came forward in its place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Binding {
    pub window: WindowRef,
    pub replaced: bool,
}

impl Binding {
    /// Creates an active binding to `window` (`replaced = false`).
    #[must_use]
    pub const fn new(window: WindowRef) -> Self {
        Self {
            window,
            replaced: false,
        }
    }

    /// Creates a refusal binding recording that `window` was replaced by another
    /// window of the same process (`replaced = true`).
    #[must_use]
    pub const fn replaced(window: WindowRef) -> Self {
        Self {
            window,
            replaced: true,
        }
    }
}

/// Result of inspecting the foreground window right before sending a keyboard line
/// (`PlannedWindow::look`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LookOutcome {
    /// No planned window was bound; no state change occurred.
    Unbound,
    /// Foreground window matched the bound window; binding is now proven (`seen = true`).
    Confirmed(WindowRef),
    /// Focus drifted to a different window (or became unreadable); binding was dropped.
    Drifted {
        expected: WindowRef,
        actual: Option<WindowRef>,
    },
}

/// Tracks the top-level window that keyboard lines after an approved left click are
/// planned for, dropping the binding on any focus drift or window-changing action.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlannedWindow {
    window: Option<WindowRef>,
    seen: bool,
}

impl PlannedWindow {
    /// Creates an unbound `PlannedWindow` (`window = None`, `seen = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            window: None,
            seen: false,
        }
    }

    /// Returns the currently tracked candidate or proven window, if any.
    #[must_use]
    pub const fn window(&self) -> Option<WindowRef> {
        self.window
    }

    /// Returns whether at least one keyboard line has been observed with the bound
    /// window actually in front (`look` matched).
    #[must_use]
    pub const fn seen(&self) -> bool {
        self.seen
    }

    /// Returns `true` when a window is bound AND has been proven in front (`seen == true`).
    #[must_use]
    pub const fn is_proven(&self) -> bool {
        self.window.is_some() && self.seen
    }

    /// Drops the current window binding and clears proof (`window = None, seen = false`).
    ///
    /// Mirrors Freefall's `PlannedWindow.drop()`.
    pub fn clear(&mut self) {
        self.window = None;
        self.seen = false;
    }

    /// Alias for [`Self::clear`] matching Freefall's `drop` terminology without colliding
    /// with [`Drop::drop`].
    pub fn drop_binding(&mut self) {
        self.clear();
    }

    /// Records that an approved left click landed on `window` (`None` if unreadable or
    /// not a top-level app window, e.g. taskbar, desktop, or popup).
    ///
    /// Always resets `seen = false` until a subsequent keyboard line is observed in front
    /// of that window via [`Self::look`].
    pub fn clicked(&mut self, window: Option<WindowRef>) {
        self.window = window;
        self.seen = false;
    }

    /// Observes `front` right before a keyboard line is dispatched.
    ///
    /// - If unbound, does nothing and returns [`LookOutcome::Unbound`].
    /// - If `front == self.window`, marks `seen = true` and returns [`LookOutcome::Confirmed`].
    /// - Otherwise (focus drifted or `front` unreadable), drops the binding and returns
    ///   [`LookOutcome::Drifted`].
    pub fn look(&mut self, front: Option<WindowRef>) -> LookOutcome {
        let Some(expected) = self.window else {
            return LookOutcome::Unbound;
        };
        if front == Some(expected) {
            self.seen = true;
            LookOutcome::Confirmed(expected)
        } else {
            self.clear();
            LookOutcome::Drifted {
                expected,
                actual: front,
            }
        }
    }

    /// Updates state after a non-left-click [`ActionCommand`] ran.
    ///
    /// Drops the binding whenever `!keeps_window_action(cmd, platform)`.
    pub fn ran(&mut self, cmd: &ActionCommand, platform: Platform) {
        if self.window.is_some() && !keeps_window_action(cmd, platform) {
            self.clear();
        }
    }

    /// Updates state after a raw Freefall DSL command verb ran (e.g. `"press"`, `"type"`,
    /// `"hold"`, `"drag"`, `"wait"`).
    pub fn ran_verb(
        &mut self,
        verb: &str,
        text: Option<&str>,
        keys: Option<&[&str]>,
        platform: Platform,
    ) {
        if self.window.is_some() && !keeps_window_verb(verb, text, keys, platform) {
            self.clear();
        }
    }

    /// Applies Freefall's full post-execution tracking rule (`_track_planned`):
    ///
    /// - If a mutating command failed (`!succeeded`), drops the binding (a failed
    ///   non-mutating command leaves the binding intact).
    /// - Else if the command was an approved coordinate left click (`Click` with
    ///   `MouseButton::Left` or `DoubleClick`), binds `clicked_window` with `seen = false`.
    /// - Otherwise runs [`Self::ran`].
    pub fn record_execution(
        &mut self,
        cmd: &ActionCommand,
        succeeded: bool,
        clicked_window: Option<WindowRef>,
        platform: Platform,
    ) {
        if !succeeded {
            if is_mutating_action(cmd) {
                self.clear();
            }
        } else if is_left_click_action(cmd) {
            self.clicked(clicked_window);
        } else {
            self.ran(cmd, platform);
        }
    }

    /// Evaluates window binding when a confirmation prompt opens with `front` in front
    /// and optional short-lived surface `kind` (`search`, `menu`, `popup`).
    ///
    /// Returns:
    /// - `None` if there is no proven binding (`window == None` or `!seen`), `front` is
    ///   unreadable (`None`), or the planned app itself is showing a transient surface
    ///   (`front.pid == win.pid && kind.is_some()`). In these cases, the prompt's own
    ///   foreground record stands.
    /// - `Some(Binding::replaced(win))` if another normal window of the planned app came
    ///   forward (`front.pid == win.pid && kind.is_none() && front != win`).
    /// - `Some(Binding::new(win))` if the planned window itself is in front, or any other
    ///   process (terminal, Start-menu search, other app popup/window) is in front.
    #[must_use]
    pub fn at_prompt(
        &self,
        front: Option<WindowRef>,
        kind: Option<TransientSurfaceKind>,
    ) -> Option<Binding> {
        let win = self.window?;
        if !self.seen {
            return None;
        }
        let front = front?;
        if front.pid == win.pid {
            if kind.is_some() {
                // Planned app's own menu/popup/search: the line may be for that surface.
                return None;
            }
            if front != win {
                return Some(Binding::replaced(win));
            }
        }
        Some(Binding::new(win))
    }
}

fn canonical_key_alias(trimmed: &str) -> Option<&'static str> {
    match trimmed {
        "\u{2318}" => return Some("cmd"),
        "\u{2325}" => return Some("option"),
        "\u{2303}" => return Some("control"),
        "\u{21e7}" => return Some("shift"),
        "\u{21a9}" => return Some("return"),
        _ => {}
    }
    if !trimmed.is_ascii() {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let canonical = match bytes.len() {
        1 => {
            if bytes[0].eq_ignore_ascii_case(&b'a') {
                "a"
            } else if bytes[0].eq_ignore_ascii_case(&b'c') {
                "c"
            } else if bytes[0].eq_ignore_ascii_case(&b'x') {
                "x"
            } else if bytes[0].eq_ignore_ascii_case(&b'v') {
                "v"
            } else if bytes[0].eq_ignore_ascii_case(&b'z') {
                "z"
            } else if bytes[0].eq_ignore_ascii_case(&b'l') {
                "l"
            } else {
                return None;
            }
        }
        2 if trimmed.eq_ignore_ascii_case("up") => "up",
        3 => {
            if trimmed.eq_ignore_ascii_case("cmd") || trimmed.eq_ignore_ascii_case("win") {
                "cmd"
            } else if trimmed.eq_ignore_ascii_case("alt") || trimmed.eq_ignore_ascii_case("opt") {
                "option"
            } else if trimmed.eq_ignore_ascii_case("ctl") {
                "control"
            } else if trimmed.eq_ignore_ascii_case("ret") {
                "return"
            } else if trimmed.eq_ignore_ascii_case("esc") {
                "escape"
            } else if trimmed.eq_ignore_ascii_case("del") {
                "forwarddelete"
            } else if trimmed.eq_ignore_ascii_case("end") {
                "end"
            } else if trimmed.eq_ignore_ascii_case("tab") {
                "tab"
            } else {
                return None;
            }
        }
        4 => {
            if trimmed.eq_ignore_ascii_case("meta") {
                "cmd"
            } else if trimmed.eq_ignore_ascii_case("ctrl") {
                "control"
            } else if trimmed.eq_ignore_ascii_case("bksp") {
                "delete"
            } else if trimmed.eq_ignore_ascii_case("pgup") {
                "pageup"
            } else if trimmed.eq_ignore_ascii_case("pgdn") {
                "pagedown"
            } else if trimmed.eq_ignore_ascii_case("plus") {
                "+"
            } else if trimmed.eq_ignore_ascii_case("left") {
                "left"
            } else if trimmed.eq_ignore_ascii_case("down") {
                "down"
            } else if trimmed.eq_ignore_ascii_case("home") {
                "home"
            } else {
                return None;
            }
        }
        5 => {
            if trimmed.eq_ignore_ascii_case("super") {
                "cmd"
            } else if trimmed.eq_ignore_ascii_case("shift") {
                "shift"
            } else if trimmed.eq_ignore_ascii_case("enter") {
                "return"
            } else if trimmed.eq_ignore_ascii_case("minus") {
                "-"
            } else if trimmed.eq_ignore_ascii_case("equal") {
                "="
            } else if trimmed.eq_ignore_ascii_case("comma") {
                ","
            } else if trimmed.eq_ignore_ascii_case("slash") {
                "/"
            } else if trimmed.eq_ignore_ascii_case("quote") {
                "'"
            } else if trimmed.eq_ignore_ascii_case("grave") {
                "`"
            } else if trimmed.eq_ignore_ascii_case("right") {
                "right"
            } else {
                return None;
            }
        }
        6 => {
            if trimmed.eq_ignore_ascii_case("equals") {
                "="
            } else if trimmed.eq_ignore_ascii_case("period") {
                "."
            } else if trimmed.eq_ignore_ascii_case("delete") {
                "delete"
            } else {
                return None;
            }
        }
        7 => {
            if trimmed.eq_ignore_ascii_case("command") {
                "cmd"
            } else if trimmed.eq_ignore_ascii_case("control") {
                "control"
            } else if trimmed.eq_ignore_ascii_case("page_up") {
                "pageup"
            } else if trimmed.eq_ignore_ascii_case("arrowup") {
                "up"
            } else {
                return None;
            }
        }
        8 => {
            if trimmed.eq_ignore_ascii_case("rightwin") {
                "rightcmd"
            } else if trimmed.eq_ignore_ascii_case("rightalt") {
                "rightoption"
            } else if trimmed.eq_ignore_ascii_case("spacebar") {
                "space"
            } else if trimmed.eq_ignore_ascii_case("backtick") {
                "`"
            } else {
                return None;
            }
        }
        9 => {
            if trimmed.eq_ignore_ascii_case("rightctrl") {
                "rightcontrol"
            } else if trimmed.eq_ignore_ascii_case("backspace") {
                "delete"
            } else if trimmed.eq_ignore_ascii_case("page_down") {
                "pagedown"
            } else if trimmed.eq_ignore_ascii_case("arrowleft") {
                "left"
            } else if trimmed.eq_ignore_ascii_case("arrowdown") {
                "down"
            } else if trimmed.eq_ignore_ascii_case("backslash") {
                "\\"
            } else if trimmed.eq_ignore_ascii_case("semicolon") {
                ";"
            } else {
                return None;
            }
        }
        10 if trimmed.eq_ignore_ascii_case("arrowright") => "right",
        13 if trimmed.eq_ignore_ascii_case("forwarddelete") => "forwarddelete",
        _ => return None,
    };
    Some(canonical)
}

/// Normalizes a single key token into Freefall's canonical lowercase key name.
///
/// Mirrors the alias table in Freefall's `act/keys.py`. Returns `None` for empty tokens.
#[must_use]
pub fn normalize_key_token(token: &str) -> Option<String> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(canonical) = canonical_key_alias(trimmed) {
        return Some(canonical.to_owned());
    }
    Some(trimmed.to_lowercase())
}

/// Parses a `+`-delimited key combo (e.g. `"Ctrl+Shift+L"`, `"cmd++"`) into canonical
/// lowercase key names. Returns `None` if empty or malformed (e.g. `"+"`, `"ctrl+"`, `"+a"`).
#[must_use]
pub fn parse_key_combo(combo: &str) -> Option<Vec<String>> {
    let trimmed = combo.trim();
    if trimmed.is_empty() || trimmed == "+" {
        return None;
    }
    let compact_owned;
    let compact = if trimmed.chars().any(char::is_whitespace) {
        compact_owned = trimmed
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>();
        compact_owned.as_str()
    } else {
        trimmed
    };
    if compact.is_empty() || compact == "+" {
        return None;
    }

    let mut parts: Vec<&str> = compact.split('+').collect();
    // "cmd++" means cmd and literal "+"; treat trailing double-plus as a "+" key.
    if compact.ends_with("++") && parts.len() >= 2 && parts.last() == Some(&"") {
        let new_len = parts.len() - 2;
        parts.truncate(new_len);
        parts.push("+");
    }

    let mut keys = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        keys.push(normalize_key_token(part)?);
    }
    if keys.is_empty() { None } else { Some(keys) }
}

/// Returns `true` if pressing the given canonical (or alias) keys is proven to stay
/// inside the focused window on `platform`.
///
/// Mirrors the `v == "press"` branch of Freefall's `keeps_window`:
/// - Any non-empty subset of [`IN_WINDOW_KEYS`], optionally combined with `"shift"`.
/// - Exactly 2 distinct keys consisting of `platform.shortcut_modifier()` plus one key
///   in [`IN_WINDOW_SHORTCUTS`].
/// - Empty or invalid keys fail closed (`false`).
#[must_use]
pub fn press_keys_keep_window<S: AsRef<str>>(keys: &[S], platform: Platform) -> bool {
    if keys.is_empty() {
        return false;
    }

    let modifier = platform.shortcut_modifier();
    let mut has_non_shift = false;
    let mut all_non_shift_in_window = true;
    let mut has_modifier = false;
    let mut shortcut_key: Option<&'static str> = None;
    let mut invalid_for_shortcut = false;

    for raw in keys {
        let trimmed = raw.as_ref().trim();
        if trimmed.is_empty() {
            return false;
        }
        let Some(k) = canonical_key_alias(trimmed) else {
            return false;
        };
        if k != "shift" {
            has_non_shift = true;
            if !IN_WINDOW_KEYS.contains(&k) {
                all_non_shift_in_window = false;
            }
        }
        if k == modifier {
            has_modifier = true;
        } else if IN_WINDOW_SHORTCUTS.contains(&k) {
            match shortcut_key {
                None => shortcut_key = Some(k),
                Some(prev) if prev == k => {}
                Some(_) => invalid_for_shortcut = true,
            }
        } else {
            invalid_for_shortcut = true;
        }
    }

    if has_non_shift && all_non_shift_in_window {
        return true;
    }
    !invalid_for_shortcut && has_modifier && shortcut_key.is_some()
}

/// Parses `combo` and checks whether pressing it stays inside the focused window.
/// Unparseable or empty combos fail closed (`false`).
#[must_use]
pub fn press_combo_keeps_window(combo: &str, platform: Platform) -> bool {
    let Some(keys) = parse_key_combo(combo) else {
        return false;
    };
    press_keys_keep_window(&keys, platform)
}

/// Returns `true` if typing `text` stays inside the focused window (contains neither
/// `\n` nor `\r`).
#[must_use]
pub fn type_text_keeps_window(text: &str) -> bool {
    !text.contains('\n') && !text.contains('\r')
}

/// Exact verb-level port of Freefall's `keeps_window(cmd, platform)`.
///
/// Returns `true` only when the command cannot activate or bring forward another window.
#[must_use]
pub fn keeps_window_verb(
    verb: &str,
    text: Option<&str>,
    keys: Option<&[&str]>,
    platform: Platform,
) -> bool {
    let v = verb.trim();
    if v.eq_ignore_ascii_case("type") {
        type_text_keeps_window(text.unwrap_or(""))
    } else if v.eq_ignore_ascii_case("press") {
        keys.is_some_and(|ks| press_keys_keep_window(ks, platform))
    } else if v.eq_ignore_ascii_case("move") || v.eq_ignore_ascii_case("scroll") {
        true
    } else {
        NON_ACTING_VERBS.iter().any(|nv| v.eq_ignore_ascii_case(nv))
    }
}

/// Returns `true` if executing `cmd` leaves the foreground window unchanged.
///
/// Conservative (fail-closed) mapping of SkyStrike's [`ActionCommand`] onto Freefall's
/// `keeps_window` contract.
#[must_use]
pub fn keeps_window_action(cmd: &ActionCommand, platform: Platform) -> bool {
    match cmd {
        ActionCommand::Type { text } => type_text_keeps_window(text),
        ActionCommand::Press { combo } => press_combo_keeps_window(combo, platform),
        // Pointer movement / scrolling without clicking does not activate a window.
        ActionCommand::Move { .. }
        | ActionCommand::Scroll { .. }
        | ActionCommand::AutoScroll { .. } => true,
        // Read-only / observation / status commands cannot activate a window.
        ActionCommand::Wait { .. }
        | ActionCommand::Say { .. }
        | ActionCommand::DrawArrow { .. }
        | ActionCommand::DrawCircle { .. }
        | ActionCommand::DrawBox { .. }
        | ActionCommand::PointAt { .. }
        | ActionCommand::Done { .. }
        | ActionCommand::Zoom { .. }
        | ActionCommand::Look { .. }
        | ActionCommand::SetPlan { .. }
        | ActionCommand::CompletePlanStep { .. }
        | ActionCommand::SwitchMonitor { .. }
        | ActionCommand::ClipboardRead
        | ActionCommand::ExpectWindow { .. }
        | ActionCommand::ExpectText { .. }
        | ActionCommand::ExpectGone { .. }
        | ActionCommand::ExpectChange { .. } => true,
        // Any click, drag, element action, window/app action, shell command, prompt,
        // media key, or clipboard mutation may shift focus or alter external state.
        ActionCommand::Click { .. }
        | ActionCommand::DoubleClick { .. }
        | ActionCommand::RightClick { .. }
        | ActionCommand::Drag { .. }
        | ActionCommand::Stroke { .. }
        | ActionCommand::ClickElement { .. }
        | ActionCommand::TypeElement { .. }
        | ActionCommand::InvokeElement { .. }
        | ActionCommand::FocusWindow { .. }
        | ActionCommand::CloseWindow { .. }
        | ActionCommand::OpenUrl { .. }
        | ActionCommand::LaunchApp { .. }
        | ActionCommand::ClipboardWrite { .. }
        | ActionCommand::SetVolume { .. }
        | ActionCommand::ToggleMute
        | ActionCommand::MediaKey { .. }
        | ActionCommand::WindowSnap { .. }
        | ActionCommand::RunPowershellSafe { .. }
        | ActionCommand::AskUser { .. } => false,
    }
}

/// Returns `true` when `cmd` is a coordinate left click (`Click { button: Left }` or
/// `DoubleClick`), matching Freefall's `left_click` check in `brain/loop.py`.
#[must_use]
pub const fn is_left_click_action(cmd: &ActionCommand) -> bool {
    matches!(
        cmd,
        ActionCommand::Click {
            button: MouseButton::Left,
            ..
        } | ActionCommand::DoubleClick { .. }
    )
}

/// Returns `true` when `cmd` injects keyboard input into the focused target.
#[must_use]
pub const fn sends_keys_action(cmd: &ActionCommand) -> bool {
    matches!(
        cmd,
        ActionCommand::Type { .. }
            | ActionCommand::Press { .. }
            | ActionCommand::TypeElement { .. }
    )
}

/// Returns `true` when `cmd` mutates desktop/OS state (matching Freefall's `MUTATING`).
///
/// Used by [`PlannedWindow::record_execution`]: a failed mutating command drops the
/// planned window binding, whereas a failed read-only command does not.
#[must_use]
pub const fn is_mutating_action(cmd: &ActionCommand) -> bool {
    match cmd {
        ActionCommand::Click { .. }
        | ActionCommand::DoubleClick { .. }
        | ActionCommand::RightClick { .. }
        | ActionCommand::Drag { .. }
        | ActionCommand::Stroke { .. }
        | ActionCommand::ClickElement { .. }
        | ActionCommand::TypeElement { .. }
        | ActionCommand::Scroll { .. }
        | ActionCommand::AutoScroll { .. }
        | ActionCommand::Type { .. }
        | ActionCommand::Press { .. }
        | ActionCommand::InvokeElement { .. }
        | ActionCommand::FocusWindow { .. }
        | ActionCommand::CloseWindow { .. }
        | ActionCommand::OpenUrl { .. }
        | ActionCommand::LaunchApp { .. }
        | ActionCommand::ClipboardWrite { .. }
        | ActionCommand::SetVolume { .. }
        | ActionCommand::ToggleMute
        | ActionCommand::MediaKey { .. }
        | ActionCommand::WindowSnap { .. }
        | ActionCommand::RunPowershellSafe { .. } => true,
        ActionCommand::Move { .. }
        | ActionCommand::ClipboardRead
        | ActionCommand::Wait { .. }
        | ActionCommand::Zoom { .. }
        | ActionCommand::Look { .. }
        | ActionCommand::SetPlan { .. }
        | ActionCommand::CompletePlanStep { .. }
        | ActionCommand::SwitchMonitor { .. }
        | ActionCommand::Say { .. }
        | ActionCommand::DrawArrow { .. }
        | ActionCommand::DrawCircle { .. }
        | ActionCommand::DrawBox { .. }
        | ActionCommand::PointAt { .. }
        | ActionCommand::ExpectWindow { .. }
        | ActionCommand::ExpectText { .. }
        | ActionCommand::ExpectGone { .. }
        | ActionCommand::ExpectChange { .. }
        | ActionCommand::AskUser { .. }
        | ActionCommand::Done { .. } => false,
    }
}

/// Why a bound keyboard line was refused during foreground lock verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Error)]
pub enum BoundRefocusRefusal {
    #[error("{}", TARGET_NOT_IN_FRONT)]
    AnsweredInUnknown,
    #[error("{}", PLANNED_IS_TERMINAL)]
    TargetIsTerminal,
    #[error("{}", PLANNED_REPLACED)]
    PlannedWindowReplaced,
    #[error("{}", PLANNED_CLOSED)]
    PlannedWindowClosed,
    #[error("{}", TARGET_NOT_IN_FRONT)]
    OtherAppInFront { actual: Option<WindowRef> },
    #[error("{}", TARGET_NOT_IN_FRONT)]
    ActivationFailed,
    #[error("{}", TARGET_NOT_IN_FRONT)]
    MovedBeforeSend {
        expected: WindowRef,
        actual: Option<WindowRef>,
    },
    #[error("{}", TARGET_NOT_IN_FRONT)]
    ProcessIdentityChanged {
        expected_creation_time_100ns: u64,
        actual_creation_time_100ns: u64,
    },
}

impl BoundRefocusRefusal {
    /// Returns Freefall's structured log result code for this refusal.
    #[must_use]
    pub const fn result_code(self) -> &'static str {
        match self {
            Self::AnsweredInUnknown => "answered_in_unknown",
            Self::TargetIsTerminal => "target_is_terminal",
            Self::PlannedWindowReplaced => "planned_window_replaced",
            Self::PlannedWindowClosed => "planned_window_closed",
            Self::OtherAppInFront { .. } => "other_app_in_front",
            Self::ActivationFailed => "not_in_front",
            Self::MovedBeforeSend { .. } => "moved_before_send",
            Self::ProcessIdentityChanged { .. } => "process_identity_changed",
        }
    }
}

/// Snapshot of desktop state evaluated by [`verify_bound_refocus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundRefocusContext {
    /// Binding captured when the confirmation prompt opened (`PlannedWindow::at_prompt`).
    pub binding: Binding,
    /// PID of the terminal application where the user answered the prompt.
    pub answered_in_pid: Option<u32>,
    /// PID that was recorded as frontmost when the prompt opened (`_refocus_target`).
    pub prompt_front_pid: Option<u32>,
    /// Whether `binding.window` still exists and belongs to `binding.window.pid`.
    pub window_alive: bool,
    /// Current foreground top-level window right before refocusing.
    pub current_front: Option<WindowRef>,
}

/// Outcome of [`verify_bound_refocus`] when the bound window is eligible to receive input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ForegroundLockPlan {
    /// Bound window is already in front; lock can be acquired without OS activation.
    AlreadyInFront(WindowRef),
    /// Bound window must be activated and read back as foreground before key dispatch.
    NeedsActivation(WindowRef),
}

/// Pure decision engine mirroring Freefall's `_refocus_bound` guard sequence.
///
/// Guarantees a bound keyboard line goes **only** to `binding.window` or is refused;
/// it never falls back to whatever unrelated window happens to be in front.
pub fn verify_bound_refocus(
    ctx: &BoundRefocusContext,
) -> Result<ForegroundLockPlan, BoundRefocusRefusal> {
    let answered_in = ctx
        .answered_in_pid
        .ok_or(BoundRefocusRefusal::AnsweredInUnknown)?;

    let target = ctx.binding.window;
    if target.pid == answered_in {
        return Err(BoundRefocusRefusal::TargetIsTerminal);
    }
    if ctx.binding.replaced {
        return Err(BoundRefocusRefusal::PlannedWindowReplaced);
    }
    if !ctx.window_alive {
        return Err(BoundRefocusRefusal::PlannedWindowClosed);
    }

    let front = ctx
        .current_front
        .ok_or(BoundRefocusRefusal::OtherAppInFront { actual: None })?;

    if front == target {
        return Ok(ForegroundLockPlan::AlreadyInFront(target));
    }

    if front.pid == target.pid {
        return Err(BoundRefocusRefusal::PlannedWindowReplaced);
    }

    let allowed_pid = front.pid == answered_in || ctx.prompt_front_pid == Some(front.pid);
    if !allowed_pid {
        return Err(BoundRefocusRefusal::OtherAppInFront {
            actual: Some(front),
        });
    }

    Ok(ForegroundLockPlan::NeedsActivation(target))
}

/// How [`bring_window_to_front_with_sleep`] confirmed the target window reached foreground.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationMethod {
    /// Target window was already the foreground window.
    Already,
    /// Target window became foreground after window-level activation.
    Activate,
    /// Target window became foreground after app-level open/raise fallback.
    Open,
}

impl ActivationMethod {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Already => "already",
            Self::Activate => "activate",
            Self::Open => "open",
        }
    }
}

/// Minimal OS window-focus reader/activator interface for [`bring_window_to_front`].
///
/// Mirrors the window reader methods required by Freefall's `act/focus.py` (`front_window`,
/// `window_alive`, `activate_window`, `open_app`).
pub trait WindowFocusBackend {
    /// Returns the current foreground top-level window, or `None` if unreadable.
    fn front_window(&mut self) -> Option<WindowRef>;

    /// Returns `true` if `window` still exists and is still owned by `window.pid`.
    fn window_alive(&mut self, window: WindowRef) -> bool;

    /// Requests that the OS bring `window` to the foreground.
    fn activate_window(&mut self, window: WindowRef) -> bool;

    /// Fallback: asks the OS to open/raise the application owning `pid`.
    fn open_app(&mut self, pid: u32) -> bool;
}

/// Brings `target` to the front and verifies via readback that `front_window() == Some(target)`.
///
/// Mirrors Freefall's `bring_window_to_front`:
/// 1. If already in front -> `Some(ActivationMethod::Already)`.
/// 2. If `!window_alive(target)` -> `None`.
/// 3. Try `activate_window(target)` + poll readback -> `Some(ActivationMethod::Activate)`.
/// 4. Fallback `open_app(target.pid)` + poll readback -> `Some(ActivationMethod::Open)`.
/// 5. Otherwise -> `None`.
pub fn bring_window_to_front_with_sleep<B, F>(
    backend: &mut B,
    target: WindowRef,
    timeout: Duration,
    poll: Duration,
    mut sleep: F,
) -> Option<ActivationMethod>
where
    B: WindowFocusBackend + ?Sized,
    F: FnMut(Duration),
{
    if backend.front_window() == Some(target) {
        return Some(ActivationMethod::Already);
    }
    if !backend.window_alive(target) {
        return None;
    }

    let attempts = if poll.is_zero() {
        1
    } else {
        let ratio = (timeout.as_secs_f64() / poll.as_secs_f64()).round();
        if ratio.is_finite() && ratio >= 1.0 {
            ratio as usize
        } else {
            1
        }
    };

    let mut read_back = |b: &mut B| -> bool {
        for _ in 0..attempts {
            sleep(poll);
            if b.front_window() == Some(target) {
                return true;
            }
        }
        false
    };

    if backend.activate_window(target) && read_back(backend) {
        return Some(ActivationMethod::Activate);
    }
    if backend.open_app(target.pid) && read_back(backend) {
        return Some(ActivationMethod::Open);
    }
    None
}

/// Convenience wrapper around [`bring_window_to_front_with_sleep`] using
/// [`REFOCUS_TIMEOUT`], [`REFOCUS_POLL`], and [`std::thread::sleep`].
pub fn bring_window_to_front<B: WindowFocusBackend + ?Sized>(
    backend: &mut B,
    target: WindowRef,
) -> Option<ActivationMethod> {
    bring_window_to_front_with_sleep(
        backend,
        target,
        REFOCUS_TIMEOUT,
        REFOCUS_POLL,
        std::thread::sleep,
    )
}

/// Verified foreground lock held between refocus/activation and keyboard input dispatch.
///
/// Mirrors Freefall's `_send_to_win` / `_still_in_front` check, optionally strengthened
/// with [`WindowIdentity::creation_time_100ns`] to prevent OS HWND/PID reuse races.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ForegroundLock {
    pub window: WindowRef,
    pub creation_time_100ns: Option<u64>,
}

impl ForegroundLock {
    /// Creates a foreground lock for `window` without process creation timestamp binding.
    #[must_use]
    pub const fn new(window: WindowRef) -> Self {
        Self {
            window,
            creation_time_100ns: None,
        }
    }

    /// Creates a foreground lock bound to a full [`WindowIdentity`] (`hwnd`, `pid`,
    /// `creation_time_100ns`).
    #[must_use]
    pub const fn from_identity(identity: WindowIdentity) -> Self {
        Self {
            window: WindowRef::new(identity.hwnd, identity.pid),
            creation_time_100ns: Some(identity.creation_time_100ns),
        }
    }

    /// Re-verifies right before keyboard injection that `current_front` is still the
    /// exact locked window (`_still_in_front`).
    pub fn verify_still_in_front(
        &self,
        current_front: Option<WindowRef>,
    ) -> Result<(), BoundRefocusRefusal> {
        if current_front == Some(self.window) {
            Ok(())
        } else {
            Err(BoundRefocusRefusal::MovedBeforeSend {
                expected: self.window,
                actual: current_front,
            })
        }
    }

    /// Re-verifies both `(hwnd, pid)` and, when captured, `creation_time_100ns` against
    /// `current_front` to defeat HWND+PID reuse after a process exits.
    pub fn verify_identity_still_in_front(
        &self,
        current_front: Option<WindowIdentity>,
    ) -> Result<(), BoundRefocusRefusal> {
        let Some(id) = current_front else {
            return Err(BoundRefocusRefusal::MovedBeforeSend {
                expected: self.window,
                actual: None,
            });
        };
        let actual_ref = WindowRef::from(id);
        if actual_ref != self.window {
            return Err(BoundRefocusRefusal::MovedBeforeSend {
                expected: self.window,
                actual: Some(actual_ref),
            });
        }
        if let Some(expected_ct) = self.creation_time_100ns
            && id.creation_time_100ns != expected_ct
        {
            return Err(BoundRefocusRefusal::ProcessIdentityChanged {
                expected_creation_time_100ns: expected_ct,
                actual_creation_time_100ns: id.creation_time_100ns,
            });
        }
        Ok(())
    }
}

/// Sanitizes and truncates an untrusted app or window label for terminal display
/// (strips control characters, collapses whitespace, caps to `max_chars` characters).
#[must_use]
pub fn sanitize_prompt_label(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len().min(max_chars.saturating_mul(4)));
    let mut char_count = 0usize;
    let mut in_word = false;
    let mut need_space = false;
    for c in raw.chars() {
        if c.is_control() || c.is_whitespace() {
            if in_word {
                need_space = true;
                in_word = false;
            }
            continue;
        }
        if need_space {
            if char_count == max_chars {
                if max_chars >= 2 {
                    out.pop();
                    out.push('\u{2026}');
                }
                return out;
            }
            out.push(' ');
            char_count += 1;
            need_space = false;
        }
        if char_count == max_chars {
            if max_chars >= 2 {
                out.pop();
                out.push('\u{2026}');
            }
            return out;
        }
        out.push(c);
        char_count += 1;
        in_word = true;
    }
    out
}

/// Formats `"{app}, {window_title}"` (or `"{app}, untitled window"`) for terminal
/// confirmation prompts of a bound line, matching Freefall's `_window_label`.
///
/// Returns `None` if neither `app_name` nor `bundle_id` yields a non-empty label, or if
/// `window_title` is `None` (indicating the window is gone or unreadable).
#[must_use]
pub fn format_window_label(
    app_name: Option<&str>,
    bundle_id: Option<&str>,
    window_title: Option<&str>,
    max_part_chars: usize,
) -> Option<String> {
    let title = window_title?;
    let raw_app = app_name
        .filter(|s| !s.trim().is_empty())
        .or_else(|| bundle_id.filter(|s| !s.trim().is_empty()))?;
    let app = sanitize_prompt_label(raw_app, max_part_chars);
    if app.is_empty() {
        return None;
    }
    let clean_title = sanitize_prompt_label(title, max_part_chars);
    if clean_title.is_empty() {
        Some(format!("{app}, untitled window"))
    } else {
        Some(format!("{app}, {clean_title}"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    const TERMINAL_PID: u32 = 100;
    const BROWSER_PID: u32 = 200;
    const SEARCH_PID: u32 = 300;
    const OTHER_PID: u32 = 400;

    const T_WIN: WindowRef = WindowRef::new(10, TERMINAL_PID);
    const B_WIN: WindowRef = WindowRef::new(20, BROWSER_PID);
    const B2_WIN: WindowRef = WindowRef::new(21, BROWSER_PID);
    const S_WIN: WindowRef = WindowRef::new(30, SEARCH_PID);
    const O_WIN: WindowRef = WindowRef::new(40, OTHER_PID);

    #[test]
    fn keeps_window_matches_freefall_parametrized_suite() {
        // Mirrors test_keeps_window in tests/test_cli_refocus_planned.py
        assert!(keeps_window_action(
            &ActionCommand::Type {
                text: "freefall".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Type {
                text: "a\nb".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Type {
                text: "a\rb".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "control+l".into(),
            },
            Platform::Windows
        ));
        // On Windows "cmd" is the Win key -> must NOT keep window.
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "cmd+l".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "cmd+l".into(),
            },
            Platform::MacOs
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "control+a".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "control+s".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "control+shift+l".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "shift+left".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "backspace".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Press {
                combo: "tab".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "return".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "escape".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "option+tab".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "cmd".into(),
            },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Press {
                combo: "space".into(),
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Wait { ms: 500 },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Scroll {
                x: Some(10),
                y: Some(10),
                dx: 0,
                dy: 3,
            },
            Platform::Windows
        ));
        assert!(keeps_window_action(
            &ActionCommand::Move { x: 10, y: 20 },
            Platform::Windows
        ));
        assert!(!keeps_window_action(
            &ActionCommand::Drag {
                x1: 1,
                y1: 1,
                x2: 5,
                y2: 5,
            },
            Platform::Windows
        ));
        assert!(!keeps_window_verb(
            "hold",
            None,
            Some(&["shift"]),
            Platform::Windows
        ));
    }

    #[test]
    fn keeps_window_press_edge_cases() {
        // Shift alone is not in-window (rest is empty).
        assert!(!press_combo_keeps_window("shift", Platform::Windows));
        // Duplicate modifier collapses to set len 1 != 2.
        assert!(!press_combo_keeps_window("ctrl+control", Platform::Windows));
        // Modifier + caret key (e.g. ctrl+left) is NOT in-window per Freefall's set rule.
        assert!(!press_combo_keeps_window("control+left", Platform::Windows));
        // Aliases normalize properly.
        assert!(press_combo_keeps_window("CTRL + A", Platform::Windows));
        assert!(press_combo_keeps_window(
            "Shift+ArrowRight",
            Platform::Windows
        ));
        assert!(press_combo_keeps_window("Del", Platform::Windows));
        assert!(press_combo_keeps_window("Bksp", Platform::Windows));
        assert!(press_combo_keeps_window("Shift+Tab", Platform::Windows));
        assert!(!press_combo_keeps_window("Win+L", Platform::Windows));
        assert!(press_combo_keeps_window("Command+V", Platform::MacOs));
        assert!(!press_combo_keeps_window("Alt+Tab", Platform::Windows));
        assert!(!press_combo_keeps_window("Enter", Platform::Windows));
        assert!(!press_combo_keeps_window("Esc", Platform::Windows));
        // Malformed combos fail closed.
        assert!(!press_combo_keeps_window("", Platform::Windows));
        assert!(!press_combo_keeps_window("+", Platform::Windows));
        assert!(!press_combo_keeps_window("ctrl+", Platform::Windows));
        assert!(!press_combo_keeps_window("+a", Platform::Windows));
        assert!(!press_combo_keeps_window("cmd++", Platform::MacOs));
        // All 6 in-window shortcuts on both Windows and macOS.
        for key in IN_WINDOW_SHORTCUTS {
            assert!(press_combo_keeps_window(
                &format!("ctrl+{key}"),
                Platform::Windows
            ));
            assert!(!press_combo_keeps_window(
                &format!("ctrl+{key}"),
                Platform::MacOs
            ));
            assert!(press_combo_keeps_window(
                &format!("cmd+{key}"),
                Platform::MacOs
            ));
            assert!(!press_combo_keeps_window(
                &format!("cmd+{key}"),
                Platform::Windows
            ));
        }
        // All non-acting Freefall verbs keep window.
        for verb in NON_ACTING_VERBS {
            assert!(keeps_window_verb(verb, None, None, Platform::Windows));
        }
        assert!(!keeps_window_verb("open", None, None, Platform::Windows));
        assert!(!keeps_window_verb("copy", None, None, Platform::Windows));
    }

    #[test]
    fn planned_window_state_machine_matches_freefall_suite() {
        // Mirrors test_planned_window_states in tests/test_cli_refocus_planned.py
        let mut p = PlannedWindow::new();
        assert_eq!(p.at_prompt(Some(T_WIN), None), None); // nothing planned

        p.clicked(Some(B_WIN));
        assert_eq!(p.window(), Some(B_WIN));
        assert!(!p.seen());
        assert!(!p.is_proven());
        assert_eq!(p.at_prompt(Some(T_WIN), None), None); // not seen in front yet

        assert_eq!(p.look(Some(B_WIN)), LookOutcome::Confirmed(B_WIN));
        assert!(p.is_proven());

        // Terminal in front -> bound to B_WIN
        assert_eq!(p.at_prompt(Some(T_WIN), None), Some(Binding::new(B_WIN)));
        // Start-menu search (another app's transient surface) -> still bound to B_WIN
        assert_eq!(
            p.at_prompt(Some(S_WIN), Some(TransientSurfaceKind::Search)),
            Some(Binding::new(B_WIN))
        );
        // Planned window itself in front -> bound to B_WIN
        assert_eq!(p.at_prompt(Some(B_WIN), None), Some(Binding::new(B_WIN)));
        // Planned app's own menu in front -> None (prompt record stands)
        assert_eq!(
            p.at_prompt(Some(B_WIN), Some(TransientSurfaceKind::Menu)),
            None
        );
        // Planned app's own popup on another window -> None
        assert_eq!(
            p.at_prompt(Some(B2_WIN), Some(TransientSurfaceKind::Popup)),
            None
        );
        // Another normal window of planned app -> Binding { replaced: true }
        assert_eq!(
            p.at_prompt(Some(B2_WIN), None),
            Some(Binding::replaced(B_WIN))
        );
        // Unreadable front -> None
        assert_eq!(p.at_prompt(None, None), None);

        // Window-changing command drops binding
        p.ran(
            &ActionCommand::Press {
                combo: "return".into(),
            },
            Platform::Windows,
        );
        assert_eq!(p.window(), None);
        assert!(!p.seen());

        // Focus drift during look drops binding
        p.clicked(Some(B_WIN));
        assert_eq!(
            p.look(Some(O_WIN)),
            LookOutcome::Drifted {
                expected: B_WIN,
                actual: Some(O_WIN),
            }
        );
        assert_eq!(p.window(), None);

        // Unreadable front during look also drops binding
        p.clicked(Some(B_WIN));
        assert_eq!(
            p.look(None),
            LookOutcome::Drifted {
                expected: B_WIN,
                actual: None,
            }
        );
        assert_eq!(p.window(), None);
    }

    #[test]
    fn re_clicking_same_window_resets_proof_until_seen_again() {
        let mut p = PlannedWindow::new();
        p.clicked(Some(B_WIN));
        assert_eq!(p.look(Some(B_WIN)), LookOutcome::Confirmed(B_WIN));
        assert!(p.is_proven());

        // New click on the same window must reset `seen` until a keyboard line proves it.
        p.clicked(Some(B_WIN));
        assert!(!p.seen());
        assert_eq!(p.at_prompt(Some(T_WIN), None), None);
    }

    #[test]
    fn record_execution_handles_failures_and_left_clicks() {
        let mut p = PlannedWindow::new();
        let left_click = ActionCommand::Click {
            x: 100,
            y: 200,
            button: MouseButton::Left,
            count: 1,
        };
        p.record_execution(&left_click, true, Some(B_WIN), Platform::Windows);
        assert_eq!(p.window(), Some(B_WIN));
        p.look(Some(B_WIN));
        assert!(p.is_proven());

        // Failed non-mutating command leaves binding intact.
        p.record_execution(
            &ActionCommand::Wait { ms: 10 },
            false,
            None,
            Platform::Windows,
        );
        assert!(p.is_proven());

        // Succeeding in-window command preserves binding.
        p.record_execution(
            &ActionCommand::Type {
                text: "hello".into(),
            },
            true,
            None,
            Platform::Windows,
        );
        assert!(p.is_proven());

        // Failed mutating command drops binding.
        p.record_execution(
            &ActionCommand::Type {
                text: "hello".into(),
            },
            false,
            None,
            Platform::Windows,
        );
        assert_eq!(p.window(), None);

        // DoubleClick is also a left click.
        p.record_execution(
            &ActionCommand::DoubleClick { x: 10, y: 20 },
            true,
            Some(B_WIN),
            Platform::Windows,
        );
        assert_eq!(p.window(), Some(B_WIN));

        // RightClick is NOT a left click -> drops binding via `ran`.
        p.record_execution(
            &ActionCommand::RightClick { x: 10, y: 20 },
            true,
            Some(O_WIN),
            Platform::Windows,
        );
        assert_eq!(p.window(), None);
    }

    #[test]
    fn verify_bound_refocus_enforces_all_guards() {
        // 1. Unknown answered_in_pid -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: None,
                prompt_front_pid: Some(T_WIN.pid),
                window_alive: true,
                current_front: Some(T_WIN),
            }),
            Err(BoundRefocusRefusal::AnsweredInUnknown)
        );

        // 2. Planned window belongs to terminal -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(T_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(TERMINAL_PID),
                window_alive: true,
                current_front: Some(T_WIN),
            }),
            Err(BoundRefocusRefusal::TargetIsTerminal)
        );

        // 3. Binding already marked replaced at prompt -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::replaced(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(BROWSER_PID),
                window_alive: true,
                current_front: Some(B2_WIN),
            }),
            Err(BoundRefocusRefusal::PlannedWindowReplaced)
        );

        // 4. Planned window closed -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(TERMINAL_PID),
                window_alive: false,
                current_front: Some(T_WIN),
            }),
            Err(BoundRefocusRefusal::PlannedWindowClosed)
        );

        // 5. Unreadable current_front -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(TERMINAL_PID),
                window_alive: true,
                current_front: None,
            }),
            Err(BoundRefocusRefusal::OtherAppInFront { actual: None })
        );

        // 6. Another window of the planned app came forward after prompt -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(TERMINAL_PID),
                window_alive: true,
                current_front: Some(B2_WIN),
            }),
            Err(BoundRefocusRefusal::PlannedWindowReplaced)
        );

        // 7. Unrelated third app in front -> refused
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(SEARCH_PID),
                window_alive: true,
                current_front: Some(O_WIN),
            }),
            Err(BoundRefocusRefusal::OtherAppInFront {
                actual: Some(O_WIN),
            })
        );

        // 8. Planned window already in front -> AlreadyInFront
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(BROWSER_PID),
                window_alive: true,
                current_front: Some(B_WIN),
            }),
            Ok(ForegroundLockPlan::AlreadyInFront(B_WIN))
        );

        // 9. Terminal in front -> NeedsActivation
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(SEARCH_PID),
                window_alive: true,
                current_front: Some(T_WIN),
            }),
            Ok(ForegroundLockPlan::NeedsActivation(B_WIN))
        );

        // 10. Prompt-time front app (e.g. Start-menu search) still in front -> NeedsActivation
        assert_eq!(
            verify_bound_refocus(&BoundRefocusContext {
                binding: Binding::new(B_WIN),
                answered_in_pid: Some(TERMINAL_PID),
                prompt_front_pid: Some(SEARCH_PID),
                window_alive: true,
                current_front: Some(S_WIN),
            }),
            Ok(ForegroundLockPlan::NeedsActivation(B_WIN))
        );
    }

    struct FakeFocusBackend {
        front: Option<WindowRef>,
        alive: HashSet<WindowRef>,
        activate_succeeds: bool,
        open_succeeds: bool,
    }

    impl WindowFocusBackend for FakeFocusBackend {
        fn front_window(&mut self) -> Option<WindowRef> {
            self.front
        }

        fn window_alive(&mut self, window: WindowRef) -> bool {
            self.alive.contains(&window)
        }

        fn activate_window(&mut self, window: WindowRef) -> bool {
            if self.activate_succeeds && self.alive.contains(&window) {
                self.front = Some(window);
                true
            } else {
                false
            }
        }

        fn open_app(&mut self, pid: u32) -> bool {
            if !self.open_succeeds {
                return false;
            }
            if let Some(&win) = self.alive.iter().find(|w| w.pid == pid) {
                self.front = Some(win);
                true
            } else {
                false
            }
        }
    }

    #[test]
    fn bring_window_to_front_matches_freefall_contract() {
        let mut alive = HashSet::new();
        alive.insert(T_WIN);
        alive.insert(B_WIN);

        let mut backend = FakeFocusBackend {
            front: Some(T_WIN),
            alive,
            activate_succeeds: true,
            open_succeeds: true,
        };

        // Activates B_WIN
        assert_eq!(
            bring_window_to_front_with_sleep(
                &mut backend,
                B_WIN,
                REFOCUS_TIMEOUT,
                REFOCUS_POLL,
                |_| {}
            ),
            Some(ActivationMethod::Activate)
        );
        assert_eq!(backend.front, Some(B_WIN));

        // Second call sees it already in front
        assert_eq!(
            bring_window_to_front_with_sleep(
                &mut backend,
                B_WIN,
                REFOCUS_TIMEOUT,
                REFOCUS_POLL,
                |_| {}
            ),
            Some(ActivationMethod::Already)
        );

        // Closed window returns None
        assert_eq!(
            bring_window_to_front_with_sleep(
                &mut backend,
                B2_WIN,
                REFOCUS_TIMEOUT,
                REFOCUS_POLL,
                |_| {}
            ),
            None
        );

        // Same window_id belonging to another PID returns None
        let wrong_pid = WindowRef::new(B_WIN.window_id, OTHER_PID);
        assert_eq!(
            bring_window_to_front_with_sleep(
                &mut backend,
                wrong_pid,
                REFOCUS_TIMEOUT,
                REFOCUS_POLL,
                |_| {}
            ),
            None
        );

        // Fallback to open_app when activate_window declines
        backend.front = Some(T_WIN);
        backend.activate_succeeds = false;
        assert_eq!(
            bring_window_to_front_with_sleep(
                &mut backend,
                B_WIN,
                REFOCUS_TIMEOUT,
                REFOCUS_POLL,
                |_| {}
            ),
            Some(ActivationMethod::Open)
        );
    }

    #[test]
    fn foreground_lock_detects_drift_and_pid_reuse() {
        let id = WindowIdentity {
            hwnd: B_WIN.window_id,
            pid: B_WIN.pid,
            creation_time_100ns: 1_234_567,
        };
        let lock = ForegroundLock::from_identity(id);

        assert_eq!(lock.verify_still_in_front(Some(B_WIN)), Ok(()));
        assert_eq!(
            lock.verify_still_in_front(Some(T_WIN)),
            Err(BoundRefocusRefusal::MovedBeforeSend {
                expected: B_WIN,
                actual: Some(T_WIN),
            })
        );
        assert_eq!(lock.verify_identity_still_in_front(Some(id)), Ok(()));

        // Same HWND + PID but different creation time (reused handle/pid) -> refused!
        let reused = WindowIdentity {
            creation_time_100ns: 9_999_999,
            ..id
        };
        assert_eq!(
            lock.verify_identity_still_in_front(Some(reused)),
            Err(BoundRefocusRefusal::ProcessIdentityChanged {
                expected_creation_time_100ns: 1_234_567,
                actual_creation_time_100ns: 9_999_999,
            })
        );
    }

    #[test]
    fn transient_classifiers_and_window_labels() {
        assert_eq!(
            classify_transient_executable(r"C:\Windows\SystemApps\SearchHost.exe"),
            Some(TransientSurfaceKind::Search)
        );
        assert_eq!(
            classify_transient_executable("ShellExperienceHost.exe"),
            Some(TransientSurfaceKind::Popup)
        );
        assert_eq!(classify_transient_executable("notepad.exe"), None);

        assert_eq!(
            classify_transient_bundle("com.apple.Spotlight"),
            Some(TransientSurfaceKind::Search)
        );
        assert_eq!(
            classify_transient_bundle("com.apple.controlcenter"),
            Some(TransientSurfaceKind::Menu)
        );
        assert_eq!(
            classify_transient_bundle("com.apple.notificationcenterui"),
            Some(TransientSurfaceKind::Popup)
        );
        assert_eq!(classify_transient_bundle("com.apple.Safari"), None);

        assert_eq!(
            format_window_label(Some("Chrome"), None, Some("Inbox - Mail"), 40),
            Some("Chrome, Inbox - Mail".into())
        );
        assert_eq!(
            format_window_label(Some("Chrome"), None, Some("   "), 40),
            Some("Chrome, untitled window".into())
        );
        assert_eq!(format_window_label(Some("Chrome"), None, None, 40), None);
        assert_eq!(format_window_label(None, None, Some("Title"), 40), None);
    }
}
