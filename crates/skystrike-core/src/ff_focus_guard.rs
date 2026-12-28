//! Pure-Rust foreground focus-drift detector, keyboard focus guard, and self-click guard.
//!
//! Clean-room rewrite of Freefall's `FocusGuard.swift` and `freefall/act/focus.py`:
//! - [`FocusGuard`]: tracks timestamped accessibility container reads so `Return`, `Enter`,
//!   `Space`, `Ctrl+M`, `Ctrl+J`, and space/line-break typing are refused (`stale_target`)
//!   whenever a sheet, dialog, menu, popover, or new window opened after the frame the
//!   safety gate judged.
//! - [`container_layer`], [`FocusGuard::container_of`], and [`FocusGuard::field_focus`]:
//!   accessibility container-walk rules determining whether typed keys for a target field
//!   will land in that field, another ordinary window, or a blocking dialog/sheet/menu.
//! - [`FrontApp`], [`WindowFrontApp`], [`bring_to_front`], [`bring_window_to_front`]:
//!   app- and window-level foreground verification and refocusing with read-back polling.
//! - Transient surface & app-window classifiers for Windows (`user32` styles/classes/exes)
//!   and macOS (`lsappinfo` output parsers & Quartz window hit-testing).
//! - [`SelfClickGuard`]: prevents clicks and keyboard input from targeting the agent's own
//!   process, protected overlay/terminal PIDs, or transient shell surfaces.

use serde::{Deserialize, Serialize};

use crate::types::ActionCommand;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default ring-buffer capacity for [`FocusGuard`] focus reads.
pub const DEFAULT_FOCUS_GUARD_CAPACITY: usize = 64;

/// Default maximum parent hops when walking an accessibility tree in [`FocusGuard::container_of`].
pub const DEFAULT_CONTAINER_WALK_LIMIT: usize = 64;

/// Default timeout (seconds) for [`bring_to_front`] and [`bring_window_to_front`].
pub const REFOCUS_TIMEOUT_S: f64 = 1.0;

/// Default polling interval (seconds) while waiting for a refocused app/window to become frontmost.
pub const REFOCUS_POLL_S: f64 = 0.05;

/// Maximum length of a sanitized macOS display name from `lsappinfo`.
pub const MAX_APP_NAME_LEN: usize = 60;

/// Unicode line-break scalars that activate the focused element when typed
/// (mirrors Freefall's `focusLineBreaks` / gate `LINE_BREAKS`).
pub const FOCUS_LINE_BREAKS: &[char] = &[
    '\n',       // LF
    '\r',       // CR
    '\u{0003}', // ETX (macOS numpad Enter)
    '\u{000B}', // Vertical Tab
    '\u{000C}', // Form Feed
    '\u{001C}', // File Separator
    '\u{001D}', // Group Separator
    '\u{001E}', // Record Separator
    '\u{0085}', // Next Line (NEL)
    '\u{2028}', // Line Separator
    '\u{2029}', // Paragraph Separator
];

/// Win32 `GetWindow` command for owner window lookup.
pub const GW_OWNER: u32 = 4;
/// Win32 `ShowWindow` command to restore a minimized window.
pub const SW_RESTORE: i32 = 9;
/// Win32 `OpenProcess` access right for querying the full executable path.
pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
/// Win32 `GetWindowLongW` index for window style flags.
pub const GWL_STYLE: i32 = -16;
/// Win32 `GetWindowLongW` index for extended window style flags.
pub const GWL_EXSTYLE: i32 = -20;
/// Win32 window style: pop-up window.
pub const WS_POPUP: u32 = 0x8000_0000;
/// Win32 window style: window has a title bar (`WS_BORDER | WS_DLGFRAME`).
pub const WS_CAPTION: u32 = 0x00C0_0000;
/// Win32 extended window style: tool window.
pub const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
/// Win32 `GUITHREADINFO.flags`: thread is in menu mode.
pub const GUI_INMENUMODE: u32 = 0x0000_0004;
/// Win32 `GUITHREADINFO.flags`: thread is in pop-up menu mode.
pub const GUI_POPUPMENUMODE: u32 = 0x0000_0010;
/// Win32 `GetAncestor` flag for root window.
pub const GA_ROOT: u32 = 2;
/// Win32 standard menu window class name.
pub const WIN32_MENU_CLASS: &str = "#32768";
/// Win32 shell surfaces (taskbars and desktop) that are never an application window target.
pub const WIN32_SHELL_CLASSES: &[&str] = &[
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Progman",
    "WorkerW",
];

// ---------------------------------------------------------------------------
// Key & Input Guarding
// ---------------------------------------------------------------------------

/// Low-level keyboard/text action variant checked by [`FocusGuard::guards_input`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FocusInput {
    /// Press a single key or chord (e.g. `["cmd", "return"]`, `["ctrl", "m"]`).
    Press(Vec<String>),
    /// Hold a key down.
    Hold(String),
    /// Release a previously held key (never activates focus on its own).
    Release(String),
    /// Type literal text.
    Type(String),
    /// Any non-keyboard command.
    Other,
}

/// Normalizes a key name or alias into its canonical lowercase Freefall key token.
///
/// Mirrors `Keys.normalize` in `Keys.swift` / `freefall/act/keys.py`.
pub fn normalize_key(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 16 {
        return None;
    }
    if !trimmed.is_ascii() {
        return match trimmed {
            "↩" => Some("return"),
            "⌘" => Some("cmd"),
            "⇧" => Some("shift"),
            "⌥" => Some("option"),
            "⌃" => Some("control"),
            _ => None,
        };
    }
    let mut buf = [0u8; 16];
    let bytes = trimmed.as_bytes();
    for (dst, &b) in buf.iter_mut().zip(bytes) {
        *dst = b.to_ascii_lowercase();
    }
    match &buf[..bytes.len()] {
        // Letters
        b"a" => Some("a"),
        b"b" => Some("b"),
        b"c" => Some("c"),
        b"d" => Some("d"),
        b"e" => Some("e"),
        b"f" => Some("f"),
        b"g" => Some("g"),
        b"h" => Some("h"),
        b"i" => Some("i"),
        b"j" => Some("j"),
        b"k" => Some("k"),
        b"l" => Some("l"),
        b"m" => Some("m"),
        b"n" => Some("n"),
        b"o" => Some("o"),
        b"p" => Some("p"),
        b"q" => Some("q"),
        b"r" => Some("r"),
        b"s" => Some("s"),
        b"t" => Some("t"),
        b"u" => Some("u"),
        b"v" => Some("v"),
        b"w" => Some("w"),
        b"x" => Some("x"),
        b"y" => Some("y"),
        b"z" => Some("z"),
        // Digits
        b"0" => Some("0"),
        b"1" => Some("1"),
        b"2" => Some("2"),
        b"3" => Some("3"),
        b"4" => Some("4"),
        b"5" => Some("5"),
        b"6" => Some("6"),
        b"7" => Some("7"),
        b"8" => Some("8"),
        b"9" => Some("9"),
        // Punctuation & aliases
        b"=" | b"equal" | b"equals" => Some("="),
        b"+" | b"plus" => Some("+"),
        b"-" | b"minus" => Some("-"),
        b"]" => Some("]"),
        b"[" => Some("["),
        b"'" | b"quote" => Some("'"),
        b";" | b"semicolon" => Some(";"),
        b"\\" | b"backslash" => Some("\\"),
        b"," | b"comma" => Some(","),
        b"/" | b"slash" => Some("/"),
        b"." | b"period" => Some("."),
        b"`" | b"backtick" | b"grave" => Some("`"),
        // Named keys & aliases
        b"return" | b"enter" | b"ret" => Some("return"),
        b"tab" => Some("tab"),
        b"space" | b"spacebar" => Some("space"),
        b"delete" | b"backspace" | b"bksp" => Some("delete"),
        b"escape" | b"esc" => Some("escape"),
        b"forwarddelete" | b"del" => Some("forwarddelete"),
        b"home" => Some("home"),
        b"end" => Some("end"),
        b"pageup" | b"pgup" | b"page_up" => Some("pageup"),
        b"pagedown" | b"pgdn" | b"page_down" => Some("pagedown"),
        b"left" | b"arrowleft" => Some("left"),
        b"right" | b"arrowright" => Some("right"),
        b"down" | b"arrowdown" => Some("down"),
        b"up" | b"arrowup" => Some("up"),
        b"help" => Some("help"),
        b"capslock" => Some("capslock"),
        b"f1" => Some("f1"),
        b"f2" => Some("f2"),
        b"f3" => Some("f3"),
        b"f4" => Some("f4"),
        b"f5" => Some("f5"),
        b"f6" => Some("f6"),
        b"f7" => Some("f7"),
        b"f8" => Some("f8"),
        b"f9" => Some("f9"),
        b"f10" => Some("f10"),
        b"f11" => Some("f11"),
        b"f12" => Some("f12"),
        b"volumeup" => Some("volumeup"),
        b"volumedown" => Some("volumedown"),
        b"mute" => Some("mute"),
        // Modifiers & aliases
        b"cmd" | b"command" | b"meta" | b"super" | b"win" => Some("cmd"),
        b"shift" => Some("shift"),
        b"option" | b"alt" | b"opt" => Some("option"),
        b"control" | b"ctrl" | b"ctl" => Some("control"),
        b"fn" => Some("fn"),
        b"rightcmd" => Some("rightcmd"),
        b"rightshift" => Some("rightshift"),
        b"rightoption" => Some("rightoption"),
        b"rightcontrol" => Some("rightcontrol"),
        _ => None,
    }
}

/// Parses a `+`-delimited key combination such as `"cmd+shift+t"` or `"ctrl+m"` into
/// normalized key names. Returns `None` if empty or if any key token is unknown.
pub fn parse_key_combo(combo: &str) -> Option<Vec<&'static str>> {
    let text = combo.trim();
    if text.is_empty() || text == "+" {
        return None;
    }
    let stripped;
    let compact = if text.contains(' ') {
        stripped = text.chars().filter(|&c| c != ' ').collect::<String>();
        stripped.as_str()
    } else {
        text
    };
    let (body, trailing_plus) = if let Some(prefix) = compact.strip_suffix("++") {
        (prefix, true)
    } else {
        (compact, false)
    };
    let mut keys = Vec::new();
    for part in body.split('+') {
        if part.is_empty() {
            return None;
        }
        keys.push(normalize_key(part)?);
    }
    if trailing_plus {
        keys.push("+");
    }
    if keys.is_empty() { None } else { Some(keys) }
}

// ---------------------------------------------------------------------------
// Accessibility Layer & FieldFocus
// ---------------------------------------------------------------------------

/// Transient/overlay accessibility container layer that can sit on top of an application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerLayer {
    Menu,
    Popover,
    Sheet,
    Dialog,
}

impl ContainerLayer {
    /// Canonical lowercase layer name matching `ElementContext.layer` in Freefall.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Menu => "menu",
            Self::Popover => "popover",
            Self::Sheet => "sheet",
            Self::Dialog => "dialog",
        }
    }
}

/// Classifies an accessibility node's `(role, subrole)` into a top-level overlay layer, if any.
///
/// Mirrors `ElementContext.layer(role:subrole:)`:
/// - `AXMenu` -> [`ContainerLayer::Menu`]
/// - `AXPopover` -> [`ContainerLayer::Popover`]
/// - `AXSheet` -> [`ContainerLayer::Sheet`]
/// - `AXDialog` or subrole in `{AXDialog, AXSystemDialog, AXApplicationDialog, AXApplicationAlertDialog}`
///   -> [`ContainerLayer::Dialog`]
pub fn container_layer(role: &str, subrole: &str) -> Option<ContainerLayer> {
    match role {
        "AXMenu" => Some(ContainerLayer::Menu),
        "AXPopover" => Some(ContainerLayer::Popover),
        "AXSheet" => Some(ContainerLayer::Sheet),
        "AXDialog" => Some(ContainerLayer::Dialog),
        _ => match subrole {
            "AXDialog" | "AXSystemDialog" | "AXApplicationDialog" | "AXApplicationAlertDialog" => {
                Some(ContainerLayer::Dialog)
            }
            _ => None,
        },
    }
}

/// Where key events typed for a target field would land, given the application's currently
/// focused element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldFocus {
    /// Focus is in the field's own sheet/dialog/window, in a menu or popover belonging to
    /// that same window (e.g. an autocomplete popup), or focus cannot be determined: safe to type.
    InField,
    /// Focus is in another ordinary window (`AXWindow`) of the app: bring the field's window
    /// forward (e.g. click the field) and re-check.
    OtherWindow,
    /// Focus is in a sheet, dialog, alert, or a menu/popover of another window:
    /// typing could activate a button there. Type nothing.
    Blocked,
}

// ---------------------------------------------------------------------------
// FocusGuard<C>
// ---------------------------------------------------------------------------

/// A single timestamped observation of the focused element's container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusRead<C> {
    /// Session clock timestamp in seconds.
    pub t: f64,
    /// Container identifier around the focused element, or `None` if focus was unreadable.
    pub container: Option<C>,
}

/// Focus-drift detector for focus-activating keys (`Return`, `Enter`, `Space`, `Ctrl+M`,
/// `Ctrl+J`, and typed text containing spaces or line breaks).
///
/// Right before posting one of these keys, the client re-reads the focused element's container
/// (`fresh`) and refuses the action with `stale_target` unless `fresh` matches every focus read
/// the safety gate could have decided on: the last two reads at or before `since` (the frame
/// timestamp the line was planned on) and every read since.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusGuard<C> {
    reads: Vec<FocusRead<C>>,
    capacity: usize,
}

impl<C> Default for FocusGuard<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C> FocusGuard<C> {
    /// Creates a `FocusGuard` with the default capacity ([`DEFAULT_FOCUS_GUARD_CAPACITY`]).
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_FOCUS_GUARD_CAPACITY)
    }

    /// Creates a `FocusGuard` retaining at most `capacity` most-recent reads.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            reads: Vec::new(),
            capacity,
        }
    }

    /// Maximum number of reads retained.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Recorded reads in chronological insertion order.
    pub fn reads(&self) -> &[FocusRead<C>] {
        &self.reads
    }

    /// Clears all recorded focus reads.
    pub fn clear(&mut self) {
        self.reads.clear();
    }

    /// Records a focus container read applied at session timestamp `at`.
    pub fn record(&mut self, container: Option<C>, at: f64) {
        self.reads.push(FocusRead { t: at, container });
        if self.reads.len() > self.capacity {
            let excess = self.reads.len() - self.capacity;
            self.reads.drain(0..excess);
        }
    }

    /// Returns the reads the safety gate could have decided on for a line planned no earlier
    /// than `since`: every read after `since` and the last two reads at or before `since`.
    ///
    /// A read reaches the brain only with the next state report, so the last read before
    /// `since` may not have been sent yet when the gate decided.
    pub fn candidates(&self, since: f64) -> &[FocusRead<C>] {
        match self.reads.iter().rposition(|r| r.t <= since) {
            None => &self.reads[..],
            Some(i) => &self.reads[i.saturating_sub(1)..],
        }
    }

    /// Returns the last read at or before `t` (where focus was on the frame a line was written on).
    pub fn last_read_at_or_before(&self, t: f64) -> Option<&FocusRead<C>> {
        self.reads.iter().rev().find(|r| r.t <= t)
    }

    /// Returns whether a guarded key may be delivered to `fresh` (the container focus sits in
    /// right now) for a line planned on or after `since`.
    ///
    /// - If no reads have been recorded yet, returns `true` (the gate had no focus read to rely on).
    /// - `opener`: when focus is now in the open menu of a focused pop-up button, pass the
    ///   button's own container (its window or sheet). Candidate reads matching `opener` are
    ///   accepted because the keys target the menu opened by that button rather than an
    ///   unexpected sheet or dialog.
    pub fn allows(&self, fresh: Option<&C>, since: f64, opener: Option<&C>) -> bool
    where
        C: PartialEq,
    {
        self.candidates(since).iter().all(|r| {
            let candidate = r.container.as_ref();
            candidate == fresh || (opener.is_some() && candidate == opener)
        })
    }

    /// Returns `true` if the key chord can activate the currently focused element:
    /// contains `return` (or `enter`), `space`, or `control` + (`m` or `j`).
    pub fn guards_keys<S: AsRef<str>>(keys: &[S]) -> bool {
        let mut has_control = false;
        let mut has_m_or_j = false;
        for key in keys {
            match normalize_key(key.as_ref()) {
                Some("return" | "space") => return true,
                Some("control") => has_control = true,
                Some("m" | "j") => has_m_or_j = true,
                _ => {}
            }
            if has_control && has_m_or_j {
                return true;
            }
        }
        false
    }

    /// Returns `true` if a `+`-delimited key combination string is guarded.
    pub fn guards_combo(combo: &str) -> bool {
        match parse_key_combo(combo) {
            Some(keys) => Self::guards_keys(&keys),
            None => false,
        }
    }

    /// Returns `true` if typed text contains an ASCII space or any line break in
    /// [`FOCUS_LINE_BREAKS`].
    pub fn guards_text(text: &str) -> bool {
        text.chars()
            .any(|ch| ch == ' ' || FOCUS_LINE_BREAKS.contains(&ch))
    }

    /// Returns `true` if a [`FocusInput`] is guarded by focus-drift checks.
    pub fn guards_input(input: &FocusInput) -> bool {
        match input {
            FocusInput::Press(keys) => Self::guards_keys(keys),
            FocusInput::Hold(key) => Self::guards_keys(&[key.as_str()]),
            FocusInput::Type(text) => Self::guards_text(text),
            FocusInput::Release(_) | FocusInput::Other => false,
        }
    }

    /// Returns `true` if a SkyStrike [`ActionCommand`] is guarded by focus-drift checks.
    pub fn guards_action(command: &ActionCommand) -> bool {
        match command {
            ActionCommand::Press { combo } => Self::guards_combo(combo),
            ActionCommand::Type { text } | ActionCommand::TypeElement { text, .. } => {
                Self::guards_text(text)
            }
            _ => false,
        }
    }

    /// Walks up from `focused` (inclusive, up to `limit` parent hops) to find its enclosing
    /// container: the nearest node that is an `AXWindow` or a [`ContainerLayer`] (`menu`,
    /// `popover`, `sheet`, `dialog`).
    ///
    /// Returns `None` if the walk reaches `AXApplication`, runs out of parents, or exceeds `limit`.
    pub fn container_of<N, FParent, FRole, FSubrole>(
        focused: N,
        mut parent: FParent,
        mut role: FRole,
        mut subrole: FSubrole,
        limit: usize,
    ) -> Option<N>
    where
        FParent: FnMut(&N) -> Option<N>,
        FRole: FnMut(&N) -> &str,
        FSubrole: FnMut(&N) -> &str,
    {
        let mut current = Some(focused);
        for _ in 0..=limit {
            let node = current?;
            let r = role(&node);
            if r == "AXApplication" {
                return None;
            }
            let sr = subrole(&node);
            if r == "AXWindow" || container_layer(r, sr).is_some() {
                return Some(node);
            }
            current = parent(&node);
        }
        None
    }

    /// Determines where typed keys for `field` would land given the app's currently `focused`
    /// element.
    ///
    /// Mirrors `FocusGuard.fieldFocus` in `FocusGuard.swift`.
    pub fn field_focus<N, FContainer, FWindow, FRole, FSubrole, FSame>(
        focused: Option<&N>,
        field: &N,
        mut container: FContainer,
        mut window: FWindow,
        mut role: FRole,
        mut subrole: FSubrole,
        mut same: FSame,
    ) -> FieldFocus
    where
        FContainer: FnMut(&N) -> Option<N>,
        FWindow: FnMut(&N) -> Option<N>,
        FRole: FnMut(&N) -> &str,
        FSubrole: FnMut(&N) -> &str,
        FSame: FnMut(&N, &N) -> bool,
    {
        let Some(f) = focused else {
            return FieldFocus::InField;
        };
        let Some(fc) = container(f).or_else(|| window(f)) else {
            return FieldFocus::InField;
        };
        let Some(tc) = container(field).or_else(|| window(field)) else {
            return FieldFocus::InField;
        };
        if same(&fc, &tc) {
            return FieldFocus::InField;
        }
        let r = role(&fc);
        let sr = subrole(&fc);
        match container_layer(r, sr) {
            Some(ContainerLayer::Menu | ContainerLayer::Popover) => {
                if let (Some(fw), Some(tw)) = (window(f), window(field))
                    && same(&fw, &tw)
                {
                    return FieldFocus::InField;
                }
                FieldFocus::Blocked
            }
            None => {
                if r == "AXWindow" {
                    FieldFocus::OtherWindow
                } else {
                    FieldFocus::Blocked
                }
            }
            Some(ContainerLayer::Sheet | ContainerLayer::Dialog) => FieldFocus::Blocked,
        }
    }
}

// ---------------------------------------------------------------------------
// Foreground App & Planned Window Refocusing (focus.py)
// ---------------------------------------------------------------------------

/// Short-lived OS surface that closes when the user clicks elsewhere; activating its owning
/// process does not restore it as it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransientKind {
    Search,
    Menu,
    Popup,
}

impl TransientKind {
    /// Canonical lowercase name matching `TRANSIENT_KINDS` in `focus.py`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Menu => "menu",
            Self::Popup => "popup",
        }
    }
}

/// Platform-agnostic identifier for a specific top-level window and its owning process
/// (mirrors `(window_id, pid)` in `focus.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowHandle {
    pub window_id: u64,
    pub pid: u32,
}

impl WindowHandle {
    pub const fn new(window_id: u64, pid: u32) -> Self {
        Self { window_id, pid }
    }
}

/// How [`bring_to_front`] or [`bring_window_to_front`] brought the target to the foreground.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefocusMethod {
    /// The target was already in front before any activation call.
    Already,
    /// Direct process/window activation succeeded and was verified by read-back.
    Activate,
    /// Fallback app open (e.g. macOS `open -b`) succeeded and was verified by read-back.
    Open,
}

impl RefocusMethod {
    /// Canonical lowercase string matching `focus.py` return values (`"already"`, `"activate"`, `"open"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Already => "already",
            Self::Activate => "activate",
            Self::Open => "open",
        }
    }
}

/// Platform adapter for querying and activating the foreground application.
///
/// Mirrors the `FrontApp` protocol in `freefall/act/focus.py`.
pub trait FrontApp {
    /// The frontmost application's process ID, or `None` if unreadable.
    fn front_pid(&self) -> Option<u32>;

    /// Requests that the application with `pid` come to the front.
    fn activate(&mut self, pid: u32) -> bool;

    /// Fallback activation (e.g. macOS `/usr/bin/open -b <bundle_id>`). Windows returns `false`.
    fn open_app(&mut self, pid: u32) -> bool;

    /// Bundle identifier (macOS) or lowercased executable filename (Windows), if readable.
    fn bundle_id(&self, pid: u32) -> Option<String>;

    /// Human-readable display name for confirmation prompts, if available.
    fn app_name(&self, pid: u32) -> Option<String>;

    /// Returns the kind of short-lived transient surface in front (`search`, `menu`, `popup`),
    /// or `None` for a normal window or when unreadable.
    fn transient_front(&self) -> Option<TransientKind> {
        None
    }
}

/// Optional window-level extension to [`FrontApp`] for binding keyboard input to the exact
/// window a planner's click landed on.
///
/// Mirrors the five `WINDOW_READERS` methods in `freefall/act/focus.py`.
pub trait WindowFrontApp: FrontApp {
    /// Top-level application window under global point `(x, y)`; `None` for the taskbar,
    /// desktop, menu, popup, transient surface, or when unreadable.
    fn window_at(&self, x: f64, y: f64) -> Option<WindowHandle>;

    /// The currently frontmost application window.
    fn front_window(&self) -> Option<WindowHandle>;

    /// Returns `true` if `win` still exists, is visible (on Windows), and still belongs to `win.pid`.
    fn window_alive(&self, win: WindowHandle) -> bool;

    /// Requests that the specific window `win` come to the front.
    fn activate_window(&mut self, win: WindowHandle) -> bool;

    /// Window title bar text (`""` when untitled or redacted), or `None` if gone / wrong PID.
    fn window_title(&self, win: WindowHandle) -> Option<String>;
}

/// Computes the number of read-back polling iterations for a refocus attempt,
/// matching `max(1, round(timeout_s / poll_s))` in `focus.py` without panicking on `poll_s <= 0`.
pub fn refocus_poll_attempts(timeout_s: f64, poll_s: f64) -> usize {
    if !timeout_s.is_finite() || !poll_s.is_finite() || timeout_s <= 0.0 || poll_s <= 0.0 {
        return 1;
    }
    let raw = (timeout_s / poll_s).round();
    if raw < 1.0 {
        1
    } else if raw > usize::MAX as f64 {
        usize::MAX
    } else {
        raw as usize
    }
}

/// Brings `pid` to the foreground and polls until `front.front_pid() == Some(pid)`.
///
/// Returns `Some(RefocusMethod)` only once `pid` has been read back as frontmost; returns `None`
/// (failing closed) if neither `activate` nor `open_app` brings `pid` to the front in time.
pub fn bring_to_front<F, S>(
    front: &mut F,
    pid: u32,
    timeout_s: f64,
    poll_s: f64,
    mut sleep: S,
) -> Option<RefocusMethod>
where
    F: FrontApp + ?Sized,
    S: FnMut(f64),
{
    if front.front_pid() == Some(pid) {
        return Some(RefocusMethod::Already);
    }

    let attempts = refocus_poll_attempts(timeout_s, poll_s);
    let mut read_back = |front: &F| -> bool {
        for _ in 0..attempts {
            sleep(poll_s);
            if front.front_pid() == Some(pid) {
                return true;
            }
        }
        false
    };

    if front.activate(pid) && read_back(front) {
        return Some(RefocusMethod::Activate);
    }
    if front.open_app(pid) && read_back(front) {
        return Some(RefocusMethod::Open);
    }
    None
}

/// Brings a specific planned window `win` to the foreground and polls until
/// `front.front_window() == Some(win)`.
///
/// Returns `None` immediately if the window is no longer alive, or if neither
/// `activate_window` nor `open_app(win.pid)` brings `win` to the front in time.
pub fn bring_window_to_front<F, S>(
    front: &mut F,
    win: WindowHandle,
    timeout_s: f64,
    poll_s: f64,
    mut sleep: S,
) -> Option<RefocusMethod>
where
    F: WindowFrontApp + ?Sized,
    S: FnMut(f64),
{
    if front.front_window() == Some(win) {
        return Some(RefocusMethod::Already);
    }
    if !front.window_alive(win) {
        return None;
    }

    let attempts = refocus_poll_attempts(timeout_s, poll_s);
    let mut read_back = |front: &F| -> bool {
        for _ in 0..attempts {
            sleep(poll_s);
            if front.front_window() == Some(win) {
                return true;
            }
        }
        false
    };

    if front.activate_window(win) && read_back(front) {
        return Some(RefocusMethod::Activate);
    }
    if front.open_app(win.pid) && read_back(front) {
        return Some(RefocusMethod::Open);
    }
    None
}

// ---------------------------------------------------------------------------
// Platform-Pure Classifiers & Parsers (Windows & macOS)
// ---------------------------------------------------------------------------

/// Extracts the lowercased executable basename from a Windows full image path
/// (mirrors `WindowsFrontApp.bundle_id` in `focus.py`).
pub fn extract_windows_exe_name(full_path: &str) -> Option<String> {
    let base = full_path.rsplit(['\\', '/']).next().unwrap_or("");
    if base.is_empty() {
        None
    } else {
        Some(base.to_ascii_lowercase())
    }
}

/// Classifies a Windows executable name (or path) into a [`TransientKind`] if it is a
/// short-lived shell surface (Start menu, Windows search, or shell flyout).
pub fn classify_windows_transient_exe(exe_or_path: &str) -> Option<TransientKind> {
    let base = exe_or_path.rsplit(['\\', '/']).next()?;
    if base.eq_ignore_ascii_case("searchhost.exe")
        || base.eq_ignore_ascii_case("searchapp.exe")
        || base.eq_ignore_ascii_case("searchui.exe")
        || base.eq_ignore_ascii_case("startmenuexperiencehost.exe")
    {
        Some(TransientKind::Search)
    } else if base.eq_ignore_ascii_case("shellexperiencehost.exe") {
        Some(TransientKind::Popup)
    } else {
        None
    }
}

/// Classifies a macOS bundle identifier into a [`TransientKind`] if it is Spotlight,
/// Control Center, or Notification Center.
pub fn classify_mac_transient_bundle(bundle_id: &str) -> Option<TransientKind> {
    let trimmed = bundle_id.trim();
    if trimmed.eq_ignore_ascii_case("com.apple.spotlight") {
        Some(TransientKind::Search)
    } else if trimmed.eq_ignore_ascii_case("com.apple.controlcenter") {
        Some(TransientKind::Menu)
    } else if trimmed.eq_ignore_ascii_case("com.apple.notificationcenterui") {
        Some(TransientKind::Popup)
    } else {
        None
    }
}

/// Snapshot of Win32 window attributes used to classify transient surfaces and valid app
/// windows in pure Rust without Win32 FFI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Win32WindowSnapshot<'a> {
    /// Window class name from `GetClassNameW`.
    pub class_name: &'a str,
    /// `GUITHREADINFO.flags` for the window's thread (0 if unreadable).
    pub gui_thread_flags: u32,
    /// `GetWindowLongW(hwnd, GWL_STYLE) as u32`.
    pub style: u32,
    /// `GetWindowLongW(hwnd, GWL_EXSTYLE) as u32`.
    pub ex_style: u32,
    /// Whether `GetWindow(hwnd, GW_OWNER)` returned a non-null HWND.
    pub has_owner: bool,
    /// Owning process ID, if readable.
    pub pid: Option<u32>,
    /// Lowercased executable basename (or full path), if readable.
    pub exe_name: Option<&'a str>,
}

/// Pure-Rust implementation of `WindowsFrontApp.transient_front`.
pub fn classify_win32_transient(snap: &Win32WindowSnapshot<'_>) -> Option<TransientKind> {
    if snap.gui_thread_flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE) != 0 {
        return Some(TransientKind::Menu);
    }
    if snap.class_name == WIN32_MENU_CLASS {
        return Some(TransientKind::Menu);
    }
    if snap.pid.is_some()
        && let Some(exe) = snap.exe_name
        && let Some(kind) = classify_windows_transient_exe(exe)
    {
        return Some(kind);
    }
    let owned = snap.has_owner || (snap.ex_style & WS_EX_TOOLWINDOW != 0);
    if (snap.style & WS_POPUP != 0) && (snap.style & WS_CAPTION == 0) && owned {
        return Some(TransientKind::Popup);
    }
    None
}

/// Pure-Rust implementation of `WindowsFrontApp._app_window`: returns `true` if a Win32
/// root window is a valid application window a line can be planned for.
pub fn is_win32_app_window(snap: &Win32WindowSnapshot<'_>) -> bool {
    if snap.class_name.is_empty()
        || snap.class_name == WIN32_MENU_CLASS
        || WIN32_SHELL_CLASSES.contains(&snap.class_name)
    {
        return false;
    }
    let owned = snap.has_owner || (snap.ex_style & WS_EX_TOOLWINDOW != 0);
    if (snap.style & WS_POPUP != 0) && (snap.style & WS_CAPTION == 0) && owned {
        return false;
    }
    if snap.pid.is_none() {
        return false;
    }
    if let Some(exe) = snap.exe_name
        && classify_windows_transient_exe(exe).is_some()
    {
        return false;
    }
    true
}

/// Single window row from macOS Quartz `CGWindowListCopyWindowInfo`, front to back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuartzWindowRow {
    pub window_id: u64,
    pub owner_pid: u32,
    pub layer: i32,
    pub alpha: f64,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub title: Option<String>,
}

/// Pure-Rust implementation of `MacFrontApp.window_at`: finds the topmost visible window
/// covering `(x, y)` and returns `None` if it is non-normal (`layer != 0`) or a macOS
/// transient surface (Spotlight, Control Center, Notification Center).
pub fn quartz_window_at<FBundle>(
    rows: &[QuartzWindowRow],
    x: f64,
    y: f64,
    mut bundle_for_pid: FBundle,
) -> Option<WindowHandle>
where
    FBundle: FnMut(u32) -> Option<String>,
{
    for row in rows {
        if row.alpha <= 0.0 {
            continue;
        }
        let in_x = x >= row.x && x < row.x + row.width;
        let in_y = y >= row.y && y < row.y + row.height;
        if !(in_x && in_y) {
            continue;
        }
        if row.layer != 0 {
            return None;
        }
        if let Some(bundle) = bundle_for_pid(row.owner_pid)
            && classify_mac_transient_bundle(&bundle).is_some()
        {
            return None;
        }
        return Some(WindowHandle::new(row.window_id, row.owner_pid));
    }
    None
}

/// Pure-Rust implementation of `MacFrontApp.front_window`: returns the front app's topmost
/// normal visible window (`layer == 0` and `alpha > 0`).
pub fn quartz_front_window(rows: &[QuartzWindowRow], front_pid: u32) -> Option<WindowHandle> {
    rows.iter()
        .find(|row| row.owner_pid == front_pid && row.layer == 0 && row.alpha > 0.0)
        .map(|row| WindowHandle::new(row.window_id, front_pid))
}

/// Parses `"pid" = 12345` from `lsappinfo info -only pid` output.
pub fn parse_lsappinfo_pid(output: &str) -> Option<u32> {
    let idx = output.find("\"pid\"")?;
    let rest = output[idx + 5..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        None
    } else {
        rest[..end].parse::<u32>().ok()
    }
}

/// Parses `"CFBundleIdentifier" = "com.example.App"` from `lsappinfo` output.
///
/// Rejects `NULL`, option-like strings (starting with `-`), or characters outside
/// `[A-Za-z0-9.-]` so the result is safe to pass to `/usr/bin/open -b`.
pub fn parse_lsappinfo_bundle_id(output: &str) -> Option<String> {
    let idx = output.find("\"CFBundleIdentifier\"")?;
    let rest = output[idx + 20..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let candidate = &rest[..end];
    let mut chars = candidate.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphanumeric() {
        return None;
    }
    if chars.all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-') {
        Some(candidate.to_string())
    } else {
        None
    }
}

/// Parses `"LSDisplayName" = "..."` from `lsappinfo` output, dropping control characters
/// and capping to [`MAX_APP_NAME_LEN`] characters.
pub fn parse_lsappinfo_display_name(output: &str) -> Option<String> {
    for line in output.lines() {
        let Some(idx) = line.find("\"LSDisplayName\"") else {
            continue;
        };
        let rest = line[idx + 15..].trim_start();
        let Some(rest) = rest.strip_prefix('=') else {
            continue;
        };
        let rest = rest.trim();
        let Some(inner) = rest.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            continue;
        };
        let cleaned: String = inner
            .chars()
            .filter(|c| !c.is_control())
            .take(MAX_APP_NAME_LEN)
            .collect();
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Self-Click & Foreground Focus-Drift Guard
// ---------------------------------------------------------------------------

/// Verdict from [`SelfClickGuard::check_click_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClickTargetVerdict {
    /// Click lands on a valid external application window.
    Allowed(WindowHandle),
    /// Click would land on the agent's own process or a protected overlay/terminal window.
    SelfTarget(WindowHandle),
    /// Click lands on the taskbar, desktop, a menu/popup, a transient surface, or unreadable target.
    NonAppSurface,
}

/// Verdict from [`SelfClickGuard::check_keyboard_target`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyboardFocusVerdict {
    /// Foreground matches the expected target app (or no expected app was bound, and it is not self).
    OnTarget(u32),
    /// A short-lived transient surface (Start menu, Spotlight, open menu, flyout) has focus.
    TransientSurface(TransientKind),
    /// The agent's own process (or a protected terminal/overlay PID) currently has focus.
    SelfFocused(u32),
    /// Foreground drifted to a different process than expected.
    Drifted { expected: u32, actual: Option<u32> },
    /// Foreground process could not be read.
    Unknown,
}

/// Guard preventing the agent from clicking or sending keyboard input to itself (its own PID,
/// HUD overlay windows, or confirmation terminal PID) and detecting foreground focus drift.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfClickGuard {
    own_pid: u32,
    protected_pids: Vec<u32>,
    protected_windows: Vec<u64>,
}

impl SelfClickGuard {
    /// Creates a self-click guard protecting `own_pid`.
    pub fn new(own_pid: u32) -> Self {
        Self {
            own_pid,
            protected_pids: Vec::new(),
            protected_windows: Vec::new(),
        }
    }

    /// Adds an extra protected process ID (e.g. parent terminal hosting confirmation prompts).
    pub fn with_protected_pid(mut self, pid: u32) -> Self {
        if pid != self.own_pid && !self.protected_pids.contains(&pid) {
            self.protected_pids.push(pid);
        }
        self
    }

    /// Adds an extra protected window ID (e.g. a HUD overlay HWND/CGWindowID).
    pub fn with_protected_window(mut self, window_id: u64) -> Self {
        if !self.protected_windows.contains(&window_id) {
            self.protected_windows.push(window_id);
        }
        self
    }

    /// Returns the primary guarded PID.
    pub fn own_pid(&self) -> u32 {
        self.own_pid
    }

    /// Returns `true` if `pid` is the agent's own PID or a protected PID.
    pub fn is_self_pid(&self, pid: u32) -> bool {
        pid == self.own_pid || self.protected_pids.contains(&pid)
    }

    /// Returns `true` if `win` belongs to a guarded PID or is a protected window ID.
    pub fn is_self_window(&self, win: WindowHandle) -> bool {
        self.is_self_pid(win.pid) || self.protected_windows.contains(&win.window_id)
    }

    /// Checks whether a pointer click at `(x, y)` would land on a safe external app window,
    /// on a self/protected window, or on a non-app surface.
    pub fn check_click_target<F: WindowFrontApp + ?Sized>(
        &self,
        front: &F,
        x: f64,
        y: f64,
    ) -> ClickTargetVerdict {
        match front.window_at(x, y) {
            None => ClickTargetVerdict::NonAppSurface,
            Some(win) if self.is_self_window(win) => ClickTargetVerdict::SelfTarget(win),
            Some(win) => ClickTargetVerdict::Allowed(win),
        }
    }

    /// Checks whether keyboard input can safely be delivered right now, detecting transient
    /// surfaces, self-focus, and focus drift away from `expected_pid`.
    pub fn check_keyboard_target<F: FrontApp + ?Sized>(
        &self,
        front: &F,
        expected_pid: Option<u32>,
    ) -> KeyboardFocusVerdict {
        if let Some(kind) = front.transient_front() {
            return KeyboardFocusVerdict::TransientSurface(kind);
        }
        let actual = front.front_pid();
        if let Some(pid) = actual
            && self.is_self_pid(pid)
        {
            return KeyboardFocusVerdict::SelfFocused(pid);
        }
        match (expected_pid, actual) {
            (Some(expected), Some(pid)) if pid == expected => KeyboardFocusVerdict::OnTarget(pid),
            (Some(expected), other) => KeyboardFocusVerdict::Drifted {
                expected,
                actual: other,
            },
            (None, Some(pid)) => KeyboardFocusVerdict::OnTarget(pid),
            (None, None) => KeyboardFocusVerdict::Unknown,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- FocusGuard key & command guarding ----

    #[test]
    fn return_enter_space_and_terminal_chords_are_guarded() {
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "return".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "enter".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "cmd".into(),
            "return".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "space".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "spacebar".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Hold(
            "return".into()
        )));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "tab".into()
        ])));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "cmd".into(),
            "s".into()
        ])));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Release(
            "return".into()
        )));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "control".into(),
            "m".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "ctrl".into(),
            "j".into()
        ])));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Press(vec![
            "m".into()
        ])));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "hello world".into()
        )));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "done\n".into()
        )));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "a\r\nb".into()
        )));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "x\u{2028}".into()
        )));
        assert!(FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "x\u{0003}".into()
        )));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Type(
            "hello".into()
        )));
        assert!(!FocusGuard::<u32>::guards_input(&FocusInput::Other));
    }

    #[test]
    fn guards_action_command_variants() {
        assert!(FocusGuard::<u32>::guards_action(&ActionCommand::Press {
            combo: "cmd+return".into()
        }));
        assert!(FocusGuard::<u32>::guards_action(&ActionCommand::Press {
            combo: "ctrl+j".into()
        }));
        assert!(!FocusGuard::<u32>::guards_action(&ActionCommand::Press {
            combo: "cmd+s".into()
        }));
        assert!(FocusGuard::<u32>::guards_action(&ActionCommand::Type {
            text: "hi there".into()
        }));
        assert!(FocusGuard::<u32>::guards_action(
            &ActionCommand::TypeElement {
                id: 1,
                text: "line1\nline2".into()
            }
        ));
        assert!(!FocusGuard::<u32>::guards_action(&ActionCommand::Type {
            text: "singleword".into()
        }));
        assert!(!FocusGuard::<u32>::guards_action(&ActionCommand::Wait {
            ms: 100
        }));
    }

    #[test]
    fn parse_key_combo_handles_trailing_plus_and_invalid() {
        assert_eq!(parse_key_combo("cmd++"), Some(vec!["cmd", "+"]));
        assert_eq!(parse_key_combo("ctrl + m"), Some(vec!["control", "m"]));
        assert_eq!(parse_key_combo("+"), None);
        assert_eq!(parse_key_combo(""), None);
        assert_eq!(parse_key_combo("cmd+notakey"), None);
    }

    // ---- FocusGuard read history & allows ----

    #[test]
    fn no_read_yet_allows_anything() {
        let g = FocusGuard::<u32>::new();
        assert!(g.allows(Some(&1), 10.0, None));
        assert!(g.allows(None, 10.0, None));
    }

    #[test]
    fn popups_own_menu_is_allowed_with_its_opener() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(2), 9.0);
        g.record(Some(5), 11.0);
        assert!(!g.allows(Some(&5), 10.0, None));
        assert!(g.allows(Some(&5), 10.0, Some(&2)));
        assert!(!g.allows(Some(&5), 10.0, Some(&3)));
        g.record(Some(7), 12.0);
        assert!(!g.allows(Some(&5), 10.0, Some(&2)));
    }

    #[test]
    fn same_container_since_planned_frame_is_allowed() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 9.0);
        g.record(Some(1), 11.0);
        assert!(g.allows(Some(&1), 10.0, None));
    }

    #[test]
    fn dialog_read_after_planned_frame_is_refused() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 9.0);
        g.record(Some(2), 11.0);
        assert!(!g.allows(Some(&2), 10.0, None));
        assert!(!g.allows(Some(&1), 10.0, None));
    }

    #[test]
    fn dialog_opening_after_line_arrived_is_refused() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 9.0);
        g.record(Some(1), 11.0);
        assert!(!g.allows(Some(&2), 10.0, None));
    }

    #[test]
    fn dialog_already_open_on_planned_frame_is_allowed() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 3.0);
        g.record(Some(2), 5.0);
        g.record(Some(2), 9.0);
        g.record(Some(2), 11.0);
        let ts: Vec<f64> = g.candidates(10.0).iter().map(|r| r.t).collect();
        assert_eq!(ts, vec![5.0, 9.0, 11.0]);
        assert!(g.allows(Some(&2), 10.0, None));
        assert_eq!(g.last_read_at_or_before(10.0).map(|r| r.t), Some(9.0));
    }

    #[test]
    fn read_before_unsent_read_counts_too() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 8.0);
        g.record(Some(2), 9.0);
        assert!(!g.allows(Some(&2), 10.0, None));
    }

    #[test]
    fn unreadable_fresh_focus_is_refused_after_recorded_container() {
        let mut g = FocusGuard::<u32>::new();
        g.record(Some(1), 9.0);
        assert!(!g.allows(None, 10.0, None));
    }

    #[test]
    fn only_newest_reads_are_kept() {
        let mut g = FocusGuard::<u32>::with_capacity(3);
        for t in 0..5u32 {
            g.record(Some(t), f64::from(t));
        }
        let ts: Vec<f64> = g.reads().iter().map(|r| r.t).collect();
        assert_eq!(ts, vec![2.0, 3.0, 4.0]);
        assert_eq!(g.candidates(-1.0).len(), 3);
    }

    // ---- Container walk & FieldFocus ----

    #[derive(Clone)]
    struct TestNode {
        role: &'static str,
        subrole: &'static str,
        parent: Option<usize>,
    }

    struct Tree {
        nodes: Vec<TestNode>,
    }

    impl Tree {
        fn new() -> Self {
            Self { nodes: Vec::new() }
        }

        fn add(
            &mut self,
            role: &'static str,
            subrole: &'static str,
            parent: Option<usize>,
        ) -> usize {
            let id = self.nodes.len();
            self.nodes.push(TestNode {
                role,
                subrole,
                parent,
            });
            id
        }

        fn container(&self, id: usize) -> Option<usize> {
            FocusGuard::<usize>::container_of(
                id,
                |&n| self.nodes[n].parent,
                |&n| self.nodes[n].role,
                |&n| self.nodes[n].subrole,
                DEFAULT_CONTAINER_WALK_LIMIT,
            )
        }
    }

    #[test]
    fn container_walk_finds_nearest_sheet_dialog_menu_or_window() {
        let mut tree = Tree::new();
        let app = tree.add("AXApplication", "", None);
        let window = tree.add("AXWindow", "AXStandardWindow", Some(app));
        let group = tree.add("AXGroup", "", Some(window));
        let field = tree.add("AXTextField", "", Some(group));
        assert_eq!(tree.container(field), Some(window));

        let sheet = tree.add("AXSheet", "", Some(window));
        let ok = tree.add("AXButton", "", Some(sheet));
        assert_eq!(tree.container(ok), Some(sheet));

        let alert = tree.add("AXWindow", "AXDialog", Some(app));
        let alert_btn = tree.add("AXButton", "", Some(alert));
        assert_eq!(tree.container(alert_btn), Some(alert));

        let menu = tree.add("AXMenu", "", Some(window));
        let menu_item = tree.add("AXMenuItem", "", Some(menu));
        assert_eq!(tree.container(menu_item), Some(menu));

        let web = tree.add("AXWebArea", "", Some(window));
        let web_dialog = tree.add("AXGroup", "AXApplicationDialog", Some(web));
        let web_btn = tree.add("AXButton", "", Some(web_dialog));
        assert_eq!(tree.container(web_btn), Some(web_dialog));

        // Sheet, alert, or window holding focus itself is its own container.
        assert_eq!(tree.container(sheet), Some(sheet));
        assert_eq!(tree.container(alert), Some(alert));
        assert_eq!(tree.container(window), Some(window));

        // Direct child of AXApplication has no container.
        let orphan = tree.add("AXButton", "", Some(app));
        assert_eq!(tree.container(orphan), None);
    }

    #[test]
    fn field_focus_distinguishes_in_field_other_window_and_blocked() {
        let mut tree = Tree::new();
        let app = tree.add("AXApplication", "", None);
        let win = tree.add("AXWindow", "AXStandardWindow", Some(app));
        let group = tree.add("AXGroup", "", Some(win));
        let field = tree.add("AXTextField", "", Some(group));
        let other = tree.add("AXTextField", "", Some(win));

        let eval = |tree: &Tree,
                    focused: Option<usize>,
                    target: usize,
                    windows: &[(usize, usize)],
                    deep: &[usize]| {
            FocusGuard::<usize>::field_focus(
                focused.as_ref(),
                &target,
                |&n| {
                    if deep.contains(&n) {
                        None
                    } else {
                        tree.container(n)
                    }
                },
                |&n| windows.iter().find(|&&(k, _)| k == n).map(|&(_, w)| w),
                |&n| tree.nodes[n].role,
                |&n| tree.nodes[n].subrole,
                |&a, &b| a == b,
            )
        };

        assert_eq!(
            eval(&tree, Some(field), field, &[], &[]),
            FieldFocus::InField
        );
        assert_eq!(
            eval(&tree, Some(other), field, &[], &[]),
            FieldFocus::InField
        );
        assert_eq!(eval(&tree, None, field, &[], &[]), FieldFocus::InField);

        // Sheet on the field's window or alert window blocks typing.
        let sheet = tree.add("AXSheet", "", Some(win));
        let delete = tree.add("AXButton", "", Some(sheet));
        assert_eq!(
            eval(&tree, Some(delete), field, &[], &[]),
            FieldFocus::Blocked
        );

        let alert = tree.add("AXWindow", "AXDialog", Some(app));
        let alert_btn = tree.add("AXButton", "", Some(alert));
        assert_eq!(
            eval(&tree, Some(alert_btn), field, &[], &[]),
            FieldFocus::Blocked
        );

        // Another ordinary window -> OtherWindow.
        let win2 = tree.add("AXWindow", "AXStandardWindow", Some(app));
        let other_win_field = tree.add("AXTextField", "", Some(win2));
        assert_eq!(
            eval(&tree, Some(other_win_field), field, &[], &[]),
            FieldFocus::OtherWindow
        );

        // Autocomplete menu of the field's own window is InField; menu of another window is Blocked.
        let menu = tree.add("AXMenu", "", Some(win));
        let item = tree.add("AXMenuItem", "", Some(menu));
        assert_eq!(
            eval(&tree, Some(item), field, &[(item, win), (field, win)], &[]),
            FieldFocus::InField
        );
        assert_eq!(
            eval(&tree, Some(item), field, &[(item, win2), (field, win)], &[]),
            FieldFocus::Blocked
        );

        // Deep web field falls back to its window; if window is also unreadable, InField.
        assert_eq!(
            eval(&tree, Some(delete), field, &[(field, win)], &[field]),
            FieldFocus::Blocked
        );
        assert_eq!(
            eval(&tree, Some(delete), field, &[], &[field]),
            FieldFocus::InField
        );
    }

    // ---- FrontApp / WindowFrontApp refocusing ----

    struct FakeFront {
        front_pid: Option<u32>,
        front_win: Option<WindowHandle>,
        alive_wins: Vec<WindowHandle>,
        click_win: Option<WindowHandle>,
        transient: Option<TransientKind>,
        activate_accepts: bool,
        activate_obeys: bool,
        open_succeeds: bool,
        activated_pids: Vec<u32>,
        activated_wins: Vec<WindowHandle>,
        opened_pids: Vec<u32>,
    }

    impl FakeFront {
        fn new(pid: u32) -> Self {
            let win = WindowHandle::new(10, pid);
            Self {
                front_pid: Some(pid),
                front_win: Some(win),
                alive_wins: vec![win],
                click_win: Some(win),
                transient: None,
                activate_accepts: true,
                activate_obeys: true,
                open_succeeds: false,
                activated_pids: Vec::new(),
                activated_wins: Vec::new(),
                opened_pids: Vec::new(),
            }
        }
    }

    impl FrontApp for FakeFront {
        fn front_pid(&self) -> Option<u32> {
            self.front_pid
        }

        fn activate(&mut self, pid: u32) -> bool {
            self.activated_pids.push(pid);
            if self.activate_obeys {
                self.front_pid = Some(pid);
            }
            self.activate_accepts
        }

        fn open_app(&mut self, pid: u32) -> bool {
            self.opened_pids.push(pid);
            if self.open_succeeds {
                self.front_pid = Some(pid);
                if let Some(&w) = self.alive_wins.iter().find(|w| w.pid == pid) {
                    self.front_win = Some(w);
                }
            }
            self.open_succeeds
        }

        fn bundle_id(&self, _pid: u32) -> Option<String> {
            Some("com.example.app".into())
        }

        fn app_name(&self, pid: u32) -> Option<String> {
            Some(format!("App {pid}"))
        }

        fn transient_front(&self) -> Option<TransientKind> {
            self.transient
        }
    }

    impl WindowFrontApp for FakeFront {
        fn window_at(&self, _x: f64, _y: f64) -> Option<WindowHandle> {
            self.click_win
        }

        fn front_window(&self) -> Option<WindowHandle> {
            self.front_win
        }

        fn window_alive(&self, win: WindowHandle) -> bool {
            self.alive_wins.contains(&win)
        }

        fn activate_window(&mut self, win: WindowHandle) -> bool {
            self.activated_wins.push(win);
            if !self.window_alive(win) {
                return false;
            }
            if self.activate_obeys {
                self.front_win = Some(win);
                self.front_pid = Some(win.pid);
            }
            self.activate_accepts
        }

        fn window_title(&self, win: WindowHandle) -> Option<String> {
            self.window_alive(win).then(|| "Main".into())
        }
    }

    #[test]
    fn bring_to_front_covers_already_activate_open_and_failure() {
        let mut front = FakeFront::new(100);
        let mut sleeps = 0usize;
        assert_eq!(
            bring_to_front(&mut front, 100, 0.2, 0.05, |_| sleeps += 1),
            Some(RefocusMethod::Already)
        );
        assert_eq!(sleeps, 0);

        // User switched to terminal (200); activate brings 100 back.
        front.front_pid = Some(200);
        assert_eq!(
            bring_to_front(&mut front, 100, 0.2, 0.05, |_| sleeps += 1),
            Some(RefocusMethod::Activate)
        );
        assert_eq!(front.activated_pids, vec![100]);
        assert!(front.opened_pids.is_empty());

        // Activation ignored, fallback open_app brings 100 back.
        front.front_pid = Some(200);
        front.activate_obeys = false;
        front.open_succeeds = true;
        assert_eq!(
            bring_to_front(&mut front, 100, 0.1, 0.05, |_| {}),
            Some(RefocusMethod::Open)
        );
        assert_eq!(front.opened_pids, vec![100]);

        // Both fail -> None (fails closed).
        front.front_pid = Some(200);
        front.open_succeeds = false;
        assert_eq!(bring_to_front(&mut front, 100, 0.1, 0.05, |_| {}), None);
    }

    #[test]
    fn bring_window_to_front_checks_liveness_and_fallback() {
        let target = WindowHandle::new(10, 100);
        let other = WindowHandle::new(20, 200);
        let mut front = FakeFront::new(100);

        // Already front.
        assert_eq!(
            bring_window_to_front(&mut front, target, 0.1, 0.05, |_| {}),
            Some(RefocusMethod::Already)
        );

        // Dead window fails closed immediately without activating.
        front.front_win = Some(other);
        front.alive_wins.clear();
        assert_eq!(
            bring_window_to_front(&mut front, target, 0.1, 0.05, |_| {}),
            None
        );
        assert!(front.activated_wins.is_empty());

        // Alive window activated back.
        front.alive_wins.push(target);
        assert_eq!(
            bring_window_to_front(&mut front, target, 0.1, 0.05, |_| {}),
            Some(RefocusMethod::Activate)
        );

        // Activation fails, open_app fallback succeeds.
        front.front_win = Some(other);
        front.activate_obeys = false;
        front.open_succeeds = true;
        assert_eq!(
            bring_window_to_front(&mut front, target, 0.1, 0.05, |_| {}),
            Some(RefocusMethod::Open)
        );
    }

    // ---- Win32 & macOS classifiers / parsers ----

    #[test]
    fn win32_transient_and_app_window_classification() {
        let normal = Win32WindowSnapshot {
            class_name: "Notepad",
            gui_thread_flags: 0,
            style: WS_CAPTION,
            ex_style: 0,
            has_owner: false,
            pid: Some(42),
            exe_name: Some(r"C:\Windows\System32\Notepad.exe"),
        };
        assert_eq!(classify_win32_transient(&normal), None);
        assert!(is_win32_app_window(&normal));

        let menu_mode = Win32WindowSnapshot {
            gui_thread_flags: GUI_INMENUMODE,
            ..normal
        };
        assert_eq!(
            classify_win32_transient(&menu_mode),
            Some(TransientKind::Menu)
        );

        let menu_class = Win32WindowSnapshot {
            class_name: WIN32_MENU_CLASS,
            ..normal
        };
        assert_eq!(
            classify_win32_transient(&menu_class),
            Some(TransientKind::Menu)
        );
        assert!(!is_win32_app_window(&menu_class));

        let start_search = Win32WindowSnapshot {
            exe_name: Some("SearchHost.exe"),
            ..normal
        };
        assert_eq!(
            classify_win32_transient(&start_search),
            Some(TransientKind::Search)
        );
        assert!(!is_win32_app_window(&start_search));

        let owned_popup = Win32WindowSnapshot {
            style: WS_POPUP,
            has_owner: true,
            ..normal
        };
        assert_eq!(
            classify_win32_transient(&owned_popup),
            Some(TransientKind::Popup)
        );
        assert!(!is_win32_app_window(&owned_popup));

        // Dialog has WS_CAPTION -> not a transient popup, valid app window.
        let dialog = Win32WindowSnapshot {
            style: WS_POPUP | WS_CAPTION,
            has_owner: true,
            ..normal
        };
        assert_eq!(classify_win32_transient(&dialog), None);
        assert!(is_win32_app_window(&dialog));

        // Taskbar is not an app window.
        let taskbar = Win32WindowSnapshot {
            class_name: "Shell_TrayWnd",
            ..normal
        };
        assert!(!is_win32_app_window(&taskbar));
    }

    #[test]
    fn mac_quartz_and_lsappinfo_parsers() {
        assert_eq!(
            parse_lsappinfo_pid("\"pid\" = 4321\n\"ASN\" = 0x0-0x1"),
            Some(4321)
        );
        assert_eq!(
            parse_lsappinfo_bundle_id("\"CFBundleIdentifier\"=\"com.apple.Safari\""),
            Some("com.apple.Safari".into())
        );
        assert_eq!(
            parse_lsappinfo_bundle_id("\"CFBundleIdentifier\"=\"-malicious\""),
            None
        );
        assert_eq!(
            parse_lsappinfo_bundle_id("\"CFBundleIdentifier\"=NULL"),
            None
        );
        assert_eq!(
            parse_lsappinfo_display_name("\"LSDisplayName\"=\"My\u{0007} App\""),
            Some("My App".into())
        );

        let rows = vec![
            QuartzWindowRow {
                window_id: 1,
                owner_pid: 10,
                layer: 25, // menu bar / status overlay
                alpha: 1.0,
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 24.0,
                title: None,
            },
            QuartzWindowRow {
                window_id: 2,
                owner_pid: 20,
                layer: 0,
                alpha: 1.0,
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
                title: Some("Spotlight".into()),
            },
            QuartzWindowRow {
                window_id: 3,
                owner_pid: 30,
                layer: 0,
                alpha: 1.0,
                x: 0.0,
                y: 0.0,
                width: 1200.0,
                height: 900.0,
                title: Some("Editor".into()),
            },
        ];

        // Menu bar layer -> None.
        assert_eq!(quartz_window_at(&rows, 50.0, 10.0, |_| None), None);
        // Spotlight bundle -> None.
        assert_eq!(
            quartz_window_at(&rows, 200.0, 200.0, |pid| {
                (pid == 20).then(|| "com.apple.Spotlight".into())
            }),
            None
        );
        // Point outside Spotlight lands on Editor.
        assert_eq!(
            quartz_window_at(&rows, 900.0, 700.0, |_| None),
            Some(WindowHandle::new(3, 30))
        );
        assert_eq!(
            quartz_front_window(&rows, 30),
            Some(WindowHandle::new(3, 30))
        );
    }

    // ---- SelfClickGuard ----

    #[test]
    fn self_click_and_keyboard_guard_blocks_self_and_drift() {
        let guard = SelfClickGuard::new(500)
            .with_protected_pid(600)
            .with_protected_window(999);

        let mut front = FakeFront::new(100);
        // Click on normal external window -> Allowed.
        assert_eq!(
            guard.check_click_target(&front, 50.0, 50.0),
            ClickTargetVerdict::Allowed(WindowHandle::new(10, 100))
        );

        // Click on own PID -> SelfTarget.
        front.click_win = Some(WindowHandle::new(55, 500));
        assert_eq!(
            guard.check_click_target(&front, 50.0, 50.0),
            ClickTargetVerdict::SelfTarget(WindowHandle::new(55, 500))
        );

        // Click on protected overlay window of another PID -> SelfTarget.
        front.click_win = Some(WindowHandle::new(999, 100));
        assert_eq!(
            guard.check_click_target(&front, 50.0, 50.0),
            ClickTargetVerdict::SelfTarget(WindowHandle::new(999, 100))
        );

        // Click on taskbar/desktop -> NonAppSurface.
        front.click_win = None;
        assert_eq!(
            guard.check_click_target(&front, 50.0, 50.0),
            ClickTargetVerdict::NonAppSurface
        );

        // Keyboard focus checks.
        assert_eq!(
            guard.check_keyboard_target(&front, Some(100)),
            KeyboardFocusVerdict::OnTarget(100)
        );
        front.front_pid = Some(600);
        assert_eq!(
            guard.check_keyboard_target(&front, Some(100)),
            KeyboardFocusVerdict::SelfFocused(600)
        );
        front.front_pid = Some(777);
        assert_eq!(
            guard.check_keyboard_target(&front, Some(100)),
            KeyboardFocusVerdict::Drifted {
                expected: 100,
                actual: Some(777)
            }
        );
        front.transient = Some(TransientKind::Popup);
        assert_eq!(
            guard.check_keyboard_target(&front, Some(100)),
            KeyboardFocusVerdict::TransientSurface(TransientKind::Popup)
        );
    }
}
