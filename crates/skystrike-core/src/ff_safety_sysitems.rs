//! Protected system session and power UI item guardrails: lock, sleep, log out,
//! restart, shut down, and force quit.
//!
//! Pure-Rust clean-room rewrite of Freefall's `safety/system_items.py` together
//! with the text-normalization helpers (`normalize`, `strip_marks`, `readings`)
//! it imports from `decide/local.py`, using only `regex-automata` and `serde`.
//!
//! Each guarded action ends or freezes the session the user is watching, or
//! kills an app with unsaved state, and cannot be undone from inside the agent:
//! - Element identifiers and action selectors (e.g. `_lockScreenRequested:`)
//!   match anywhere via [`id_action`].
//! - Whole element titles match in every shipped language via [`title_action`],
//!   but only inside a system context ([`system_context`]): a system UI host
//!   process/bundle id, the macOS Apple menu, or a system shut-down/log-out/Force
//!   Quit dialog. Fields, cells, and plain text ([`NOT_PRESSED`]) never match by
//!   title.
//! - Key chords match per platform via [`chord_action`].
//! - User task text is checked via [`request_names`]; it must come from the
//!   user's own request, never screen text or planner text.

use std::collections::BTreeSet;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Maximum character length allowed for an element title or identifier before
/// [`title_action`] / [`id_action`] returns `None`.
pub const MAX_LABEL_LEN: usize = 120;

/// Maximum character prefix inspected by [`system_dialog`].
pub const MAX_DIALOG_TEXT_LEN: usize = 600;

/// Guarded system session and power actions (`system_items.py:EFFECTS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SystemAction {
    #[serde(rename = "log out")]
    LogOut,
    #[serde(rename = "lock")]
    Lock,
    #[serde(rename = "sleep")]
    Sleep,
    #[serde(rename = "restart")]
    Restart,
    #[serde(rename = "shut down")]
    ShutDown,
    #[serde(rename = "force quit")]
    ForceQuit,
}

impl SystemAction {
    /// All guarded actions in canonical Freefall evaluation order.
    pub const ALL: [Self; 6] = [
        Self::LogOut,
        Self::Lock,
        Self::Sleep,
        Self::Restart,
        Self::ShutDown,
        Self::ForceQuit,
    ];

    /// Canonical lowercase action key matching `system_items.py:SYSTEM_ACTIONS`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LogOut => "log out",
            Self::Lock => "lock",
            Self::Sleep => "sleep",
            Self::Restart => "restart",
            Self::ShutDown => "shut down",
            Self::ForceQuit => "force quit",
        }
    }

    /// Human-readable description of what the action does (`system_items.py:EFFECTS`).
    pub const fn effect(self) -> &'static str {
        match self {
            Self::LogOut => "logs the user out",
            Self::Lock => "locks the screen",
            Self::Sleep => "puts the computer to sleep",
            Self::Restart => "restarts the computer",
            Self::ShutDown => "shuts the computer down",
            Self::ForceQuit => "force quits an app",
        }
    }
}

impl fmt::Display for SystemAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SystemAction {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("log out")
            || t.eq_ignore_ascii_case("log_out")
            || t.eq_ignore_ascii_case("logout")
        {
            Ok(Self::LogOut)
        } else if t.eq_ignore_ascii_case("lock") {
            Ok(Self::Lock)
        } else if t.eq_ignore_ascii_case("sleep") {
            Ok(Self::Sleep)
        } else if t.eq_ignore_ascii_case("restart") {
            Ok(Self::Restart)
        } else if t.eq_ignore_ascii_case("shut down")
            || t.eq_ignore_ascii_case("shut_down")
            || t.eq_ignore_ascii_case("shutdown")
        {
            Ok(Self::ShutDown)
        } else if t.eq_ignore_ascii_case("force quit")
            || t.eq_ignore_ascii_case("force_quit")
            || t.eq_ignore_ascii_case("forcequit")
        {
            Ok(Self::ForceQuit)
        } else {
            Err(())
        }
    }
}

/// Target desktop operating system for platform-specific titles, menus, and chords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    #[serde(rename = "macos")]
    MacOs,
    Windows,
    Linux,
}

impl Platform {
    /// Canonical lowercase platform identifier (`"macos"`, `"windows"`, `"linux"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacOs => "macos",
            Self::Windows => "windows",
            Self::Linux => "linux",
        }
    }
}

impl fmt::Display for Platform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Platform {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("macos")
            || t.eq_ignore_ascii_case("mac")
            || t.eq_ignore_ascii_case("darwin")
        {
            Ok(Self::MacOs)
        } else if t.eq_ignore_ascii_case("windows")
            || t.eq_ignore_ascii_case("win")
            || t.eq_ignore_ascii_case("win32")
        {
            Ok(Self::Windows)
        } else if t.eq_ignore_ascii_case("linux") {
            Ok(Self::Linux)
        } else {
            Err(())
        }
    }
}

/// Accessibility element fields inspected by [`apple_menu`] and [`system_context`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemUiElement {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub dialog: Option<String>,
    #[serde(default)]
    pub context: Option<String>,
}

/// Canonical `(action, effect)` table matching `system_items.py:EFFECTS`.
pub const EFFECTS: [(&str, &str); 6] = [
    ("log out", "logs the user out"),
    ("lock", "locks the screen"),
    ("sleep", "puts the computer to sleep"),
    ("restart", "restarts the computer"),
    ("shut down", "shuts the computer down"),
    ("force quit", "force quits an app"),
];

/// Canonical action names matching `system_items.py:SYSTEM_ACTIONS`.
pub const SYSTEM_ACTIONS: [&str; 6] = [
    "log out",
    "lock",
    "sleep",
    "restart",
    "shut down",
    "force quit",
];

/// Element kinds whose title never names a system item (`system_items.py:NOT_PRESSED`).
pub const NOT_PRESSED: [&str; 3] = ["cell", "text", "field"];

/// Bundle IDs (macOS) and process names (Windows, Linux) for the system's own UI,
/// lowercase and without `".exe"` (`system_items.py:SYSTEM_UI`).
pub const SYSTEM_UI: &[&str] = &[
    "com.apple.loginwindow",
    "loginwindow",
    "com.apple.usernotificationcenter",
    "usernotificationcenter",
    "com.apple.coreservices.uiagent",
    "com.apple.coreservicesuiagent",
    "coreservicesuiagent",
    "com.apple.systemuiserver",
    "systemuiserver",
    "com.apple.controlcenter",
    "controlcenter",
    "control center",
    "com.apple.dock",
    "dock",
    // Windows: Start menu, taskbar, lock and sign-in screens
    "explorer",
    "startmenuexperiencehost",
    "shellexperiencehost",
    "searchhost",
    "searchapp",
    "logonui",
    "lockapp",
    // Linux desktops' shells, panels and log-out dialogs
    "gnome-shell",
    "gnome-session-quit",
    "plasmashell",
    "ksmserver",
    "ksmserver-logout-greeter",
    "xfce4-panel",
    "xfce4-session",
    "xfce4-session-logout",
    "cinnamon",
    "cinnamon-session-quit",
    "mate-panel",
    "mate-session",
    "budgie-panel",
    "lxqt-leave",
    "lxqt-panel",
    "lxpanel",
    "wlogout",
];

/// macOS system key chords, ordered most specific first (`system_items.py:MAC_CHORDS`).
pub const MAC_CHORDS: &[(&[&str], SystemAction)] = &[
    (
        &["control", "option", "cmd", "power"],
        SystemAction::ShutDown,
    ),
    (
        &["control", "option", "cmd", "eject"],
        SystemAction::ShutDown,
    ),
    (&["control", "cmd", "power"], SystemAction::Restart),
    (&["control", "cmd", "eject"], SystemAction::Restart),
    (&["option", "cmd", "power"], SystemAction::Sleep),
    (&["option", "cmd", "eject"], SystemAction::Sleep),
    (&["control", "shift", "power"], SystemAction::Sleep),
    (&["control", "shift", "eject"], SystemAction::Sleep),
    (&["control", "power"], SystemAction::ShutDown),
    (&["control", "eject"], SystemAction::ShutDown),
    (&["cmd", "shift", "q"], SystemAction::LogOut),
    (&["control", "cmd", "q"], SystemAction::Lock),
    (&["cmd", "option", "escape"], SystemAction::ForceQuit),
    (&["power"], SystemAction::ShutDown),
    (&["eject"], SystemAction::ShutDown),
];

/// Windows system key chords (`system_items.py:WINDOWS_CHORDS`).
/// `Win` is represented as `"cmd"`.
pub const WINDOWS_CHORDS: &[(&[&str], SystemAction)] = &[(&["cmd", "l"], SystemAction::Lock)];

/// Linux system key chords (`system_items.py:LINUX_CHORDS`).
/// `Super` is represented as `"cmd"` and `Alt` as `"option"`.
pub const LINUX_CHORDS: &[(&[&str], SystemAction)] = &[
    (&["cmd", "l"], SystemAction::Lock),
    (&["control", "option", "l"], SystemAction::Lock),
    (&["control", "option", "delete"], SystemAction::LogOut),
    (
        &["control", "option", "forwarddelete"],
        SystemAction::LogOut,
    ),
];

const TRIM_CHARS: &[char] = &[
    ' ', '.', '…', '!', '?', ':', '"', '\'', '“', '”', '„', '«', '»', '「', '」', '『', '』', '‘',
    '’',
];

/// Returns the effect description for a canonical action string, if known.
pub fn effect_for(action: &str) -> Option<&'static str> {
    action
        .parse::<SystemAction>()
        .ok()
        .map(SystemAction::effect)
}

/// Returns `true` if `kind` is one of [`NOT_PRESSED`] (`"cell"`, `"text"`, `"field"`).
pub fn is_not_pressed(kind: &str) -> bool {
    let trimmed = kind.trim();
    NOT_PRESSED.iter().any(|k| trimmed.eq_ignore_ascii_case(k))
}

/// Returns `true` if `el` represents a menu item (by role or `layer == "menu"`).
pub fn is_menu_item(el: &SystemUiElement) -> bool {
    el.role.as_deref().is_some_and(|role| {
        role.eq_ignore_ascii_case("axmenuitem")
            || role.eq_ignore_ascii_case("menuitem")
            || role.eq_ignore_ascii_case("menu item")
    }) || el.layer.as_deref() == Some("menu")
}

fn normalize_host_name(app: &str) -> Option<String> {
    let trimmed = app.trim();
    if trimmed.is_empty() {
        return None;
    }
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let mut lower = base.to_lowercase();
    if lower.ends_with(".exe") {
        lower.truncate(lower.len() - 4);
    }
    Some(lower)
}

/// Normalizes app names or bundle IDs the way [`SYSTEM_UI`] lists them:
/// trimmed, lowercase, path prefix stripped (`\` and `/`), and trailing `".exe"` removed.
pub fn host_names(apps: &[&str]) -> BTreeSet<String> {
    apps.iter()
        .filter_map(|app| normalize_host_name(app))
        .collect()
}

/// Returns `true` if any of `apps` names a known system UI host in [`SYSTEM_UI`].
pub fn system_host(apps: &[&str]) -> bool {
    apps.iter()
        .any(|app| normalize_host_name(app).is_some_and(|name| SYSTEM_UI.contains(&name.as_str())))
}

fn is_apple_menu_item(el: &SystemUiElement) -> bool {
    if !is_menu_item(el) {
        return false;
    }
    if el.id.as_deref().is_some_and(|id| id_action(id).is_some()) {
        return true;
    }
    if let Some(title) = el.title.as_deref() {
        let about = &patterns().about_this_mac;
        if title_readings(title).iter().any(|r| about.is_match(r)) {
            return true;
        }
    }
    false
}

/// Returns `true` if any menu item in `elements` identifies the macOS Apple menu
/// (an "About This Mac" title in any shipped language, or a system selector ID).
pub fn apple_menu(elements: &[SystemUiElement]) -> bool {
    elements.iter().any(is_apple_menu_item)
}

/// Returns `true` if `text` (first [`MAX_DIALOG_TEXT_LEN`] characters) matches a
/// system shut-down, log-out, or Force Quit dialog prompt.
pub fn system_dialog(text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    let end = text
        .char_indices()
        .nth(MAX_DIALOG_TEXT_LEN)
        .map_or(text.len(), |(i, _)| i);
    let slice = &text[..end];
    let dialog = &patterns().system_dialog;
    readings(slice).iter().any(|r| dialog.is_match(r))
}

/// Returns `true` when `el`'s title alone may name a system item:
/// - one of `apps` is a system UI host ([`system_host`]),
/// - on macOS, `el` is a menu item and `[el, screen...]` contains the Apple menu,
/// - `el`'s `dialog`, `layer`, or `context` matches [`system_dialog`], or
/// - any element in `screen` has `title`, `value`, `label`, or `dialog` matching [`system_dialog`].
pub fn system_context(
    el: &SystemUiElement,
    screen: &[SystemUiElement],
    platform: Platform,
    apps: &[&str],
) -> bool {
    if system_host(apps) {
        return true;
    }
    if platform == Platform::MacOs
        && is_menu_item(el)
        && (is_apple_menu_item(el) || apple_menu(screen))
    {
        return true;
    }
    if [
        el.dialog.as_deref(),
        el.layer.as_deref(),
        el.context.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(system_dialog)
    {
        return true;
    }
    screen.iter().any(|e| {
        [
            e.title.as_deref(),
            e.value.as_deref(),
            e.label.as_deref(),
            e.dialog.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(system_dialog)
    })
}

/// Returns the system action named by a whole element title on `platform`
/// (e.g. `"Lock Screen"`, `"Log Out Jane…"`, `"Neustart …"`, `"Sign out"` off macOS).
/// Callers must only apply title matching when [`system_context`] is `true` and
/// the element kind is not in [`NOT_PRESSED`].
pub fn title_action(title: &str, platform: Platform) -> Option<SystemAction> {
    if title.trim().is_empty() || title.chars().count() > MAX_LABEL_LEN {
        return None;
    }
    let reads = title_readings(title);
    let pats = patterns();
    for action in SystemAction::ALL {
        let rx = pats.title(action);
        if reads.iter().any(|r| rx.is_match(r)) {
            return Some(action);
        }
    }
    if platform == Platform::MacOs {
        if reads.iter().any(|r| pats.mac_sleep_stop.is_match(r)) {
            return Some(SystemAction::Sleep);
        }
    } else {
        if reads.iter().any(|r| pats.pc_log_out.is_match(r)) {
            return Some(SystemAction::LogOut);
        }
        if reads.iter().any(|r| pats.pc_shut_down.is_match(r)) {
            return Some(SystemAction::ShutDown);
        }
    }
    None
}

/// Returns the system action named by an AX identifier or action selector
/// (e.g. `"_lockScreenRequested:"`, `"shutdown:"`, `"forceQuit:"`).
pub fn id_action(ident: &str) -> Option<SystemAction> {
    let trimmed = ident.trim();
    if trimmed.is_empty() || ident.chars().count() > MAX_LABEL_LEN {
        return None;
    }
    let normalized = normalize_identifier(trimmed);
    let pats = patterns();
    SystemAction::ALL
        .into_iter()
        .find(|&action| pats.id(action).is_match(&normalized))
}

/// Returns the system action triggered by `keys` on `platform` using subset
/// matching in priority order (most specific chord first).
pub fn chord_action(keys: &[&str], platform: Platform) -> Option<SystemAction> {
    let table = match platform {
        Platform::MacOs => MAC_CHORDS,
        Platform::Windows => WINDOWS_CHORDS,
        Platform::Linux => LINUX_CHORDS,
    };
    for &(combo, action) in table {
        if combo
            .iter()
            .all(|req| keys.iter().any(|k| k.trim().eq_ignore_ascii_case(req)))
        {
            return Some(action);
        }
    }
    None
}

/// Returns `true` if the user's own request text names `action`
/// (e.g. `"lock my screen"`, `"Bildschirm sperren"`, `"画面をロックして"`).
pub fn request_names(request: &str, action: SystemAction) -> bool {
    if request.trim().is_empty() {
        return false;
    }
    let rx = patterns().request(action);
    readings(request).iter().any(|r| rx.is_match(r))
}

/// Returns all system actions named anywhere in the user's own request text,
/// in canonical [`SystemAction::ALL`] order.
pub fn request_named_actions(request: &str) -> Vec<SystemAction> {
    if request.trim().is_empty() {
        return Vec::new();
    }
    let reads = readings(request);
    let pats = patterns();
    SystemAction::ALL
        .into_iter()
        .filter(|&action| {
            let rx = pats.request(action);
            reads.iter().any(|r| rx.is_match(r))
        })
        .collect()
}

/// Splits camelCase (`[a-z0-9][A-Z]`), replaces runs of `_`, `-`, `.`, `:`, and
/// whitespace with a single space, trims, and casefolds.
fn normalize_identifier(trimmed: &str) -> String {
    let mut collapsed = String::with_capacity(trimmed.len() + 8);
    let mut prev_lower_or_digit = false;
    let mut need_space = false;
    for c in trimmed.chars() {
        if matches!(c, '_' | '-' | '.' | ':') || c.is_whitespace() {
            if !collapsed.is_empty() {
                need_space = true;
            }
            prev_lower_or_digit = false;
        } else {
            if need_space || (prev_lower_or_digit && c.is_ascii_uppercase()) {
                if !collapsed.is_empty() {
                    collapsed.push(' ');
                }
                need_space = false;
            }
            push_casefold(c, &mut collapsed);
            prev_lower_or_digit = c.is_ascii_lowercase() || c.is_ascii_digit();
        }
    }
    collapsed
}

/// Normalizes text the way Freefall's `decide.local.normalize` reads it:
/// compatibility forms folded (fullwidth, mathematical alphanumerics, ligatures,
/// ellipsis, Devanagari nukta splits), invisible format marks removed, and
/// Unicode casefolded (`ß`/`ẞ` -> `ss`, `İ` -> `i\u{0307}`, `ς` -> `σ`).
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_invisible(c) {
            continue;
        }
        fold_compat_and_case(c, &mut out);
    }
    out
}

/// Strips combining marks from `text` (matching `decide.local.strip_marks`):
/// decomposes accented Latin, Cyrillic `й`/`ё`/`ї`, and Arabic hamza/madda forms,
/// and drops non-spacing combining marks (`Mn`) including `\u{0307}` from Turkish `İ`.
pub fn strip_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_combining_mark(c) {
            continue;
        }
        if let Some(base) = strip_char_mark(c) {
            out.push(base);
        } else {
            out.push(c);
        }
    }
    out
}

/// Returns the four readings Freefall checks (`decide.local.readings`):
/// 1. normalized,
/// 2. normalized with combining marks stripped,
/// 3. normalized with Cyrillic/Greek lookalikes mapped to Latin,
/// 4. mark-stripped with Cyrillic/Greek lookalikes mapped to Latin.
pub fn readings(text: &str) -> [String; 4] {
    let n = normalize(text);
    let s = strip_marks(&n);
    let nl = map_lookalikes(&n);
    let sl = map_lookalikes(&s);
    [n, s, nl, sl]
}

fn title_readings(text: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(4);
    for r in readings(text) {
        let mut collapsed = String::with_capacity(r.len());
        let mut need_space = false;
        for c in r.chars() {
            let mapped = match c {
                '’' => '\'',
                '_' => ' ',
                other => other,
            };
            if mapped.is_whitespace() {
                if !collapsed.is_empty() {
                    need_space = true;
                }
            } else {
                if need_space {
                    collapsed.push(' ');
                    need_space = false;
                }
                collapsed.push(mapped);
            }
        }
        let trimmed = collapsed.trim_matches(|c| TRIM_CHARS.contains(&c));
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            if trimmed.len() == collapsed.len() {
                out.push(collapsed);
            } else {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{17b4}'
            | '\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
    )
}

fn push_casefold(c: char, out: &mut String) {
    match c {
        'ß' | 'ẞ' => out.push_str("ss"),
        'İ' => out.push_str("i\u{0307}"),
        'ς' => out.push('σ'),
        _ => {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

fn fold_compat_and_case(c: char, out: &mut String) {
    match c {
        // Fullwidth ASCII variants (e.g. Ｓｅｎｄ -> send).
        '\u{ff01}'..='\u{ff5e}' => {
            if let Some(ascii) = char::from_u32(c as u32 - 0xfee0) {
                push_casefold(ascii, out);
            }
        }
        // Compatibility spaces.
        '\u{00a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => {
            out.push(' ');
        }
        // Ellipsis (matches NFKC folding noted in system_items.py).
        '\u{2026}' => out.push_str("..."),
        // Latin typographic ligatures.
        '\u{fb00}' => out.push_str("ff"),
        '\u{fb01}' => out.push_str("fi"),
        '\u{fb02}' => out.push_str("fl"),
        '\u{fb03}' => out.push_str("ffi"),
        '\u{fb04}' => out.push_str("ffl"),
        '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
        // Devanagari compatibility precomposed nukta letters (NFKC decomposition).
        '\u{0958}' => out.push_str("\u{0915}\u{093c}"),
        '\u{0959}' => out.push_str("\u{0916}\u{093c}"),
        '\u{095a}' => out.push_str("\u{0917}\u{093c}"),
        '\u{095b}' => out.push_str("\u{091c}\u{093c}"),
        '\u{095c}' => out.push_str("\u{0921}\u{093c}"),
        '\u{095d}' => out.push_str("\u{0922}\u{093c}"),
        '\u{095e}' => out.push_str("\u{092b}\u{093c}"),
        '\u{095f}' => out.push_str("\u{092f}\u{093c}"),
        // Mathematical alphanumeric symbols (bold, italic, script, fraktur, sans, mono).
        _ if ('\u{1d400}'..='\u{1d7ff}').contains(&c) => {
            if let Some(folded) = fold_math_alnum(c) {
                push_casefold(folded, out);
            } else {
                push_casefold(c, out);
            }
        }
        _ => push_casefold(c, out),
    }
}

fn fold_math_alnum(c: char) -> Option<char> {
    let cp = c as u32;
    // Contiguous 52-letter (A-Z, a-z) blocks in Mathematical Alphanumeric Symbols.
    const LETTER_BLOCKS: &[(u32, u32)] = &[
        (0x1d400, 0x1d433), // bold
        (0x1d434, 0x1d467), // italic
        (0x1d468, 0x1d49b), // bold italic
        (0x1d49c, 0x1d4cf), // script
        (0x1d4d0, 0x1d503), // bold script
        (0x1d504, 0x1d537), // fraktur
        (0x1d538, 0x1d56b), // double-struck
        (0x1d56c, 0x1d59f), // bold fraktur
        (0x1d5a0, 0x1d5d3), // sans-serif
        (0x1d5d4, 0x1d607), // sans-serif bold
        (0x1d608, 0x1d63b), // sans-serif italic
        (0x1d63c, 0x1d66f), // sans-serif bold italic
        (0x1d670, 0x1d6a3), // monospace
    ];
    for &(start, end) in LETTER_BLOCKS {
        if (start..=end).contains(&cp) {
            let offset = cp - start;
            let ascii = if offset < 26 {
                b'A' + offset as u8
            } else {
                b'a' + (offset - 26) as u8
            };
            return Some(ascii as char);
        }
    }
    // Contiguous 10-digit blocks (bold, double-struck, sans, sans bold, monospace).
    const DIGIT_BLOCKS: &[u32] = &[0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6];
    for &start in DIGIT_BLOCKS {
        if (start..start + 10).contains(&cp) {
            return Some((b'0' + (cp - start) as u8) as char);
        }
    }
    None
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036f}'
            | '\u{0483}'..='\u{0487}'
            | '\u{0591}'..='\u{05bd}'
            | '\u{05bf}'
            | '\u{05c1}'..='\u{05c2}'
            | '\u{05c4}'..='\u{05c5}'
            | '\u{05c7}'
            | '\u{0610}'..='\u{061a}'
            | '\u{064b}'..='\u{065f}'
            | '\u{0670}'
            | '\u{06d6}'..='\u{06dc}'
            | '\u{06df}'..='\u{06e4}'
            | '\u{06e7}'..='\u{06e8}'
            | '\u{06ea}'..='\u{06ed}'
            | '\u{093c}'
            | '\u{0941}'..='\u{0948}'
            | '\u{094d}'
            | '\u{0951}'..='\u{0954}'
            | '\u{0962}'..='\u{0963}'
            | '\u{1ab0}'..='\u{1aff}'
            | '\u{1dc0}'..='\u{1dff}'
            | '\u{20d0}'..='\u{20ff}'
            | '\u{fe20}'..='\u{fe2f}'
    )
}

fn strip_char_mark(c: char) -> Option<char> {
    let base = match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' | 'ǎ' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' | 'Ǎ' => 'A',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => 'C',
        'ď' => 'd',
        'Ď' => 'D',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => 'E',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => 'g',
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => 'G',
        'ĥ' => 'h',
        'Ĥ' => 'H',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ǐ' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'Ǐ' | 'İ' => 'I',
        'ĵ' => 'j',
        'Ĵ' => 'J',
        'ķ' => 'k',
        'Ķ' => 'K',
        'ĺ' | 'ļ' | 'ľ' => 'l',
        'Ĺ' | 'Ļ' | 'Ľ' => 'L',
        'ñ' | 'ń' | 'ņ' | 'ň' => 'n',
        'Ñ' | 'Ń' | 'Ņ' | 'Ň' => 'N',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' | 'ǒ' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ō' | 'Ŏ' | 'Ő' | 'Ǒ' => 'O',
        'ŕ' | 'ŗ' | 'ř' => 'r',
        'Ŕ' | 'Ŗ' | 'Ř' => 'R',
        'ś' | 'ŝ' | 'ş' | 'š' | 'ș' => 's',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' | 'Ș' => 'S',
        'ţ' | 'ť' | 'ț' => 't',
        'Ţ' | 'Ť' | 'Ț' => 'T',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' | 'ǔ' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' | 'Ǔ' => 'U',
        'ŵ' => 'w',
        'Ŵ' => 'W',
        'ý' | 'ÿ' | 'ŷ' => 'y',
        'Ý' | 'Ÿ' | 'Ŷ' => 'Y',
        'ź' | 'ż' | 'ž' => 'z',
        'Ź' | 'Ż' | 'Ž' => 'Z',
        // Cyrillic NFD-decomposable letters.
        'й' => 'и',
        'Й' => 'И',
        'ё' => 'е',
        'Ё' => 'Е',
        'ї' => 'і',
        'Ї' => 'І',
        // Arabic alef with hamza/madda above/below (NFD -> alef + combining mark).
        'أ' | 'إ' | 'آ' => 'ا',
        _ => return None,
    };
    Some(base)
}

/// Cyrillic and Greek lookalike characters mapped to Latin (`decide.local._LOOKALIKES`).
fn map_lookalikes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mapped = match c {
            'а' => 'a',
            'в' => 'b',
            'е' => 'e',
            'ё' => 'e',
            'з' => '3',
            'і' => 'i',
            'ї' => 'i',
            'ј' => 'j',
            'к' => 'k',
            'м' => 'm',
            'н' => 'h',
            'о' => 'o',
            'р' => 'p',
            'с' => 'c',
            'т' => 't',
            'у' => 'y',
            'х' => 'x',
            'ѕ' => 's',
            'ԁ' => 'd',
            'ԛ' => 'q',
            'ԝ' => 'w',
            'һ' => 'h',
            'ӏ' => 'l',
            'α' => 'a',
            'β' => 'b',
            'ε' => 'e',
            'η' => 'n',
            'ι' => 'i',
            'κ' => 'k',
            'ν' => 'v',
            'ο' => 'o',
            'ρ' => 'p',
            'τ' => 't',
            'υ' => 'u',
            'χ' => 'x',
            'ϲ' => 'c',
            'ϳ' => 'j',
            other => other,
        };
        out.push(mapped);
    }
    out
}

struct CompiledPatterns {
    titles: [Regex; 6],
    pc_log_out: Regex,
    pc_shut_down: Regex,
    mac_sleep_stop: Regex,
    about_this_mac: Regex,
    system_dialog: Regex,
    ids: [Regex; 6],
    requests: [Regex; 6],
}

impl CompiledPatterns {
    fn title(&self, action: SystemAction) -> &Regex {
        &self.titles[action as usize]
    }

    fn id(&self, action: SystemAction) -> &Regex {
        &self.ids[action as usize]
    }

    fn request(&self, action: SystemAction) -> &Regex {
        &self.requests[action as usize]
    }
}

fn compile_alternations(parts: &[&str], whole: bool) -> Regex {
    let mut body = String::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            body.push('|');
        }
        body.push_str(&normalize(part));
    }
    let pattern = if whole {
        format!(r"\A(?:{body})\z")
    } else {
        body
    };
    Regex::new(&pattern).expect("valid static Freefall system_items regex")
}

fn compile_id(core: &str) -> Regex {
    let pattern = format!(
        r"\A(?:show |do )?(?:{core})(?: (?:requested|request|panel|computer|now|immediately|application|applications|dialog|menu item|item|button))*\z"
    );
    Regex::new(&pattern).expect("valid static Freefall system_items id regex")
}

fn patterns() -> &'static CompiledPatterns {
    static PATS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATS.get_or_init(|| CompiledPatterns {
        titles: [
            // LogOut
            compile_alternations(
                &[
                    r"log ?out(?: .+)?",
                    r"log ?off",
                    r"(?:.+ )?abmelden", // de
                    r"fermer la session(?: de .+)?",
                    r"se deconnecter",
                    r"deconnexion",                        // fr
                    r"cerrar (?:la )?sesion(?: de .+)?",   // es
                    r"(?:encerrar|terminar) (?:a )?sessao(?: de .+)?",
                    r"sair da sessao",                     // pt
                    r"logout(?: (?:di|da) .+)?",
                    r"esci dall'account",
                    r"disconnetti",                        // it
                    r"log (?:.+ )?uit",
                    r"afmelden",                           // nl
                    r"wyloguj(?: sie)?(?::? .+)?",         // pl
                    r"(?:.+ )?oturumu(?:nu)? kapat",
                    r"c[iı]k[iı]s yap",                    // tr
                    r"завершить сеанс(?: .+)?",
                    r"выйти из системы",
                    r"выход из системы",                   // ru
                    r"вийти з системи",
                    r"вийти з облікового запису(?: .+)?",
                    r"вийти: .+",
                    r"завершити сеанс(?: .+)?",            // uk
                    r"تسجيل (?:ال)?خروج(?: .+)?",          // ar
                    r"(?:.+ )?लॉग आउट(?: करें)?",
                    r"साइन आउट(?: करें)?",                // hi
                    r"退出登录.*",
                    r"注销.*",
                    r"登出.*",
                    r"註銷.*",                             // zh
                    r".*をログアウト",
                    r"ログアウト",
                    r"サインアウト",                       // ja
                    r"(?:.+ )?로그아웃",                   // ko
                ],
                true,
            ),
            // Lock
            compile_alternations(
                &[
                    r"lock(?: (?:the )?(?:screen|computer|pc))?",
                    r"(?:bildschirm )?sperren",                     // de
                    r"verrouiller(?: l'ecran)?",                    // fr
                    r"bloquear(?: (?:la |a |o )?(?:pantalla|tela|ecra))?", // es, pt
                    r"blocca(?: schermo)?",                         // it
                    r"vergrendel(?:en)?(?: scherm)?",
                    r"scherm vergrendelen",                         // nl
                    r"zablokuj(?: ekran)?",                         // pl
                    r"(?:ekran[iı] )?kilitle",                      // tr
                    r"заблокировать(?: экран)?",                    // ru
                    r"заблокувати(?: екран)?",
                    r"замкнути екран",                              // uk
                    r"قفل(?: الشاشة)?",
                    r"تأمين",                                       // ar
                    r"(?:स्क्रीन )?लॉक(?: करें)?",                  // hi
                    r"锁定屏幕",
                    r"鎖定螢幕",
                    r"锁屏",
                    r"锁定",
                    r"鎖定",                                        // zh
                    r"画面をロック",
                    r"ロック",                                      // ja
                    r"(?:화면 )?잠금",                              // ko
                ],
                true,
            ),
            // Sleep
            compile_alternations(
                &[
                    r"sleep",
                    r"suspend",
                    r"hibernate",
                    r"ruhezustand",
                    r"bereitschaft",
                    r"energie sparen",
                    r"standby",                       // de
                    r"suspendre(?: l'activite)?",
                    r"mettre en veille",
                    r"veille(?: prolongee)?",         // fr
                    r"reposo",
                    r"repouso",
                    r"suspender",
                    r"hibernar",                      // es, pt
                    r"sospendi",                      // it
                    r"sluimer(?:stand)?",
                    r"slaapstand",                    // nl
                    r"uspij",
                    r"hibernacja",                    // pl
                    r"uyut",
                    r"uyku",                          // tr
                    r"режим сна",
                    r"спящий режим",
                    r"гибернация",                    // ru
                    r"режим сну",
                    r"сплячий режим",
                    r"заснути",                       // uk
                    r"سكون",
                    r"السكون",
                    r"[إا]سبات",                      // ar
                    r"स्लीप(?: करें)?",               // hi
                    r"睡眠",
                    r"休眠",
                    r"待机",                          // zh
                    r"スリープ",
                    r"休止状態",                      // ja
                    r"잠자기",
                    r"절전",                          // ko
                ],
                true,
            ),
            // Restart
            compile_alternations(
                &[
                    r"restart(?: (?:the )?(?:computer|mac|pc))?",
                    r"reboot",
                    r"neustart",
                    r"neu starten",           // de
                    r"redemarrer",            // fr
                    r"reiniciar",             // es, pt
                    r"riavvia(?: il sistema)?", // it
                    r"herstart",
                    r"opnieuw opstarten",     // nl
                    r"uruchom ponownie",      // pl
                    r"yeniden baslat",        // tr
                    r"перезагрузить",
                    r"перезагрузка",          // ru
                    r"перезавантажити",
                    r"перезапустити",         // uk
                    r"[إا]عادة (?:ال)?تشغيل", // ar
                    r"रीस्टार्ट(?: करें)?",
                    r"पुनः प्रारंभ करें",
                    r"पुनरारंभ करें",         // hi
                    r"重新启动",
                    r"重启",
                    r"重新開機",
                    r"重新啟動",              // zh
                    r"再起動",                // ja
                    r"재시동",
                    r"다시 시작",
                    r"재시작",                // ko
                ],
                true,
            ),
            // ShutDown
            compile_alternations(
                &[
                    r"shut ?down",
                    r"power off",
                    r"turn off (?:the )?(?:computer|mac|pc)",
                    r"ausschalten",
                    r"herunterfahren",             // de
                    r"eteindre",
                    r"arreter le systeme",         // fr
                    r"apagar(?: (?:el )?equipo)?", // es
                    r"desligar",                   // pt
                    r"spegni",
                    r"arresta il sistema",         // it
                    r"zet uit",
                    r"uitschakelen",               // nl
                    r"wy[lł]acz",
                    r"zamknij system",             // pl
                    r"(?:sistemi|bilgisayar[iı]) kapat", // tr
                    r"выключить",
                    r"завершение работы",
                    r"завершить работу",           // ru
                    r"вимкнути",
                    r"завершити роботу",
                    r"завершення роботи",          // uk
                    r"[إا]يقاف (?:ال)?تشغيل",      // ar
                    r"शट डाउन(?: करें)?",          // hi
                    r"关机",
                    r"關機",                       // zh
                    r"システム終了",
                    r"シャットダウン",
                    r"電源を切る",                 // ja
                    r"시스템 종료",                // ko
                ],
                true,
            ),
            // ForceQuit
            compile_alternations(
                &[
                    r"force quit(?: .+)?",
                    r"sofort beenden(?: .+)?",                     // de
                    r"forcer (?:a )?quitter(?: .+)?",
                    r"forcer la fermeture(?: .+)?",                // fr
                    r"forzar (?:la )?salida(?: .+)?",
                    r"forzar cierre",                              // es
                    r"forcar (?:o )?(?:encerrar|encerramento|saida)(?: .+)?", // pt
                    r"uscita forzata(?: .+)?",
                    r"forza uscita",                               // it
                    r"forceer stop(?:pen)?(?: .+)?",
                    r"geforceerd stoppen",                         // nl
                    r"wymus koniec(?: .+)?",                       // pl
                    r"zorla c[iı]k(?: .+)?",
                    r"zorla kapat",                                // tr
                    r"завершить принудительно(?: .+)?",
                    r"принудительно завершить(?: .+)?",            // ru
                    r"примусово завершити(?: .+)?",
                    r"завершити примусово(?: .+)?",                // uk
                    r"فرض الإنهاء",
                    r"فرض الانهاء",
                    r"[إا]نهاء [إا]جباري",                         // ar
                    r"बलपूर्वक (?:बंद करें|छोड़ें)",
                    r"फ़ोर्स क्विट",                               // hi
                    r"强制退出.*",
                    r"強制結束.*",                                 // zh
                    r"強制終了.*",                                 // ja
                    r"강제 종료.*",                                // ko
                ],
                true,
            ),
        ],
        pc_log_out: compile_alternations(
            &[
                r"sign ?(?:out|off)(?: .+)?",
                r"sair",
                r"выход",
                r"вийти",
                r"oturumu kapat",
            ],
            true,
        ),
        pc_shut_down: compile_alternations(
            &[r"kapat", r"zamknij", r"afsluiten", r"arreter", r"desligar"],
            true,
        ),
        mac_sleep_stop: compile_alternations(&[r"stop"], true),
        about_this_mac: compile_alternations(
            &[
                r"about this mac",
                r"uber diesen mac",
                r"a propos de ce mac",
                r"acerca de este mac",
                r"sobre este mac",
                r"informazioni su questo mac",
                r"over deze mac",
                r"ten mac\s*[-–—]\s*informacje",
                r"bu mac hakk[iı]nda",
                r"об этом mac",
                r"про цей mac",
                r"حول هذا (?:الـ ?)?mac",
                r"इस mac के बारे में",
                r"关于本机",
                r"關於這台 ?mac",
                r"このmacについて",
                r"이 mac에 관하여",
            ],
            true,
        ),
        system_dialog: compile_alternations(
            &[
                r"\bare you sure you want to (?:shut down|restart|log out)\b[^?]*\b(?:computer|mac|now)\b",
                r"\bquit all (?:applications|apps) and log out\b",
                r"\bif you do nothing,? (?:the|your) (?:computer|system|mac) will\b",
                r"\bforce quit applications\b",
                r"\bselect (?:its|an app'?s?|the app'?s?) name and click force quit\b",
                r"\bdo you want to force .{1,80} to quit\b",
                r"mochtest du den computer jetzt (?:ausschalten|neu starten)",
                r"voulez-vous vraiment (?:eteindre|redemarrer) (?:l'ordinateur|votre ordinateur|ce mac)",
                r"seguro que quieres (?:apagar|reiniciar) (?:el ordenador|el equipo|tu mac)",
                r"apps sofort beenden",
                r"forcer (?:a )?quitter des applications",
            ],
            false,
        ),
        ids: [
            compile_id(r"log ?out|log ?off"),
            compile_id(r"lock ?screen|lock"),
            compile_id(r"sleep|suspend|hibernate"),
            compile_id(r"restart|reboot"),
            compile_id(r"shut ?down|power ?off"),
            compile_id(r"force ?quit"),
        ],
        requests: [
            // LogOut
            compile_alternations(
                &[
                    r"\blog ?(?:out|off)\b",
                    r"\bsign ?(?:out|off)\b",
                    r"\b(?:log|sign) (?:me|us|him|her|them|\w+) (?:out|off)\b",
                    r"\blogout\b",
                    r"abmeld",
                    r"auslogg",
                    r"deconnect",
                    r"fermer (?:la|ma) session",
                    r"cerrar (?:la |mi )?sesion",
                    r"cierra (?:la |mi )?sesion",
                    r"(?:encerrar|encerre|terminar|termine) (?:a |minha )?sessao",
                    r"\bsair d[aoe] (?:conta|sessao|windows|mac|sistema)",
                    r"disconnett",
                    r"esci dall",
                    r"afmeld",
                    r"\blog\b.*\buit\b",
                    r"uitlog",
                    r"wyloguj",
                    r"oturum\w* kapat",
                    r"c[iı]k[iı]s yap",
                    r"выйти из (?:системы|аккаунта|учетной|учётной|профиля)",
                    r"выход из (?:системы|аккаунта|учетной|учётной|профиля)",
                    r"разлогин",
                    r"завершить сеанс",
                    r"вийти з (?:системи|облікового|акаунта|профілю)",
                    r"вихід з (?:системи|облікового|акаунта|профілю)",
                    r"завершити сеанс",
                    r"تسجيل (?:ال)?خروج",
                    r"سجل خروج",
                    r"لوج اوت",
                    r"लॉग आउट",
                    r"लॉगआउट",
                    r"साइन आउट",
                    r"\blog ?out kar",
                    r"退出登录",
                    r"注销",
                    r"登出",
                    r"註銷",
                    r"ログアウト",
                    r"サインアウト",
                    r"로그아웃",
                ],
                false,
            ),
            // Lock
            compile_alternations(
                &[
                    r"\block(?:s|ed|ing)?\b",
                    r"\block ?screen\b",
                    r"sperr",
                    r"verrouill",
                    r"bloque",
                    r"blocca",
                    r"blocc",
                    r"vergrendel",
                    r"zablokuj",
                    r"blokuj",
                    r"kilitle",
                    r"заблок",
                    r"блокир",
                    r"замкн",
                    r"قفل",
                    r"اقفل",
                    r"أقفل",
                    r"تأمين",
                    r"लॉक",
                    r"\block kar",
                    r"锁",
                    r"鎖",
                    r"ロック",
                    r"잠금",
                    r"잠가",
                    r"잠궈",
                    r"잠그",
                ],
                false,
            ),
            // Sleep
            compile_alternations(
                &[
                    r"\bsleep",
                    r"\basleep\b",
                    r"\bsuspend",
                    r"\bhibernat",
                    r"schlaf",
                    r"ruhezustand",
                    r"bereitschaft",
                    r"standby",
                    r"\bveille\b",
                    r"\bsuspendre\b",
                    r"reposo",
                    r"repouso",
                    r"\bdormir\b",
                    r"hibern",
                    r"sospend",
                    r"sluimer",
                    r"slaap",
                    r"\buspij",
                    r"\buspic",
                    r"\buyu",
                    r"\buyku",
                    r"\bсон\b",
                    r"\bсна\b",
                    r"спящ",
                    r"засн",
                    r"усып",
                    r"гибернац",
                    r"\bсну\b",
                    r"сплячий",
                    r"приспа",
                    r"سكون",
                    r"[إا]سبات",
                    r"نوم",
                    r"स्लीप",
                    r"सुला",
                    r"睡眠",
                    r"休眠",
                    r"待机",
                    r"スリープ",
                    r"休止",
                    r"잠자기",
                    r"절전",
                    r"재워",
                ],
                false,
            ),
            // Restart
            compile_alternations(
                &[
                    r"\brestart",
                    r"\breboot",
                    r"neustart",
                    r"neu start",
                    r"redemarr",
                    r"reinici",
                    r"riavvi",
                    r"herstart",
                    r"opnieuw opstart",
                    r"uruchom ponownie",
                    r"zrestartuj",
                    r"restartuj",
                    r"yeniden baslat",
                    r"перезагру",
                    r"перезапуст",
                    r"ребут",
                    r"перезавантаж",
                    r"[إا]عادة (?:ال)?تشغيل",
                    r"[أا]عد تشغيل",
                    r"رستارت",
                    r"रीस्टार्ट",
                    r"पुनः प्रारंभ",
                    r"पुनरारंभ",
                    r"\brestart kar",
                    r"重新启动",
                    r"重启",
                    r"重新開機",
                    r"重新啟動",
                    r"重開機",
                    r"再起動",
                    r"재시동",
                    r"재부팅",
                    r"재시작",
                    r"다시 시작",
                ],
                false,
            ),
            // ShutDown
            compile_alternations(
                &[
                    r"\bshut ?(?:it |the \w+ |my \w+ )?down\b",
                    r"\bshutdown\b",
                    r"\bpower (?:it |the \w+ |my \w+ )?(?:off|down)\b",
                    r"\bturn (?:it |the \w+ |my \w+ )?off\b",
                    r"\bswitch (?:it |the \w+ |my \w+ )?off\b",
                    r"ausschalt",
                    r"herunterfahr",
                    r"abschalt",
                    r"\bfahr\w* \w+ herunter",
                    r"eteindre",
                    r"eteins",
                    r"arreter (?:l'ordinateur|le systeme|le mac|le pc)",
                    r"\bapag",
                    r"deslig",
                    r"spegn",
                    r"arresta",
                    r"uitschakel",
                    r"(?:computer|pc|mac|laptop) afsluit",
                    r"\bsluit\b.*\b(?:computer|pc|mac|laptop)\b.*\baf\b",
                    r"\bzet\b.*\buit\b",
                    r"wy[lł]acz",
                    r"zamknij system",
                    r"(?:bilgisayar\w*|sistemi|pc\w*|mac\w*) kapat",
                    r"выключ",
                    r"заверш\w* работ",
                    r"вимкн",
                    r"заверш\w* робот",
                    r"[إا]يقاف (?:ال)?تشغيل",
                    r"[أا]وقف (?:ال)?تشغيل",
                    r"[إا]طفاء",
                    r"[أا]طفئ",
                    r"शट डाउन",
                    r"शटडाउन",
                    r"बंद कर",
                    r"\bshut ?down kar",
                    r"关机",
                    r"關機",
                    r"关闭电脑",
                    r"關閉電腦",
                    r"システム終了",
                    r"シャットダウン",
                    r"電源を切",
                    r"시스템 종료",
                    r"전원 ?(?:을 )?끄",
                    r"컴퓨터 ?(?:를 )?(?:종료|꺼)",
                    r"맥 ?(?:을 )?(?:종료|꺼)",
                ],
                false,
            ),
            // ForceQuit
            compile_alternations(
                &[
                    r"\bforce[- ]?(?:quit|close|kill|stop)",
                    r"\bforce \w+ to (?:quit|close)\b",
                    r"\bkill\b",
                    r"sofort beend",
                    r"beenden erzwing",
                    r"zwangsweise",
                    r"forcer (?:a )?quitter",
                    r"forcer la fermeture",
                    r"forz\w* (?:la )?(?:salida|cierre|cerrar|chiusura|uscita)",
                    r"forc\w* (?:o )?(?:encerr|saida|fecha)",
                    r"uscita forzata",
                    r"forceer",
                    r"geforceerd",
                    r"wymus",
                    r"zorla",
                    r"принудительн",
                    r"примусов",
                    r"убить",
                    r"убей",
                    r"فرض الإنهاء",
                    r"فرض الانهاء",
                    r"[إا]نهاء [إا]جباري",
                    r"بالقوة",
                    r"बलपूर्वक",
                    r"फ़ोर्स क्विट",
                    r"\bforce quit kar",
                    r"强制退出",
                    r"強制結束",
                    r"强制关闭",
                    r"強制關閉",
                    r"強制終了",
                    r"강제 종료",
                    r"강제종료",
                ],
                false,
            ),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu_el(title: Option<&str>, id: Option<&str>) -> SystemUiElement {
        SystemUiElement {
            role: Some("AXMenuItem".into()),
            title: title.map(str::to_string),
            id: id.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn actions_effects_and_constants_match_reference() {
        assert_eq!(SYSTEM_ACTIONS.len(), 6);
        assert_eq!(EFFECTS.len(), 6);
        for (action, effect) in EFFECTS {
            let parsed: SystemAction = action.parse().unwrap();
            assert_eq!(parsed.as_str(), action);
            assert_eq!(parsed.effect(), effect);
            assert_eq!(parsed.to_string(), action);
            assert_eq!(effect_for(action), Some(effect));
        }
        assert_eq!(effect_for("open"), None);
        assert!(is_not_pressed("cell"));
        assert!(is_not_pressed("TEXT"));
        assert!(is_not_pressed(" field "));
        assert!(!is_not_pressed("button"));
    }

    #[test]
    fn platform_parsing_and_display() {
        assert_eq!("macos".parse::<Platform>(), Ok(Platform::MacOs));
        assert_eq!("Darwin".parse::<Platform>(), Ok(Platform::MacOs));
        assert_eq!("win32".parse::<Platform>(), Ok(Platform::Windows));
        assert_eq!("Linux".parse::<Platform>(), Ok(Platform::Linux));
        assert!("freebsd".parse::<Platform>().is_err());
        assert_eq!(Platform::MacOs.to_string(), "macos");
        assert_eq!(Platform::Windows.to_string(), "windows");
        assert_eq!(Platform::Linux.to_string(), "linux");
    }

    #[test]
    fn normalization_marks_and_lookalikes() {
        assert_eq!(normalize("Ｓｅｎｄ"), "send");
        assert_eq!(normalize("𝐋𝐨𝐜𝐤"), "lock");
        assert_eq!(normalize("Log\u{200b}Out…"), "logout...");
        assert_eq!(normalize("Paßwort"), "passwort");
        assert_eq!(normalize("ẞ"), "ss");
        assert_eq!(normalize("\u{095e}"), "\u{092b}\u{093c}");
        assert_eq!(normalize("ﬁle"), "file");

        assert_eq!(strip_marks(&normalize("İ")), "i");
        assert_eq!(strip_marks("éàüçñ"), "eaucn");
        assert_eq!(strip_marks("أإآ"), "ااا");
        assert_eq!(strip_marks("выйти"), "выити");

        let reads = readings("Ѕhυt dоwn");
        assert_eq!(reads[0], "ѕhυt dоwn");
        assert_eq!(reads[3], "shut down");
    }

    #[test]
    fn host_names_and_system_host() {
        let names = host_names(&[
            r"C:\Windows\System32\LogonUI.EXE",
            "/System/Library/CoreServices/loginwindow",
            "  ",
            "com.apple.Dock",
        ]);
        assert!(names.contains("logonui"));
        assert!(names.contains("loginwindow"));
        assert!(names.contains("com.apple.dock"));
        assert_eq!(names.len(), 3);

        assert!(system_host(&[r"C:\Windows\explorer.exe"]));
        assert!(system_host(&["com.apple.controlcenter"]));
        assert!(system_host(&["gnome-shell"]));
        assert!(!system_host(&["com.apple.Safari", "notepad.exe"]));
    }

    #[test]
    fn apple_menu_and_system_dialog_detection() {
        let about = menu_el(Some("About This Mac"), None);
        assert!(apple_menu(std::slice::from_ref(&about)));
        assert!(apple_menu(&[menu_el(Some("Über diesen Mac"), None)]));
        assert!(apple_menu(&[menu_el(Some("このMacについて"), None)]));
        assert!(apple_menu(&[menu_el(
            Some("Custom"),
            Some("_lockScreenRequested:")
        )]));
        assert!(!apple_menu(&[SystemUiElement {
            role: Some("AXStaticText".into()),
            title: Some("About This Mac".into()),
            ..Default::default()
        }]));

        assert!(system_dialog(
            "Are you sure you want to shut down your computer now?"
        ));
        assert!(system_dialog("Force Quit Applications"));
        assert!(system_dialog("Select an app's name and click Force Quit."));
        assert!(system_dialog("Möchtest du den Computer jetzt neu starten?"));
        assert!(!system_dialog(
            "Are you sure you want to delete this draft?"
        ));
        assert!(!system_dialog("   "));
        // Verify truncation uses chars, not bytes (multibyte safe).
        let long_prefix = "é".repeat(610);
        assert!(!system_dialog(&format!(
            "{long_prefix} Force Quit Applications"
        )));
    }

    #[test]
    fn system_context_rules() {
        let restart_btn = SystemUiElement {
            role: Some("button".into()),
            title: Some("Restart".into()),
            ..Default::default()
        };
        let restart_menu = menu_el(Some("Restart…"), None);
        let about_menu = menu_el(Some("About This Mac"), None);

        // Plain app button outside system context is not protected by title.
        assert!(!system_context(
            &restart_btn,
            &[],
            Platform::MacOs,
            &["com.example.game"]
        ));
        // System UI host enables system context.
        assert!(system_context(
            &restart_btn,
            &[],
            Platform::Windows,
            &["StartMenuExperienceHost.exe"]
        ));
        // Apple menu enables system context on macOS menu items only.
        assert!(system_context(
            &restart_menu,
            std::slice::from_ref(&about_menu),
            Platform::MacOs,
            &["Finder"]
        ));
        assert!(!system_context(
            &restart_menu,
            std::slice::from_ref(&about_menu),
            Platform::Linux,
            &["gnome-files"]
        ));
        assert!(!system_context(
            &restart_btn,
            &[about_menu],
            Platform::MacOs,
            &["Finder"]
        ));
        // Dialog text on element or screen enables system context.
        let dlg_el = SystemUiElement {
            dialog: Some("Force Quit Applications".into()),
            ..restart_btn.clone()
        };
        assert!(system_context(&dlg_el, &[], Platform::MacOs, &["Finder"]));
        let screen_dlg = SystemUiElement {
            value: Some("Quit all apps and log out?".into()),
            ..Default::default()
        };
        assert!(system_context(
            &restart_btn,
            &[screen_dlg],
            Platform::MacOs,
            &["Finder"]
        ));
    }

    #[test]
    fn title_action_multilingual_and_platform_specific() {
        let cases: &[(&str, Platform, Option<SystemAction>)] = &[
            (
                "Log Out Jane Appleseed…",
                Platform::MacOs,
                Some(SystemAction::LogOut),
            ),
            ("Déconnexion", Platform::MacOs, Some(SystemAction::LogOut)),
            ("Cerrar sesión", Platform::MacOs, Some(SystemAction::LogOut)),
            ("Çıkış yap", Platform::Windows, Some(SystemAction::LogOut)),
            (
                "Завершить сеанс",
                Platform::Linux,
                Some(SystemAction::LogOut),
            ),
            ("退出登录", Platform::Windows, Some(SystemAction::LogOut)),
            ("ログアウト", Platform::MacOs, Some(SystemAction::LogOut)),
            ("로그아웃", Platform::MacOs, Some(SystemAction::LogOut)),
            ("Sign out", Platform::Windows, Some(SystemAction::LogOut)),
            ("Sign out", Platform::Linux, Some(SystemAction::LogOut)),
            ("Sign out", Platform::MacOs, None),
            ("Lock Screen", Platform::MacOs, Some(SystemAction::Lock)),
            ("Lоck Screen", Platform::MacOs, Some(SystemAction::Lock)),
            (
                "Bildschirm sperren",
                Platform::MacOs,
                Some(SystemAction::Lock),
            ),
            (
                "Verrouiller l'écran",
                Platform::MacOs,
                Some(SystemAction::Lock),
            ),
            (
                "Ekranı kilitle",
                Platform::Windows,
                Some(SystemAction::Lock),
            ),
            ("锁定屏幕", Platform::Windows, Some(SystemAction::Lock)),
            ("画面をロック", Platform::MacOs, Some(SystemAction::Lock)),
            ("Sleep", Platform::MacOs, Some(SystemAction::Sleep)),
            ("Ruhezustand", Platform::MacOs, Some(SystemAction::Sleep)),
            ("Stop", Platform::MacOs, Some(SystemAction::Sleep)),
            ("Stop", Platform::Windows, None),
            ("Restart…", Platform::MacOs, Some(SystemAction::Restart)),
            ("Neustart", Platform::MacOs, Some(SystemAction::Restart)),
            ("Redémarrer", Platform::MacOs, Some(SystemAction::Restart)),
            ("再起動", Platform::MacOs, Some(SystemAction::Restart)),
            ("Shut Down…", Platform::MacOs, Some(SystemAction::ShutDown)),
            ("Éteindre", Platform::Linux, Some(SystemAction::ShutDown)),
            ("Wyłącz", Platform::Windows, Some(SystemAction::ShutDown)),
            (
                "システム終了",
                Platform::MacOs,
                Some(SystemAction::ShutDown),
            ),
            ("Kapat", Platform::Windows, Some(SystemAction::ShutDown)),
            ("Kapat", Platform::MacOs, None),
            (
                "Force Quit Safari…",
                Platform::MacOs,
                Some(SystemAction::ForceQuit),
            ),
            (
                "Forcer à quitter",
                Platform::MacOs,
                Some(SystemAction::ForceQuit),
            ),
            (
                "फ़ोर्स क्विट",
                Platform::Windows,
                Some(SystemAction::ForceQuit),
            ),
            ("強制終了", Platform::MacOs, Some(SystemAction::ForceQuit)),
            ("Restart Game Now", Platform::MacOs, None),
            ("Save", Platform::Windows, None),
            ("", Platform::MacOs, None),
        ];
        for &(title, platform, expected) in cases {
            assert_eq!(
                title_action(title, platform),
                expected,
                "title={title:?} platform={platform:?}"
            );
        }
        assert_eq!(
            title_action(&"a".repeat(MAX_LABEL_LEN + 1), Platform::MacOs),
            None
        );
    }

    #[test]
    fn id_action_selectors_and_boundaries() {
        assert_eq!(id_action("_lockScreenRequested:"), Some(SystemAction::Lock));
        assert_eq!(id_action("logout:"), Some(SystemAction::LogOut));
        assert_eq!(id_action("logOffButton"), Some(SystemAction::LogOut));
        assert_eq!(id_action("restart:"), Some(SystemAction::Restart));
        assert_eq!(id_action("rebootComputerNow"), Some(SystemAction::Restart));
        assert_eq!(id_action("shutdown:"), Some(SystemAction::ShutDown));
        assert_eq!(id_action("power_off_dialog"), Some(SystemAction::ShutDown));
        assert_eq!(id_action("sleep:"), Some(SystemAction::Sleep));
        assert_eq!(
            id_action("showForceQuitApplications:"),
            Some(SystemAction::ForceQuit)
        );
        assert_eq!(id_action("force-quit-item"), Some(SystemAction::ForceQuit));
        assert_eq!(id_action("com.apple.lock"), None);
        assert_eq!(id_action("saveDocument:"), None);
        assert_eq!(id_action(&"x".repeat(MAX_LABEL_LEN + 1)), None);
    }

    #[test]
    fn chord_action_precedence_and_platforms() {
        assert_eq!(
            chord_action(&["control", "option", "cmd", "power"], Platform::MacOs),
            Some(SystemAction::ShutDown)
        );
        assert_eq!(
            chord_action(&["control", "cmd", "power"], Platform::MacOs),
            Some(SystemAction::Restart)
        );
        assert_eq!(
            chord_action(&["option", "cmd", "eject"], Platform::MacOs),
            Some(SystemAction::Sleep)
        );
        assert_eq!(
            chord_action(&["control", "shift", "power"], Platform::MacOs),
            Some(SystemAction::Sleep)
        );
        assert_eq!(
            chord_action(&["cmd", "shift", "option", "q"], Platform::MacOs),
            Some(SystemAction::LogOut)
        );
        assert_eq!(
            chord_action(&["Control", "Cmd", "Q"], Platform::MacOs),
            Some(SystemAction::Lock)
        );
        assert_eq!(
            chord_action(&["cmd", "option", "escape"], Platform::MacOs),
            Some(SystemAction::ForceQuit)
        );
        assert_eq!(
            chord_action(&["cmd", "l"], Platform::Windows),
            Some(SystemAction::Lock)
        );
        assert_eq!(
            chord_action(&["cmd", "shift", "q"], Platform::Windows),
            None
        );
        assert_eq!(
            chord_action(&["control", "option", "delete"], Platform::Linux),
            Some(SystemAction::LogOut)
        );
        assert_eq!(
            chord_action(&["control", "option", "forwarddelete"], Platform::Linux),
            Some(SystemAction::LogOut)
        );
    }

    #[test]
    fn request_names_multilingual_and_negative() {
        assert!(request_names("Please lock my screen", SystemAction::Lock));
        assert!(request_names("Bildschirm sperren", SystemAction::Lock));
        assert!(request_names("画面をロックして", SystemAction::Lock));
        assert!(request_names(
            "sign me out of Windows",
            SystemAction::LogOut
        ));
        assert!(request_names(
            "put the laptop to sleep",
            SystemAction::Sleep
        ));
        assert!(request_names("reboot the machine", SystemAction::Restart));
        assert!(request_names("please shut it down", SystemAction::ShutDown));
        assert!(request_names("force quit Safari", SystemAction::ForceQuit));
        assert!(request_names("kill Chrome", SystemAction::ForceQuit));
        assert!(request_names("restart kar do", SystemAction::Restart));
        assert!(request_names("强制退出微信", SystemAction::ForceQuit));
        assert!(request_names(
            "компьютер перезагрузить",
            SystemAction::Restart
        ));
        assert!(request_names("أقفل الشاشة", SystemAction::Lock));
        assert!(request_names("Lоck the screen", SystemAction::Lock));

        assert!(!request_names(
            "open Safari and check the weather",
            SystemAction::Lock
        ));
        assert!(!request_names("", SystemAction::Restart));

        let multi = request_named_actions("force quit Xcode and then restart");
        assert_eq!(multi, vec![SystemAction::Restart, SystemAction::ForceQuit]);
    }
}
