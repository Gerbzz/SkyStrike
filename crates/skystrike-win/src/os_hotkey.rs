//! Pure-Rust clean-room port of OpenSky's `app/hotkey.js` with native Win32 global hotkey support.
//!
//! Combines:
//! - Electron-compatible accelerator parsing and platform validation ([`parse`], [`ParsedShortcut`],
//!   [`Modifier`], [`HotkeyKey`], [`Platform`]) matching OpenSky's `hotkey.js` rules.
//! - Human-readable keyboard keycap labels ([`labels`]).
//! - System shortcut conflict checking ([`conflict`], [`conflict_with_table`],
//!   [`parse_darwin_symbolic_hotkeys_json`], [`ConflictChecker`]).
//! - Transactional global hotkey lifecycle manager ([`Hotkey`]) supporting fallback startup,
//!   pause/resume while recording new keys, and atomic change-with-persistence rollback.
//! - Native Windows `RegisterHotKey` / `UnregisterHotKey` + `WM_HOTKEY` message-pump backend
//!   ([`Win32GlobalShortcut`]) implementing [`GlobalShortcutBackend`].

use std::collections::BTreeMap;
#[cfg(windows)]
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
#[cfg(windows)]
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(windows)]
use crate::WinError;

/// Supported accelerator modifier names in canonical OpenSky order.
pub const MODIFIERS: [&str; 5] = ["Command", "Control", "Alt", "Shift", "Super"];

/// Supported named non-alphanumeric, non-function keys.
pub const NAMED_KEYS: [&str; 7] = ["Space", "Enter", "Tab", "Up", "Down", "Left", "Right"];

/// Default fallback shortcuts tried in order during [`Hotkey::start`].
pub const STANDARD_SHORTCUTS: [&str; 3] = ["Control+Space", "Alt+Space", "Control+Alt+Space"];

/// Win32 `RegisterHotKey` modifier flag: `MOD_ALT`.
pub const WIN_MOD_ALT: u32 = 0x0001;
/// Win32 `RegisterHotKey` modifier flag: `MOD_CONTROL`.
pub const WIN_MOD_CONTROL: u32 = 0x0002;
/// Win32 `RegisterHotKey` modifier flag: `MOD_SHIFT`.
pub const WIN_MOD_SHIFT: u32 = 0x0004;
/// Win32 `RegisterHotKey` modifier flag: `MOD_WIN`.
pub const WIN_MOD_WIN: u32 = 0x0008;
/// Win32 `RegisterHotKey` modifier flag: `MOD_NOREPEAT`.
pub const WIN_MOD_NOREPEAT: u32 = 0x4000;

/// macOS `CGEventFlags` bit for Shift (`1 << 17`).
pub const DARWIN_FLAG_SHIFT: u32 = 1 << 17;
/// macOS `CGEventFlags` bit for Control (`1 << 18`).
pub const DARWIN_FLAG_CONTROL: u32 = 1 << 18;
/// macOS `CGEventFlags` bit for Alt/Option (`1 << 19`).
pub const DARWIN_FLAG_ALT: u32 = 1 << 19;
/// macOS `CGEventFlags` bit for Command (`1 << 20`).
pub const DARWIN_FLAG_COMMAND: u32 = 1 << 20;
/// Bitmask covering all tracked macOS modifier flags.
pub const DARWIN_FLAG_ALL: u32 =
    DARWIN_FLAG_SHIFT | DARWIN_FLAG_CONTROL | DARWIN_FLAG_ALT | DARWIN_FLAG_COMMAND;

/// Target platform used for shortcut validation, display labels, and conflict checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Platform {
    Win32,
    Darwin,
    Linux,
}

impl Platform {
    /// Returns the compile-time host platform.
    pub const fn current() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::Win32
        }
        #[cfg(target_os = "macos")]
        {
            Self::Darwin
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            Self::Linux
        }
    }
}

impl Default for Platform {
    fn default() -> Self {
        Self::current()
    }
}

/// Modifier key in an Electron-style accelerator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Modifier {
    Command,
    Control,
    Alt,
    Shift,
    Super,
}

impl Modifier {
    /// Parses a canonical modifier name (case-sensitive, matching Electron / OpenSky).
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "Command" => Some(Self::Command),
            "Control" => Some(Self::Control),
            "Alt" => Some(Self::Alt),
            "Shift" => Some(Self::Shift),
            "Super" => Some(Self::Super),
            _ => None,
        }
    }

    /// Returns the canonical accelerator token for this modifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Command => "Command",
            Self::Control => "Control",
            Self::Alt => "Alt",
            Self::Shift => "Shift",
            Self::Super => "Super",
        }
    }

    /// Returns the keyboard keycap label for this modifier on `platform`.
    pub const fn label(self, platform: Platform) -> &'static str {
        match (platform, self) {
            (Platform::Darwin, Self::Command) => "⌘",
            (Platform::Darwin, Self::Control) => "⌃",
            (Platform::Darwin, Self::Alt) => "⌥",
            (Platform::Darwin, Self::Shift) => "⇧",
            (Platform::Darwin, Self::Super) => "Super",
            (_, Self::Control) => "Ctrl",
            (_, other) => other.as_str(),
        }
    }

    /// Returns the Win32 `MOD_*` flag for this modifier, if representable on Windows.
    pub const fn win32_flag(self) -> Option<u32> {
        match self {
            Self::Control => Some(WIN_MOD_CONTROL),
            Self::Alt => Some(WIN_MOD_ALT),
            Self::Shift => Some(WIN_MOD_SHIFT),
            Self::Super => Some(WIN_MOD_WIN),
            Self::Command => None,
        }
    }

    /// Returns the macOS `CGEventFlags` bit for this modifier, if applicable.
    pub const fn darwin_flag(self) -> Option<u32> {
        match self {
            Self::Shift => Some(DARWIN_FLAG_SHIFT),
            Self::Control => Some(DARWIN_FLAG_CONTROL),
            Self::Alt => Some(DARWIN_FLAG_ALT),
            Self::Command => Some(DARWIN_FLAG_COMMAND),
            Self::Super => None,
        }
    }
}

impl fmt::Display for Modifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Primary (non-modifier) key in an Electron-style accelerator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HotkeyKey {
    Space,
    Enter,
    Tab,
    Up,
    Down,
    Left,
    Right,
    /// Single uppercase ASCII letter (`A`..=`Z`) or digit (`0`..=`9`).
    Alnum(char),
    /// Function key `F1`..=`F24`.
    Function(u8),
}

impl HotkeyKey {
    /// Parses a canonical key token (`Space`, `A`, `0`, `F1`..=`F24`, etc.).
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "Space" => return Some(Self::Space),
            "Enter" => return Some(Self::Enter),
            "Tab" => return Some(Self::Tab),
            "Up" => return Some(Self::Up),
            "Down" => return Some(Self::Down),
            "Left" => return Some(Self::Left),
            "Right" => return Some(Self::Right),
            _ => {}
        }

        let bytes = token.as_bytes();
        if bytes.len() == 1 {
            let b = bytes[0];
            if b.is_ascii_uppercase() || b.is_ascii_digit() {
                return Some(Self::Alnum(b as char));
            }
            return None;
        }

        if let Some(rest) = token.strip_prefix('F') {
            // Match `/^F(?:[1-9]|1\d|2[0-4])$/` strictly (reject leading zeros like `F01`).
            if rest.is_empty() || rest.starts_with('0') {
                return None;
            }
            if !rest.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let n: u8 = rest.parse().ok()?;
            if (1..=24).contains(&n) {
                return Some(Self::Function(n));
            }
        }

        None
    }

    /// Returns `true` if this key is a function key (`F1`..=`F24`).
    pub const fn is_function(self) -> bool {
        matches!(self, Self::Function(_))
    }

    /// Formats the key as its canonical accelerator / keycap label string.
    pub fn as_string(self) -> String {
        match self {
            Self::Space => "Space".to_string(),
            Self::Enter => "Enter".to_string(),
            Self::Tab => "Tab".to_string(),
            Self::Up => "Up".to_string(),
            Self::Down => "Down".to_string(),
            Self::Left => "Left".to_string(),
            Self::Right => "Right".to_string(),
            Self::Alnum(c) => c.to_string(),
            Self::Function(n) => format!("F{n}"),
        }
    }

    /// Maps this key to its Win32 virtual-key code (`VK_*`).
    pub const fn win32_vk(self) -> u32 {
        match self {
            Self::Space => 0x20, // VK_SPACE
            Self::Enter => 0x0D, // VK_RETURN
            Self::Tab => 0x09,   // VK_TAB
            Self::Left => 0x25,  // VK_LEFT
            Self::Up => 0x26,    // VK_UP
            Self::Right => 0x27, // VK_RIGHT
            Self::Down => 0x28,  // VK_DOWN
            Self::Alnum(c) => c as u32,
            Self::Function(n) => 0x70 + (n as u32 - 1), // VK_F1..=VK_F24
        }
    }

    /// Maps named keys to macOS virtual keycodes used by `com.apple.symbolichotkeys`.
    pub const fn darwin_keycode(self) -> Option<u32> {
        match self {
            Self::Space => Some(49),
            Self::Tab => Some(48),
            Self::Enter => Some(36),
            Self::Left => Some(123),
            Self::Right => Some(124),
            Self::Down => Some(125),
            Self::Up => Some(126),
            Self::Alnum(_) | Self::Function(_) => None,
        }
    }
}

impl fmt::Display for HotkeyKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Space => f.write_str("Space"),
            Self::Enter => f.write_str("Enter"),
            Self::Tab => f.write_str("Tab"),
            Self::Up => f.write_str("Up"),
            Self::Down => f.write_str("Down"),
            Self::Left => f.write_str("Left"),
            Self::Right => f.write_str("Right"),
            Self::Alnum(c) => write!(f, "{c}"),
            Self::Function(n) => write!(f, "F{n}"),
        }
    }
}

/// Native Win32 `RegisterHotKey` parameters derived from a [`ParsedShortcut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Win32HotkeySpec {
    /// Bitwise OR of `WIN_MOD_*` flags.
    pub modifiers: u32,
    /// Win32 virtual-key code (`VK_*`).
    pub vk: u32,
}

/// Validated accelerator split into modifiers (`keys`) and primary `key`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParsedShortcut {
    pub keys: Vec<Modifier>,
    pub key: HotkeyKey,
}

impl ParsedShortcut {
    /// Converts this parsed shortcut into Win32 `RegisterHotKey` flags and virtual-key code.
    ///
    /// Returns `None` if any modifier cannot be represented on Windows (e.g. `Command`).
    pub fn to_win32(&self, no_repeat: bool) -> Option<Win32HotkeySpec> {
        let mut modifiers = if no_repeat { WIN_MOD_NOREPEAT } else { 0 };
        for &m in &self.keys {
            modifiers |= m.win32_flag()?;
        }
        Some(Win32HotkeySpec {
            modifiers,
            vk: self.key.win32_vk(),
        })
    }

    /// Reconstructs the canonical accelerator string (e.g. `"Control+Alt+Space"`).
    pub fn accelerator(&self) -> String {
        let mut parts: Vec<String> = self.keys.iter().map(|m| m.as_str().to_string()).collect();
        parts.push(self.key.as_string());
        parts.join("+")
    }

    /// Returns the keyboard keycap labels for `platform`.
    pub fn labels(&self, platform: Platform) -> Vec<String> {
        let mut out: Vec<String> = self
            .keys
            .iter()
            .map(|m| m.label(platform).to_string())
            .collect();
        out.push(self.key.as_string());
        out
    }
}

/// Parses and validates an Electron-style accelerator string for `platform`.
///
/// Mirrors OpenSky's `parse(value, platform)`:
/// - Requires at least one modifier and a valid primary key (`Space`, `Enter`, `Tab`, arrows,
///   `A-Z`, `0-9`, or `F1-F24`).
/// - Rejects duplicate or unknown modifiers.
/// - Rejects `Shift` alone unless paired with a function key (`F1..=F24`).
/// - Rejects `Super` on `Darwin` and `Win32`; rejects `Command` on non-`Darwin`.
pub fn parse(value: &str, platform: Platform) -> Option<ParsedShortcut> {
    let mut parts: Vec<&str> = value.split('+').collect();
    let key_token = parts.pop()?;
    if parts.is_empty() {
        return None;
    }

    let key = HotkeyKey::parse(key_token)?;
    let mut keys = Vec::with_capacity(parts.len());
    for token in parts {
        let modifier = Modifier::parse(token)?;
        if keys.contains(&modifier) {
            return None;
        }
        keys.push(modifier);
    }

    // Shift alone would catch ordinary typing.
    if keys.iter().all(|&m| m == Modifier::Shift) && !key.is_function() {
        return None;
    }

    // Platform-specific modifier restrictions.
    let forbidden = if platform == Platform::Darwin {
        Modifier::Super
    } else {
        Modifier::Command
    };
    if keys.contains(&forbidden) {
        return None;
    }
    // Windows keeps its own Win/Super key.
    if platform == Platform::Win32 && keys.contains(&Modifier::Super) {
        return None;
    }

    Some(ParsedShortcut { keys, key })
}

/// Parses and validates an accelerator string for the current host platform.
pub fn parse_for_current(value: &str) -> Option<ParsedShortcut> {
    parse(value, Platform::current())
}

/// Returns the human-readable keycap labels for `value` on `platform`, or an empty `Vec` if invalid.
pub fn labels(value: &str, platform: Platform) -> Vec<String> {
    parse(value, platform)
        .map(|parsed| parsed.labels(platform))
        .unwrap_or_default()
}

/// Entry from macOS `com.apple.symbolichotkeys` (`AppleSymbolicHotKeys`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SymbolicHotkeyEntry {
    pub code: u32,
    pub flags: u32,
}

/// Default macOS system shortcuts assumed when `com.apple.symbolichotkeys` is unavailable.
pub fn standard_darwin_shortcuts() -> BTreeMap<u32, SymbolicHotkeyEntry> {
    let mut map = BTreeMap::new();
    map.insert(
        64,
        SymbolicHotkeyEntry {
            code: 49,
            flags: DARWIN_FLAG_COMMAND,
        },
    );
    map.insert(
        65,
        SymbolicHotkeyEntry {
            code: 49,
            flags: DARWIN_FLAG_COMMAND | DARWIN_FLAG_ALT,
        },
    );
    map
}

/// Maps a macOS symbolic hotkey ID to its user-facing owner name.
pub fn darwin_shortcut_owner(id: u32) -> &'static str {
    match id {
        60 | 61 => "input",
        64 => "Spotlight",
        65 => "Finder",
        _ => "system",
    }
}

/// Merges a JSON-converted `com.apple.symbolichotkeys` plist into [`standard_darwin_shortcuts`].
///
/// Invalid JSON falls back cleanly to the standard Apple defaults (matching `hotkey.js`).
pub fn parse_darwin_symbolic_hotkeys_json(json: &str) -> BTreeMap<u32, SymbolicHotkeyEntry> {
    let mut list = standard_darwin_shortcuts();
    let Ok(root) = serde_json::from_str::<serde_json::Value>(json) else {
        return list;
    };
    let Some(saved) = root.get("AppleSymbolicHotKeys").and_then(|v| v.as_object()) else {
        return list;
    };

    for (id_str, entry) in saved {
        let Ok(id) = id_str.parse::<u32>() else {
            continue;
        };
        let enabled = entry
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !enabled {
            list.remove(&id);
            continue;
        }
        let params = entry
            .get("value")
            .and_then(|v| v.get("parameters"))
            .and_then(|v| v.as_array());
        if let Some(params) = params
            && params.len() >= 3
            && let (Some(code), Some(mask)) = (params[1].as_u64(), params[2].as_u64())
            && let (Ok(code), Ok(mask)) = (u32::try_from(code), u32::try_from(mask))
        {
            list.insert(id, SymbolicHotkeyEntry { code, flags: mask });
        }
    }

    list
}

/// Checks whether `value` conflicts with an entry in `shortcuts` on `platform`.
///
/// On `Platform::Win32` and `Platform::Linux`, this always returns `None` because the OS
/// atomically reports conflicts at registration time (e.g. Win32 `RegisterHotKey`).
pub fn conflict_with_table(
    value: &str,
    platform: Platform,
    shortcuts: &BTreeMap<u32, SymbolicHotkeyEntry>,
) -> Option<String> {
    if platform != Platform::Darwin {
        return None;
    }
    let parsed = parse(value, platform)?;
    let code = parsed.key.darwin_keycode()?;
    let mask = parsed
        .keys
        .iter()
        .filter_map(|m| m.darwin_flag())
        .fold(0u32, |acc, bit| acc | bit);

    for (&id, entry) in shortcuts {
        if entry.code == code && (entry.flags & DARWIN_FLAG_ALL) == mask {
            return Some(darwin_shortcut_owner(id).to_string());
        }
    }
    None
}

/// Checks whether `value` conflicts with known OS-reserved shortcuts on `platform`.
///
/// On `Platform::Win32` and `Platform::Linux` this returns `None`; on `Platform::Darwin`
/// it checks against [`standard_darwin_shortcuts`].
pub fn conflict(value: &str, platform: Platform) -> Option<String> {
    if platform != Platform::Darwin {
        return None;
    }
    conflict_with_table(value, platform, &standard_darwin_shortcuts())
}

/// Callback invoked when a registered global shortcut fires.
pub type HotkeyCallback = Arc<dyn Fn() + Send + Sync + 'static>;

/// Abstraction over OS global shortcut registration (mirrors Electron's `globalShortcut`).
pub trait GlobalShortcutBackend: Send + Sync {
    /// Registers `accelerator` to invoke `callback`. Returns `true` on success.
    fn register(&self, accelerator: &str, callback: HotkeyCallback) -> bool;

    /// Unregisters `accelerator` if currently registered by this backend.
    fn unregister(&self, accelerator: &str);

    /// Returns `true` if `accelerator` is currently registered by this backend.
    fn is_registered(&self, accelerator: &str) -> bool;
}

/// Abstraction over system-shortcut conflict lookup for [`Hotkey`].
pub trait ConflictChecker: Send + Sync {
    /// Returns the conflicting system owner name (e.g. `"Spotlight"`), if any.
    fn check_conflict(&self, value: &str, platform: Platform) -> Option<String>;
}

/// Default [`ConflictChecker`] delegating to [`conflict`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultConflictChecker;

impl ConflictChecker for DefaultConflictChecker {
    fn check_conflict(&self, value: &str, platform: Platform) -> Option<String> {
        conflict(value, platform)
    }
}

/// Errors returned by [`Hotkey::change`].
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ChangeError {
    /// The proposed accelerator is invalid or disallowed on the current platform.
    #[error("unsuitable shortcut")]
    Unsuitable,
    /// The proposed accelerator is reserved by the system or already claimed by another app.
    #[error("shortcut already taken")]
    Taken { owner: Option<String> },
    /// Persisting the new shortcut failed; the previous registration remains active.
    #[error("shortcut could not be saved")]
    Unsaved,
}

/// Stateful manager holding the single global shortcut that toggles SkyStrike from any app.
///
/// Direct clean-room port of OpenSky's `class Hotkey` in `app/hotkey.js`.
pub struct Hotkey<B, C = DefaultConflictChecker> {
    backend: B,
    toggle: HotkeyCallback,
    platform: Platform,
    conflicts: C,
    current: Option<String>,
    lost: bool,
}

impl<B: GlobalShortcutBackend> Hotkey<B, DefaultConflictChecker> {
    /// Creates a new [`Hotkey`] manager for the host platform with [`DefaultConflictChecker`].
    pub fn new(backend: B, toggle: HotkeyCallback) -> Self {
        Self::with_platform_and_conflicts(
            backend,
            toggle,
            Platform::current(),
            DefaultConflictChecker,
        )
    }
}

impl<B: GlobalShortcutBackend, C: ConflictChecker> Hotkey<B, C> {
    /// Creates a [`Hotkey`] manager with an explicit [`Platform`] and [`ConflictChecker`].
    pub fn with_platform_and_conflicts(
        backend: B,
        toggle: HotkeyCallback,
        platform: Platform,
        conflicts: C,
    ) -> Self {
        Self {
            backend,
            toggle,
            platform,
            conflicts,
            current: None,
            lost: false,
        }
    }

    /// Returns the currently registered accelerator, if any.
    pub fn current(&self) -> Option<&str> {
        self.current.as_deref()
    }

    /// Returns `true` if the user's previously chosen shortcut became unavailable.
    pub fn is_lost(&self) -> bool {
        self.lost
    }

    /// Returns the platform configured for this manager.
    pub fn platform(&self) -> Platform {
        self.platform
    }

    /// Returns a shared reference to the underlying [`GlobalShortcutBackend`].
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Attempts to register `value` with the backend using this manager's toggle callback.
    pub fn register(&self, value: &str) -> bool {
        self.backend.register(value, Arc::clone(&self.toggle))
    }

    /// Registers `saved` if valid and available, otherwise falls back through
    /// [`STANDARD_SHORTCUTS`] while skipping OS-conflicting fallbacks.
    pub fn start(&mut self, saved: Option<&str>) -> Option<String> {
        let wanted = saved.filter(|s| parse(s, self.platform).is_some());
        let mut candidates: Vec<&str> = Vec::with_capacity(1 + STANDARD_SHORTCUTS.len());
        if let Some(w) = wanted {
            candidates.push(w);
        }
        for &std_shortcut in &STANDARD_SHORTCUTS {
            if !candidates.contains(&std_shortcut) {
                candidates.push(std_shortcut);
            }
        }

        for value in candidates {
            if Some(value) != saved
                && self
                    .conflicts
                    .check_conflict(value, self.platform)
                    .is_some()
            {
                continue;
            }
            if self.register(value) {
                self.current = Some(value.to_string());
                // Say so when the keys they picked stopped being available.
                self.lost = wanted.is_some() && Some(value) != saved;
                return Some(value.to_string());
            }
        }
        None
    }

    /// Temporarily unregisters the active shortcut (e.g. while recording a new one).
    pub fn pause(&self) {
        if let Some(ref cur) = self.current {
            self.backend.unregister(cur);
        }
    }

    /// Re-registers the previously active shortcut if it is not currently registered.
    ///
    /// If another app claimed the keys while paused, clears [`Self::current`] and sets
    /// [`Self::is_lost`] to `true`.
    pub fn resume(&mut self) {
        let Some(cur) = self.current.clone() else {
            return;
        };
        if self.backend.is_registered(&cur) {
            return;
        }
        if !self.register(&cur) {
            // Another app may have claimed these keys while we were recording.
            self.current = None;
            self.lost = true;
        }
    }

    /// Atomically changes the active shortcut to `value`, persisting via `save`.
    ///
    /// Restores the previous shortcut first and keeps it active until both registration
    /// and `save(value)` succeed. If `save` fails, unregisters the newly claimed shortcut
    /// and returns [`ChangeError::Unsaved`].
    pub fn change<F, E>(&mut self, value: &str, save: F) -> Result<String, ChangeError>
    where
        F: FnOnce(&str) -> Result<(), E>,
    {
        if parse(value, self.platform).is_none() {
            self.resume();
            return Err(ChangeError::Unsuitable);
        }

        let owner = self.conflicts.check_conflict(value, self.platform);
        // Restore the old keys first. Keep them until both registration and the
        // synchronous settings write have succeeded.
        let same = self.current.as_deref() == Some(value);
        self.resume();

        let registration_failed = if same {
            self.current.is_none()
        } else {
            !self.register(value)
        };
        if owner.is_some() || registration_failed {
            return Err(ChangeError::Taken { owner });
        }

        if save(value).is_err() {
            if !same {
                self.backend.unregister(value);
            }
            return Err(ChangeError::Unsaved);
        }

        if !same {
            self.pause();
        }
        self.current = Some(value.to_string());
        self.lost = false;
        Ok(value.to_string())
    }

    /// Convenience variant of [`Self::change`] when no external persistence step is needed.
    pub fn change_no_save(&mut self, value: &str) -> Result<String, ChangeError> {
        self.change(value, |_| Ok::<(), ()>(()))
    }
}

/// Native Windows [`GlobalShortcutBackend`] powered by `RegisterHotKey` / `UnregisterHotKey`
/// on a dedicated Win32 message-pump thread.
#[cfg(windows)]
pub struct Win32GlobalShortcut {
    thread_id: u32,
    cmd_tx: Mutex<std::sync::mpsc::Sender<Win32Command>>,
    registered: Mutex<HashMap<String, i32>>,
    next_id: Mutex<i32>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

#[cfg(windows)]
enum Win32Command {
    Register {
        id: i32,
        modifiers: u32,
        vk: u32,
        callback: HotkeyCallback,
        reply: std::sync::mpsc::Sender<bool>,
    },
    Unregister {
        id: i32,
        reply: std::sync::mpsc::Sender<()>,
    },
    Shutdown,
}

#[cfg(windows)]
impl Win32GlobalShortcut {
    /// Custom thread message waking the hotkey pump thread to drain pending commands.
    const WM_HOTKEY_CMD: u32 = windows::Win32::UI::WindowsAndMessaging::WM_APP + 1;

    /// Maximum valid application hotkey ID (`0x0000..=0xBFFF` per Win32 `RegisterHotKey` docs).
    const MAX_HOTKEY_ID: i32 = 0xBFFF;

    /// Spawns the dedicated Win32 `WM_HOTKEY` message-pump thread.
    pub fn new() -> Result<Self, WinError> {
        use windows::Win32::System::Threading::GetCurrentThreadId;
        use windows::Win32::UI::Input::KeyboardAndMouse::{
            HOT_KEY_MODIFIERS, RegisterHotKey, UnregisterHotKey,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            GetMessageW, MSG, PM_NOREMOVE, PeekMessageW, WM_HOTKEY,
        };

        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<Win32Command>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<u32>();

        let handle = std::thread::Builder::new()
            .name("skystrike-hotkey".to_string())
            .spawn(move || {
                let mut msg = MSG::default();
                // Force creation of the thread message queue before advertising thread_id.
                unsafe {
                    let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                }
                let tid = unsafe { GetCurrentThreadId() };
                let _ = ready_tx.send(tid);

                let mut callbacks: HashMap<i32, HotkeyCallback> = HashMap::new();

                loop {
                    let ret = unsafe { GetMessageW(&mut msg, None, 0, 0).0 };
                    if ret <= 0 {
                        break;
                    }

                    if msg.message == WM_HOTKEY {
                        let id = msg.wParam.0 as i32;
                        if let Some(cb) = callbacks.get(&id).cloned() {
                            cb();
                        }
                    } else if msg.message == Self::WM_HOTKEY_CMD {
                        let mut shutdown = false;
                        while let Ok(cmd) = cmd_rx.try_recv() {
                            match cmd {
                                Win32Command::Register {
                                    id,
                                    modifiers,
                                    vk,
                                    callback,
                                    reply,
                                } => {
                                    let ok = unsafe {
                                        RegisterHotKey(None, id, HOT_KEY_MODIFIERS(modifiers), vk)
                                    }
                                    .is_ok();
                                    if ok {
                                        callbacks.insert(id, callback);
                                    }
                                    let _ = reply.send(ok);
                                }
                                Win32Command::Unregister { id, reply } => {
                                    let _ = unsafe { UnregisterHotKey(None, id) };
                                    callbacks.remove(&id);
                                    let _ = reply.send(());
                                }
                                Win32Command::Shutdown => {
                                    shutdown = true;
                                }
                            }
                        }
                        if shutdown {
                            break;
                        }
                    }
                }

                // Clean up any remaining registrations on thread exit.
                for id in callbacks.keys().copied() {
                    let _ = unsafe { UnregisterHotKey(None, id) };
                }
            })
            .map_err(|e| WinError::Os(format!("failed to spawn skystrike-hotkey thread: {e}")))?;

        let thread_id = ready_rx.recv().map_err(|_| {
            WinError::Os("skystrike-hotkey thread exited before initializing".to_string())
        })?;

        Ok(Self {
            thread_id,
            cmd_tx: Mutex::new(cmd_tx),
            registered: Mutex::new(HashMap::new()),
            next_id: Mutex::new(1),
            worker: Mutex::new(Some(handle)),
        })
    }

    fn allocate_id(&self, active: &HashMap<String, i32>) -> Option<i32> {
        let mut cursor = self.next_id.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..Self::MAX_HOTKEY_ID {
            let candidate = *cursor;
            *cursor = if candidate >= Self::MAX_HOTKEY_ID {
                1
            } else {
                candidate + 1
            };
            if !active.values().any(|&existing| existing == candidate) {
                return Some(candidate);
            }
        }
        None
    }

    fn wake_pump(&self, message: u32) -> bool {
        use windows::Win32::Foundation::{LPARAM, WPARAM};
        use windows::Win32::UI::WindowsAndMessaging::PostThreadMessageW;

        unsafe { PostThreadMessageW(self.thread_id, message, WPARAM(0), LPARAM(0)) }.is_ok()
    }

    /// Unregisters all hotkeys currently held by this backend.
    pub fn unregister_all(&self) {
        let keys: Vec<String> = {
            let map = self.registered.lock().unwrap_or_else(|e| e.into_inner());
            map.keys().cloned().collect()
        };
        for key in keys {
            self.unregister(&key);
        }
    }
}

#[cfg(windows)]
impl GlobalShortcutBackend for Win32GlobalShortcut {
    fn register(&self, accelerator: &str, callback: HotkeyCallback) -> bool {
        let Some(parsed) = parse(accelerator, Platform::Win32) else {
            return false;
        };
        let Some(spec) = parsed.to_win32(true) else {
            return false;
        };

        let id = {
            let map = self.registered.lock().unwrap_or_else(|e| e.into_inner());
            if map.contains_key(accelerator) {
                return false;
            }
            match self.allocate_id(&map) {
                Some(id) => id,
                None => return false,
            }
        };

        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        if self
            .cmd_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(Win32Command::Register {
                id,
                modifiers: spec.modifiers,
                vk: spec.vk,
                callback,
                reply: reply_tx,
            })
            .is_err()
        {
            return false;
        }
        if !self.wake_pump(Self::WM_HOTKEY_CMD) {
            return false;
        }
        let ok = reply_rx.recv().unwrap_or(false);
        if ok {
            let mut map = self.registered.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(accelerator.to_string(), id);
        }
        ok
    }

    fn unregister(&self, accelerator: &str) {
        let id = {
            let mut map = self.registered.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(accelerator)
        };
        let Some(id) = id else {
            return;
        };

        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        if self
            .cmd_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(Win32Command::Unregister {
                id,
                reply: reply_tx,
            })
            .is_ok()
            && self.wake_pump(Self::WM_HOTKEY_CMD)
        {
            let _ = reply_rx.recv();
        }
    }

    fn is_registered(&self, accelerator: &str) -> bool {
        let map = self.registered.lock().unwrap_or_else(|e| e.into_inner());
        map.contains_key(accelerator)
    }
}

#[cfg(windows)]
impl Drop for Win32GlobalShortcut {
    fn drop(&mut self) {
        use windows::Win32::UI::WindowsAndMessaging::WM_QUIT;

        let _ = self
            .cmd_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(Win32Command::Shutdown);
        let _ = self.wake_pump(Self::WM_HOTKEY_CMD);
        let _ = self.wake_pump(WM_QUIT);

        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct MockBackend {
        registered: Mutex<HashMap<String, HotkeyCallback>>,
        blocked: Mutex<HashSet<String>>,
    }

    impl MockBackend {
        fn block(&self, accel: &str) {
            self.blocked.lock().unwrap().insert(accel.to_string());
        }

        fn unblock(&self, accel: &str) {
            self.blocked.lock().unwrap().remove(accel);
        }

        fn trigger(&self, accel: &str) {
            let cb = self.registered.lock().unwrap().get(accel).cloned();
            if let Some(cb) = cb {
                cb();
            }
        }
    }

    impl GlobalShortcutBackend for Arc<MockBackend> {
        fn register(&self, accelerator: &str, callback: HotkeyCallback) -> bool {
            if self.blocked.lock().unwrap().contains(accelerator) {
                return false;
            }
            let mut map = self.registered.lock().unwrap();
            if map.contains_key(accelerator) {
                return false;
            }
            map.insert(accelerator.to_string(), callback);
            true
        }

        fn unregister(&self, accelerator: &str) {
            self.registered.lock().unwrap().remove(accelerator);
        }

        fn is_registered(&self, accelerator: &str) -> bool {
            self.registered.lock().unwrap().contains_key(accelerator)
        }
    }

    struct MapConflicts(BTreeMap<u32, SymbolicHotkeyEntry>);

    impl ConflictChecker for MapConflicts {
        fn check_conflict(&self, value: &str, platform: Platform) -> Option<String> {
            conflict_with_table(value, platform, &self.0)
        }
    }

    fn noop_toggle() -> HotkeyCallback {
        Arc::new(|| {})
    }

    #[test]
    fn parse_valid_shortcuts_on_win32() {
        let parsed = parse("Control+Space", Platform::Win32).unwrap();
        assert_eq!(parsed.keys, vec![Modifier::Control]);
        assert_eq!(parsed.key, HotkeyKey::Space);
        assert_eq!(parsed.accelerator(), "Control+Space");

        let spec = parsed.to_win32(true).unwrap();
        assert_eq!(spec.modifiers, WIN_MOD_CONTROL | WIN_MOD_NOREPEAT);
        assert_eq!(spec.vk, 0x20);

        let fn_key = parse("Shift+F12", Platform::Win32).unwrap();
        assert_eq!(fn_key.keys, vec![Modifier::Shift]);
        assert_eq!(fn_key.key, HotkeyKey::Function(12));
        let fn_spec = fn_key.to_win32(false).unwrap();
        assert_eq!(fn_spec.modifiers, WIN_MOD_SHIFT);
        assert_eq!(fn_spec.vk, 0x7B);

        let multi = parse("Control+Alt+Shift+Z", Platform::Win32).unwrap();
        assert_eq!(
            multi.keys,
            vec![Modifier::Control, Modifier::Alt, Modifier::Shift]
        );
        assert_eq!(multi.key, HotkeyKey::Alnum('Z'));
        assert_eq!(multi.to_win32(false).unwrap().vk, 'Z' as u32);

        let f24 = parse("Alt+F24", Platform::Win32).unwrap();
        assert_eq!(f24.key, HotkeyKey::Function(24));
        assert_eq!(f24.to_win32(false).unwrap().vk, 0x87);
    }

    #[test]
    fn parse_rejects_invalid_and_platform_forbidden_shortcuts() {
        // Missing modifiers or unknown keys.
        assert!(parse("", Platform::Win32).is_none());
        assert!(parse("Space", Platform::Win32).is_none());
        assert!(parse("Control+", Platform::Win32).is_none());
        assert!(parse("Control+a", Platform::Win32).is_none());
        assert!(parse("Control+F0", Platform::Win32).is_none());
        assert!(parse("Control+F01", Platform::Win32).is_none());
        assert!(parse("Control+F25", Platform::Win32).is_none());
        assert!(parse("Control+Control+Space", Platform::Win32).is_none());

        // Shift alone rejected for non-function keys, allowed for function keys.
        assert!(parse("Shift+A", Platform::Win32).is_none());
        assert!(parse("Shift+Space", Platform::Win32).is_none());
        assert!(parse("Shift+F1", Platform::Win32).is_some());

        // Platform modifier rules.
        assert!(parse("Command+Space", Platform::Win32).is_none());
        assert!(parse("Super+Space", Platform::Win32).is_none());
        assert!(parse("Command+Space", Platform::Linux).is_none());
        assert!(parse("Super+Space", Platform::Linux).is_some());
        assert!(parse("Command+Space", Platform::Darwin).is_some());
        assert!(parse("Super+Space", Platform::Darwin).is_none());
    }

    #[test]
    fn labels_match_platform_keycaps() {
        assert_eq!(
            labels("Control+Alt+Space", Platform::Win32),
            vec!["Ctrl", "Alt", "Space"]
        );
        assert_eq!(
            labels("Command+Alt+Shift+Space", Platform::Darwin),
            vec!["⌘", "⌥", "⇧", "Space"]
        );
        assert_eq!(labels("Control+F8", Platform::Darwin), vec!["⌃", "F8"]);
        assert!(labels("Super+Space", Platform::Win32).is_empty());
    }

    #[test]
    fn conflict_detection_windows_and_darwin_plist() {
        assert_eq!(conflict("Control+Space", Platform::Win32), None);
        assert_eq!(conflict("Control+Space", Platform::Linux), None);
        assert_eq!(
            conflict("Command+Space", Platform::Darwin).as_deref(),
            Some("Spotlight")
        );
        assert_eq!(
            conflict("Command+Alt+Space", Platform::Darwin).as_deref(),
            Some("Finder")
        );
        assert_eq!(conflict("Control+Space", Platform::Darwin), None);

        // Disable Spotlight (64), remap input source (60) to Control+Space.
        let json = r#"{
            "AppleSymbolicHotKeys": {
                "64": { "enabled": false, "value": { "parameters": [32, 49, 1048576] } },
                "60": { "enabled": true, "value": { "parameters": [32, 49, 262144] } }
            }
        }"#;
        let table = parse_darwin_symbolic_hotkeys_json(json);
        assert_eq!(
            conflict_with_table("Command+Space", Platform::Darwin, &table),
            None
        );
        assert_eq!(
            conflict_with_table("Control+Space", Platform::Darwin, &table).as_deref(),
            Some("input")
        );
    }

    #[test]
    fn hotkey_start_fallback_and_lost_flag() {
        let backend = Arc::new(MockBackend::default());
        backend.block("Control+K");
        backend.block("Control+Space");

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let mut hk = Hotkey::with_platform_and_conflicts(
            Arc::clone(&backend),
            Arc::new(move || {
                hits_cb.fetch_add(1, Ordering::SeqCst);
            }),
            Platform::Win32,
            DefaultConflictChecker,
        );

        let chosen = hk.start(Some("Control+K"));
        assert_eq!(chosen.as_deref(), Some("Alt+Space"));
        assert_eq!(hk.current(), Some("Alt+Space"));
        assert!(hk.is_lost());

        backend.trigger("Alt+Space");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn hotkey_start_with_no_saved_does_not_mark_lost() {
        let backend = Arc::new(MockBackend::default());
        let mut hk = Hotkey::with_platform_and_conflicts(
            Arc::clone(&backend),
            noop_toggle(),
            Platform::Win32,
            DefaultConflictChecker,
        );

        assert_eq!(hk.start(None).as_deref(), Some("Control+Space"));
        assert!(!hk.is_lost());
    }

    #[test]
    fn hotkey_pause_resume_and_loss_while_paused() {
        let backend = Arc::new(MockBackend::default());
        let mut hk = Hotkey::with_platform_and_conflicts(
            Arc::clone(&backend),
            noop_toggle(),
            Platform::Win32,
            DefaultConflictChecker,
        );

        assert_eq!(
            hk.start(Some("Control+Space")).as_deref(),
            Some("Control+Space")
        );
        hk.pause();
        assert!(!backend.is_registered("Control+Space"));

        // Re-acquiring succeeds if unblocked.
        hk.resume();
        assert!(backend.is_registered("Control+Space"));
        assert!(!hk.is_lost());

        // Another app claims the shortcut while paused.
        hk.pause();
        backend.block("Control+Space");
        hk.resume();
        assert_eq!(hk.current(), None);
        assert!(hk.is_lost());
    }

    #[test]
    fn hotkey_change_transactional_save_and_rollback() {
        let backend = Arc::new(MockBackend::default());
        let mut hk = Hotkey::with_platform_and_conflicts(
            Arc::clone(&backend),
            noop_toggle(),
            Platform::Win32,
            DefaultConflictChecker,
        );

        hk.start(Some("Control+Space"));
        hk.pause();

        // 1. Unsuitable restores old shortcut.
        assert_eq!(
            hk.change("Shift+A", |_| Ok::<(), ()>(())),
            Err(ChangeError::Unsuitable)
        );
        assert_eq!(hk.current(), Some("Control+Space"));
        assert!(backend.is_registered("Control+Space"));

        // 2. Save failure unregisters candidate and preserves old shortcut.
        hk.pause();
        assert_eq!(
            hk.change("Alt+F8", |_| Err("disk full")),
            Err(ChangeError::Unsaved)
        );
        assert_eq!(hk.current(), Some("Control+Space"));
        assert!(backend.is_registered("Control+Space"));
        assert!(!backend.is_registered("Alt+F8"));

        // 3. Taken shortcut preserves old shortcut.
        backend.block("Alt+Space");
        hk.pause();
        assert_eq!(
            hk.change("Alt+Space", |_| Ok::<(), ()>(())),
            Err(ChangeError::Taken { owner: None })
        );
        assert_eq!(hk.current(), Some("Control+Space"));
        assert!(backend.is_registered("Control+Space"));

        // 4. Successful change unregisters old shortcut and keeps new one.
        backend.unblock("Alt+Space");
        hk.pause();
        let saved = Mutex::new(String::new());
        let res = hk.change("Alt+Space", |next| {
            *saved.lock().unwrap() = next.to_string();
            Ok::<(), ()>(())
        });
        assert_eq!(res.as_deref(), Ok("Alt+Space"));
        assert_eq!(*saved.lock().unwrap(), "Alt+Space");
        assert_eq!(hk.current(), Some("Alt+Space"));
        assert!(!hk.is_lost());
        assert!(backend.is_registered("Alt+Space"));
        assert!(!backend.is_registered("Control+Space"));
    }

    #[test]
    fn hotkey_change_reports_darwin_conflict_owner() {
        let backend = Arc::new(MockBackend::default());
        let mut hk = Hotkey::with_platform_and_conflicts(
            Arc::clone(&backend),
            noop_toggle(),
            Platform::Darwin,
            MapConflicts(standard_darwin_shortcuts()),
        );
        hk.start(Some("Control+Space"));
        hk.pause();

        let err = hk
            .change("Command+Space", |_| Ok::<(), ()>(()))
            .unwrap_err();
        assert_eq!(
            err,
            ChangeError::Taken {
                owner: Some("Spotlight".to_string())
            }
        );
        assert!(backend.is_registered("Control+Space"));
    }
}
