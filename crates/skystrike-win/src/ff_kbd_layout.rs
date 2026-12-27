//! Active keyboard layout mapping from characters and key names to Windows
//! virtual-key (`VK_*`) codes and required layer modifier flags.
//!
//! Clean-room Rust 2024 port of Freefall's `KeyboardLayout.swift`, adapted
//! natively for Windows 11 (`GetKeyboardLayout`, `GetKeyboardLayoutList`,
//! `MapVirtualKeyExW`, `ToUnicodeEx` with `TOUNICODE_NO_DEAD_KEYS`).
//!
//! Virtual-key codes represent layout/positional keys rather than universal
//! letters: on AZERTY, typing `'a'` requires the physical key mapped to `'a'`
//! on that layout rather than blindly assuming US-ANSI positions, and on ISO
//! European layouts punctuation such as `'='`, `'/'`, `'['`, `']'`, and `'@'`
//! requires Shift or AltGr (`Ctrl+Alt`) on main-keyboard keys rather than
//! ANSI positions or numeric keypad keys.
//!
//! For non-Latin layouts (e.g. Cyrillic, Greek, Hebrew, Arabic), ASCII-capable
//! fallback keys are merged in for any unmapped characters so Latin shortcuts
//! like `ctrl+c`, `ctrl+l`, or `win+r` continue to resolve.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::ff_win_keys::normalize_key_alias;

// ---------------------------------------------------------------------------
// Modifier flag constants (matching Freefall's Keys.modifierFlags bitmask)
// ---------------------------------------------------------------------------

/// No layer modifiers required.
pub const MOD_FLAG_NONE: u64 = 0;
/// Shift layer modifier flag.
pub const MOD_FLAG_SHIFT: u64 = 0x0002_0000;
/// Control layer modifier flag.
pub const MOD_FLAG_CONTROL: u64 = 0x0004_0000;
/// Alt / Option layer modifier flag.
pub const MOD_FLAG_ALT: u64 = 0x0008_0000;
/// Windows / Command modifier flag.
pub const MOD_FLAG_WIN: u64 = 0x0010_0000;
/// AltGr layer modifier flag on ISO/European Windows layouts (`Ctrl + Alt`).
pub const MOD_FLAG_ALTGR: u64 = MOD_FLAG_CONTROL | MOD_FLAG_ALT;

/// `ToUnicodeEx` flag bit 2 (Windows 10 1607+): do not modify the active
/// thread's kernel dead-key state while probing keys.
pub const TOUNICODE_NO_DEAD_KEYS: u32 = 0x0004;

// Win32 modifier virtual-key codes used in `ToUnicodeEx` key-state arrays.
const VK_SHIFT: usize = 0x10;
const VK_CONTROL: usize = 0x11;
const VK_MENU: usize = 0x12;

// Side-specific modifier virtual-key codes for `SendInput` callers.
const VK_LSHIFT: u16 = 0xA0;
const VK_LCONTROL: u16 = 0xA2;
const VK_LMENU: u16 = 0xA4;
const VK_RMENU: u16 = 0xA5;
const VK_LWIN: u16 = 0x5B;

/// Main-keyboard virtual-key codes scanned across all modifier layers BEFORE
/// [`AUX_KEYBOARD_VKS`] so numeric keypad keys never shadow shifted or AltGr
/// punctuation on ISO layouts (e.g. `Shift+0` -> `'='` beats `VK_OEM_NEC_EQUAL`,
/// and `Shift+7` -> `'/'` beats `VK_DIVIDE`).
pub const MAIN_KEYBOARD_VKS: &[u16] = &[
    // Digits 0..=9
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, // Letters A..=Z
    0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F, 0x50,
    0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, // Space
    0x20, // OEM punctuation keys (US-ANSI + ISO VK_OEM_102)
    0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF, 0xE2,
];

/// Auxiliary / numeric-keypad virtual-key codes scanned only after
/// [`MAIN_KEYBOARD_VKS`].
pub const AUX_KEYBOARD_VKS: &[u16] = &[
    // VK_NUMPAD0..=VK_NUMPAD9, VK_MULTIPLY..=VK_DIVIDE
    0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F,
    // VK_OEM_NEC_EQUAL
    0x92,
];

// ---------------------------------------------------------------------------
// KeyStroke & LayerMod
// ---------------------------------------------------------------------------

/// A resolved Windows virtual-key code together with any layer modifier flags
/// required to produce the target character on the active keyboard layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct KeyStroke {
    /// Windows Virtual-Key (`VK_*`) code.
    pub code: u16,
    /// Modifier bitmask (`MOD_FLAG_SHIFT`, `MOD_FLAG_ALTGR`, etc.).
    pub flags: u64,
}

impl KeyStroke {
    /// Creates a [`KeyStroke`] with explicit virtual-key code and modifier flags.
    #[inline]
    pub const fn new(code: u16, flags: u64) -> Self {
        Self { code, flags }
    }

    /// Creates a [`KeyStroke`] with no layer modifier flags (`flags == 0`).
    #[inline]
    pub const fn unmodified(code: u16) -> Self {
        Self {
            code,
            flags: MOD_FLAG_NONE,
        }
    }

    /// Returns `true` when Shift is required.
    #[inline]
    pub const fn has_shift(self) -> bool {
        self.flags & MOD_FLAG_SHIFT != 0
    }

    /// Returns `true` when Control is required.
    #[inline]
    pub const fn has_control(self) -> bool {
        self.flags & MOD_FLAG_CONTROL != 0
    }

    /// Returns `true` when Alt is required.
    #[inline]
    pub const fn has_alt(self) -> bool {
        self.flags & MOD_FLAG_ALT != 0
    }

    /// Returns `true` when Win/Cmd is required.
    #[inline]
    pub const fn has_win(self) -> bool {
        self.flags & MOD_FLAG_WIN != 0
    }

    /// Returns `true` when AltGr (`Ctrl + Alt`) is required.
    #[inline]
    pub const fn has_altgr(self) -> bool {
        (self.flags & MOD_FLAG_ALTGR) == MOD_FLAG_ALTGR
    }

    /// Returns the side-specific Windows modifier virtual-key codes that must
    /// be held down before pressing `self.code`.
    pub fn modifier_vks(self) -> Vec<u16> {
        let mut vks = Vec::new();
        if self.has_altgr() {
            // AltGr is represented on Windows as Ctrl+Alt (or RMENU). Using
            // VK_LCONTROL + VK_RMENU matches Windows keyboard-driver AltGr state.
            vks.push(VK_LCONTROL);
            vks.push(VK_RMENU);
        } else {
            if self.has_control() {
                vks.push(VK_LCONTROL);
            }
            if self.has_alt() {
                vks.push(VK_LMENU);
            }
        }
        if self.has_shift() {
            vks.push(VK_LSHIFT);
        }
        if self.has_win() {
            vks.push(VK_LWIN);
        }
        vks
    }
}

/// Modifier layer combination probed against a keyboard layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LayerMod(u8);

impl LayerMod {
    pub const NONE: Self = Self(0);
    pub const SHIFT: Self = Self(1 << 0);
    pub const CONTROL: Self = Self(1 << 1);
    pub const ALT: Self = Self(1 << 2);
    pub const ALTGR: Self = Self((1 << 1) | (1 << 2));
    pub const SHIFT_ALTGR: Self = Self((1 << 0) | (1 << 1) | (1 << 2));

    /// Raw layer bitmask.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if Shift is set in this layer.
    #[inline]
    pub const fn has_shift(self) -> bool {
        self.0 & Self::SHIFT.0 != 0
    }

    /// Returns `true` if Control is set in this layer.
    #[inline]
    pub const fn has_control(self) -> bool {
        self.0 & Self::CONTROL.0 != 0
    }

    /// Returns `true` if Alt is set in this layer.
    #[inline]
    pub const fn has_alt(self) -> bool {
        self.0 & Self::ALT.0 != 0
    }

    /// Converts this layer into the 256-byte Win32 key-state array expected by
    /// `ToUnicodeEx`.
    pub fn to_key_state(self) -> [u8; 256] {
        let mut state = [0u8; 256];
        if self.has_shift() {
            state[VK_SHIFT] = 0x80;
        }
        if self.has_control() {
            state[VK_CONTROL] = 0x80;
        }
        if self.has_alt() {
            state[VK_MENU] = 0x80;
        }
        state
    }

    /// Converts this layer into [`KeyStroke::flags`] modifier bits.
    #[inline]
    pub const fn to_modifier_flags(self) -> u64 {
        let mut flags = MOD_FLAG_NONE;
        if self.has_shift() {
            flags |= MOD_FLAG_SHIFT;
        }
        if self.has_control() {
            flags |= MOD_FLAG_CONTROL;
        }
        if self.has_alt() {
            flags |= MOD_FLAG_ALT;
        }
        flags
    }
}

/// Ordered keyboard layers probed for each key group:
/// unshifted -> Shift -> AltGr (`Ctrl+Alt`) -> Shift+AltGr.
pub const PROBE_LAYERS: [LayerMod; 4] = [
    LayerMod::NONE,
    LayerMod::SHIFT,
    LayerMod::ALTGR,
    LayerMod::SHIFT_ALTGR,
];

// ---------------------------------------------------------------------------
// Pure table construction, fallback merging & named-key resolution
// ---------------------------------------------------------------------------

/// Builds a character -> [`KeyStroke`] lookup table using the supplied `probe`
/// function `(vk, layer) -> Option<String>`.
///
/// Scans [`MAIN_KEYBOARD_VKS`] across all [`PROBE_LAYERS`] before
/// [`AUX_KEYBOARD_VKS`] so main-keyboard keys (even shifted or AltGr) always
/// take precedence over numeric-keypad keys. Keys are stored under their
/// lowercased single-character string; control characters (`< 0x20` or `0x7F`)
/// and multi-character strings are ignored.
pub fn build_table<F>(mut probe: F) -> HashMap<String, KeyStroke>
where
    F: FnMut(u16, LayerMod) -> Option<String>,
{
    let mut out = HashMap::new();
    for codes in [MAIN_KEYBOARD_VKS, AUX_KEYBOARD_VKS] {
        for layer in PROBE_LAYERS {
            let flags = layer.to_modifier_flags();
            for &code in codes {
                let Some(raw) = probe(code, layer) else {
                    continue;
                };
                let lower = raw.to_lowercase();
                let mut chars = lower.chars();
                let (Some(ch), None) = (chars.next(), chars.next()) else {
                    continue;
                };
                let scalar = u32::from(ch);
                if scalar < 0x20 || scalar == 0x7F {
                    continue;
                }
                out.entry(lower).or_insert(KeyStroke::new(code, flags));
            }
        }
    }
    out
}

/// Merges `fallback` entries into `primary` without overwriting any character
/// already mapped by `primary`.
///
/// Used to populate ASCII-capable fallback keys on non-Latin layouts (e.g.
/// Cyrillic, Greek, Hebrew, Arabic) so Latin shortcuts like `ctrl+c` or
/// `ctrl+l` still resolve.
pub fn merge_fallback(
    primary: &mut HashMap<String, KeyStroke>,
    fallback: &HashMap<String, KeyStroke>,
) {
    for (k, &v) in fallback {
        primary.entry(k.clone()).or_insert(v);
    }
}

/// Static US-ANSI ASCII fallback table used when no Latin `HKL` is installed
/// in the system keyboard layout list.
pub fn ascii_fallback_table() -> HashMap<String, KeyStroke> {
    let mut map = HashMap::with_capacity(64);
    for c in 'a'..='z' {
        map.insert(
            c.to_string(),
            KeyStroke::unmodified(u16::from(c.to_ascii_uppercase() as u8)),
        );
    }
    for c in '0'..='9' {
        map.insert(c.to_string(), KeyStroke::unmodified(u16::from(c as u8)));
    }
    map.insert(" ".to_string(), KeyStroke::unmodified(0x20));
    const US_OEM: &[(char, u16, u64)] = &[
        (';', 0xBA, MOD_FLAG_NONE),
        (':', 0xBA, MOD_FLAG_SHIFT),
        ('=', 0xBB, MOD_FLAG_NONE),
        ('+', 0xBB, MOD_FLAG_SHIFT),
        (',', 0xBC, MOD_FLAG_NONE),
        ('<', 0xBC, MOD_FLAG_SHIFT),
        ('-', 0xBD, MOD_FLAG_NONE),
        ('_', 0xBD, MOD_FLAG_SHIFT),
        ('.', 0xBE, MOD_FLAG_NONE),
        ('>', 0xBE, MOD_FLAG_SHIFT),
        ('/', 0xBF, MOD_FLAG_NONE),
        ('?', 0xBF, MOD_FLAG_SHIFT),
        ('`', 0xC0, MOD_FLAG_NONE),
        ('~', 0xC0, MOD_FLAG_SHIFT),
        ('[', 0xDB, MOD_FLAG_NONE),
        ('{', 0xDB, MOD_FLAG_SHIFT),
        ('\\', 0xDC, MOD_FLAG_NONE),
        ('|', 0xDC, MOD_FLAG_SHIFT),
        (']', 0xDD, MOD_FLAG_NONE),
        ('}', 0xDD, MOD_FLAG_SHIFT),
        ('\'', 0xDE, MOD_FLAG_NONE),
        ('"', 0xDE, MOD_FLAG_SHIFT),
        ('!', 0x31, MOD_FLAG_SHIFT),
        ('@', 0x32, MOD_FLAG_SHIFT),
        ('#', 0x33, MOD_FLAG_SHIFT),
        ('$', 0x34, MOD_FLAG_SHIFT),
        ('%', 0x35, MOD_FLAG_SHIFT),
        ('^', 0x36, MOD_FLAG_SHIFT),
        ('&', 0x37, MOD_FLAG_SHIFT),
        ('*', 0x38, MOD_FLAG_SHIFT),
        ('(', 0x39, MOD_FLAG_SHIFT),
        (')', 0x30, MOD_FLAG_SHIFT),
    ];
    for &(ch, vk, flags) in US_OEM {
        map.entry(ch.to_string())
            .or_insert(KeyStroke::new(vk, flags));
    }
    map
}

/// Resolves a canonical named key (non-character key such as `"return"`,
/// `"tab"`, `"left"`, `"f12"`, `"cmd"`, `"shift"`) to its fixed Windows
/// virtual-key code.
pub fn named_key_code(canonical: &str) -> Option<u16> {
    match canonical {
        "delete" | "backspace" => Some(0x08),
        "tab" => Some(0x09),
        "return" | "enter" => Some(0x0D),
        "capslock" => Some(0x14),
        "escape" | "esc" => Some(0x1B),
        "space" => Some(0x20),
        "pageup" => Some(0x21),
        "pagedown" => Some(0x22),
        "end" => Some(0x23),
        "home" => Some(0x24),
        "left" => Some(0x25),
        "up" => Some(0x26),
        "right" => Some(0x27),
        "down" => Some(0x28),
        "insert" | "ins" => Some(0x2D),
        "forwarddelete" => Some(0x2E),
        "help" => Some(0x2F),
        "cmd" | "win" => Some(0x5B),
        "rightcmd" | "rightwin" => Some(0x5C),
        "shift" => Some(0xA0),
        "rightshift" => Some(0xA1),
        "control" | "ctrl" => Some(0xA2),
        "rightcontrol" | "rightctrl" => Some(0xA3),
        "option" | "alt" => Some(0xA4),
        "rightoption" | "rightalt" => Some(0xA5),
        "mute" => Some(0xAD),
        "volumedown" => Some(0xAE),
        "volumeup" => Some(0xAF),
        "media_next" => Some(0xB0),
        "media_prev" => Some(0xB1),
        "media_stop" => Some(0xB2),
        "media_play_pause" => Some(0xB3),
        s if s.starts_with('f') && s.len() <= 3 => {
            let n: u16 = s[1..].parse().ok()?;
            (1..=24).contains(&n).then_some(0x70 + n - 1)
        }
        _ => None,
    }
}

/// Formats a raw Win32 `HKL` handle into its canonical 8-character uppercase
/// hexadecimal identifier (e.g. `"04090409"` for US QWERTY, `"F0020409"` for
/// US Dvorak, `"040C040C"` for French AZERTY).
#[inline]
pub fn format_hkl_id(hkl_raw: usize) -> String {
    format!("{:08X}", hkl_raw as u32)
}

/// Returns `true` when the primary language identifier (`lang_id & 0x03FF`)
/// belongs to a Latin-script Windows keyboard layout family.
pub const fn is_latin_lang_id(lang_id: u16) -> bool {
    let primary = lang_id & 0x03FF;
    matches!(
        primary,
        0x03 // Catalan
            | 0x05 // Czech
            | 0x06 // Danish
            | 0x07 // German
            | 0x09 // English
            | 0x0A // Spanish
            | 0x0B // Finnish
            | 0x0C // French
            | 0x0E // Hungarian
            | 0x0F // Icelandic
            | 0x10 // Italian
            | 0x13 // Dutch
            | 0x14 // Norwegian
            | 0x15 // Polish
            | 0x16 // Portuguese
            | 0x18 // Romanian
            | 0x1A // Croatian / Bosnian / Serbian (Latin)
            | 0x1B // Slovak
            | 0x1C // Albanian
            | 0x1D // Swedish
            | 0x1F // Turkish
            | 0x21 // Indonesian
            | 0x24 // Slovenian
            | 0x25 // Estonian
            | 0x26 // Latvian
            | 0x27 // Lithuanian
            | 0x2A // Vietnamese
            | 0x2D // Basque
            | 0x3C // Irish
            | 0x3E // Malay
            | 0x52 // Welsh
    )
}

// ---------------------------------------------------------------------------
// Win32 live HKL probing
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win32 {
    use std::collections::HashMap;

    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayout, GetKeyboardLayoutList, HKL, MAPVK_VK_TO_VSC, MapVirtualKeyExW,
        ToUnicodeEx,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

    use super::{
        KeyStroke, TOUNICODE_NO_DEAD_KEYS, ascii_fallback_table, build_table, format_hkl_id,
        is_latin_lang_id, merge_fallback,
    };

    const LANGID_EN_US: u16 = 0x0409;

    /// Returns the active keyboard layout (`HKL`) of the current foreground
    /// window's thread, falling back to the calling thread's layout when no
    /// foreground window is present.
    pub fn foreground_hkl() -> HKL {
        // SAFETY: Read-only Win32 queries with no borrowed pointers.
        unsafe {
            let thread = GetWindowThreadProcessId(GetForegroundWindow(), None);
            GetKeyboardLayout(thread)
        }
    }

    /// Probes all [`super::MAIN_KEYBOARD_VKS`] and [`super::AUX_KEYBOARD_VKS`]
    /// against `hkl` via `ToUnicodeEx` with [`TOUNICODE_NO_DEAD_KEYS`] so the
    /// thread's kernel dead-key state is never mutated.
    pub fn table_for_hkl(hkl: HKL) -> HashMap<String, KeyStroke> {
        if hkl.0.is_null() {
            return HashMap::new();
        }
        build_table(|vk, layer| {
            let state = layer.to_key_state();
            let mut buf = [0u16; 8];
            // SAFETY: `state` is a valid 256-byte array, `buf` is a valid
            // mutable UTF-16 buffer, and `TOUNICODE_NO_DEAD_KEYS` prevents
            // kernel dead-key state mutation.
            let len = unsafe {
                let scan = MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_VSC, Some(hkl));
                ToUnicodeEx(
                    u32::from(vk),
                    scan,
                    &state,
                    &mut buf,
                    TOUNICODE_NO_DEAD_KEYS,
                    Some(hkl),
                )
            };
            if len != 1 {
                return None;
            }
            char::from_u32(u32::from(buf[0])).map(|c| c.to_string())
        })
    }

    /// Searches the system's loaded keyboard layouts (`GetKeyboardLayoutList`)
    /// for an ASCII-capable Latin layout, preferring `en-US` (`0x0409`).
    pub fn ascii_capable_hkl() -> Option<HKL> {
        // SAFETY: First call queries count with `None`; second fills an owned Vec.
        let count = unsafe { GetKeyboardLayoutList(None) };
        if count <= 0 {
            return None;
        }
        let mut list = vec![HKL::default(); count as usize];
        let written = unsafe { GetKeyboardLayoutList(Some(&mut list)) };
        if written <= 0 {
            return None;
        }
        list.truncate(written as usize);

        // Prefer exact en-US if loaded.
        if let Some(&hkl) = list
            .iter()
            .find(|h| ((h.0 as usize) as u16) == LANGID_EN_US)
        {
            return Some(hkl);
        }
        // Otherwise pick the first Latin-script layout.
        list.into_iter()
            .find(|h| is_latin_lang_id((h.0 as usize) as u16))
    }

    /// Returns the canonical layout ID string for the current foreground `HKL`.
    pub fn current_layout_id() -> String {
        let hkl = foreground_hkl();
        if hkl.0.is_null() {
            String::new()
        } else {
            format_hkl_id(hkl.0 as usize)
        }
    }

    /// Builds the full active character table for the foreground `HKL`,
    /// merging an ASCII-capable fallback layout (and static US-ANSI fallback)
    /// so Latin shortcuts still resolve on non-Latin layouts.
    pub fn build_active_table() -> HashMap<String, KeyStroke> {
        let hkl = foreground_hkl();
        let mut table = table_for_hkl(hkl);

        if let Some(ascii_hkl) = ascii_capable_hkl()
            && ascii_hkl != hkl
        {
            let ascii_table = table_for_hkl(ascii_hkl);
            merge_fallback(&mut table, &ascii_table);
        }
        // Always ensure basic ASCII shortcuts have a fallback even if only
        // non-Latin layouts are installed on the machine.
        merge_fallback(&mut table, &ascii_fallback_table());
        table
    }
}

#[cfg(windows)]
pub use win32::{ascii_capable_hkl, foreground_hkl, table_for_hkl};

// ---------------------------------------------------------------------------
// LayoutProvider & KeyboardLayout
// ---------------------------------------------------------------------------

/// Abstraction over OS keyboard-layout queries, enabling deterministic unit
/// testing without mutating the desktop's active input language.
pub trait LayoutProvider: Send + Sync {
    /// Returns an opaque identifier for the currently active keyboard layout.
    /// When this value changes, [`KeyboardLayout`] rebuilds its cached table.
    fn current_layout_id(&self) -> String;

    /// Builds the complete character -> [`KeyStroke`] table for the active
    /// layout (including any ASCII-capable fallback entries).
    fn build_active_table(&self) -> HashMap<String, KeyStroke>;
}

/// Default live OS keyboard-layout provider backed by Win32 `HKL` /
/// `ToUnicodeEx` on Windows (and static US-ANSI on non-Windows targets).
#[derive(Debug, Default)]
pub struct Win32LayoutProvider;

impl LayoutProvider for Win32LayoutProvider {
    fn current_layout_id(&self) -> String {
        #[cfg(windows)]
        {
            win32::current_layout_id()
        }
        #[cfg(not(windows))]
        {
            "US-ANSI".to_string()
        }
    }

    fn build_active_table(&self) -> HashMap<String, KeyStroke> {
        #[cfg(windows)]
        {
            win32::build_active_table()
        }
        #[cfg(not(windows))]
        {
            ascii_fallback_table()
        }
    }
}

#[derive(Debug, Default)]
struct LayoutCache {
    table: HashMap<String, KeyStroke>,
    layout_id: String,
    warmed: bool,
}

/// Thread-safe, cached mapper from characters and Freefall/SkyStrike key names
/// to Windows virtual-key codes and required layer modifier flags.
///
/// Mirrors `FreefallClient.KeyboardLayout`: lazily warms on first query (or
/// eagerly via [`Self::warm_up`]), automatically refreshes whenever the active
/// layout ID changes, and safely serves concurrent readers from any thread.
pub struct KeyboardLayout {
    provider: Box<dyn LayoutProvider>,
    cache: Mutex<LayoutCache>,
}

impl std::fmt::Debug for KeyboardLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("KeyboardLayout")
            .field("layout_id", &guard.layout_id)
            .field("warmed", &guard.warmed)
            .field("entries", &guard.table.len())
            .finish()
    }
}

impl Default for KeyboardLayout {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyboardLayout {
    /// Process-wide singleton mirroring `KeyboardLayout.shared`.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<KeyboardLayout> = OnceLock::new();
        SHARED.get_or_init(Self::new)
    }

    /// Creates a new [`KeyboardLayout`] backed by [`Win32LayoutProvider`].
    pub fn new() -> Self {
        Self::with_provider(Box::new(Win32LayoutProvider))
    }

    /// Creates a new [`KeyboardLayout`] with a custom [`LayoutProvider`] (for
    /// deterministic unit tests or custom layout simulation).
    pub fn with_provider(provider: Box<dyn LayoutProvider>) -> Self {
        Self {
            provider,
            cache: Mutex::new(LayoutCache::default()),
        }
    }

    /// Ensures the layout table is populated before background execution.
    pub fn warm_up(&self) {
        self.refresh();
    }

    /// Refreshes the cached lookup table if the layout has not yet been warmed
    /// or if the active layout ID has changed.
    pub fn refresh(&self) {
        let id = self.provider.current_layout_id();
        {
            let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if guard.warmed && guard.layout_id == id && !guard.table.is_empty() {
                return;
            }
        }

        let next_table = if id.is_empty() {
            HashMap::new()
        } else {
            self.provider.build_active_table()
        };

        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.layout_id = id;
        guard.table = next_table;
        guard.warmed = true;
    }

    /// Marks the cached table stale so the next query rebuilds it (e.g. after
    /// observing `WM_INPUTLANGCHANGE`).
    pub fn invalidate(&self) {
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.warmed = false;
    }

    /// Key stroke (virtual-key code + layer modifiers) that types `ch` on the
    /// current layout, or `None` when no single key does. Safe to call from
    /// any thread.
    pub fn stroke(&self, ch: &str) -> Option<KeyStroke> {
        self.refresh();
        let lower = ch.to_lowercase();
        let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.table.get(&lower).copied()
    }

    /// Virtual-key code that types `ch` (lowercased) on the current layout, or
    /// `None` when unavailable.
    pub fn key_code(&self, ch: &str) -> Option<u16> {
        self.stroke(ch).map(|s| s.code)
    }

    /// Resolves a grammar key name to its virtual-key code and layer modifiers:
    /// single-character keys (and aliases that normalize to single characters,
    /// such as `"equal"` -> `"="`) go through the active layout; named keys
    /// (`return`, `tab`, arrows, F-keys, modifiers, media keys) keep their
    /// fixed Windows virtual-key codes.
    pub fn resolve_stroke(&self, key: &str) -> Option<KeyStroke> {
        if key.is_empty() {
            return None;
        }
        if key.chars().count() == 1 {
            return self.stroke(key);
        }
        let canonical = normalize_key_alias(key);
        if canonical.is_empty() {
            return None;
        }
        if canonical.chars().count() == 1 {
            return self.stroke(&canonical);
        }
        named_key_code(&canonical).map(KeyStroke::unmodified)
    }

    /// Resolves a grammar key name to its virtual-key code: character keys go
    /// through the active layout, named keys keep their fixed codes.
    pub fn resolve(&self, key: &str) -> Option<u16> {
        self.resolve_stroke(key).map(|s| s.code)
    }

    /// Returns the identifier of the currently active keyboard layout.
    pub fn current_layout_id(&self) -> String {
        self.refresh();
        let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.layout_id.clone()
    }

    /// Returns a cloned snapshot of the current character -> [`KeyStroke`]
    /// lookup table.
    pub fn snapshot(&self) -> HashMap<String, KeyStroke> {
        self.refresh();
        let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.table.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct MockProvider {
        layout_id: Mutex<String>,
        table: Mutex<HashMap<String, KeyStroke>>,
        build_calls: Arc<AtomicUsize>,
    }

    impl MockProvider {
        fn new(id: &str, table: HashMap<String, KeyStroke>) -> (Self, Arc<AtomicUsize>) {
            let calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    layout_id: Mutex::new(id.to_string()),
                    table: Mutex::new(table),
                    build_calls: Arc::clone(&calls),
                },
                calls,
            )
        }
    }

    impl LayoutProvider for MockProvider {
        fn current_layout_id(&self) -> String {
            self.layout_id.lock().unwrap().clone()
        }

        fn build_active_table(&self) -> HashMap<String, KeyStroke> {
            self.build_calls.fetch_add(1, Ordering::SeqCst);
            self.table.lock().unwrap().clone()
        }
    }

    struct SwitchableProvider {
        state: Arc<Mutex<(String, HashMap<String, KeyStroke>)>>,
        build_calls: Arc<AtomicUsize>,
    }

    impl LayoutProvider for SwitchableProvider {
        fn current_layout_id(&self) -> String {
            self.state.lock().unwrap().0.clone()
        }

        fn build_active_table(&self) -> HashMap<String, KeyStroke> {
            self.build_calls.fetch_add(1, Ordering::SeqCst);
            self.state.lock().unwrap().1.clone()
        }
    }

    #[test]
    fn build_table_prefers_main_shifted_over_numpad_aux() {
        // Simulate an ISO layout where `=` is on Shift+0 (main keyboard) and
        // also on VK_OEM_NEC_EQUAL (0x92, aux), and `/` is on Shift+7 (main)
        // and also on VK_DIVIDE (0x6F, aux).
        let table = build_table(|vk, layer| match (vk, layer) {
            (0x30, LayerMod::SHIFT) => Some("=".into()),
            (0x92, LayerMod::NONE) => Some("=".into()),
            (0x37, LayerMod::SHIFT) => Some("/".into()),
            (0x6F, LayerMod::NONE) => Some("/".into()),
            (0x41, LayerMod::NONE) => Some("a".into()),
            (0x41, LayerMod::SHIFT) => Some("A".into()),
            _ => None,
        });

        assert_eq!(table.get("="), Some(&KeyStroke::new(0x30, MOD_FLAG_SHIFT)));
        assert_eq!(table.get("/"), Some(&KeyStroke::new(0x37, MOD_FLAG_SHIFT)));
        // Unshifted 'a' wins over shifted 'A' (lowercased to "a").
        assert_eq!(table.get("a"), Some(&KeyStroke::unmodified(0x41)));
    }

    #[test]
    fn build_table_handles_azerty_and_iso_altgr_layers() {
        // French AZERTY / German ISO style probe:
        // - physical VK_Q (0x51) produces 'a' unshifted
        // - physical VK_A (0x41) produces 'q' unshifted
        // - physical VK_1 (0x31) produces '&' unshifted, '1' with Shift
        // - physical VK_Q (0x51) produces '@' with AltGr
        // - physical VK_8 (0x38) produces '[' with AltGr
        // - physical VK_9 (0x39) produces ']' with AltGr
        // - physical VK_E (0x45) produces '€' with AltGr
        let table = build_table(|vk, layer| match (vk, layer) {
            (0x51, LayerMod::NONE) => Some("a".into()),
            (0x41, LayerMod::NONE) => Some("q".into()),
            (0x31, LayerMod::NONE) => Some("&".into()),
            (0x31, LayerMod::SHIFT) => Some("1".into()),
            (0x51, LayerMod::ALTGR) => Some("@".into()),
            (0x38, LayerMod::ALTGR) => Some("[".into()),
            (0x39, LayerMod::ALTGR) => Some("]".into()),
            (0x45, LayerMod::ALTGR) => Some("€".into()),
            _ => None,
        });

        assert_eq!(table.get("a"), Some(&KeyStroke::unmodified(0x51)));
        assert_eq!(table.get("q"), Some(&KeyStroke::unmodified(0x41)));
        assert_eq!(table.get("&"), Some(&KeyStroke::unmodified(0x31)));
        assert_eq!(table.get("1"), Some(&KeyStroke::new(0x31, MOD_FLAG_SHIFT)));
        assert_eq!(table.get("@"), Some(&KeyStroke::new(0x51, MOD_FLAG_ALTGR)));
        assert_eq!(table.get("["), Some(&KeyStroke::new(0x38, MOD_FLAG_ALTGR)));
        assert_eq!(table.get("]"), Some(&KeyStroke::new(0x39, MOD_FLAG_ALTGR)));
        assert_eq!(table.get("€"), Some(&KeyStroke::new(0x45, MOD_FLAG_ALTGR)));
    }

    #[test]
    fn build_table_ignores_control_chars_and_multi_char_expansions() {
        let table = build_table(|vk, layer| match (vk, layer) {
            (0x41, LayerMod::NONE) => Some("\x01".into()), // control char
            (0x42, LayerMod::NONE) => Some("\x7f".into()), // DEL
            (0x43, LayerMod::NONE) => Some("ab".into()),   // multi-char expansion
            (0x44, LayerMod::NONE) => Some("".into()),     // empty
            (0x20, LayerMod::NONE) => Some(" ".into()),    // space (0x20) is allowed
            _ => None,
        });

        assert!(!table.contains_key("\x01"));
        assert!(!table.contains_key("\x7f"));
        assert!(!table.contains_key("ab"));
        assert!(!table.contains_key(""));
        assert_eq!(table.get(" "), Some(&KeyStroke::unmodified(0x20)));
    }

    #[test]
    fn merge_fallback_preserves_cyrillic_and_adds_ascii_shortcuts() {
        let mut cyrillic = build_table(|vk, layer| match (vk, layer) {
            (0x43, LayerMod::NONE) => Some("с".into()), // Cyrillic 'с' on physical C
            (0x4C, LayerMod::NONE) => Some("д".into()), // Cyrillic 'д' on physical L
            (0xBE, LayerMod::NONE) => Some("ю".into()), // Cyrillic 'ю' on OEM_PERIOD
            (0xBF, LayerMod::NONE) => Some(".".into()), // '.' on OEM_2 in Russian layout
            _ => None,
        });
        let ascii = ascii_fallback_table();
        merge_fallback(&mut cyrillic, &ascii);

        // Cyrillic primary keys remain intact.
        assert_eq!(cyrillic.get("с"), Some(&KeyStroke::unmodified(0x43)));
        assert_eq!(cyrillic.get("д"), Some(&KeyStroke::unmodified(0x4C)));
        // Primary '.' on OEM_2 (0xBF) is NOT overwritten by US-ANSI OEM_PERIOD (0xBE).
        assert_eq!(cyrillic.get("."), Some(&KeyStroke::unmodified(0xBF)));
        // Latin ASCII shortcuts are filled in from fallback.
        assert_eq!(cyrillic.get("c"), Some(&KeyStroke::unmodified(0x43)));
        assert_eq!(cyrillic.get("l"), Some(&KeyStroke::unmodified(0x4C)));
        assert_eq!(cyrillic.get("v"), Some(&KeyStroke::unmodified(0x56)));
    }

    #[test]
    fn keyboard_layout_caches_and_refreshes_on_layout_switch() {
        let us_table = ascii_fallback_table();
        let azerty_table = build_table(|vk, layer| match (vk, layer) {
            (0x51, LayerMod::NONE) => Some("a".into()),
            (0x41, LayerMod::NONE) => Some("q".into()),
            _ => None,
        });

        let state = Arc::new(Mutex::new(("04090409".to_string(), us_table)));
        let calls = Arc::new(AtomicUsize::new(0));
        let layout = KeyboardLayout::with_provider(Box::new(SwitchableProvider {
            state: Arc::clone(&state),
            build_calls: Arc::clone(&calls),
        }));

        // Warm-up builds once.
        layout.warm_up();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(layout.current_layout_id(), "04090409");
        assert_eq!(layout.key_code("a"), Some(0x41));
        assert_eq!(layout.key_code("A"), Some(0x41));
        // Repeated queries with same layout ID do not rebuild.
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Switch active layout to French AZERTY.
        {
            let mut guard = state.lock().unwrap();
            *guard = ("040C040C".to_string(), azerty_table);
        }
        assert_eq!(layout.key_code("a"), Some(0x51));
        assert_eq!(layout.key_code("q"), Some(0x41));
        assert_eq!(layout.current_layout_id(), "040C040C");
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Invalidate forces rebuild on next lookup even with same ID.
        layout.invalidate();
        assert_eq!(layout.key_code("a"), Some(0x51));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn resolve_stroke_routes_characters_through_layout_and_named_keys_fixed() {
        let iso_table = build_table(|vk, layer| match (vk, layer) {
            (0x51, LayerMod::NONE) => Some("a".into()),
            (0x30, LayerMod::SHIFT) => Some("=".into()),
            (0x20, LayerMod::NONE) => Some(" ".into()),
            _ => None,
        });
        let (provider, _) = MockProvider::new("040C040C", iso_table);
        let layout = KeyboardLayout::with_provider(Box::new(provider));

        // Character keys go through active layout.
        assert_eq!(
            layout.resolve_stroke("a"),
            Some(KeyStroke::unmodified(0x51))
        );
        assert_eq!(
            layout.resolve_stroke("A"),
            Some(KeyStroke::unmodified(0x51))
        );
        assert_eq!(
            layout.resolve_stroke("="),
            Some(KeyStroke::new(0x30, MOD_FLAG_SHIFT))
        );
        // Single-char alias ("equal" -> "=") also goes through active layout!
        assert_eq!(
            layout.resolve_stroke("equal"),
            Some(KeyStroke::new(0x30, MOD_FLAG_SHIFT))
        );
        // Single space character resolves cleanly without being trimmed away.
        assert_eq!(
            layout.resolve_stroke(" "),
            Some(KeyStroke::unmodified(0x20))
        );

        // Named keys keep fixed Win32 VK codes with flags == 0.
        assert_eq!(layout.resolve("return"), Some(0x0D));
        assert_eq!(layout.resolve("Enter"), Some(0x0D));
        assert_eq!(layout.resolve("esc"), Some(0x1B));
        assert_eq!(layout.resolve("tab"), Some(0x09));
        assert_eq!(layout.resolve("space"), Some(0x20));
        assert_eq!(layout.resolve("backspace"), Some(0x08));
        assert_eq!(layout.resolve("del"), Some(0x2E));
        assert_eq!(layout.resolve("left"), Some(0x25));
        assert_eq!(layout.resolve("arrowup"), Some(0x26));
        assert_eq!(layout.resolve("cmd"), Some(0x5B));
        assert_eq!(layout.resolve("ctrl"), Some(0xA2));
        assert_eq!(layout.resolve("alt"), Some(0xA4));
        assert_eq!(layout.resolve("shift"), Some(0xA0));
        assert_eq!(layout.resolve("f1"), Some(0x70));
        assert_eq!(layout.resolve("F12"), Some(0x7B));
        assert_eq!(layout.resolve("f24"), Some(0x87));
        assert_eq!(layout.resolve("mute"), Some(0xAD));

        // Unknown / empty / out-of-range keys return None.
        assert_eq!(layout.resolve(""), None);
        assert_eq!(layout.resolve("f0"), None);
        assert_eq!(layout.resolve("f25"), None);
        assert_eq!(layout.resolve("nonexistent_key"), None);
    }

    #[test]
    fn key_stroke_modifier_helpers_and_layer_state() {
        let s = KeyStroke::new(0x38, MOD_FLAG_ALTGR | MOD_FLAG_SHIFT);
        assert!(s.has_shift());
        assert!(s.has_control());
        assert!(s.has_alt());
        assert!(s.has_altgr());
        assert!(!s.has_win());
        assert_eq!(s.modifier_vks(), vec![VK_LCONTROL, VK_RMENU, VK_LSHIFT]);

        let ks = LayerMod::SHIFT_ALTGR.to_key_state();
        assert_eq!(ks[VK_SHIFT], 0x80);
        assert_eq!(ks[VK_CONTROL], 0x80);
        assert_eq!(ks[VK_MENU], 0x80);
        assert_eq!(ks[0x41], 0);
        assert_eq!(
            LayerMod::SHIFT_ALTGR.to_modifier_flags(),
            MOD_FLAG_SHIFT | MOD_FLAG_ALTGR
        );
    }

    #[test]
    fn hkl_formatting_and_latin_language_detection() {
        assert_eq!(format_hkl_id(0x0409_0409), "04090409");
        assert_eq!(format_hkl_id(0xF002_0409), "F0020409");
        #[cfg(target_pointer_width = "64")]
        assert_eq!(format_hkl_id(0xFFFF_FFFF_F002_0409_usize), "F0020409");

        assert!(is_latin_lang_id(0x0409)); // en-US
        assert!(is_latin_lang_id(0x040C)); // fr-FR
        assert!(is_latin_lang_id(0x0407)); // de-DE
        assert!(!is_latin_lang_id(0x0419)); // ru-RU (Cyrillic)
        assert!(!is_latin_lang_id(0x0408)); // el-GR (Greek)
        assert!(!is_latin_lang_id(0x040D)); // he-IL (Hebrew)
        assert!(!is_latin_lang_id(0x0411)); // ja-JP (Japanese)
    }

    #[test]
    fn keyboard_layout_is_thread_safe_under_concurrent_reads() {
        let (provider, calls) = MockProvider::new("04090409", ascii_fallback_table());
        let layout = Arc::new(KeyboardLayout::with_provider(Box::new(provider)));
        layout.warm_up();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let l = Arc::clone(&layout);
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        assert_eq!(l.key_code("a"), Some(0x41));
                        assert_eq!(l.resolve("return"), Some(0x0D));
                        assert_eq!(l.current_layout_id(), "04090409");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[cfg(windows)]
    #[test]
    fn live_win32_layout_resolves_ascii_and_named_keys() {
        let layout = KeyboardLayout::new();
        layout.warm_up();
        assert!(!layout.current_layout_id().is_empty());
        assert!(layout.key_code("a").is_some());
        assert_eq!(layout.resolve("return"), Some(0x0D));
        assert_eq!(layout.resolve("escape"), Some(0x1B));
    }
}
