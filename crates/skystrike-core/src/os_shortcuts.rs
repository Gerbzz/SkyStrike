//! Spoken-phrase to local desktop shortcut action mapping.
//!
//! Pure-Rust clean-room port of OpenSky's `app/shortcuts.js`.
//! Each recognized phrase maps to a single [`ShortcutAction`]; unrecognized
//! clauses return `None` so callers keep them intact for the model.

use serde::{Deserialize, Serialize};

/// Default vertical scroll magnitude for bare `"scroll up"` / `"scroll down"`,
/// `"more"`, and `"again"`.
pub const DEFAULT_SCROLL_DELTA: i64 = 600;

/// Smaller vertical scroll magnitude for `"a little"`, `"a bit"`, and their
/// `"… more"` variants.
pub const SMALL_SCROLL_DELTA: i64 = 200;

/// Normalized full-screen capture region (`0..=1000` on both axes).
pub const FULL_SCREEN_REGION: (u32, u32, u32, u32) = (0, 0, 1000, 1000);

/// Platform-independent phrase-to-key-chord mappings.
pub const KEY_SHORTCUTS: &[(&str, &str)] = &[
    ("new tab", "primary+t"),
    ("open a new tab", "primary+t"),
    ("open new tab", "primary+t"),
    ("next tab", "ctrl+tab"),
    ("previous tab", "ctrl+shift+tab"),
    ("last tab", "primary+9"),
    ("reopen closed tab", "primary+shift+t"),
    ("reopen the last tab", "primary+shift+t"),
    ("address bar", "primary+l"),
    ("select the address bar", "primary+l"),
    ("focus the address bar", "primary+l"),
    ("find on page", "primary+f"),
    ("find on this page", "primary+f"),
    ("zoom in", "primary+="),
    ("zoom out", "primary+-"),
    ("reset zoom", "primary+0"),
    ("actual size", "primary+0"),
    ("page down", "pagedown"),
    ("page up", "pageup"),
    ("select all", "primary+a"),
    ("copy selection", "primary+c"),
    ("copy the selection", "primary+c"),
    ("copy selected text", "primary+c"),
    ("bold the selection", "primary+b"),
    ("bold selected text", "primary+b"),
    ("italicize the selection", "primary+i"),
    ("italicize selected text", "primary+i"),
    ("underline the selection", "primary+u"),
    ("underline selected text", "primary+u"),
];

/// Platform-dependent navigation phrase mappings: `(phrase, darwin_chord, other_chord)`.
pub const NAVIGATION_SHORTCUTS: &[(&str, &str, &str)] = &[
    ("go back", "primary+[", "alt+left"),
    ("go forward", "primary+]", "alt+right"),
    ("switch apps", "primary+tab", "alt+tab"),
    ("scroll to the top", "primary+up", "ctrl+home"),
    ("scroll to the bottom", "primary+down", "ctrl+end"),
    ("start of line", "primary+left", "home"),
    ("end of line", "primary+right", "end"),
    (
        "select to the start of the line",
        "primary+shift+left",
        "shift+home",
    ),
    (
        "select to the end of the line",
        "primary+shift+right",
        "shift+end",
    ),
    ("select previous word", "alt+shift+left", "ctrl+shift+left"),
    ("select next word", "alt+shift+right", "ctrl+shift+right"),
];

/// Target desktop platform used to resolve OS-specific navigation chords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// macOS (`"darwin"` in Node/Electron).
    Darwin,
    /// Windows (`"win32"` in Node/Electron).
    Win32,
    /// Linux or any other non-macOS platform.
    Other,
}

impl Platform {
    /// Parses a Node/Electron `process.platform` string into a [`Platform`].
    pub fn from_platform_str(platform: &str) -> Self {
        match platform {
            "darwin" => Self::Darwin,
            "win32" => Self::Win32,
            _ => Self::Other,
        }
    }

    /// Returns the [`Platform`] for the current compilation target.
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Win32
        } else {
            Self::Other
        }
    }

    /// Returns `true` when this platform uses macOS navigation bindings.
    pub const fn is_darwin(self) -> bool {
        matches!(self, Self::Darwin)
    }

    /// Canonical wire string matching Node's `process.platform` convention.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Darwin => "darwin",
            Self::Win32 => "win32",
            Self::Other => "other",
        }
    }
}

/// Local desktop action produced by [`shortcut`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ShortcutAction {
    /// Press a single key or chord (e.g. `"primary+t"`, `"ctrl+tab"`, `"left"`).
    Press { text: String },
    /// Vertical scroll delta (`dy < 0` scrolls up, `dy > 0` scrolls down).
    Scroll { dy: i64 },
    /// Right-click at the current pointer location.
    RightClick,
    /// Double-click at the current pointer location.
    DoubleClick,
    /// Capture/copy a normalized screen region (`0..=1000` on both axes).
    CopyRegion { x: u32, y: u32, w: u32, h: u32 },
}

impl ShortcutAction {
    /// Convenience constructor for [`ShortcutAction::Press`].
    pub fn press(text: impl Into<String>) -> Self {
        Self::Press { text: text.into() }
    }

    /// Convenience constructor for [`ShortcutAction::Scroll`].
    pub const fn scroll(dy: i64) -> Self {
        Self::Scroll { dy }
    }

    /// Full-screen screenshot capture action (`x: 0, y: 0, w: 1000, h: 1000`).
    pub const fn full_screen_copy_region() -> Self {
        let (x, y, w, h) = FULL_SCREEN_REGION;
        Self::CopyRegion { x, y, w, h }
    }

    /// Wire action discriminator string (`"press"`, `"scroll"`, `"right_click"`,
    /// `"double_click"`, or `"copy_region"`).
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::Press { .. } => "press",
            Self::Scroll { .. } => "scroll",
            Self::RightClick => "right_click",
            Self::DoubleClick => "double_click",
            Self::CopyRegion { .. } => "copy_region",
        }
    }
}

/// Looks up a platform-independent key chord in [`KEY_SHORTCUTS`].
pub fn lookup_key_shortcut(text: &str) -> Option<&'static str> {
    KEY_SHORTCUTS
        .iter()
        .find_map(|&(phrase, chord)| (phrase == text).then_some(chord))
}

/// Looks up a platform-dependent navigation chord in [`NAVIGATION_SHORTCUTS`].
pub fn lookup_navigation_shortcut(text: &str, platform: Platform) -> Option<&'static str> {
    NAVIGATION_SHORTCUTS
        .iter()
        .find_map(|&(phrase, darwin, other)| {
            (phrase == text).then_some(if platform.is_darwin() { darwin } else { other })
        })
}

/// Maps a normalized spoken phrase to a single local [`ShortcutAction`], or
/// returns `None` when the clause is unrecognized and should stay intact for
/// the model.
pub fn shortcut(text: &str, platform: Platform) -> Option<ShortcutAction> {
    if let Some(chord) = lookup_navigation_shortcut(text, platform) {
        return Some(ShortcutAction::press(chord));
    }

    if let Some(chord) = lookup_key_shortcut(text) {
        return Some(ShortcutAction::press(chord));
    }

    if let Some(action) = parse_relative_tab(text) {
        return Some(action);
    }

    if let Some(action) = parse_numbered_tab(text) {
        return Some(action);
    }

    if let Some(action) = parse_arrow_key(text) {
        return Some(action);
    }

    if let Some(action) = parse_scroll(text) {
        return Some(action);
    }

    match text {
        "right click" | "right-click" => return Some(ShortcutAction::RightClick),
        "double click" | "double-click" => return Some(ShortcutAction::DoubleClick),
        "screenshot" | "take a screenshot" | "copy a screenshot" => {
            return Some(ShortcutAction::full_screen_copy_region());
        }
        _ => {}
    }

    None
}

/// Convenience wrapper around [`shortcut`] accepting a raw Node/Electron
/// platform string such as `"darwin"`, `"win32"`, or `"linux"`.
pub fn shortcut_for_platform_str(text: &str, platform: &str) -> Option<ShortcutAction> {
    shortcut(text, Platform::from_platform_str(platform))
}

/// Matches `/^(?:go|switch) to (?:the )?((?:next|previous|last) tab)$/`.
fn parse_relative_tab(text: &str) -> Option<ShortcutAction> {
    let rest = text
        .strip_prefix("go to ")
        .or_else(|| text.strip_prefix("switch to "))?;
    let target = rest.strip_prefix("the ").unwrap_or(rest);
    if matches!(target, "next tab" | "previous tab" | "last tab") {
        lookup_key_shortcut(target).map(ShortcutAction::press)
    } else {
        None
    }
}

/// Matches `/^(?:go to |switch to )?tab ([1-9])$/`.
fn parse_numbered_tab(text: &str) -> Option<ShortcutAction> {
    let rest = text
        .strip_prefix("go to ")
        .or_else(|| text.strip_prefix("switch to "))
        .unwrap_or(text);
    let digit = rest.strip_prefix("tab ")?;
    if digit.len() == 1 && matches!(digit.as_bytes()[0], b'1'..=b'9') {
        Some(ShortcutAction::press(format!("primary+{digit}")))
    } else {
        None
    }
}

/// Matches `/^press (?:the )?(left|right|up|down) arrow(?: key)?$/`.
fn parse_arrow_key(text: &str) -> Option<ShortcutAction> {
    let rest = text.strip_prefix("press ")?;
    let rest = rest.strip_prefix("the ").unwrap_or(rest);
    let rest = rest.strip_suffix(" key").unwrap_or(rest);
    let dir = rest.strip_suffix(" arrow")?;
    if matches!(dir, "left" | "right" | "up" | "down") {
        Some(ShortcutAction::press(dir))
    } else {
        None
    }
}

/// Matches `/^scroll (up|down)(?: (a (?:little(?: bit)?|bit)(?: more)?|more|again|\d+))?$/`.
fn parse_scroll(text: &str) -> Option<ShortcutAction> {
    let rest = text.strip_prefix("scroll ")?;
    let (is_up, after_dir) = if let Some(r) = rest.strip_prefix("up") {
        (true, r)
    } else {
        let r = rest.strip_prefix("down")?;
        (false, r)
    };

    let dy = if after_dir.is_empty() {
        DEFAULT_SCROLL_DELTA
    } else {
        let amount = after_dir.strip_prefix(' ')?;
        match amount {
            "a little" | "a little bit" | "a little more" | "a little bit more" | "a bit"
            | "a bit more" => SMALL_SCROLL_DELTA,
            "more" | "again" => DEFAULT_SCROLL_DELTA,
            _ if !amount.is_empty() && amount.bytes().all(|b| b.is_ascii_digit()) => {
                amount.parse::<i64>().ok()?
            }
            _ => return None,
        }
    };

    let signed = if is_up { dy.checked_neg()? } else { dy };
    Some(ShortcutAction::scroll(signed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_shortcuts_match_all_phrases_across_platforms() {
        for &(phrase, expected_chord) in KEY_SHORTCUTS {
            for platform in [Platform::Darwin, Platform::Win32, Platform::Other] {
                assert_eq!(
                    shortcut(phrase, platform),
                    Some(ShortcutAction::press(expected_chord)),
                    "phrase {phrase:?} on {platform:?}"
                );
            }
        }
        assert_eq!(KEY_SHORTCUTS.len(), 29);
    }

    #[test]
    fn navigation_shortcuts_differ_between_darwin_and_other_platforms() {
        for &(phrase, darwin_chord, other_chord) in NAVIGATION_SHORTCUTS {
            assert_eq!(
                shortcut(phrase, Platform::Darwin),
                Some(ShortcutAction::press(darwin_chord)),
                "darwin phrase {phrase:?}"
            );
            assert_eq!(
                shortcut(phrase, Platform::Win32),
                Some(ShortcutAction::press(other_chord)),
                "win32 phrase {phrase:?}"
            );
            assert_eq!(
                shortcut(phrase, Platform::Other),
                Some(ShortcutAction::press(other_chord)),
                "other phrase {phrase:?}"
            );
        }
        assert_eq!(NAVIGATION_SHORTCUTS.len(), 11);
    }

    #[test]
    fn platform_string_helper_matches_node_conventions() {
        assert_eq!(
            shortcut_for_platform_str("go back", "darwin"),
            Some(ShortcutAction::press("primary+["))
        );
        assert_eq!(
            shortcut_for_platform_str("go back", "win32"),
            Some(ShortcutAction::press("alt+left"))
        );
        assert_eq!(
            shortcut_for_platform_str("go back", "linux"),
            Some(ShortcutAction::press("alt+left"))
        );
        assert_eq!(Platform::from_platform_str("darwin"), Platform::Darwin);
        assert_eq!(Platform::from_platform_str("win32"), Platform::Win32);
        assert_eq!(Platform::from_platform_str("freebsd"), Platform::Other);
    }

    #[test]
    fn relative_tab_phrases_resolve_to_tab_chords() {
        let cases = [
            ("go to next tab", "ctrl+tab"),
            ("go to the next tab", "ctrl+tab"),
            ("switch to next tab", "ctrl+tab"),
            ("switch to the next tab", "ctrl+tab"),
            ("go to previous tab", "ctrl+shift+tab"),
            ("go to the previous tab", "ctrl+shift+tab"),
            ("switch to previous tab", "ctrl+shift+tab"),
            ("switch to the previous tab", "ctrl+shift+tab"),
            ("go to last tab", "primary+9"),
            ("go to the last tab", "primary+9"),
            ("switch to last tab", "primary+9"),
            ("switch to the last tab", "primary+9"),
        ];
        for (phrase, chord) in cases {
            assert_eq!(
                shortcut(phrase, Platform::Win32),
                Some(ShortcutAction::press(chord)),
                "phrase {phrase:?}"
            );
        }

        for rejected in [
            "go to new tab",
            "switch to the new tab",
            "go to the the next tab",
            "open next tab",
            "go to next tab please",
        ] {
            assert_eq!(shortcut(rejected, Platform::Win32), None, "{rejected:?}");
        }
    }

    #[test]
    fn numbered_tab_phrases_accept_one_through_nine_only() {
        for n in 1..=9 {
            let expected = Some(ShortcutAction::press(format!("primary+{n}")));
            assert_eq!(shortcut(&format!("tab {n}"), Platform::Darwin), expected);
            assert_eq!(
                shortcut(&format!("go to tab {n}"), Platform::Darwin),
                expected
            );
            assert_eq!(
                shortcut(&format!("switch to tab {n}"), Platform::Win32),
                expected
            );
        }

        for rejected in [
            "tab 0",
            "tab 10",
            "go to tab 0",
            "switch to tab 12",
            "go to the tab 1",
            "tab a",
            "tab ",
        ] {
            assert_eq!(shortcut(rejected, Platform::Darwin), None, "{rejected:?}");
        }
    }

    #[test]
    fn arrow_key_phrases_match_all_variants_and_reject_malformed() {
        for dir in ["left", "right", "up", "down"] {
            let expected = Some(ShortcutAction::press(dir));
            assert_eq!(
                shortcut(&format!("press {dir} arrow"), Platform::Win32),
                expected
            );
            assert_eq!(
                shortcut(&format!("press the {dir} arrow"), Platform::Win32),
                expected
            );
            assert_eq!(
                shortcut(&format!("press {dir} arrow key"), Platform::Win32),
                expected
            );
            assert_eq!(
                shortcut(&format!("press the {dir} arrow key"), Platform::Win32),
                expected
            );
        }

        for rejected in [
            "press left",
            "press the left",
            "press left key",
            "press the arrow",
            "press left arrow key key",
            "press the the left arrow",
            "left arrow",
        ] {
            assert_eq!(shortcut(rejected, Platform::Win32), None, "{rejected:?}");
        }
    }

    #[test]
    fn scroll_phrases_compute_signed_deltas() {
        let cases = [
            ("scroll up", -600),
            ("scroll down", 600),
            ("scroll up more", -600),
            ("scroll down more", 600),
            ("scroll up again", -600),
            ("scroll down again", 600),
            ("scroll up a little", -200),
            ("scroll down a little", 200),
            ("scroll up a little bit", -200),
            ("scroll down a little bit", 200),
            ("scroll up a little more", -200),
            ("scroll down a little more", 200),
            ("scroll up a little bit more", -200),
            ("scroll down a little bit more", 200),
            ("scroll up a bit", -200),
            ("scroll down a bit", 200),
            ("scroll up a bit more", -200),
            ("scroll down a bit more", 200),
            ("scroll up 0", 0),
            ("scroll down 0", 0),
            ("scroll up 350", -350),
            ("scroll down 1200", 1200),
        ];
        for (phrase, dy) in cases {
            assert_eq!(
                shortcut(phrase, Platform::Darwin),
                Some(ShortcutAction::scroll(dy)),
                "phrase {phrase:?}"
            );
        }

        for rejected in [
            "scroll",
            "scroll left",
            "scroll right",
            "scroll up ",
            "scroll down ",
            "scroll up -100",
            "scroll down +100",
            "scroll up 12.5",
            "scroll up a lot",
            "scroll up 999999999999999999999999999999",
            "scroll upmore",
        ] {
            assert_eq!(shortcut(rejected, Platform::Darwin), None, "{rejected:?}");
        }
    }

    #[test]
    fn click_and_screenshot_phrases() {
        assert_eq!(
            shortcut("right click", Platform::Win32),
            Some(ShortcutAction::RightClick)
        );
        assert_eq!(
            shortcut("right-click", Platform::Darwin),
            Some(ShortcutAction::RightClick)
        );
        assert_eq!(
            shortcut("double click", Platform::Win32),
            Some(ShortcutAction::DoubleClick)
        );
        assert_eq!(
            shortcut("double-click", Platform::Darwin),
            Some(ShortcutAction::DoubleClick)
        );

        let full = Some(ShortcutAction::CopyRegion {
            x: 0,
            y: 0,
            w: 1000,
            h: 1000,
        });
        assert_eq!(shortcut("screenshot", Platform::Darwin), full);
        assert_eq!(shortcut("take a screenshot", Platform::Win32), full);
        assert_eq!(shortcut("copy a screenshot", Platform::Other), full);

        for rejected in [
            "right_click",
            "double_click",
            "triple click",
            "take screenshot",
            "save a screenshot",
        ] {
            assert_eq!(shortcut(rejected, Platform::Win32), None, "{rejected:?}");
        }
    }

    #[test]
    fn unrecognized_clauses_remain_none_and_action_names_match_wire_format() {
        for phrase in [
            "",
            "open settings",
            "scroll down and click save",
            "NEW TAB",
            "new tab ",
            " new tab",
        ] {
            assert_eq!(shortcut(phrase, Platform::Win32), None, "{phrase:?}");
        }

        assert_eq!(ShortcutAction::press("primary+t").action_name(), "press");
        assert_eq!(ShortcutAction::scroll(600).action_name(), "scroll");
        assert_eq!(ShortcutAction::RightClick.action_name(), "right_click");
        assert_eq!(ShortcutAction::DoubleClick.action_name(), "double_click");
        assert_eq!(
            ShortcutAction::full_screen_copy_region().action_name(),
            "copy_region"
        );
    }
}
