//! Freefall-compatible sub-millisecond zero-LLM instant desktop command matcher.
//!
//! Pure-Rust clean-room port of `freefall/instant.py` (together with the exact
//! key-chord parser, URL/TLD gate, and command-line quoting rules it relies on).
//!
//! Supported zero-LLM grammar:
//! - `open <app, folder, or link>` -> `open "<name>"`
//! - `switch to <app>` -> `open "<name>"` (with `switch = true`)
//! - `scroll up|down [N|a bit|a little|a lot|more]` -> `scroll X Y 0 DY`
//! - `scroll|go|move up|down [half a | N [full|whole|entire]] page(s)|screen(s)`
//! - `page up|down`
//! - `another [one] | another|one more|next [full] page|screen`
//! - `again | once more | one more time | keep going | keep scrolling | scroll more | more | [a] little|tiny|bit|wee [bit] more`
//! - `[go|switch to] [the] next|previous|prev tab`
//! - `zoom in | zoom out`
//! - Browser-gated shortcuts (English & Spanish, including NFD decomposed accents):
//!   `find`, `back`, `forward`, `reload`, `new_tab` (and global `undo`)
//! - `press [the] <key chord> [key|keys]`
//! - `[double|right] click [here|there|it|that]`
//! - `type <literal text | "quoted text">`
//!
//! Anything compound, task-like, or ambiguous (`"open settings and turn on dark mode"`,
//! `"type a reply to Anna"`, `"find Jev on this page"`) returns `None` so it falls
//! through to the LLM planner.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Repeat window in seconds for `"again"`, `"a little more"`, and `"another page"`.
pub const REPEAT_WINDOW_S: f64 = 15.0;
/// One scroll notch in screenshot pixels (3 lines of 40 px).
pub const NOTCH_PX: i32 = 120;
/// Default scroll count when no amount is specified.
pub const DEFAULT_NOTCHES: i32 = 3;
/// Maximum numeric notch count accepted by the instant scroll grammar.
pub const MAX_NOTCHES: i32 = 30;
/// Maximum character length of a bare app or folder name in `open <name>`.
pub const MAX_OPEN_CHARS: usize = 60;
/// Maximum character length of an `open` target (matches client link cap).
pub const MAX_LINK_CHARS: usize = 200;
/// Maximum character length of a `type` command payload.
pub const MAX_TYPE_CHARS: usize = 2_000;
/// Fraction of the frame height scrolled by one page so visual context remains.
pub const PAGE_FRACTION: f64 = 0.85;
/// Maximum number of pages accepted by the instant page-scroll grammar.
pub const MAX_PAGES: i32 = 10;

/// Shortcuts that only fire locally when input targets a known web browser.
pub const BROWSER_ONLY_SHORTCUTS: &[&str] = &["find", "back", "forward", "reload", "new_tab"];

/// Error message for disallowed URI schemes in `open`.
pub const LINK_REFUSED_MSG: &str =
    "open_scheme_refused: use an HTTP or HTTPS link or a mailto draft";
/// Error message for UNC/device/executable paths in `open`.
pub const PATH_REFUSED_MSG: &str =
    "open_path_refused: open a folder on this computer, not a program, a network share or a device";
/// Error message for malformed HTTP/HTTPS/mailto URLs in `open`.
pub const INVALID_URL_MSG: &str = "open_invalid_url: check the address and encode spaces as %20";

/// Client OS platform governing shortcut modifiers (`cmd` on macOS vs `control`/`alt` elsewhere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    MacOs,
    Windows,
    Linux,
}

impl Platform {
    /// Returns the local host platform (`Windows` on Windows, `MacOs` otherwise, matching Freefall).
    pub const fn local() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self::MacOs
        }
    }

    /// Canonical lowercase platform identifier (`"macos"`, `"windows"`, `"linux"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacOs => "macos",
            Self::Windows => "windows",
            Self::Linux => "linux",
        }
    }
}

impl FromStr for Platform {
    type Err = InstantError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "macos" => Ok(Self::MacOs),
            "windows" => Ok(Self::Windows),
            "linux" => Ok(Self::Linux),
            other => Err(InstantError::UnknownPlatform(other.to_owned())),
        }
    }
}

/// Errors produced when a matched instant command cannot be planned on the current frame.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InstantError {
    #[error("no screen frame yet")]
    NoScreenFrame,
    #[error(
        "Point at what to click, then hold the talk keys and say “click”: the pointer is not over the screen Freefall sees."
    )]
    PointerOutsideFrame,
    #[error("{0}")]
    InvalidLink(String),
    #[error("open address exceeds {0} characters")]
    OpenAddressTooLong(usize),
    #[error("unknown platform {0:?}")]
    UnknownPlatform(String),
}

/// Discriminant for a matched instant [`Intent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentKind {
    Open,
    Scroll,
    Press,
    Click,
    Type,
    Repeat,
}

/// Mouse button for an instant click intent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickButton {
    #[default]
    Left,
    Right,
}

/// Structured instant command returned by [`match_intent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Intent {
    pub kind: IntentKind,
    /// `open`: app/folder/link target; `type`: literal text to type.
    pub text: String,
    /// `press`: canonical key names in chord order.
    pub keys: Vec<String>,
    /// `scroll` / `repeat`: horizontal pixel delta.
    pub dx: i32,
    /// `scroll` / `repeat`: vertical pixel delta (`down > 0`, `up < 0`).
    pub dy: i32,
    /// `click`: left or right button.
    pub button: ClickButton,
    /// `click`: click count (`1` for click, `2` for double-click).
    pub count: u8,
    /// `repeat`: scale factor (`1.0` for `"again"`, `0.5` for `"a little more"`).
    pub scale: f64,
    /// `scroll`: signed page count (`down > 0`); [`plan`] converts this to frame pixels.
    pub pages: f64,
    /// `open`: `true` when phrased as `"switch to <name>"`.
    pub switch: bool,
}

impl Intent {
    fn base(kind: IntentKind) -> Self {
        Self {
            kind,
            text: String::new(),
            keys: Vec::new(),
            dx: 0,
            dy: 0,
            button: ClickButton::Left,
            count: 1,
            scale: 1.0,
            pages: 0.0,
            switch: false,
        }
    }

    pub fn open(text: impl Into<String>, switch: bool) -> Self {
        let mut i = Self::base(IntentKind::Open);
        i.text = text.into();
        i.switch = switch;
        i
    }

    pub fn scroll_px(dx: i32, dy: i32) -> Self {
        let mut i = Self::base(IntentKind::Scroll);
        i.dx = dx;
        i.dy = dy;
        i
    }

    pub fn scroll_pages(pages: f64) -> Self {
        let mut i = Self::base(IntentKind::Scroll);
        i.pages = pages;
        i
    }

    pub fn press<I, S>(keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut i = Self::base(IntentKind::Press);
        i.keys = keys.into_iter().map(Into::into).collect();
        i
    }

    pub fn click(button: ClickButton, count: u8) -> Self {
        let mut i = Self::base(IntentKind::Click);
        i.button = button;
        i.count = count;
        i
    }

    pub fn type_text(text: impl Into<String>) -> Self {
        let mut i = Self::base(IntentKind::Type);
        i.text = text.into();
        i
    }

    pub fn repeat(dx: i32, dy: i32, scale: f64) -> Self {
        let mut i = Self::base(IntentKind::Repeat);
        i.dx = dx;
        i.dy = dy;
        i.scale = scale;
        i
    }
}

/// Optional contextual inputs for [`match_intent`].
#[derive(Debug, Clone, Default)]
pub struct MatchOptions<'a> {
    /// `(timestamp_secs, dx, dy)` of the last scroll executed in this session.
    pub last_scroll: Option<(f64, i32, i32)>,
    /// Current session clock in seconds (required alongside `last_scroll` for repeats).
    pub now: Option<f64>,
    /// Target client OS platform (`None` resolves to [`Platform::local`]).
    pub platform: Option<Platform>,
    /// App that receives input (target app, else reported frontmost app).
    pub app: Option<&'a str>,
    /// User's home directory on macOS for `"open my <Folder> folder"` -> `~/<Folder>`.
    pub home: Option<&'a Path>,
}

/// Display bounds in global points (from `session.create`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub origin: [f64; 2],
    pub width_pt: f64,
    pub height_pt: f64,
}

/// Captured frame pixel size and optional crop region / display ID.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrameGeometry {
    pub width: u32,
    pub height: u32,
    pub display: Option<u64>,
    /// Optional `[x, y, w, h]` capture crop region in global points.
    pub region: Option<[f64; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShortcutKind {
    Find,
    Back,
    Forward,
    Reload,
    NewTab,
    Undo,
}

impl ShortcutKind {
    const fn from_pattern_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Find),
            1 => Some(Self::Back),
            2 => Some(Self::Forward),
            3 => Some(Self::Reload),
            4 => Some(Self::NewTab),
            5 => Some(Self::Undo),
            _ => None,
        }
    }

    const fn is_browser_only(self) -> bool {
        !matches!(self, Self::Undo)
    }

    fn keys(self, platform: Platform) -> [&'static str; 2] {
        let mac = platform == Platform::MacOs;
        match self {
            Self::Back => {
                if mac {
                    ["cmd", "["]
                } else {
                    ["alt", "left"]
                }
            }
            Self::Forward => {
                if mac {
                    ["cmd", "]"]
                } else {
                    ["alt", "right"]
                }
            }
            Self::Find => [if mac { "cmd" } else { "control" }, "f"],
            Self::Reload => [if mac { "cmd" } else { "control" }, "r"],
            Self::NewTab => [if mac { "cmd" } else { "control" }, "t"],
            Self::Undo => [if mac { "cmd" } else { "control" }, "z"],
        }
    }
}

struct Patterns {
    tasky: Regex,
    article: Regex,
    open_name: Regex,
    polite: Regex,
    please_suffix: Regex,
    open_full: Regex,
    strip_the_my_prefix: Regex,
    strip_app_suffix: Regex,
    strip_folder_suffix: Regex,
    strip_the_prefix: Regex,
    strip_key_suffix: Regex,
    scroll: Regex,
    page_scroll: Regex,
    page_key: Regex,
    another_page: Regex,
    tab: Regex,
    switch: Regex,
    zoom: Regex,
    click: Regex,
    shortcuts: Regex,
    browser_family: Regex,
    repeat: Regex,
    scheme: Regex,
    program_ext: Regex,
    domain: Regex,
    mailto_addr: Regex,
}

fn patterns() -> &'static Patterns {
    static PATS: OnceLock<Patterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_instant regex");
        let shortcuts = Regex::new_many(&[
            // 0: find
            r"(?i)^(?:find|find\s+(?:on|in)\s+(?:this\s+|the\s+)?page|(?:open|show)\s+(?:the\s+)?find(?:\s+bar)?|search\s+(?:on\s+)?(?:this|the)\s+page|abr[ea]\s+(?:la\s+)?barra\s+de\s+b[uú]squeda|buscar\s+en\s+(?:la|esta)\s+p[aá]gina)$",
            // 1: back
            r"(?i)^(?:(?:go\s+)?back|go\s+back\s+a\s+page|(?:ir\s+)?atr[aá]s|vuelve\s+atr[aá]s|volver(?:\s+atr[aá]s)?|regresar)$",
            // 2: forward
            r"(?i)^(?:go\s+forward|(?:ir\s+)?adelante|avanzar)$",
            // 3: reload
            r"(?i)^(?:(?:reload|refresh)(?:\s+(?:the|this)\s+page)?|(?:recarga|recargar|actualiza|actualizar)(?:\s+(?:la|esta)\s+p[aá]gina)?)$",
            // 4: new_tab
            r"(?i)^(?:(?:open\s+)?(?:a\s+)?new\s+tab|(?:abr[ea]\s+)?(?:una\s+)?nueva\s+pesta[nñ]a)$",
            // 5: undo
            r"(?i)^(?:undo(?:\s+(?:that|it|this))?|deshac(?:er|e)(?:\s+eso)?)$",
        ])
        .expect("valid static ff_instant shortcut regex set");

        Patterns {
            tasky: rx(
                r"(?i)\b(?:and|then|in|into|on|onto|to|with|for|from|at|about|after|before|until|so|that|which|if)\b|[,;:!?]",
            ),
            article: rx(r"(?i)^(?:a|an|the|my|some|this|that|new)\b"),
            open_name: rx(r"^[\w .'&+~/-]+$"),
            polite: rx(
                r"(?i)^(?:please\s+|hey\s+freefall[,\s]+|freefall[,\s]+|can you\s+|could you\s+)+",
            ),
            please_suffix: rx(r"(?i)\splease[.!]*$"),
            open_full: rx(r"(?i)^open\s+(.+)$"),
            strip_the_my_prefix: rx(r"(?i)^(?:the|my)\s+"),
            strip_app_suffix: rx(r"(?i)\s(?:app|application)$"),
            strip_folder_suffix: rx(r"(?i)\sfolder$"),
            strip_the_prefix: rx(r"(?i)^the\s+"),
            strip_key_suffix: rx(r"(?i)\s(?:key|keys)$"),
            scroll: rx(
                r"(?i)^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?|\s+(a\s+(?:little\s+)?bit|a\s+little|a\s+lot|more))?$",
            ),
            page_scroll: rx(
                r"(?i)^(?:scroll|go|move)\s+(up|down)\s+(?:by\s+)?(?:(half)\s+(?:a\s+|of\s+a\s+)?|(a|one|two|three|four|five|\d{1,2})\s+(?:full\s+|whole\s+|entire\s+)?)(?:page|screen)s?$",
            ),
            page_key: rx(r"(?i)^page\s+(up|down)$"),
            another_page: rx(
                r"(?i)^(?:another|one\s+more|next)\s+(?:full\s+)?(?:page|screen)$|^another(?:\s+one)?$",
            ),
            tab: rx(r"(?i)^(?:(?:go|switch)\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+tab$"),
            switch: rx(r"(?i)^switch\s+to\s+(.+)$"),
            zoom: rx(r"(?i)^zoom\s+(in|out)$"),
            click: rx(r"(?i)^(?:(double|right)[\s-]+)?click(?:\s+(?:here|there|it|that))?$"),
            shortcuts,
            browser_family: rx(
                r"^(?:google\s+chrome|chromium|microsoft\s+edge|mozilla\s+firefox|firefox|safari|brave(?:\s+browser)?|opera)(?:\s.*)?$",
            ),
            repeat: rx(
                r"(?i)^(?:(again|once\s+more|one\s+more\s+time|keep\s+going|keep\s+scrolling|scroll\s+more|more)|((?:a\s+)?(?:little|tiny|bit|wee)(?:\s+bit)?\s+more))$",
            ),
            scheme: rx(r"(?-u)^[a-zA-Z][a-zA-Z0-9+.-]*:"),
            program_ext: rx(
                r"(?i-u)\.(?:exe|bat|cmd|ps1|lnk|msi|msp|com|scr|pif|vbs|vbe|js|jse|wsf|wsh|hta|cpl|msc|reg|url|appref-ms)[. ]*$",
            ),
            domain: rx(r"(?i-u)^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"),
            mailto_addr: rx(r"^[^@/:,;?&%]+@[\w.-]+$"),
        }
    })
}

/// Precompiles all `regex-automata` engines up front so matching has zero cold-start latency.
pub fn warmup() {
    let _ = patterns();
}

const CLIENT_FOLDERS: &[&str] = &[
    "applications",
    "desktop",
    "documents",
    "downloads",
    "home",
    "home folder",
    "movies",
    "music",
    "pictures",
    "public",
];

const NOT_AN_APP: &[&str] = &[
    "account",
    "background",
    "column",
    "columns",
    "dark",
    "desktop",
    "drive",
    "dry-run",
    "english",
    "first",
    "full",
    "fullscreen",
    "grid",
    "guide",
    "her",
    "him",
    "incognito",
    "it",
    "keyboard",
    "language",
    "last",
    "layout",
    "light",
    "list",
    "mode",
    "next",
    "one",
    "other",
    "page",
    "previous",
    "private",
    "profile",
    "screen",
    "space",
    "split",
    "tab",
    "tabs",
    "that",
    "them",
    "theme",
    "this",
    "view",
    "window",
    "windows",
];

const BROWSER_NAMES: &[&str] = &[
    "arc",
    "chrome",
    "comet",
    "dia",
    "duckduckgo",
    "edge",
    "epiphany",
    "floorp",
    "gnome web",
    "konqueror",
    "librewolf",
    "msedge",
    "mullvad browser",
    "naver whale",
    "orion",
    "sigmaos",
    "thorium",
    "tor browser",
    "vivaldi",
    "waterfox",
    "whale",
    "yandex",
    "zen",
    "zen browser",
];

/// Returns `true` when `app` (a reported or target app name) is a known web browser.
pub fn is_browser(app: Option<&str>) -> bool {
    let Some(app) = app else {
        return false;
    };
    let trimmed = app.trim();
    let lower: Cow<'_, str> = if trimmed
        .bytes()
        .all(|b| b.is_ascii() && !b.is_ascii_uppercase())
    {
        Cow::Borrowed(trimmed)
    } else {
        Cow::Owned(trimmed.to_lowercase())
    };
    let name = lower.strip_suffix(".exe").unwrap_or(&lower).trim();
    BROWSER_NAMES.binary_search(&name).is_ok() || patterns().browser_family.is_match(name)
}

/// Normalizes common NFD decomposed Latin/Spanish accents into NFC for shortcut matching.
///
/// Dictation engines and some keyboards emit decomposed sequences (e.g. `a` + U+0301 for `á`,
/// `n` + U+0303 for `ñ`). Only the lowercased shortcut-matching copy is normalized; typed text
/// is never modified.
fn normalize_nfc_for_shortcuts(input: &str) -> Cow<'_, str> {
    if input.is_ascii() {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(base) = chars.next() {
        let composed = match (base, chars.peek().copied()) {
            // Combining acute accent (U+0301)
            ('a', Some('\u{0301}')) => Some('á'),
            ('e', Some('\u{0301}')) => Some('é'),
            ('i', Some('\u{0301}')) => Some('í'),
            ('o', Some('\u{0301}')) => Some('ó'),
            ('u', Some('\u{0301}')) => Some('ú'),
            ('y', Some('\u{0301}')) => Some('ý'),
            // Combining tilde (U+0303)
            ('n', Some('\u{0303}')) => Some('ñ'),
            ('a', Some('\u{0303}')) => Some('ã'),
            ('o', Some('\u{0303}')) => Some('õ'),
            // Combining grave accent (U+0300)
            ('a', Some('\u{0300}')) => Some('à'),
            ('e', Some('\u{0300}')) => Some('è'),
            ('i', Some('\u{0300}')) => Some('ì'),
            ('o', Some('\u{0300}')) => Some('ò'),
            ('u', Some('\u{0300}')) => Some('ù'),
            // Combining circumflex (U+0302)
            ('a', Some('\u{0302}')) => Some('â'),
            ('e', Some('\u{0302}')) => Some('ê'),
            ('i', Some('\u{0302}')) => Some('î'),
            ('o', Some('\u{0302}')) => Some('ô'),
            ('u', Some('\u{0302}')) => Some('û'),
            // Combining diaeresis (U+0308)
            ('a', Some('\u{0308}')) => Some('ä'),
            ('e', Some('\u{0308}')) => Some('ë'),
            ('i', Some('\u{0308}')) => Some('ï'),
            ('o', Some('\u{0308}')) => Some('ö'),
            ('u', Some('\u{0308}')) => Some('ü'),
            ('y', Some('\u{0308}')) => Some('ÿ'),
            // Combining cedilla (U+0327)
            ('c', Some('\u{0327}')) => Some('ç'),
            _ => None,
        };
        if let Some(c) = composed {
            chars.next();
            out.push(c);
        } else {
            out.push(base);
        }
    }
    Cow::Owned(out)
}

/// Checks Python-equivalent `str.isprintable()` semantics (ASCII space allowed; control,
/// non-ASCII whitespace separators, and invisible/format characters rejected).
fn is_printable_str(s: &str) -> bool {
    s.chars().all(|c| {
        if c.is_ascii() {
            (0x20..=0x7E).contains(&(c as u32))
        } else if c.is_control() || c.is_whitespace() {
            false
        } else {
            let u = c as u32;
            !matches!(
                u,
                0x00AD
                    | 0x061C
                    | 0x180E
                    | 0x200B..=0x200F
                    | 0x202A..=0x202E
                    | 0x2060..=0x206F
                    | 0xE000..=0xF8FF
                    | 0xFDD0..=0xFDEF
                    | 0xFEFF
                    | 0xFFF9..=0xFFFB
                    | 0xE0000..=0xE007F
            ) && (u & 0xFFFF) < 0xFFFE
        }
    })
}

/// Extracts the inner text if `s` (after trimming) is enclosed in matching quotes
/// (`"..."`, `'...'`, `“...“`, or `“...”`).
fn extract_quoted(s: &str) -> Option<&str> {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        return Some(inner);
    }
    if let Some(inner) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Some(inner);
    }
    if let Some(inner) = s.strip_prefix('“').and_then(|x| x.strip_suffix('“')) {
        return Some(inner);
    }
    if let Some(inner) = s.strip_prefix('“').and_then(|x| x.strip_suffix('”')) {
        return Some(inner);
    }
    None
}

fn strip_leading_match<'a>(re: &Regex, s: &'a str) -> &'a str {
    if let Some(m) = re.find(s) {
        &s[m.end()..]
    } else {
        s
    }
}

fn strip_trailing_match<'a>(re: &Regex, s: &'a str) -> &'a str {
    if let Some(m) = re.find(s) {
        &s[..m.start()]
    } else {
        s
    }
}

/// Extracts the app or folder name from `open <rest>` or `switch to <rest>`, or `None`
/// when it reads like a task, compound sentence, or invalid target.
fn open_name(rest: &str, pats: &Patterns) -> Option<String> {
    let s = strip_leading_match(&pats.strip_the_my_prefix, rest).trim();
    let s = strip_trailing_match(&pats.strip_app_suffix, s).trim();
    let name = strip_trailing_match(&pats.strip_folder_suffix, s).trim();
    if name.is_empty()
        || name.chars().count() > MAX_OPEN_CHARS
        || name.split_whitespace().count() > 4
        || !pats.open_name.is_match(name)
        || pats.article.is_match(name)
        || pats.tasky.is_match(name)
    {
        return None;
    }
    if [
        "tab",
        "window",
        "it",
        "this",
        "that",
        "up",
        "a new tab",
        "new tab",
    ]
    .iter()
    .any(|&w| name.eq_ignore_ascii_case(w))
    {
        return None;
    }
    Some(name.to_owned())
}

/// Resolves a visible child directory inside `home` by case-insensitive name (preferring exact
/// spelling), refusing paths, traversal, dotfiles, client folders, files, and escaping symlinks.
fn home_folder(home: &Path, name: &str) -> Option<String> {
    if name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.starts_with('.')
        || name.starts_with('~')
    {
        return None;
    }
    let name_cf = name.to_lowercase();
    if CLIENT_FOLDERS.binary_search(&name_cf.as_str()).is_ok() {
        return None;
    }
    let root = std::fs::canonicalize(home).ok()?;
    let read_dir = std::fs::read_dir(home).ok()?;
    let name_is_ascii = name.is_ascii();
    let mut entries: Vec<(String, std::path::PathBuf)> = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        let os_name = entry.file_name();
        let Some(entry_name) = os_name.to_str() else {
            continue;
        };
        let matches = if name_is_ascii && entry_name.is_ascii() {
            entry_name.eq_ignore_ascii_case(name)
        } else {
            entry_name.to_lowercase() == name_cf
        };
        if !matches {
            continue;
        }
        entries.push((entry_name.to_owned(), entry.path()));
    }
    // Exact spelling first when a case-sensitive disk holds both "Projects" and "projects".
    entries.sort_by(|(a, _), (b, _)| (a != name, a.as_str()).cmp(&(b != name, b.as_str())));
    for (entry_name, path) in entries {
        if path.is_dir()
            && let Ok(resolved) = std::fs::canonicalize(&path)
            && resolved.starts_with(&root)
        {
            return Some(entry_name);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Key chord parsing (clean-room port of freefall/act/keys.py)
// ---------------------------------------------------------------------------

const CANONICAL_KEYS: &[&str] = &[
    "'",
    "+",
    ",",
    "-",
    ".",
    "/",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    ";",
    "=",
    "[",
    "\\",
    "]",
    "`",
    "a",
    "b",
    "c",
    "capslock",
    "cmd",
    "control",
    "d",
    "delete",
    "down",
    "e",
    "end",
    "escape",
    "f",
    "f1",
    "f10",
    "f11",
    "f12",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "fn",
    "forwarddelete",
    "g",
    "h",
    "help",
    "home",
    "i",
    "j",
    "k",
    "l",
    "left",
    "m",
    "mute",
    "n",
    "o",
    "option",
    "p",
    "pagedown",
    "pageup",
    "q",
    "r",
    "return",
    "right",
    "rightcmd",
    "rightcontrol",
    "rightoption",
    "rightshift",
    "s",
    "shift",
    "space",
    "t",
    "tab",
    "u",
    "up",
    "v",
    "volumedown",
    "volumeup",
    "w",
    "x",
    "y",
    "z",
];

fn key_alias(k: &str) -> Option<&'static str> {
    match k {
        "command" | "meta" | "super" | "win" | "⌘" => Some("cmd"),
        "rightwin" => Some("rightcmd"),
        "rightalt" => Some("rightoption"),
        "rightctrl" => Some("rightcontrol"),
        "alt" | "opt" | "⌥" => Some("option"),
        "ctrl" | "ctl" | "⌃" => Some("control"),
        "⇧" => Some("shift"),
        "enter" | "ret" | "↩" => Some("return"),
        "esc" => Some("escape"),
        "backspace" | "bksp" => Some("delete"),
        "del" => Some("forwarddelete"),
        "pgup" | "page_up" => Some("pageup"),
        "pgdn" | "page_down" => Some("pagedown"),
        "arrowleft" => Some("left"),
        "arrowright" => Some("right"),
        "arrowup" => Some("up"),
        "arrowdown" => Some("down"),
        "spacebar" => Some("space"),
        "minus" => Some("-"),
        "equal" | "equals" => Some("="),
        "comma" => Some(","),
        "period" => Some("."),
        "slash" => Some("/"),
        "backslash" => Some("\\"),
        "semicolon" => Some(";"),
        "quote" => Some("'"),
        "backtick" | "grave" => Some("`"),
        "plus" => Some("+"),
        _ => None,
    }
}

fn is_canonical_key(k: &str) -> bool {
    CANONICAL_KEYS.binary_search(&k).is_ok()
}

/// Normalizes a single key name for `platform`, returning its canonical Quartz key identifier.
pub fn normalize_key_for_platform(name: &str, platform: Platform) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let k: Cow<'_, str> = if trimmed
        .bytes()
        .all(|b| b.is_ascii() && !b.is_ascii_uppercase())
    {
        Cow::Borrowed(trimmed)
    } else {
        Cow::Owned(trimmed.to_lowercase())
    };
    let k_str: &str = &k;
    if k_str.len() == 1 && is_canonical_key(k_str) {
        return Some(k.into_owned());
    }
    if platform == Platform::Windows && k_str == "delete" {
        return Some("forwarddelete".to_owned());
    }
    let resolved = key_alias(k_str).unwrap_or(k_str);
    if is_canonical_key(resolved) {
        Some(resolved.to_owned())
    } else {
        None
    }
}

/// Normalizes a single key name for the local host platform.
pub fn normalize_key(name: &str) -> Option<String> {
    normalize_key_for_platform(name, Platform::local())
}

/// Parses a `"+"`-separated key chord (e.g. `"cmd+shift+t"`) into canonical key names.
pub fn parse_combo_for_platform(combo: &str, platform: Platform) -> Option<Vec<String>> {
    let text = combo.trim();
    if text.is_empty() || text == "+" {
        return None;
    }
    let compact: Cow<'_, str> = if text.contains(' ') {
        Cow::Owned(text.replace(' ', ""))
    } else {
        Cow::Borrowed(text)
    };
    let mut parts: Vec<&str> = compact.split('+').collect();
    // "cmd++" means cmd and "+"; treat empty trailing split parts as literal "+".
    if parts.len() >= 2 && parts.last() == Some(&"") && text.ends_with("++") {
        parts.truncate(parts.len() - 2);
        parts.push("+");
    }
    let mut keys = Vec::with_capacity(parts.len());
    for p in parts {
        if p.is_empty() {
            return None;
        }
        keys.push(normalize_key_for_platform(p, platform)?);
    }
    if keys.is_empty() { None } else { Some(keys) }
}

/// Parses a `"+"`-separated key chord for the local host platform.
pub fn parse_combo(combo: &str) -> Option<Vec<String>> {
    parse_combo_for_platform(combo, Platform::local())
}

// ---------------------------------------------------------------------------
// URL & TLD rules (clean-room port of freefall/open_links.py + tlds.py)
// ---------------------------------------------------------------------------

/// Recognizes explicit URI schemes or bare hostnames with a real IANA TLD.
///
/// Local bundle IDs (`com.apple.Safari`), file-like suffixes (`.app`, `.exe`, `.txt`, `.md`,
/// `.pdf`, `.docx`, `.xlsx`), and app names shaped like hosts (`zoom.us`, `draw.io`, `battle.net`)
/// stay plain names so they open as local apps or folders.
pub fn instant_link(name: &str) -> Option<String> {
    let pats = patterns();
    let host = name.split_once(['/', '#', '?']).map_or(name, |(h, _)| h);
    let (domain, port) = match host.split_once(':') {
        Some((d, p)) => (d, Some(p)),
        None => (host, None),
    };
    if domain.contains('.') {
        let domain_low_cow: Cow<'_, str> = if domain.bytes().any(|b| b.is_ascii_uppercase()) {
            Cow::Owned(domain.to_ascii_lowercase())
        } else {
            Cow::Borrowed(domain)
        };
        let domain_low: &str = &domain_low_cow;
        let dot_count = domain_low.bytes().filter(|&b| b == b'.').count();
        let mut local = (domain_low.starts_with("com.")
            || domain_low.starts_with("org.")
            || domain_low.starts_with("net.")
            || domain_low.starts_with("io."))
            && dot_count >= 2;
        local |= [".app", ".exe", ".txt", ".md", ".pdf", ".docx", ".xlsx"]
            .iter()
            .any(|ext| domain_low.ends_with(ext));
        local |= matches!(domain_low, "zoom.us" | "draw.io" | "battle.net");

        let real = domain_low
            .rsplit_once('.')
            .is_some_and(|(_, tld)| is_real_tld(tld));
        let port_ok = match port {
            None | Some("") => true,
            Some(p) => p.bytes().all(|b| b.is_ascii_digit()),
        };
        if !local && real && pats.domain.is_match(domain) && port_ok {
            return Some(format!("https://{name}"));
        }
    }
    if pats.scheme.is_match(name) {
        return Some(name.to_owned());
    }
    None
}

/// Validates an `open` target, returning `Some(reason)` when the path or URL is refused/invalid.
///
/// Plain app names and safe `~` folder paths return `None`.
pub fn link_error(name: &str) -> Option<&'static str> {
    let pats = patterns();
    let name = name.trim();
    if name.starts_with("\\\\")
        || name.starts_with("//")
        || name.starts_with("\\/")
        || name.starts_with("/\\")
    {
        return Some(PATH_REFUSED_MSG);
    }
    if name == "~" || name.starts_with("~/") || name.starts_with("~\\") {
        return if pats.program_ext.is_match(name) {
            Some(PATH_REFUSED_MSG)
        } else {
            None
        };
    }
    if !pats.scheme.is_match(name) {
        return None;
    }
    let (scheme_raw, after_colon) = name.split_once(':')?;
    let is_mailto = scheme_raw.eq_ignore_ascii_case("mailto");
    if !is_mailto
        && !scheme_raw.eq_ignore_ascii_case("http")
        && !scheme_raw.eq_ignore_ascii_case("https")
    {
        return Some(LINK_REFUSED_MSG);
    }
    if has_invalid_url_chars_or_escapes(name) {
        return Some(INVALID_URL_MSG);
    }
    let unquoted = percent_unquote_lossy(name);
    if !is_printable_str(&unquoted) {
        return Some(INVALID_URL_MSG);
    }

    if is_mailto {
        if after_colon.starts_with("//") || name.contains('#') {
            return Some(INVALID_URL_MSG);
        }
        let (path, query) = match after_colon.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (after_colon, None),
        };
        if !pats.mailto_addr.is_match(path) {
            return Some(INVALID_URL_MSG);
        }
        if let Some(q) = query
            && !q.is_empty()
        {
            for field in q.split('&') {
                let Some((k, _)) = field.split_once('=') else {
                    return Some(INVALID_URL_MSG);
                };
                if !k.eq_ignore_ascii_case("subject") && !k.eq_ignore_ascii_case("body") {
                    return Some(INVALID_URL_MSG);
                }
            }
        }
        return None;
    }

    // http / https validation mirroring urllib.parse.urlsplit
    let Some(rest) = after_colon.strip_prefix("//") else {
        return Some(INVALID_URL_MSG);
    };
    let netloc = rest.split_once(['/', '?', '#']).map_or(rest, |(n, _)| n);
    if netloc.is_empty() || netloc.contains('@') || netloc.contains('%') || netloc.ends_with(':') {
        return Some(INVALID_URL_MSG);
    }
    let (host, port_str) = if let Some(after_open) = netloc.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return Some(INVALID_URL_MSG);
        };
        if ipv6.is_empty() || ipv6.contains('[') || ipv6.contains(']') {
            return Some(INVALID_URL_MSG);
        }
        if tail.is_empty() {
            (ipv6, None)
        } else if let Some(p) = tail.strip_prefix(':') {
            (ipv6, Some(p))
        } else {
            return Some(INVALID_URL_MSG);
        }
    } else if let Some((h, p)) = netloc.split_once(':') {
        if p.contains(':') {
            return Some(INVALID_URL_MSG);
        }
        (h, Some(p))
    } else {
        (netloc, None)
    };
    if host.is_empty() {
        return Some(INVALID_URL_MSG);
    }
    if let Some(p) = port_str {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return Some(INVALID_URL_MSG);
        }
        let Ok(port_num) = p.parse::<u16>() else {
            return Some(INVALID_URL_MSG);
        };
        if port_num == 0 {
            return Some(INVALID_URL_MSG);
        }
    }
    None
}

fn has_invalid_url_chars_or_escapes(s: &str) -> bool {
    if s.chars()
        .any(|c| c.is_whitespace() || matches!(c, '\\' | '"' | '<' | '>'))
    {
        return true;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len()
                || !bytes[i + 1].is_ascii_hexdigit()
                || !bytes[i + 2].is_ascii_hexdigit()
            {
                return true;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    false
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_unquote_lossy(s: &str) -> Cow<'_, str> {
    if !s.contains('%') {
        return Cow::Borrowed(s);
    }
    let bytes = s.as_bytes();
    let mut raw = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            raw.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        raw.push(bytes[i]);
        i += 1;
    }
    Cow::Owned(String::from_utf8_lossy(&raw).into_owned())
}

/// Double-quotes `text` using the exact escapes expected by Freefall's line command parser.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Main instant grammar matcher, command planner, and pointer projection
// ---------------------------------------------------------------------------

/// Matches `text` against the zero-LLM instant desktop command grammar.
///
/// Returns `None` for any compound, ambiguous, or unrecognized request so it is routed to the
/// LLM planner instead.
pub fn match_intent(text: &str, opts: &MatchOptions<'_>) -> Option<Intent> {
    if text.trim().contains('\n') || text.chars().count() > MAX_TYPE_CHARS + 16 {
        return None;
    }
    let pats = patterns();
    let platform = opts.platform.unwrap_or_else(Platform::local);

    // Strip polite wrappers before trimming sentence punctuation: a trailing `.` or `!`
    // may belong to a URL or quoted payload.
    let mut request = strip_leading_match(&pats.polite, text.trim());
    if let Some(m) = pats.please_suffix.find(request) {
        let prefix = request[..m.start()].trim_end();
        request = prefix.strip_suffix(',').unwrap_or(prefix);
    }

    // Check `open <url/host>` before stripping trailing sentence punctuation.
    if request
        .as_bytes()
        .get(..4)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"open"))
    {
        let mut caps = pats.open_full.create_captures();
        pats.open_full.captures(request, &mut caps);
        if caps.is_match()
            && let Some(sp) = caps.get_group(1)
        {
            let rest = &request[sp.range()];
            let quoted = extract_quoted(rest);
            if quoted.is_some() || !rest.chars().any(char::is_whitespace) {
                let target = match quoted {
                    Some(q) if !q.is_empty() => q,
                    _ => rest,
                };
                let mut link = instant_link(target);
                // Dictated sentences often end with a period: "Open Amazon.com."
                // Retry an unquoted bare host without one trailing period when it resolves to
                // an https:// link with a real IANA TLD.
                if quoted.is_none()
                    && rest.ends_with('.')
                    && !rest.chars().any(|c| matches!(c, '/' | '#' | '?'))
                    && link.as_deref().is_none_or(|l| !l.starts_with("https://"))
                    && let Some(retry) = instant_link(&rest[..rest.len() - 1])
                    && retry.starts_with("https://")
                {
                    link = Some(retry);
                }
                if let Some(link) = link {
                    return Some(Intent::open(link, false));
                }
            }
        }
    }

    let replaced: Cow<'_, str> = if request.contains('’') {
        Cow::Owned(request.replace('’', "'"))
    } else {
        Cow::Borrowed(request)
    };
    let s = replaced.trim_end_matches([' ', '.', '!']).trim();
    if s.is_empty() {
        return None;
    }
    let low_cow: Cow<'_, str> = if s.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(s.to_lowercase())
    };
    let low: &str = &low_cow;

    // Split the verb on any Unicode whitespace run (tabs, NBSP, spaces).
    let (verb, rest) = match s.find(char::is_whitespace) {
        Some(idx) => (&s[..idx], s[idx..].trim()),
        None => (s, ""),
    };

    // Quoted words are literal text to act on, never a shortcut ("search 'undo'").
    if !s
        .chars()
        .any(|c| matches!(c, '"' | '\'' | '“' | '”' | '‘' | '«' | '»'))
    {
        let nfc = normalize_nfc_for_shortcuts(low);
        let candidate = nfc.trim_start_matches(['¡', '¿']).trim();
        if let Some(m) = pats.shortcuts.find(candidate)
            && let Some(kind) = ShortcutKind::from_pattern_index(m.pattern().as_usize())
        {
            if kind.is_browser_only() && !is_browser(opts.app) {
                // Do not fall through to `open`: "open the find bar" must never become `open "find bar"`.
                return None;
            }
            return Some(Intent::press(kind.keys(platform)));
        }
    }

    if verb.eq_ignore_ascii_case("type") && !rest.is_empty() {
        let body = if let Some(q) = extract_quoted(rest) {
            q
        } else {
            // Unquoted text only matches when it does not read like a task or sentence.
            if pats.article.is_match(rest) || pats.tasky.is_match(rest) {
                return None;
            }
            rest
        };
        if body.is_empty()
            || body.chars().count() > MAX_TYPE_CHARS
            || body.contains('\n')
            || !is_printable_str(body)
        {
            return None;
        }
        return Some(Intent::type_text(body));
    }

    if verb.eq_ignore_ascii_case("open") && !rest.is_empty() {
        let name = open_name(rest, pats)?;
        // "open my Projects folder" -> "~/Projects" when that directory exists under `home`.
        let said = strip_leading_match(&pats.strip_the_my_prefix, rest).trim();
        let said = strip_trailing_match(&pats.strip_app_suffix, said).trim();
        let is_folder_phrase = pats.strip_folder_suffix.is_match(said);
        if is_folder_phrase
            && let Some(home) = opts.home
            && let Some(found) = home_folder(home, &name)
        {
            return Some(Intent::open(format!("~/{found}"), false));
        }
        return Some(Intent::open(name, false));
    }

    // "switch to Safari": app switching mapped to `open` with `switch = true`.
    // Tabs, windows, modes, and similar non-app targets stay on the planner path.
    if verb.eq_ignore_ascii_case("switch") && !pats.tab.is_match(low) {
        let mut switch_caps = pats.switch.create_captures();
        pats.switch.captures(s, &mut switch_caps);
        if switch_caps.is_match() {
            let raw_target = &s[switch_caps.get_group(1)?.range()];
            let name = open_name(raw_target, pats)?;
            let has_disallowed_word = name
                .to_lowercase()
                .split_whitespace()
                .any(|w| NOT_AN_APP.binary_search(&w).is_ok());
            if !name.contains('.') && !name.contains('/') && !has_disallowed_word {
                return Some(Intent::open(name, true));
            }
            return None;
        }
    }

    if verb.eq_ignore_ascii_case("scroll") {
        let mut scroll_caps = pats.scroll.create_captures();
        pats.scroll.captures(low, &mut scroll_caps);
        if scroll_caps.is_match() {
            let dir = &low[scroll_caps.get_group(1)?.range()];
            let sign = if dir == "down" { 1 } else { -1 };
            let notches = if let Some(sp) = scroll_caps.get_group(2) {
                let n = low[sp.range()].parse::<i32>().ok()?;
                if !(1..=MAX_NOTCHES).contains(&n) {
                    return None;
                }
                n
            } else if let Some(sp) = scroll_caps.get_group(3) {
                let word = &low[sp.range()];
                if word.contains("lot") {
                    8
                } else if word == "more" {
                    DEFAULT_NOTCHES
                } else {
                    1
                }
            } else {
                DEFAULT_NOTCHES
            };
            return Some(Intent::scroll_px(0, sign * notches * NOTCH_PX));
        }
    }

    if verb.eq_ignore_ascii_case("scroll")
        || verb.eq_ignore_ascii_case("go")
        || verb.eq_ignore_ascii_case("move")
    {
        let mut page_caps = pats.page_scroll.create_captures();
        pats.page_scroll.captures(low, &mut page_caps);
        if page_caps.is_match() {
            let dir = &low[page_caps.get_group(1)?.range()];
            let sign = if dir == "down" { 1.0 } else { -1.0 };
            if page_caps.get_group(2).is_some() {
                return Some(Intent::scroll_pages(sign * 0.5));
            }
            let raw_num = &low[page_caps.get_group(3)?.range()];
            let n = match raw_num {
                "a" | "one" | "1" => 1,
                "two" => 2,
                "three" => 3,
                "four" => 4,
                "five" => 5,
                other => other.parse::<i32>().ok()?,
            };
            if !(1..=MAX_PAGES).contains(&n) {
                return None;
            }
            return Some(Intent::scroll_pages(sign * f64::from(n)));
        }
    }

    if verb.eq_ignore_ascii_case("page") {
        let mut page_key_caps = pats.page_key.create_captures();
        pats.page_key.captures(low, &mut page_key_caps);
        if page_key_caps.is_match() {
            let dir = &low[page_key_caps.get_group(1)?.range()];
            return Some(Intent::scroll_pages(if dir == "down" { 1.0 } else { -1.0 }));
        }
    }

    if pats.another_page.is_match(low) {
        if let (Some((t, dx, dy)), Some(now)) = (opts.last_scroll, opts.now) {
            let dt = now - t;
            if (0.0..=REPEAT_WINDOW_S).contains(&dt) && (dx != 0 || dy != 0) {
                return Some(Intent::repeat(dx, dy, 1.0));
            }
        }
        if low.starts_with("another") && !low.contains("page") && !low.contains("screen") {
            return None;
        }
        return Some(Intent::scroll_pages(1.0));
    }

    if low.ends_with("tab") {
        let mut tab_caps = pats.tab.create_captures();
        pats.tab.captures(low, &mut tab_caps);
        if tab_caps.is_match() {
            let dir = &low[tab_caps.get_group(1)?.range()];
            return if dir == "next" {
                Some(Intent::press(["control", "tab"]))
            } else {
                Some(Intent::press(["control", "shift", "tab"]))
            };
        }
    }

    if verb.eq_ignore_ascii_case("zoom") {
        let mut zoom_caps = pats.zoom.create_captures();
        pats.zoom.captures(low, &mut zoom_caps);
        if zoom_caps.is_match() {
            let dir = &low[zoom_caps.get_group(1)?.range()];
            let modifier = if platform == Platform::MacOs {
                "cmd"
            } else {
                "control"
            };
            let key = if dir == "in" { "=" } else { "-" };
            return Some(Intent::press([modifier, key]));
        }
    }

    if verb.eq_ignore_ascii_case("press") && !rest.is_empty() {
        let chord = strip_leading_match(&pats.strip_the_prefix, rest);
        let chord = strip_trailing_match(&pats.strip_key_suffix, chord).trim();
        let mut keys = Vec::with_capacity(5);
        for word in chord
            .split(|c: char| c == '+' || c.is_whitespace())
            .filter(|w| !w.is_empty())
        {
            if keys.len() == 5 {
                return None;
            }
            keys.push(normalize_key_for_platform(word, platform)?);
        }
        if keys.is_empty() {
            return None;
        }
        return Some(Intent::press(keys));
    }

    if low.contains("click") {
        let mut click_caps = pats.click.create_captures();
        pats.click.captures(low, &mut click_caps);
        if click_caps.is_match() {
            return match click_caps.get_group(1).map(|sp| &low[sp.range()]) {
                Some("double") => Some(Intent::click(ClickButton::Left, 2)),
                Some("right") => Some(Intent::click(ClickButton::Right, 1)),
                _ => Some(Intent::click(ClickButton::Left, 1)),
            };
        }
    }

    if let (Some((t, dx, dy)), Some(now)) = (opts.last_scroll, opts.now) {
        let dt = now - t;
        if (0.0..=REPEAT_WINDOW_S).contains(&dt) && (dx != 0 || dy != 0) {
            let mut repeat_caps = pats.repeat.create_captures();
            pats.repeat.captures(low, &mut repeat_caps);
            if repeat_caps.is_match() {
                let scale = if repeat_caps.get_group(2).is_some() {
                    0.5
                } else {
                    1.0
                };
                return Some(Intent::repeat(dx, dy, scale));
            }
        }
    }

    None
}

/// Scales `v` by `k` in the same direction, clamping magnitude to at least one 40 px line.
fn scaled(v: i32, k: f64) -> i32 {
    if v == 0 {
        return 0;
    }
    let mag = (f64::from(v.unsigned_abs()) * k).round_ties_even() as i32;
    let clamped = mag.max(40);
    if v < 0 { -clamped } else { clamped }
}

/// Converts a matched [`Intent`] into Freefall command lines for a `width` × `height` pixel frame.
///
/// Scrolls land at `pointer` when it is inside the frame, otherwise at the frame center.
/// Clicks require a valid in-frame `pointer`.
pub fn plan(
    intent: &Intent,
    width: i32,
    height: i32,
    pointer: Option<(i32, i32)>,
) -> Result<Vec<String>, InstantError> {
    if width <= 0 || height <= 0 {
        return Err(InstantError::NoScreenFrame);
    }
    let valid_pointer = pointer.filter(|&(px, py)| 0 <= px && px < width && 0 <= py && py < height);
    let (x, y) = valid_pointer.unwrap_or((width / 2, height / 2));

    match intent.kind {
        IntentKind::Scroll => {
            let dy = if intent.pages != 0.0 {
                let mag = (intent.pages.abs() * f64::from(height) * PAGE_FRACTION).round_ties_even()
                    as i32;
                let clamped = mag.max(NOTCH_PX);
                if intent.pages.is_sign_negative() {
                    -clamped
                } else {
                    clamped
                }
            } else {
                intent.dy
            };
            Ok(vec![format!("scroll {x} {y} {} {dy}", intent.dx)])
        }
        IntentKind::Repeat => Ok(vec![format!(
            "scroll {x} {y} {} {}",
            scaled(intent.dx, intent.scale),
            scaled(intent.dy, intent.scale),
        )]),
        IntentKind::Press => Ok(vec![format!("press {}", intent.keys.join("+"))]),
        IntentKind::Type => Ok(vec![format!("type {}", quote(&intent.text))]),
        IntentKind::Open => {
            if let Some(err) = link_error(&intent.text) {
                return Err(InstantError::InvalidLink(err.to_owned()));
            }
            if intent.text.chars().count() > MAX_LINK_CHARS {
                return Err(InstantError::OpenAddressTooLong(MAX_LINK_CHARS));
            }
            Ok(vec![format!("open {}", quote(&intent.text))])
        }
        IntentKind::Click => {
            if valid_pointer.is_none() {
                return Err(InstantError::PointerOutsideFrame);
            }
            if intent.count == 2 {
                return Ok(vec![format!("double {x} {y}")]);
            }
            if intent.button == ClickButton::Right {
                Ok(vec![format!("click {x} {y} right")])
            } else {
                Ok(vec![format!("click {x} {y}")])
            }
        }
    }
}

/// Projects a global pointer point `(gx, gy)` into pixel coordinates of `frame`, or `None`
/// when outside the frame or when coordinates/bounds are non-finite.
pub fn pointer_in_frame(
    gx: f64,
    gy: f64,
    frame: &FrameGeometry,
    displays: &HashMap<u64, DisplayGeometry>,
) -> Option<(i32, i32)> {
    if !gx.is_finite() || !gy.is_finite() {
        return None;
    }
    let (ox, oy, w_pt, h_pt) = match frame.region {
        Some([ox, oy, w_pt, h_pt])
            if ox.is_finite() && oy.is_finite() && w_pt.is_finite() && h_pt.is_finite() =>
        {
            (ox, oy, w_pt, h_pt)
        }
        _ => {
            let display_id = frame.display?;
            let d = displays.get(&display_id)?;
            let [ox, oy] = d.origin;
            let (w_pt, h_pt) = (d.width_pt, d.height_pt);
            if !ox.is_finite() || !oy.is_finite() || !w_pt.is_finite() || !h_pt.is_finite() {
                return None;
            }
            (ox, oy, w_pt, h_pt)
        }
    };
    if !(w_pt > 0.0 && h_pt > 0.0) {
        return None;
    }
    let lx = gx - ox;
    let ly = gy - oy;
    if !(0.0 <= lx && lx < w_pt && 0.0 <= ly && ly < h_pt) {
        return None;
    }
    Some((
        (lx * f64::from(frame.width) / w_pt) as i32,
        (ly * f64::from(frame.height) / h_pt) as i32,
    ))
}

fn is_real_tld(tld: &str) -> bool {
    IANA_TLDS.binary_search(&tld).is_ok()
}

/// Sorted ASCII IANA root-zone TLDs (matching `freefall/tlds.py`, version 2026121600).
const IANA_TLDS: &[&str] = &[
    "aaa",
    "aarp",
    "abb",
    "abbott",
    "abbvie",
    "abc",
    "able",
    "abogado",
    "abudhabi",
    "ac",
    "academy",
    "accenture",
    "accountant",
    "accountants",
    "aco",
    "actor",
    "ad",
    "ads",
    "adult",
    "ae",
    "aeg",
    "aero",
    "aetna",
    "af",
    "afl",
    "africa",
    "ag",
    "agakhan",
    "agency",
    "ai",
    "aig",
    "airbus",
    "airforce",
    "airtel",
    "akdn",
    "al",
    "alibaba",
    "alipay",
    "allfinanz",
    "allstate",
    "ally",
    "alsace",
    "alstom",
    "am",
    "amazon",
    "americanexpress",
    "americanfamily",
    "amex",
    "amfam",
    "amica",
    "amsterdam",
    "analytics",
    "android",
    "anquan",
    "anz",
    "ao",
    "aol",
    "apartments",
    "app",
    "apple",
    "aq",
    "aquarelle",
    "ar",
    "arab",
    "aramco",
    "archi",
    "army",
    "arpa",
    "art",
    "arte",
    "as",
    "asda",
    "asia",
    "associates",
    "at",
    "athleta",
    "attorney",
    "au",
    "auction",
    "audi",
    "audible",
    "audio",
    "auspost",
    "author",
    "auto",
    "autos",
    "aw",
    "aws",
    "ax",
    "axa",
    "az",
    "azure",
    "ba",
    "baby",
    "baidu",
    "banamex",
    "band",
    "bank",
    "bar",
    "barcelona",
    "barclaycard",
    "barclays",
    "barefoot",
    "bargains",
    "baseball",
    "basketball",
    "bauhaus",
    "bayern",
    "bb",
    "bbc",
    "bbt",
    "bbva",
    "bcg",
    "bcn",
    "bd",
    "be",
    "beats",
    "beauty",
    "beer",
    "berlin",
    "best",
    "bestbuy",
    "bet",
    "bf",
    "bg",
    "bh",
    "bharti",
    "bi",
    "bible",
    "bid",
    "bike",
    "bing",
    "bingo",
    "bio",
    "biz",
    "bj",
    "black",
    "blackfriday",
    "blockbuster",
    "blog",
    "bloomberg",
    "blue",
    "bm",
    "bms",
    "bmw",
    "bn",
    "bnpparibas",
    "bo",
    "boats",
    "boehringer",
    "bofa",
    "bom",
    "bond",
    "boo",
    "book",
    "booking",
    "bosch",
    "bostik",
    "boston",
    "bot",
    "boutique",
    "box",
    "br",
    "bradesco",
    "bridgestone",
    "broadway",
    "broker",
    "brother",
    "brussels",
    "bs",
    "bt",
    "build",
    "builders",
    "business",
    "buy",
    "buzz",
    "bv",
    "bw",
    "by",
    "bz",
    "bzh",
    "ca",
    "cab",
    "cafe",
    "cal",
    "call",
    "calvinklein",
    "cam",
    "camera",
    "camp",
    "canon",
    "capetown",
    "capital",
    "capitalone",
    "car",
    "caravan",
    "cards",
    "care",
    "career",
    "careers",
    "cars",
    "casa",
    "case",
    "cash",
    "casino",
    "cat",
    "catering",
    "catholic",
    "cba",
    "cbn",
    "cbre",
    "cc",
    "cd",
    "center",
    "ceo",
    "cern",
    "cf",
    "cfa",
    "cfd",
    "cg",
    "ch",
    "chanel",
    "channel",
    "charity",
    "chase",
    "chat",
    "cheap",
    "chintai",
    "christmas",
    "chrome",
    "church",
    "ci",
    "cipriani",
    "circle",
    "cisco",
    "citadel",
    "citi",
    "citic",
    "city",
    "ck",
    "cl",
    "claims",
    "cleaning",
    "click",
    "clinic",
    "clinique",
    "clothing",
    "cloud",
    "club",
    "clubmed",
    "cm",
    "cn",
    "co",
    "coach",
    "codes",
    "coffee",
    "college",
    "cologne",
    "com",
    "commbank",
    "community",
    "company",
    "compare",
    "computer",
    "comsec",
    "condos",
    "construction",
    "consulting",
    "contact",
    "contractors",
    "cooking",
    "cool",
    "coop",
    "corsica",
    "country",
    "coupon",
    "coupons",
    "courses",
    "cpa",
    "cr",
    "credit",
    "creditcard",
    "creditunion",
    "cricket",
    "crown",
    "crs",
    "cruise",
    "cruises",
    "cu",
    "cuisinella",
    "cv",
    "cw",
    "cx",
    "cy",
    "cymru",
    "cyou",
    "cz",
    "dad",
    "dance",
    "data",
    "date",
    "dating",
    "datsun",
    "day",
    "dclk",
    "dds",
    "de",
    "deal",
    "dealer",
    "deals",
    "degree",
    "delivery",
    "dell",
    "deloitte",
    "delta",
    "democrat",
    "dental",
    "dentist",
    "desi",
    "design",
    "dev",
    "dhl",
    "diamonds",
    "diet",
    "digital",
    "direct",
    "directory",
    "discount",
    "discover",
    "dish",
    "diy",
    "dj",
    "dk",
    "dm",
    "dnp",
    "do",
    "docs",
    "doctor",
    "dog",
    "domains",
    "dot",
    "download",
    "drive",
    "dtv",
    "dubai",
    "dupont",
    "durban",
    "dvag",
    "dvr",
    "dz",
    "earth",
    "eat",
    "ec",
    "eco",
    "edeka",
    "edu",
    "education",
    "ee",
    "eg",
    "email",
    "emerck",
    "energy",
    "engineer",
    "engineering",
    "enterprises",
    "epson",
    "equipment",
    "er",
    "ericsson",
    "erni",
    "es",
    "esq",
    "estate",
    "et",
    "eu",
    "eurovision",
    "eus",
    "events",
    "exchange",
    "expert",
    "exposed",
    "express",
    "extraspace",
    "fage",
    "fail",
    "fairwinds",
    "faith",
    "family",
    "fan",
    "fans",
    "farm",
    "farmers",
    "fashion",
    "fast",
    "fedex",
    "feedback",
    "ferrari",
    "ferrero",
    "fi",
    "fidelity",
    "fido",
    "film",
    "final",
    "finance",
    "financial",
    "fire",
    "firestone",
    "firmdale",
    "fish",
    "fishing",
    "fit",
    "fitness",
    "fj",
    "fk",
    "flickr",
    "flights",
    "flir",
    "florist",
    "flowers",
    "fly",
    "fm",
    "fo",
    "foo",
    "food",
    "football",
    "ford",
    "forex",
    "forsale",
    "forum",
    "foundation",
    "fox",
    "fr",
    "free",
    "fresenius",
    "frl",
    "frogans",
    "frontier",
    "ftr",
    "fujitsu",
    "fun",
    "fund",
    "furniture",
    "futbol",
    "fyi",
    "ga",
    "gal",
    "gallery",
    "gallo",
    "gallup",
    "game",
    "games",
    "gap",
    "garden",
    "gay",
    "gb",
    "gbiz",
    "gd",
    "gdn",
    "ge",
    "gea",
    "gent",
    "genting",
    "george",
    "gf",
    "gg",
    "ggee",
    "gh",
    "gi",
    "gift",
    "gifts",
    "gives",
    "giving",
    "gl",
    "glass",
    "gle",
    "global",
    "globo",
    "gm",
    "gmail",
    "gmbh",
    "gmo",
    "gmx",
    "gn",
    "godaddy",
    "gold",
    "goldpoint",
    "golf",
    "goodyear",
    "goog",
    "google",
    "gop",
    "got",
    "gov",
    "gp",
    "gq",
    "gr",
    "grainger",
    "graphics",
    "gratis",
    "green",
    "gripe",
    "grocery",
    "group",
    "gs",
    "gt",
    "gu",
    "gucci",
    "guge",
    "guide",
    "guitars",
    "guru",
    "gw",
    "gy",
    "hair",
    "hamburg",
    "hangout",
    "haus",
    "hbo",
    "hdfc",
    "hdfcbank",
    "health",
    "healthcare",
    "help",
    "here",
    "hermes",
    "hiphop",
    "hisamitsu",
    "hitachi",
    "hiv",
    "hk",
    "hkt",
    "hm",
    "hn",
    "hockey",
    "holdings",
    "holiday",
    "homedepot",
    "homegoods",
    "homes",
    "homesense",
    "honda",
    "horse",
    "hospital",
    "host",
    "hosting",
    "hot",
    "hotels",
    "hotmail",
    "house",
    "how",
    "hr",
    "hsbc",
    "ht",
    "hu",
    "hughes",
    "hyatt",
    "hyundai",
    "ibm",
    "icbc",
    "ice",
    "icu",
    "id",
    "ie",
    "ieee",
    "ifm",
    "ikano",
    "il",
    "im",
    "imamat",
    "imdb",
    "immo",
    "immobilien",
    "in",
    "inc",
    "industries",
    "infiniti",
    "info",
    "ing",
    "ink",
    "institute",
    "insurance",
    "insure",
    "int",
    "international",
    "intuit",
    "investments",
    "io",
    "ipiranga",
    "iq",
    "ir",
    "irish",
    "is",
    "ismaili",
    "ist",
    "istanbul",
    "it",
    "itau",
    "itv",
    "jaguar",
    "java",
    "jcb",
    "je",
    "jeep",
    "jetzt",
    "jewelry",
    "jio",
    "jll",
    "jm",
    "jmp",
    "jnj",
    "jo",
    "jobs",
    "joburg",
    "jot",
    "joy",
    "jp",
    "jpmorgan",
    "jprs",
    "juegos",
    "kaufen",
    "kddi",
    "ke",
    "kerryhotels",
    "kerryproperties",
    "kfh",
    "kg",
    "kh",
    "ki",
    "kia",
    "kids",
    "kim",
    "kindle",
    "kitchen",
    "kiwi",
    "km",
    "kn",
    "koeln",
    "komatsu",
    "kosher",
    "kp",
    "kpmg",
    "kpn",
    "kr",
    "krd",
    "kred",
    "kuokgroup",
    "kw",
    "ky",
    "kyoto",
    "kz",
    "la",
    "lacaixa",
    "lamborghini",
    "lamer",
    "land",
    "landrover",
    "lanxess",
    "lasalle",
    "lat",
    "latino",
    "latrobe",
    "law",
    "lawyer",
    "lb",
    "lc",
    "lds",
    "lease",
    "leclerc",
    "lefrak",
    "legal",
    "lego",
    "lexus",
    "lgbt",
    "li",
    "lidl",
    "life",
    "lifeinsurance",
    "lifestyle",
    "lighting",
    "like",
    "lilly",
    "limited",
    "limo",
    "lincoln",
    "link",
    "live",
    "living",
    "lk",
    "llc",
    "llp",
    "loan",
    "loans",
    "locker",
    "locus",
    "lol",
    "london",
    "lotte",
    "lotto",
    "love",
    "lpl",
    "lplfinancial",
    "lr",
    "ls",
    "lt",
    "ltd",
    "ltda",
    "lu",
    "lundbeck",
    "luxe",
    "luxury",
    "lv",
    "ly",
    "ma",
    "madrid",
    "maif",
    "maison",
    "makeup",
    "man",
    "management",
    "mango",
    "map",
    "market",
    "marketing",
    "markets",
    "marriott",
    "marshalls",
    "mattel",
    "mba",
    "mc",
    "mckinsey",
    "md",
    "me",
    "med",
    "media",
    "meet",
    "melbourne",
    "meme",
    "memorial",
    "men",
    "menu",
    "merck",
    "merckmsd",
    "mg",
    "mh",
    "miami",
    "microsoft",
    "mil",
    "mini",
    "mint",
    "mit",
    "mitsubishi",
    "mk",
    "ml",
    "mlb",
    "mls",
    "mm",
    "mma",
    "mn",
    "mo",
    "mobi",
    "mobile",
    "moda",
    "moe",
    "moi",
    "mom",
    "monash",
    "money",
    "monster",
    "mormon",
    "mortgage",
    "moscow",
    "moto",
    "motorcycles",
    "mov",
    "movie",
    "mp",
    "mq",
    "mr",
    "ms",
    "msd",
    "mt",
    "mtn",
    "mtr",
    "mu",
    "museum",
    "music",
    "mv",
    "mw",
    "mx",
    "my",
    "mz",
    "na",
    "nab",
    "nagoya",
    "name",
    "navy",
    "nba",
    "nc",
    "ne",
    "nec",
    "net",
    "netbank",
    "netflix",
    "network",
    "neustar",
    "new",
    "news",
    "next",
    "nextdirect",
    "nexus",
    "nf",
    "nfl",
    "ng",
    "ngo",
    "nhk",
    "ni",
    "nico",
    "nike",
    "nikon",
    "ninja",
    "nissan",
    "nissay",
    "nl",
    "no",
    "nokia",
    "norton",
    "now",
    "nowruz",
    "nowtv",
    "np",
    "nr",
    "nra",
    "nrw",
    "ntt",
    "nu",
    "nyc",
    "nz",
    "obi",
    "observer",
    "office",
    "okinawa",
    "olayan",
    "olayangroup",
    "ollo",
    "om",
    "omega",
    "one",
    "ong",
    "onl",
    "online",
    "ooo",
    "open",
    "oracle",
    "orange",
    "org",
    "organic",
    "origins",
    "osaka",
    "otsuka",
    "ott",
    "ovh",
    "pa",
    "page",
    "panasonic",
    "paris",
    "pars",
    "partners",
    "parts",
    "party",
    "pay",
    "pccw",
    "pe",
    "pet",
    "pf",
    "pfizer",
    "pg",
    "ph",
    "pharmacy",
    "phd",
    "philips",
    "phone",
    "photo",
    "photography",
    "photos",
    "physio",
    "pics",
    "pictet",
    "pictures",
    "pid",
    "pin",
    "ping",
    "pink",
    "pioneer",
    "pizza",
    "pk",
    "pl",
    "place",
    "play",
    "playstation",
    "plumbing",
    "plus",
    "pm",
    "pn",
    "pnc",
    "pohl",
    "poker",
    "politie",
    "porn",
    "post",
    "pr",
    "praxi",
    "press",
    "prime",
    "pro",
    "prod",
    "productions",
    "prof",
    "progressive",
    "promo",
    "properties",
    "property",
    "protection",
    "pru",
    "prudential",
    "ps",
    "pt",
    "pub",
    "pw",
    "pwc",
    "py",
    "qa",
    "qpon",
    "quebec",
    "quest",
    "racing",
    "radio",
    "re",
    "read",
    "realestate",
    "realtor",
    "realty",
    "recipes",
    "red",
    "redumbrella",
    "rehab",
    "reise",
    "reisen",
    "reit",
    "reliance",
    "ren",
    "rent",
    "rentals",
    "repair",
    "report",
    "republican",
    "rest",
    "restaurant",
    "review",
    "reviews",
    "rexroth",
    "rich",
    "richardli",
    "ricoh",
    "ril",
    "rio",
    "rip",
    "ro",
    "rocks",
    "rodeo",
    "rogers",
    "room",
    "rs",
    "rsvp",
    "ru",
    "rugby",
    "ruhr",
    "run",
    "rw",
    "rwe",
    "ryukyu",
    "sa",
    "saarland",
    "safe",
    "safety",
    "sakura",
    "sale",
    "salon",
    "samsclub",
    "samsung",
    "sandvik",
    "sandvikcoromant",
    "sanofi",
    "sap",
    "sarl",
    "sas",
    "save",
    "saxo",
    "sb",
    "sbi",
    "sbs",
    "sc",
    "scb",
    "schaeffler",
    "schmidt",
    "scholarships",
    "school",
    "schule",
    "schwarz",
    "science",
    "scot",
    "sd",
    "se",
    "search",
    "seat",
    "secure",
    "security",
    "seek",
    "select",
    "sener",
    "services",
    "seven",
    "sew",
    "sex",
    "sexy",
    "sfr",
    "sg",
    "sh",
    "shangrila",
    "sharp",
    "shell",
    "shia",
    "shiksha",
    "shoes",
    "shop",
    "shopping",
    "shouji",
    "show",
    "si",
    "silk",
    "sina",
    "singles",
    "site",
    "sj",
    "sk",
    "ski",
    "skin",
    "sky",
    "skype",
    "sl",
    "sling",
    "sm",
    "smart",
    "smile",
    "sn",
    "sncf",
    "so",
    "soccer",
    "social",
    "softbank",
    "software",
    "sohu",
    "solar",
    "solutions",
    "song",
    "sony",
    "soy",
    "spa",
    "space",
    "sport",
    "spot",
    "sr",
    "srl",
    "ss",
    "st",
    "stada",
    "staples",
    "star",
    "statebank",
    "statefarm",
    "stc",
    "stcgroup",
    "stockholm",
    "storage",
    "store",
    "stream",
    "studio",
    "study",
    "style",
    "su",
    "sucks",
    "supplies",
    "supply",
    "support",
    "surf",
    "surgery",
    "suzuki",
    "sv",
    "swatch",
    "swiss",
    "sx",
    "sy",
    "sydney",
    "systems",
    "sz",
    "tab",
    "taipei",
    "talk",
    "taobao",
    "target",
    "tatamotors",
    "tatar",
    "tattoo",
    "tax",
    "taxi",
    "tc",
    "tci",
    "td",
    "tdk",
    "team",
    "tech",
    "technology",
    "tel",
    "temasek",
    "tennis",
    "teva",
    "tf",
    "tg",
    "th",
    "thd",
    "theater",
    "theatre",
    "tiaa",
    "tickets",
    "tienda",
    "tips",
    "tires",
    "tirol",
    "tj",
    "tjmaxx",
    "tjx",
    "tk",
    "tkmaxx",
    "tl",
    "tm",
    "tmall",
    "tn",
    "to",
    "today",
    "tokyo",
    "tools",
    "top",
    "toray",
    "toshiba",
    "total",
    "tours",
    "town",
    "toyota",
    "toys",
    "tr",
    "trade",
    "trading",
    "training",
    "travel",
    "travelers",
    "travelersinsurance",
    "trust",
    "trv",
    "tt",
    "tube",
    "tui",
    "tunes",
    "tushu",
    "tv",
    "tvs",
    "tw",
    "tz",
    "ua",
    "ubank",
    "ubs",
    "ug",
    "uk",
    "unicom",
    "university",
    "uno",
    "uol",
    "ups",
    "us",
    "uy",
    "uz",
    "va",
    "vacations",
    "vana",
    "vanguard",
    "vc",
    "ve",
    "vegas",
    "ventures",
    "verisign",
    "versicherung",
    "vet",
    "vg",
    "vi",
    "viajes",
    "video",
    "vig",
    "viking",
    "villas",
    "vin",
    "vip",
    "virgin",
    "visa",
    "vision",
    "viva",
    "vivo",
    "vlaanderen",
    "vn",
    "vodka",
    "volvo",
    "vote",
    "voting",
    "voto",
    "voyage",
    "vu",
    "wales",
    "walmart",
    "walter",
    "wang",
    "wanggou",
    "watch",
    "watches",
    "weather",
    "weatherchannel",
    "web",
    "webcam",
    "weber",
    "website",
    "wed",
    "wedding",
    "weibo",
    "weir",
    "wf",
    "whoswho",
    "wien",
    "wiki",
    "williamhill",
    "win",
    "windows",
    "wine",
    "winners",
    "wme",
    "woodside",
    "work",
    "works",
    "world",
    "wow",
    "ws",
    "wtc",
    "wtf",
    "xbox",
    "xerox",
    "xin",
    "xxx",
    "xyz",
    "yachts",
    "yahoo",
    "yamaxun",
    "yandex",
    "ye",
    "yodobashi",
    "yoga",
    "yokohama",
    "you",
    "youtube",
    "yt",
    "yun",
    "za",
    "zappos",
    "zara",
    "zero",
    "zip",
    "zm",
    "zone",
    "zuerich",
    "zw",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn mac_opts<'a>() -> MatchOptions<'a> {
        MatchOptions {
            platform: Some(Platform::MacOs),
            ..Default::default()
        }
    }

    fn browser_opts<'a>(platform: Platform, app: &'a str) -> MatchOptions<'a> {
        MatchOptions {
            platform: Some(platform),
            app: Some(app),
            ..Default::default()
        }
    }

    #[test]
    fn static_lookup_tables_are_strictly_sorted() {
        warmup();
        for table in [IANA_TLDS, CLIENT_FOLDERS, NOT_AN_APP, BROWSER_NAMES] {
            for pair in table.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "unsorted pair: {:?} >= {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }

    #[test]
    fn grammar_matches_all_freefall_cases() {
        let opts = mac_opts();

        assert_eq!(
            match_intent("scroll down", &opts),
            Some(Intent::scroll_px(0, 360))
        );
        assert_eq!(
            match_intent("Scroll up 5", &opts),
            Some(Intent::scroll_px(0, -600))
        );
        assert_eq!(
            match_intent("scroll down by 2 notches", &opts),
            Some(Intent::scroll_px(0, 240))
        );
        assert_eq!(
            match_intent("scroll down a bit", &opts),
            Some(Intent::scroll_px(0, 120))
        );
        assert_eq!(
            match_intent("scroll up a lot", &opts),
            Some(Intent::scroll_px(0, -960))
        );
        assert_eq!(
            match_intent("please scroll down.", &opts),
            Some(Intent::scroll_px(0, 360))
        );
        assert_eq!(
            match_intent("Scroll down a full page", &opts),
            Some(Intent::scroll_pages(1.0))
        );
        assert_eq!(
            match_intent("scroll down a page", &opts),
            Some(Intent::scroll_pages(1.0))
        );
        assert_eq!(
            match_intent("scroll up one whole screen", &opts),
            Some(Intent::scroll_pages(-1.0))
        );
        assert_eq!(
            match_intent("scroll down 2 pages", &opts),
            Some(Intent::scroll_pages(2.0))
        );
        assert_eq!(
            match_intent("scroll down three pages", &opts),
            Some(Intent::scroll_pages(3.0))
        );
        assert_eq!(
            match_intent("scroll up half a page", &opts),
            Some(Intent::scroll_pages(-0.5))
        );
        assert_eq!(
            match_intent("page down", &opts),
            Some(Intent::scroll_pages(1.0))
        );
        assert_eq!(
            match_intent("Page up.", &opts),
            Some(Intent::scroll_pages(-1.0))
        );
        assert_eq!(
            match_intent("Another page, please", &opts),
            Some(Intent::scroll_pages(1.0))
        );
        assert_eq!(
            match_intent("one more page", &opts),
            Some(Intent::scroll_pages(1.0))
        );
        assert_eq!(
            match_intent("next tab", &opts),
            Some(Intent::press(["control", "tab"]))
        );
        assert_eq!(
            match_intent("go to the previous tab", &opts),
            Some(Intent::press(["control", "shift", "tab"]))
        );
        assert_eq!(
            match_intent("zoom in", &opts),
            Some(Intent::press(["cmd", "="]))
        );
        assert_eq!(
            match_intent("zoom out", &opts),
            Some(Intent::press(["cmd", "-"]))
        );
        assert_eq!(
            match_intent(
                "zoom in",
                &MatchOptions {
                    platform: Some(Platform::Windows),
                    ..Default::default()
                }
            ),
            Some(Intent::press(["control", "="]))
        );
        assert_eq!(
            match_intent("press cmd+t", &opts),
            Some(Intent::press(["cmd", "t"]))
        );
        assert_eq!(
            match_intent("press\tcmd+t", &opts),
            Some(Intent::press(["cmd", "t"]))
        );
        assert_eq!(
            match_intent("press\u{00a0}cmd+t", &opts),
            Some(Intent::press(["cmd", "t"]))
        );
        assert_eq!(
            match_intent("press command shift t", &opts),
            Some(Intent::press(["cmd", "shift", "t"]))
        );
        assert_eq!(
            match_intent("press return", &opts),
            Some(Intent::press(["return"]))
        );
        assert_eq!(
            match_intent("click", &opts),
            Some(Intent::click(ClickButton::Left, 1))
        );
        for dbl in [
            "double click",
            "double\tclick",
            "double  click",
            "double\u{00a0}\u{00a0}click",
            "double \u{00a0} click",
        ] {
            assert_eq!(
                match_intent(dbl, &opts),
                Some(Intent::click(ClickButton::Left, 2)),
                "{dbl:?}"
            );
        }
        for rclick in [
            "right-click here",
            "right\u{00a0}click",
            "right  click",
            "right \t click",
            "right\u{2003}click",
        ] {
            assert_eq!(
                match_intent(rclick, &opts),
                Some(Intent::click(ClickButton::Right, 1)),
                "{rclick:?}"
            );
        }
        assert_eq!(
            match_intent("type hello world", &opts),
            Some(Intent::type_text("hello world"))
        );
        assert_eq!(
            match_intent("type \"see you at 5, ok\"", &opts),
            Some(Intent::type_text("see you at 5, ok"))
        );
        assert_eq!(
            match_intent("type\thello", &opts),
            Some(Intent::type_text("hello"))
        );
        assert_eq!(
            match_intent("type\u{00a0}hello", &opts),
            Some(Intent::type_text("hello"))
        );
        assert_eq!(
            match_intent("open Safari", &opts),
            Some(Intent::open("Safari", false))
        );
        assert_eq!(
            match_intent("open\tSafari", &opts),
            Some(Intent::open("Safari", false))
        );
        assert_eq!(
            match_intent("open\u{00a0}Safari", &opts),
            Some(Intent::open("Safari", false))
        );
        assert_eq!(
            match_intent("open the Downloads folder", &opts),
            Some(Intent::open("Downloads", false))
        );
        assert_eq!(
            match_intent("open System Settings", &opts),
            Some(Intent::open("System Settings", false))
        );
        assert_eq!(
            match_intent("open ~/Projects", &opts),
            Some(Intent::open("~/Projects", false))
        );
        assert_eq!(
            match_intent("switch to Safari", &opts),
            Some(Intent::open("Safari", true))
        );
    }

    #[test]
    fn strictly_rejects_compound_and_ambiguous_sentences() {
        let opts = MatchOptions::default();
        for text in [
            "find the cheapest flight to Lisbon",
            "open settings and turn on dark mode",
            "open the file in Preview",
            "type a reply to Anna",
            "type thanks, see you then",
            "press the blue button",
            "scroll down and click buy",
            "scroll down 500",
            "click the Send button",
            "again",
            "a little more",
            "another",
            "another one",
            "scroll down 40 pages",
            "scroll down a page and click the link",
            "go to the next page of results",
            "another tab",
            "switch to dark mode",
            "switch to incognito",
            "switch to the other window",
            "",
            "   ",
            "type",
            "open",
        ] {
            assert_eq!(match_intent(text, &opts), None, "must reject: {text:?}");
        }
    }

    #[test]
    fn strip_only_separators_of_trailing_words_and_handle_padded_spaces() {
        let opts = mac_opts();
        for gap in [" \t\u{00a0}".to_owned(), " ".repeat(600)] {
            assert_eq!(
                match_intent(&format!("open my Rain  Notes{gap}APP,{gap}Please.!"), &opts),
                Some(Intent::open("Rain  Notes", false))
            );
            assert_eq!(
                match_intent(
                    &format!("open the Downloads{gap}folder{gap}application"),
                    &opts
                ),
                Some(Intent::open("Downloads", false))
            );
            assert_eq!(
                match_intent(&format!("press the ctrl+t{gap}keys{gap}please"), &opts),
                Some(Intent::press(["control", "t"]))
            );
            assert_eq!(
                match_intent(&format!("type \"hello  there\"{gap}please"), &opts),
                Some(Intent::type_text("hello  there"))
            );
            assert_eq!(
                match_intent(&format!("scroll down,,{gap}please!"), &opts),
                None
            );
        }

        let big_gap = " ".repeat(1900);
        assert_eq!(
            match_intent(&format!("type \"A{big_gap}B\""), &opts),
            Some(Intent::type_text(format!("A{big_gap}B")))
        );
        assert_eq!(
            match_intent(&format!("press ctrl{big_gap}t"), &opts),
            Some(Intent::press(["control", "t"]))
        );
        assert_eq!(
            match_intent(&format!("open Downloads{big_gap}folder"), &opts),
            Some(Intent::open("Downloads", false))
        );
        assert_eq!(
            match_intent(&format!("open Notes{big_gap}and type hello"), &opts),
            None
        );
        assert_eq!(
            match_intent(&format!("scroll down,{big_gap}please continue"), &opts),
            None
        );
    }

    #[test]
    fn repeat_window_and_page_scrolling_math() {
        let opts = MatchOptions {
            last_scroll: Some((100.0, 0, 360)),
            now: Some(114.9),
            platform: Some(Platform::MacOs),
            ..Default::default()
        };
        let again = match_intent("again", &opts).unwrap();
        assert_eq!(again.kind, IntentKind::Repeat);
        assert_eq!(again.scale, 1.0);
        assert_eq!(
            plan(&again, 200, 100, None).unwrap(),
            vec!["scroll 100 50 0 360"]
        );

        let more = match_intent(
            "a little more",
            &MatchOptions {
                last_scroll: Some((100.0, 0, 360)),
                now: Some(101.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(more.scale, 0.5);
        assert_eq!(
            plan(&more, 200, 100, None).unwrap(),
            vec!["scroll 100 50 0 180"]
        );

        // Outside 15s repeat window:
        assert_eq!(
            match_intent(
                "again",
                &MatchOptions {
                    last_scroll: Some((100.0, 0, 360)),
                    now: Some(115.1),
                    ..Default::default()
                }
            ),
            None
        );

        // Half of a 40 px line stays at least 40 px in the same direction.
        let min_line = match_intent(
            "a bit more",
            &MatchOptions {
                last_scroll: Some((0.0, 0, -40)),
                now: Some(1.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            plan(&min_line, 10, 10, None).unwrap(),
            vec!["scroll 5 5 0 -40"]
        );

        // Page sizing: 85% of frame height.
        let page = match_intent("Scroll down a full page", &mac_opts()).unwrap();
        assert_eq!(
            plan(&page, 1280, 800, None).unwrap(),
            vec!["scroll 640 400 0 680"]
        );
        let two_up = match_intent("scroll up 2 pages", &mac_opts()).unwrap();
        assert_eq!(
            plan(&two_up, 1280, 800, None).unwrap(),
            vec!["scroll 640 400 0 -1360"]
        );
        let half = match_intent("scroll down half a page", &mac_opts()).unwrap();
        assert_eq!(
            plan(&half, 1280, 800, Some((10, 20))).unwrap(),
            vec!["scroll 10 20 0 340"]
        );

        // "Another page, please" within 15s repeats prior scroll (direction included).
        let up_rep = match_intent(
            "Another page, please",
            &MatchOptions {
                last_scroll: Some((100.0, 0, -680)),
                now: Some(105.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(up_rep.kind, IntentKind::Repeat);
        assert_eq!(
            plan(&up_rep, 1280, 800, None).unwrap(),
            vec!["scroll 640 400 0 -680"]
        );

        // Later than 15s: falls back to one page down.
        let late = match_intent(
            "another page",
            &MatchOptions {
                last_scroll: Some((100.0, 0, -680)),
                now: Some(130.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(late, Intent::scroll_pages(1.0));
    }

    #[test]
    fn browser_only_shortcuts_and_spanish_nfd_accents() {
        let browsers = [
            "Tor Browser",
            "Mullvad Browser",
            "mullvad browser.exe",
            "LibreWolf",
            "Floorp",
            "Waterfox",
            "Safari",
            "Safari Technology Preview",
            "Google Chrome",
            "Google Chrome Canary",
            "chrome.exe",
            "Chromium",
            "Firefox",
            "Firefox Developer Edition",
            "firefox",
            "Microsoft Edge",
            "msedge.exe",
            "Arc",
            "Brave Browser",
            "Opera",
            "Vivaldi",
            "Orion",
            "Zen",
        ];
        for app in browsers {
            assert!(is_browser(Some(app)), "expected browser: {app}");
            assert_eq!(
                match_intent("reload", &browser_opts(Platform::MacOs, app)),
                Some(Intent::press(["cmd", "r"]))
            );
            assert_eq!(
                match_intent("go back", &browser_opts(Platform::Windows, app)),
                Some(Intent::press(["alt", "left"]))
            );
        }

        let not_browsers = [
            Some("Tor"),
            Some("Tor Browser Launcher"),
            Some("Mullvad"),
            Some("Mullvad VPN"),
            Some("Xcode"),
            Some("Mail"),
            Some("Visual Studio Code"),
            Some("Code"),
            Some("Cursor"),
            Some("Sublime Text"),
            Some("code.exe"),
            Some("Outlook"),
            Some("Finder"),
            Some("Arcade"),
            Some(""),
            None,
        ];
        for app in not_browsers {
            assert!(!is_browser(app), "expected non-browser: {app:?}");
            let opts = MatchOptions {
                platform: Some(Platform::MacOs),
                app,
                ..Default::default()
            };
            for phrase in [
                "Open the find bar.",
                "find",
                "go back",
                "go forward",
                "reload",
                "refresh",
                "new tab",
                "atrás",
            ] {
                assert_eq!(match_intent(phrase, &opts), None, "{app:?} / {phrase}");
            }
        }

        // Undo stays global across non-browser apps and unknown app.
        for app in [
            Some("Xcode"),
            Some("Mail"),
            Some("Visual Studio Code"),
            None,
        ] {
            assert_eq!(
                match_intent(
                    "undo",
                    &MatchOptions {
                        platform: Some(Platform::MacOs),
                        app,
                        ..Default::default()
                    }
                ),
                Some(Intent::press(["cmd", "z"]))
            );
            assert_eq!(
                match_intent(
                    "deshacer",
                    &MatchOptions {
                        platform: Some(Platform::Windows),
                        app,
                        ..Default::default()
                    }
                ),
                Some(Intent::press(["control", "z"]))
            );
        }

        // NFD decomposed Spanish accents match shortcuts, while typed text is never normalized.
        let safari = browser_opts(Platform::MacOs, "Safari");
        assert_eq!(
            match_intent("Atra\u{0301}s", &safari),
            Some(Intent::press(["cmd", "["]))
        );
        assert_eq!(
            match_intent("Nueva pestan\u{0303}a", &safari),
            Some(Intent::press(["cmd", "t"]))
        );
        assert_eq!(
            match_intent("buscar en esta pa\u{0301}gina", &safari),
            Some(Intent::press(["cmd", "f"]))
        );
        assert_eq!(
            match_intent("Recarga la pa\u{0301}gina", &safari),
            Some(Intent::press(["cmd", "r"]))
        );
        assert_eq!(match_intent("¡Deshaz eso!", &safari), None);
        assert_eq!(match_intent("\"undo\"", &safari), None);
        assert_eq!(match_intent("“go back”", &safari), None);
        assert_eq!(match_intent("forward", &safari), None);

        for body in ["\u{2126}", "R = 4.7 k\u{2126}", "atra\u{0301}s"] {
            assert_eq!(
                match_intent(&format!("type {body}"), &safari),
                Some(Intent::type_text(body))
            );
            assert_eq!(
                match_intent(&format!("type \"{body}\""), &safari),
                Some(Intent::type_text(body))
            );
        }
    }

    #[test]
    fn open_links_trailing_period_and_validation() {
        let opts = mac_opts();
        assert_eq!(
            match_intent("open example.com", &opts),
            Some(Intent::open("https://example.com", false))
        );
        assert_eq!(
            match_intent("Open Amazon.com.", &opts),
            Some(Intent::open("https://Amazon.com", false))
        );
        assert_eq!(
            match_intent("Open Notes.", &opts),
            Some(Intent::open("Notes", false))
        );
        assert_eq!(
            match_intent("open zoom.us", &opts),
            Some(Intent::open("zoom.us", false))
        );

        assert_eq!(link_error("https://example.com/path?a=1"), None);
        assert_eq!(
            link_error("mailto:ada@example.com?subject=Hi&body=Hello"),
            None
        );
        assert_eq!(link_error("file:///etc/passwd"), Some(LINK_REFUSED_MSG));
        assert_eq!(link_error("javascript:alert(1)"), Some(LINK_REFUSED_MSG));
        assert_eq!(link_error(r"\\server\share"), Some(PATH_REFUSED_MSG));
        assert_eq!(link_error("~/setup.exe."), Some(PATH_REFUSED_MSG));
        assert_eq!(link_error("~/Projects"), None);
        assert_eq!(link_error("https://example.com:0/"), Some(INVALID_URL_MSG));
        assert_eq!(link_error("https://example.com:"), Some(INVALID_URL_MSG));
        assert_eq!(
            link_error("https://user@example.com/"),
            Some(INVALID_URL_MSG)
        );
        assert_eq!(
            link_error("mailto:ada@example.com?cc=evil@example.com"),
            Some(INVALID_URL_MSG)
        );
    }

    #[test]
    fn plan_emits_valid_lines_and_enforces_click_pointer_bounds() {
        let opts = mac_opts();
        let expected = [
            ("scroll down", "scroll 320 200 0 360"),
            ("next tab", "press control+tab"),
            ("zoom in", "press cmd+="),
            ("press cmd+t", "press cmd+t"),
            ("type hi", "type \"hi\""),
            ("open Safari", "open \"Safari\""),
        ];
        for (input, line) in expected {
            let intent = match_intent(input, &opts).unwrap();
            assert_eq!(plan(&intent, 640, 400, None).unwrap(), vec![line]);
        }

        let click = match_intent("click", &opts).unwrap();
        assert_eq!(
            plan(&click, 640, 400, Some((10, 20))).unwrap(),
            vec!["click 10 20"]
        );
        assert_eq!(
            plan(
                &match_intent("right click", &opts).unwrap(),
                640,
                400,
                Some((10, 20))
            )
            .unwrap(),
            vec!["click 10 20 right"]
        );
        assert_eq!(
            plan(
                &match_intent("double click", &opts).unwrap(),
                640,
                400,
                Some((10, 20))
            )
            .unwrap(),
            vec!["double 10 20"]
        );
        assert_eq!(
            plan(&click, 640, 400, None),
            Err(InstantError::PointerOutsideFrame)
        );
        assert_eq!(
            plan(&click, 640, 400, Some((700, 20))),
            Err(InstantError::PointerOutsideFrame)
        );
        assert_eq!(
            plan(&click, 0, 400, Some((0, 0))),
            Err(InstantError::NoScreenFrame)
        );
    }

    #[test]
    fn pointer_in_frame_projects_display_and_region_and_rejects_non_finite() {
        let mut displays = HashMap::new();
        displays.insert(
            7,
            DisplayGeometry {
                origin: [100.0, 50.0],
                width_pt: 64.0,
                height_pt: 48.0,
            },
        );
        let frame = FrameGeometry {
            width: 128,
            height: 96,
            display: Some(7),
            region: None,
        };
        assert_eq!(
            pointer_in_frame(110.0, 60.0, &frame, &displays),
            Some((20, 20))
        );
        assert_eq!(pointer_in_frame(99.0, 60.0, &frame, &displays), None);
        assert_eq!(pointer_in_frame(110.0, 60.0, &frame, &HashMap::new()), None);
        assert_eq!(pointer_in_frame(f64::NAN, 1.0, &frame, &displays), None);

        let cropped = FrameGeometry {
            width: 128,
            height: 96,
            display: Some(7),
            region: Some([0.0, 0.0, 256.0, 192.0]),
        };
        assert_eq!(
            pointer_in_frame(128.0, 96.0, &cropped, &displays),
            Some((64, 48))
        );

        let bad_region = FrameGeometry {
            width: 100,
            height: 100,
            display: None,
            region: Some([0.0, 0.0, f64::INFINITY, 100.0]),
        };
        assert_eq!(
            pointer_in_frame(10.0, 10.0, &bad_region, &HashMap::new()),
            None
        );
    }

    #[test]
    fn home_folder_resolution_checks_dirs_and_client_folders() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("skystrike_ff_instant_test_{unique}"));
        let home = root.join("home");
        for dir in [
            "Projects",
            "side projects",
            "Downloads",
            "Applications",
            ".ssh",
        ] {
            std::fs::create_dir_all(home.join(dir)).unwrap();
        }
        std::fs::write(home.join("notes"), "a file, not a folder").unwrap();

        let opts = MatchOptions {
            home: Some(&home),
            ..Default::default()
        };
        for (said, opens) in [
            ("Open my Projects folder", "~/Projects"),
            ("open the projects folder.", "~/Projects"),
            ("please open PROJECTS folder", "~/Projects"),
            ("open my Side Projects folder", "~/side projects"),
            ("open my Invoices folder", "Invoices"),
            ("open my notes folder", "notes"),
            ("open my Downloads folder", "Downloads"),
            ("open the Applications folder", "Applications"),
            ("open my Safari", "Safari"),
            ("open my Projects", "Projects"),
            ("open ../Projects folder", "../Projects"),
            ("open Projects/.. folder", "Projects/.."),
            ("open side/projects folder", "side/projects"),
            ("open my .ssh folder", ".ssh"),
        ] {
            assert_eq!(
                match_intent(said, &opts),
                Some(Intent::open(opens, false)),
                "{said}"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
