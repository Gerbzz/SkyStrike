//! The Freefall line grammar: one command per line, parsed as soon as its
//! newline arrives.
//!
//! Pure-Rust, self-contained port of Freefall's `freefall-lines` command parser
//! (`commands.rs`, plus the embedded key normalization, `open` link validation,
//! and overlay draw-line grammar it dispatches to). Uses only `std`, `serde`,
//! and `regex-automata` from `skystrike-core`.
//!
//! Arguments stay in an ordered dynamic value map (`ArgMap = BTreeMap<String,
//! ArgValue>`) with `#[serde(untagged)]` so serialized commands match Freefall's
//! JSON wire representation directly without requiring `serde_json` in
//! `skystrike-core`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------------ constants

pub const VERBS: &[&str] = &[
    "move", "click", "double", "drag", "scroll", "type", "press", "hold", "release", "wait",
    "inspect", "say", "done", "task", "note", "point", "focus", "open", "ink", "copy",
];

pub const VERB_ALIASES: &[(&str, &str)] = &[
    ("doubleclick", "double"),
    ("double_click", "double"),
    ("dblclick", "double"),
    ("rightclick", "click"),
    ("right_click", "click"),
    ("mouse_move", "move"),
    ("hover", "move"),
    ("key", "press"),
    ("hotkey", "press"),
    ("keypress", "press"),
    ("sleep", "wait"),
    ("finish", "done"),
    ("write", "type"),
];

pub const ELEMENT_VERBS: &[&str] = &["el_press", "el_type", "el_focus"];
pub const POINTER: &[&str] = &["move", "click", "double", "drag", "scroll", "inspect"];
pub const RECT_VERBS: &[&str] = &["inspect", "highlight", "copy"];
pub const STRING_VERBS: &[&str] = &["type", "say", "done", "note", "point", "open"];

pub const MAX_WAIT_MS: i64 = 10_000;
pub const MIN_COPY_PX: i64 = 8;
pub const MAX_TYPE_CHARS: usize = 2_000;
pub const MAX_POINT_CHARS: usize = 200;
pub const MAX_OPEN_CHARS: usize = 200;
pub const MAX_LABEL_CHARS: usize = 120;
pub const MAX_ELEMENT_ID: i64 = 100_000;
pub const GRID: i64 = 1000;
pub const NAME_KEYS: &[&str] = &["title", "label", "placeholder", "help", "id"];

pub const PIXELS: &str = "pixels";
pub const NORM1000: &str = "norm1000";

/// A reasoning model's thinking, when the reply text carries it between
/// `THINK_OPEN` and `THINK_CLOSE` instead of a separate reasoning field. None
/// of it is the reply: it is skipped whole, never run. A reply whose chat
/// template put `THINK_OPEN` in the prompt carries only `THINK_CLOSE` and is
/// read as before (its lines have run by the time the tag arrives).
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const THINK_UNCLOSED: &str = "the reply ended inside this thinking block, so nothing after it ran. Keep the thinking short, close it with </think>, then write the command lines";

// Draw grammar constants
pub const DRAW_SHAPES: &[&str] = &[
    "box",
    "highlight",
    "circle",
    "ellipse",
    "line",
    "arrow",
    "stroke",
    "step",
    "label",
    "card",
    "text",
    "pen",
    "marker",
    "erase",
    "answer",
];

pub const DRAW_ALIASES: &[(&str, &str)] = &[
    ("rect", "box"),
    ("rectangle", "box"),
    ("oval", "ellipse"),
    ("polyline", "stroke"),
    ("highlighter", "marker"),
    ("badge", "step"),
    ("eraser", "erase"),
    ("callout", "card"),
];

pub const ELEMENT_SHAPES: &[&str] = &[
    "box",
    "highlight",
    "circle",
    "ellipse",
    "arrow",
    "step",
    "label",
    "card",
    "answer",
];

pub const DRAW_MAX_LABEL: usize = 120;
pub const DRAW_MAX_TEXT: usize = 120;
pub const DRAW_MAX_CARD: usize = 600;
pub const DRAW_MAX_ANSWER: usize = 4000;
pub const DRAW_MAX_STROKE_POINTS: usize = 48;
pub const DRAW_MAX_INK_MOVES: usize = 64;
pub const DRAW_MAX_STEP: i64 = 99;
pub const DRAW_MAX_WIDTH: i64 = 24;
pub const DRAW_MIN_SPEED: i64 = 50;
pub const DRAW_MAX_SPEED: i64 = 4000;
pub const DRAW_MIN_ALPHA: i64 = 0x40;

pub const DRAW_COLORS: &[&str] = &[
    "red", "orange", "yellow", "green", "mint", "teal", "cyan", "blue", "indigo", "purple", "pink",
    "brown", "gray", "white", "black",
];
pub const DRAW_REFUSED_ICONS: &[&str] = &["apple.logo", "applelogo"];

const DRAW_LABELED: &[&str] = &["box", "highlight", "circle", "ellipse", "arrow", "step"];
const DRAW_NEEDS_TEXT: &[&str] = &["label", "card", "text", "answer"];
const DRAW_WIDTHS: &[&str] = &[
    "line",
    "arrow",
    "stroke",
    "pen",
    "marker",
    "box",
    "highlight",
    "circle",
    "ellipse",
];
const DRAW_ICONS: &[&str] = &["label", "card", "step", "answer"];
const DRAW_PACED: &[&str] = &["stroke", "pen", "marker"];

// Link validation error messages
pub const LINK_SCHEME_REFUSED: &str =
    "open_scheme_refused: use an HTTP or HTTPS link or a mailto draft";
pub const LINK_INVALID_URL: &str = "open_invalid_url: check the address and encode spaces as %20";
pub const LINK_PATH_REFUSED: &str =
    "open_path_refused: open a folder on this computer, not a program, a network share or a device";

const LINK_PROGRAMS: &str =
    "exe bat cmd ps1 lnk msi msp com scr pif vbs vbe js jse wsf wsh hta cpl msc reg url appref-ms";

// Key tables
const KEY_NAMES: &[&str] = &[
    "a",
    "s",
    "d",
    "f",
    "h",
    "g",
    "z",
    "x",
    "c",
    "v",
    "b",
    "q",
    "w",
    "e",
    "r",
    "y",
    "t",
    "o",
    "u",
    "i",
    "p",
    "l",
    "j",
    "k",
    "n",
    "m",
    "1",
    "2",
    "3",
    "4",
    "6",
    "5",
    "9",
    "7",
    "8",
    "0",
    "=",
    "+",
    "-",
    "]",
    "[",
    "'",
    ";",
    "\\",
    ",",
    "/",
    ".",
    "`",
    "return",
    "tab",
    "space",
    "delete",
    "escape",
    "forwarddelete",
    "home",
    "end",
    "pageup",
    "pagedown",
    "left",
    "right",
    "down",
    "up",
    "help",
    "capslock",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "volumeup",
    "volumedown",
    "mute",
    "cmd",
    "shift",
    "option",
    "control",
    "fn",
    "rightcmd",
    "rightshift",
    "rightoption",
    "rightcontrol",
];

const KEY_ALIASES: &[(&str, &str)] = &[
    ("command", "cmd"),
    ("meta", "cmd"),
    ("super", "cmd"),
    ("win", "cmd"),
    ("⌘", "cmd"),
    ("rightwin", "rightcmd"),
    ("rightalt", "rightoption"),
    ("rightctrl", "rightcontrol"),
    ("alt", "option"),
    ("opt", "option"),
    ("⌥", "option"),
    ("ctrl", "control"),
    ("ctl", "control"),
    ("⌃", "control"),
    ("⇧", "shift"),
    ("enter", "return"),
    ("ret", "return"),
    ("↩", "return"),
    ("esc", "escape"),
    ("backspace", "delete"),
    ("bksp", "delete"),
    ("del", "forwarddelete"),
    ("pgup", "pageup"),
    ("pgdn", "pagedown"),
    ("page_up", "pageup"),
    ("page_down", "pagedown"),
    ("arrowleft", "left"),
    ("arrowright", "right"),
    ("arrowup", "up"),
    ("arrowdown", "down"),
    ("spacebar", "space"),
    ("minus", "-"),
    ("equal", "="),
    ("equals", "="),
    ("comma", ","),
    ("period", "."),
    ("slash", "/"),
    ("backslash", "\\"),
    ("semicolon", ";"),
    ("quote", "'"),
    ("backtick", "`"),
    ("grave", "`"),
    ("plus", "+"),
];

const KEY_MODIFIERS: &[&str] = &[
    "shift",
    "control",
    "option",
    "cmd",
    "fn",
    "rightshift",
    "rightcontrol",
    "rightoption",
    "rightcmd",
];

// ------------------------------------------------------------------ dynamic value types

/// Ordered key-value map for parsed command arguments and element metadata.
pub type ArgMap = BTreeMap<String, ArgValue>;

/// JSON-compatible dynamic value used for `Command.args` and `Elements` without
/// requiring `serde_json` in `skystrike-core`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ArgValue {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<ArgValue>),
    Object(ArgMap),
}

impl ArgValue {
    pub fn is_null(&self) -> bool {
        matches!(self, ArgValue::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            ArgValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ArgValue::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ArgValue::Float(f) => Some(*f),
            ArgValue::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            ArgValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[ArgValue]> {
        match self {
            ArgValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&ArgMap> {
        match self {
            ArgValue::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&ArgValue> {
        self.as_object().and_then(|m| m.get(key))
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            ArgValue::Null | ArgValue::Bool(false) => false,
            ArgValue::Bool(true) => true,
            ArgValue::Int(i) => *i != 0,
            ArgValue::Float(f) => *f != 0.0,
            ArgValue::String(s) => !s.is_empty(),
            ArgValue::Array(a) => !a.is_empty(),
            ArgValue::Object(o) => !o.is_empty(),
        }
    }

    fn display_scalar(&self) -> String {
        match self {
            ArgValue::Null => "null".to_string(),
            ArgValue::Bool(b) => b.to_string(),
            ArgValue::Int(i) => i.to_string(),
            ArgValue::Float(f) => f.to_string(),
            ArgValue::String(s) => s.clone(),
            ArgValue::Array(a) => format!(
                "[{}]",
                a.iter()
                    .map(ArgValue::display_scalar)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            ArgValue::Object(_) => "{...}".to_string(),
        }
    }
}

impl From<bool> for ArgValue {
    fn from(v: bool) -> Self {
        ArgValue::Bool(v)
    }
}

impl From<i64> for ArgValue {
    fn from(v: i64) -> Self {
        ArgValue::Int(v)
    }
}

impl From<i32> for ArgValue {
    fn from(v: i32) -> Self {
        ArgValue::Int(i64::from(v))
    }
}

impl From<f64> for ArgValue {
    fn from(v: f64) -> Self {
        ArgValue::Float(v)
    }
}

impl From<&str> for ArgValue {
    fn from(v: &str) -> Self {
        ArgValue::String(v.to_string())
    }
}

impl From<String> for ArgValue {
    fn from(v: String) -> Self {
        ArgValue::String(v)
    }
}

impl From<ArgMap> for ArgValue {
    fn from(v: ArgMap) -> Self {
        ArgValue::Object(v)
    }
}

impl From<[i64; 2]> for ArgValue {
    fn from(v: [i64; 2]) -> Self {
        ArgValue::Array(vec![ArgValue::Int(v[0]), ArgValue::Int(v[1])])
    }
}

impl<T: Into<ArgValue>> From<Vec<T>> for ArgValue {
    fn from(v: Vec<T>) -> Self {
        ArgValue::Array(v.into_iter().map(Into::into).collect())
    }
}

impl<T: Into<ArgValue>> From<Option<T>> for ArgValue {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(inner) => inner.into(),
            None => ArgValue::Null,
        }
    }
}

macro_rules! args {
    ($($k:expr => $v:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut m = ArgMap::new();
        $(m.insert($k.to_string(), ArgValue::from($v));)*
        m
    }};
}

// ------------------------------------------------------------------ public types

/// The element table the model was shown this turn: `table` is its id
/// (`ArgValue::Null` for a plain map), `items` the elements by number.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Elements {
    pub table: ArgValue,
    pub items: BTreeMap<i64, ArgValue>,
}

impl Elements {
    pub fn new(table: impl Into<ArgValue>, items: BTreeMap<i64, ArgValue>) -> Self {
        Self {
            table: table.into(),
            items,
        }
    }

    pub fn get(&self, n: i64) -> Option<&ArgValue> {
        self.items.get(&n)
    }

    pub fn insert(&mut self, n: i64, element: ArgValue) {
        self.items.insert(n, element);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Command {
    pub verb: String,
    pub args: ArgMap,
    pub raw: String,
    pub index: i64,
    /// The line as the model wrote it, when `raw` was rewritten.
    pub source: Option<String>,
}

impl Command {
    pub fn new(verb: &str, args: ArgMap, raw: &str, index: i64) -> Command {
        Command {
            verb: verb.into(),
            args,
            raw: raw.into(),
            index,
            source: None,
        }
    }

    pub fn as_written(&self) -> &str {
        self.source.as_deref().unwrap_or(&self.raw)
    }

    pub fn int(&self, k: &str) -> i64 {
        self.args.get(k).and_then(ArgValue::as_i64).unwrap_or(0)
    }

    pub fn str_arg(&self, k: &str) -> Option<&str> {
        self.args.get(k).and_then(ArgValue::as_str)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rejected {
    pub raw: String,
    pub reason: String,
    pub index: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Parsed {
    Command(Command),
    Rejected(Rejected),
}

impl Parsed {
    pub fn is_command(&self) -> bool {
        matches!(self, Parsed::Command(_))
    }

    pub fn is_rejected(&self) -> bool {
        matches!(self, Parsed::Rejected(_))
    }

    /// The dictionary shape Freefall's parity fixture uses for Python's result.
    pub fn to_map(&self) -> ArgMap {
        match self {
            Parsed::Command(c) => args! {
                "verb" => c.verb.clone(),
                "args" => ArgValue::Object(c.args.clone()),
                "raw" => c.raw.clone(),
                "index" => c.index,
                "source" => c.source.clone(),
            },
            Parsed::Rejected(r) => args! {
                "rejected" => true,
                "raw" => r.raw.clone(),
                "reason" => r.reason.clone(),
                "index" => r.index,
            },
        }
    }
}

/// The screenshot bounds a point must fall in (`None`: any non-negative point).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bounds {
    pub width: Option<i64>,
    pub height: Option<i64>,
}

impl Bounds {
    pub fn contains(&self, x: i64, y: i64) -> bool {
        match (self.width, self.height) {
            (Some(w), Some(h)) => 0 <= x && x < w && 0 <= y && y < h,
            _ => x >= 0 && y >= 0,
        }
    }
}

fn rejected(raw: &str, reason: impl Into<String>, index: i64) -> Option<Parsed> {
    Some(Parsed::Rejected(Rejected {
        raw: raw.into(),
        reason: reason.into(),
        index,
    }))
}

// ------------------------------------------------------------------ verb predicates

/// A drawing verb the model writes (`clear` included).
pub fn is_draw_verb(v: &str) -> bool {
    DRAW_SHAPES.contains(&v) || v == "clear"
}

/// A drawing verb or its element form (`el_box` ...).
pub fn is_any_draw_verb(v: &str) -> bool {
    is_draw_verb(v)
        || v.strip_prefix("el_")
            .is_some_and(|s| ELEMENT_SHAPES.contains(&s))
}

/// Every verb the parser knows, drawing verbs included.
pub fn is_verb(v: &str) -> bool {
    VERBS.contains(&v) || is_draw_verb(v)
}

pub fn is_coord_verb(v: &str) -> bool {
    POINTER.contains(&v) || ["point_at", "circle", "arrow", "highlight", "copy"].contains(&v)
}

fn draw_alias(v: &str) -> &str {
    DRAW_ALIASES
        .iter()
        .find(|(a, _)| *a == v)
        .map_or(v, |(_, b)| *b)
}

/// `VERB_ALIASES`: the command aliases, then the drawing aliases (`rect` ...).
fn alias(v: &str) -> &str {
    VERB_ALIASES
        .iter()
        .find(|(a, _)| *a == v)
        .map_or_else(|| draw_alias(v), |(_, b)| *b)
}

fn draw_base_verb(verb: &str) -> &str {
    match verb.strip_prefix("el_") {
        Some(s) if ELEMENT_SHAPES.contains(&s) => s,
        _ => verb,
    }
}

// ------------------------------------------------------------------ text helpers (Python parity)

fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

fn is_printable_char(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    if c.is_control() || is_space(c) {
        return false;
    }
    let cp = c as u32;
    // Unicode format (Cf), private use (Co), and noncharacters
    !(matches!(
        cp,
        0x00ad
            | 0x0600..=0x0605
            | 0x061c
            | 0x06dd
            | 0x070f
            | 0x0890..=0x0891
            | 0x08e2
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x206f
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0xe000..=0xf8ff
            | 0xfdd0..=0xfdef
            | 0xf0000..=0xffffd
            | 0x100000..=0x10fffd
    ) || (cp & 0xfffe) == 0xfffe)
}

fn is_printable(s: &str) -> bool {
    s.chars().all(is_printable_char)
}

fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

fn squash(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for part in s.split(is_space).filter(|p| !p.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn char_prefix(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

fn char_suffix(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[i..],
        None => "",
    }
}

fn lower(s: &str) -> String {
    s.to_lowercase()
}

/// Python `round(x)`: halves round to the nearest even integer.
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Python `repr(s)` for a string.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            _ if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            _ if c.is_ascii() || is_printable_char(c) => out.push(c),
            _ if (c as u32) <= 0xff => out.push_str(&format!("\\x{:02x}", c as u32)),
            _ if (c as u32) <= 0xffff => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

/// Non-ASCII code points whose NFKC form introduces a URL delimiter
/// (`/`, `?`, `#`, `@`, or `:`), matching Python's `urllib.parse._checknetloc`.
fn nfkc_has_url_delimiter(c: char) -> bool {
    matches!(
        c,
        '\u{2047}'
            | '\u{2048}'
            | '\u{2049}'
            | '\u{2100}'
            | '\u{2101}'
            | '\u{2105}'
            | '\u{2106}'
            | '\u{2a74}'
            | '\u{fe13}'
            | '\u{fe16}'
            | '\u{fe55}'
            | '\u{fe56}'
            | '\u{fe5f}'
            | '\u{fe6b}'
            | '\u{ff03}'
            | '\u{ff0f}'
            | '\u{ff1a}'
            | '\u{ff1f}'
            | '\u{ff20}'
    )
}

// ------------------------------------------------------------------ compiled regexes

struct Patterns {
    prefix: Regex,
    call: Regex,
    verb: Regex,
    num_full: Regex,
    num_start: Regex,
    element: Regex,
    point: Regex,
    asks_secret: Regex,
    md_link: Regex,
    autolink: Regex,
    mailto_path: Regex,
}

fn patterns() -> &'static Patterns {
    static PATS: OnceLock<Patterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_lines_commands regex");
        Patterns {
            prefix: rx(r"\A(?:\s*(?:[-*•>]+\s*|[0-9]+[.)]\s+|`+))+"),
            call: rx(r"\A([A-Za-z_]+)\(([^\n]*)\)\s*;?\z"),
            verb: rx(r"\A([A-Za-z_]+)\b([^\n]*)\z"),
            num_full: rx(r"\A-?[0-9]+(?:\.[0-9]+)?\z"),
            num_start: rx(r"\A-?[0-9]+(?:\.[0-9]+)?"),
            element: rx(r"(?s)\A#([0-9]{1,6})\b(.*)\z"),
            point: rx(r"(?s)\A(-?[0-9]+(?:\.[0-9]+)?)[\s,]+(-?[0-9]+(?:\.[0-9]+)?)(.*)\z"),
            asks_secret: rx(concat!(
                r"(?i)\b(?:enter|type|give|send|share|tell|provide|paste|input|write|re-?enter|confirm|submit|say|read out|",
                r"what(?:'s| is))\b[^.\n]{0,30}?\b(?:password|passcode|passphrase|pin|",
                r"(?:verification|security|one[- ]time|2fa|login|sms|authentication) code)s?\b"
            )),
            md_link: rx(r"\[([^\]\n]*)\]\(([^)\n]*)\)"),
            autolink: rx(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>"),
            mailto_path: rx(r"\A[^@/:,;?&%]+@[\w.-]+\z"),
        }
    })
}

fn regex_replace_group(re: &Regex, text: &str, group_idx: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for caps in re.captures_iter(text) {
        let Some(full) = caps.get_match() else {
            continue;
        };
        out.push_str(&text[last..full.start()]);
        if let Some(sp) = caps.get_group(group_idx) {
            out.push_str(&text[sp.range()]);
        }
        last = full.end();
    }
    out.push_str(&text[last..]);
    out
}

fn is_fence_tag(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_task_id(s: &str) -> bool {
    (1..=18).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_draw_id(s: &str) -> bool {
    (1..=24).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_draw_hex(s: &str) -> bool {
    let Some(hex) = s.strip_prefix('#') else {
        return false;
    };
    (hex.len() == 6 || hex.len() == 8) && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_draw_icon(s: &str) -> bool {
    (1..=48).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.')
}

fn parse_draw_elem(s: &str) -> Option<i64> {
    let digits = s.strip_prefix('#')?;
    if !(1..=6).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<i64>().ok()
}

// ------------------------------------------------------------------ quoting & cleaning

/// Double-quoted, with the escapes `unquote` (and the Swift parser) read.
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn quoted(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && (b[0] == b'"' || b[0] == b'\'') && b[b.len() - 1] == b[0]
}

/// `_unquote`: strip, then drop matching quotes and read the escapes.
pub fn unquote(text: &str) -> String {
    let s = strip(text);
    if !quoted(s) {
        return s.to_string();
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    '\\' => out.push('\\'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push('\\');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// True when `text` opens a quote that never closes (a cut-off line).
fn unterminated_quote(text: &str) -> bool {
    let s = strip(text).as_bytes();
    if s.is_empty() || !(s[0] == b'"' || s[0] == b'\'') {
        return false;
    }
    let mut i = 1;
    while i < s.len() {
        if s[i] == b'\\' {
            i += 2;
            continue;
        }
        if s[i] == s[0] {
            return false;
        }
        i += 1;
    }
    true
}

fn clean(line: &str) -> String {
    let s: std::borrow::Cow<'_, str> = if line.is_ascii()
        || !line
            .chars()
            .any(|c| matches!(c, '“' | '”' | '„' | '‘' | '’'))
    {
        std::borrow::Cow::Borrowed(line)
    } else {
        std::borrow::Cow::Owned(
            line.chars()
                .map(|c| match c {
                    '“' | '”' | '„' => '"',
                    '‘' | '’' => '\'',
                    c => c,
                })
                .collect(),
        )
    };
    let p = patterns();
    let stripped = strip(&s);
    let after_prefix = match p.prefix.find(stripped) {
        Some(m) => &stripped[m.end()..],
        None => stripped,
    };
    let trimmed = strip(after_prefix.trim_end_matches('`'));
    // click(10, 20) / click 10,20 -> click 10 20
    let mut caps = p.call.create_captures();
    p.call.captures(trimmed, &mut caps);
    if caps.is_match() {
        let g1 = caps.get_group(1).map_or("", |sp| &trimmed[sp.range()]);
        let g2 = caps.get_group(2).map_or("", |sp| &trimmed[sp.range()]);
        format!("{g1} {g2}")
    } else {
        trimmed.to_string()
    }
}

// ------------------------------------------------------------------ numbers & labels

/// A number token: `float()` then `round()`, within a 32-bit int, or `None`.
fn number(t: &str) -> Option<i64> {
    if !patterns().num_full.is_match(t) {
        return None;
    }
    let v = t.parse::<f64>().ok()?;
    if !(-(2f64.powi(31))..=2f64.powi(31) - 1.0).contains(&v) {
        return None;
    }
    Some(py_round(v))
}

fn nums(tokens: &[&str], n: usize) -> Option<Vec<i64>> {
    if tokens.len() < n {
        return None;
    }
    tokens[..n].iter().map(|t| number(t)).collect()
}

fn starts_with_num(s: &str) -> bool {
    patterns().num_start.is_match(s)
}

/// An optional quoted label after a point: `""` when absent, `None` when the
/// tail is not one short quoted string.
fn label(tail: &str) -> Option<String> {
    let mut tail = strip(tail);
    if let Some(t) = tail.strip_prefix(':') {
        tail = strip(t);
    }
    if tail.is_empty() {
        return Some(String::new());
    }
    if !quoted(tail) {
        return None;
    }
    let text = squash(&unquote(tail));
    if char_len(&text) > MAX_LABEL_CHARS || !is_printable(&text) {
        return None;
    }
    Some(text)
}

/// The element's visible name: title, label, placeholder, help, then id.
pub fn element_name(el: &ArgValue) -> String {
    for k in NAME_KEYS {
        if let Some(ArgValue::String(v)) = el.get(k) {
            let v = strip(v);
            if !v.is_empty() {
                return v.to_string();
            }
        }
    }
    String::new()
}

fn first_upper(word: &str) -> bool {
    word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

// ------------------------------------------------------------------ keys

pub fn is_key(k: &str) -> bool {
    KEY_NAMES.contains(&k)
}

pub fn is_modifier(k: &str) -> bool {
    KEY_MODIFIERS.contains(&k)
}

/// The canonical key name, or `None`. `windows_keys`: the brain reads key
/// names as on Windows, where the literal Delete key is forward delete.
pub fn normalize_key(name: &str, windows_keys: bool) -> Option<String> {
    let k = lower(strip(name));
    if k.is_empty() {
        return None;
    }
    if char_len(&k) == 1 && is_key(&k) {
        return Some(k);
    }
    if windows_keys && k == "delete" {
        return Some("forwarddelete".into());
    }
    let resolved = KEY_ALIASES
        .iter()
        .find(|(a, _)| *a == k)
        .map_or(k, |(_, v)| (*v).to_string());
    is_key(&resolved).then_some(resolved)
}

/// `"cmd+shift+t"` -> `["cmd", "shift", "t"]`; `None` if any key is unknown.
pub fn parse_combo(combo: &str, windows_keys: bool) -> Option<Vec<String>> {
    let text = strip(combo);
    if text == "+" {
        return None;
    }
    let joined = text.replace(' ', "");
    let mut parts: Vec<&str> = joined.split('+').collect();
    if parts.last() == Some(&"") && text.ends_with("++") {
        parts.truncate(parts.len().saturating_sub(2));
        parts.push("+");
    }
    let mut keys = Vec::with_capacity(parts.len());
    for p in parts {
        if p.is_empty() {
            return None;
        }
        keys.push(normalize_key(p, windows_keys)?);
    }
    (!keys.is_empty()).then_some(keys)
}

// ------------------------------------------------------------------ link validation (`open`)

fn is_program_path(name: &str) -> bool {
    let low = name.trim_end_matches(['.', ' ']).to_ascii_lowercase();
    LINK_PROGRAMS.split(' ').any(|ext| {
        low.strip_suffix(ext)
            .is_some_and(|stem| stem.ends_with('.'))
    })
}

/// Why `open` refuses `name`, or `None`. A plain app or folder name (no
/// `scheme:`) is left for the client to resolve.
pub fn link_error(name: &str) -> Option<&'static str> {
    let name = strip(name);
    let b = name.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'\\' | b'/') && matches!(b[1], b'\\' | b'/') {
        return Some(LINK_PATH_REFUSED);
    }
    if name == "~" || name.starts_with("~/") || name.starts_with("~\\") {
        return is_program_path(name).then_some(LINK_PATH_REFUSED);
    }
    let colon = scheme_end(name)?;
    let scheme = &name[..colon];
    let is_mailto = scheme.eq_ignore_ascii_case("mailto");
    if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") || is_mailto) {
        return Some(LINK_SCHEME_REFUSED);
    }
    if has_bad_url_char(name) || !is_printable(&percent_unquote(name)) {
        return Some(LINK_INVALID_URL);
    }
    if url_ok(name, colon, is_mailto) {
        None
    } else {
        Some(LINK_INVALID_URL)
    }
}

fn scheme_end(name: &str) -> Option<usize> {
    let b = name.as_bytes();
    if !b.first()?.is_ascii_alphabetic() {
        return None;
    }
    let i = 1 + b[1..]
        .iter()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'.' | b'-'))
        .count();
    (b.get(i) == Some(&b':')).then_some(i)
}

fn has_bad_url_char(name: &str) -> bool {
    let bytes = name.as_bytes();
    name.char_indices().any(|(i, c)| {
        is_space(c)
            || matches!(c, '\\' | '"' | '<' | '>')
            || c == '%'
                && !(bytes.get(i + 1).is_some_and(u8::is_ascii_hexdigit)
                    && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit))
    })
}

fn percent_unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let mut out = String::new();
    let mut rest = s;
    while !rest.is_empty() {
        let ascii = rest.bytes().take_while(u8::is_ascii).count();
        if ascii == 0 {
            let other = rest.find(|c: char| c.is_ascii()).unwrap_or(rest.len());
            out.push_str(&rest[..other]);
            rest = &rest[other..];
            continue;
        }
        out.push_str(&String::from_utf8_lossy(&percent_unquote_bytes(
            &rest[..ascii],
        )));
        rest = &rest[ascii..];
    }
    out
}

fn percent_unquote_bytes(run: &str) -> Vec<u8> {
    let mut bits = run.split('%');
    let mut out = bits.next().unwrap_or("").as_bytes().to_vec();
    for item in bits {
        let b = item.as_bytes();
        match (b.first().and_then(hex_digit), b.get(1).and_then(hex_digit)) {
            (Some(hi), Some(lo)) => {
                out.push(hi << 4 | lo);
                out.extend_from_slice(&b[2..]);
            }
            _ => {
                out.push(b'%');
                out.extend_from_slice(b);
            }
        }
    }
    out
}

fn hex_digit(b: &u8) -> Option<u8> {
    (*b as char).to_digit(16).map(|d| d as u8)
}

fn url_ok(name: &str, colon: usize, is_mailto: bool) -> bool {
    let rest = &name[colon + 1..];
    let (netloc, mut url) = match rest.strip_prefix("//") {
        Some(after) => {
            let end = after.find(['/', '?', '#']).unwrap_or(after.len());
            let netloc = &after[..end];
            let (open, close) = (netloc.contains('['), netloc.contains(']'));
            if open != close || (open && !bracketed_netloc_ok(netloc)) {
                return false;
            }
            (netloc, &after[end..])
        }
        None => ("", rest),
    };
    if let Some(i) = url.find('#') {
        url = &url[..i];
    }
    let mut query = "";
    if let Some(i) = url.find('?') {
        query = &url[i + 1..];
        url = &url[..i];
    }
    if !netloc.is_ascii()
        && netloc
            .chars()
            .filter(|c| !matches!(c, '@' | ':' | '#' | '?'))
            .any(nfkc_has_url_delimiter)
    {
        return false;
    }
    if is_mailto {
        if name[7..].starts_with("//")
            || name.contains('#')
            || !patterns().mailto_path.is_match(url)
        {
            return false;
        }
        let bad_field = |f: &str| {
            let key = f.split('=').next().unwrap_or("");
            !(key.eq_ignore_ascii_case("subject") || key.eq_ignore_ascii_case("body"))
                || !f.contains('=')
        };
        return query.is_empty() || !query.split('&').any(bad_field);
    }
    host_ok(netloc)
}

fn host_ok(netloc: &str) -> bool {
    if netloc.contains('@') || netloc.contains('%') || netloc.ends_with(':') {
        return false;
    }
    let (hostname, port) = match netloc.split_once('[') {
        Some((_, bracketed)) => {
            let (h, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            (h, after.split_once(':').map_or("", |p| p.1))
        }
        None => netloc.split_once(':').unwrap_or((netloc, "")),
    };
    if hostname.is_empty() {
        return false;
    }
    if port.is_empty() {
        return true;
    }
    if port.len() > 4_300 || !port.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let digits = port.trim_start_matches('0');
    let value = if digits.len() > 5 {
        u32::MAX
    } else {
        digits.parse().unwrap_or(0)
    };
    (1..=65535).contains(&value)
}

fn bracketed_netloc_ok(netloc: &str) -> bool {
    let host_port = netloc.rsplit_once('@').map_or(netloc, |p| p.1);
    let hostname = match host_port.split_once('[') {
        Some((before, bracketed)) => {
            if !before.is_empty() {
                return false;
            }
            let (h, port) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            if !port.is_empty() && !port.starts_with(':') {
                return false;
            }
            h
        }
        None => host_port.split_once(':').map_or(host_port, |p| p.0),
    };
    if let Some(rest) = hostname.strip_prefix(['v', 'V']) {
        let n = rest.bytes().take_while(u8::is_ascii_hexdigit).count();
        return n > 0
            && rest[n..]
                .strip_prefix('.')
                .is_some_and(|t| !t.is_empty() && !t.contains('\n'));
    }
    ipv4(hostname).is_none() && ipv6(hostname)
}

fn ipv4(s: &str) -> Option<u32> {
    let mut count = 0usize;
    let acc = s.split('.').try_fold(0u32, |acc, o| {
        count += 1;
        if count > 4 {
            return None;
        }
        let ok = !o.is_empty()
            && o.len() <= 3
            && o.bytes().all(|b| b.is_ascii_digit())
            && (o == "0" || !o.starts_with('0'));
        let v: u32 = if ok { o.parse().ok()? } else { return None };
        (v <= 255).then_some(acc << 8 | v)
    })?;
    (count == 4).then_some(acc)
}

fn ipv6(s: &str) -> bool {
    if s.is_empty() || s.contains('%') {
        return false;
    }
    let mut parts: Vec<std::borrow::Cow<'_, str>> =
        s.split(':').map(std::borrow::Cow::Borrowed).collect();
    if parts.len() < 3 {
        return false;
    }
    if let Some(last) = parts.pop_if(|p| p.contains('.')) {
        let Some(v4) = ipv4(&last) else {
            return false;
        };
        parts.push(std::borrow::Cow::Owned(format!(
            "{:x}",
            (v4 >> 16) & 0xFFFF
        )));
        parts.push(std::borrow::Cow::Owned(format!("{:x}", v4 & 0xFFFF)));
    }
    if parts.len() > 9 {
        return false;
    }
    let mut skip = None;
    for (i, p) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
        if p.is_empty() {
            if skip.is_some() {
                return false;
            }
            skip = Some(i);
        }
    }
    let (hi, lo) = match skip {
        Some(i) => {
            let (mut hi, mut lo) = (i, parts.len() - i - 1);
            if parts[0].is_empty() {
                hi -= 1;
                if hi > 0 {
                    return false;
                }
            }
            if parts[parts.len() - 1].is_empty() {
                lo -= 1;
                if lo > 0 {
                    return false;
                }
            }
            if 8 < hi + lo + 1 {
                return false;
            }
            (hi, lo)
        }
        None => {
            if parts.len() != 8 || parts[0].is_empty() || parts[7].is_empty() {
                return false;
            }
            (8, 0)
        }
    };
    let hextet = |p: &std::borrow::Cow<'_, str>| {
        !p.is_empty() && p.len() <= 4 && p.bytes().all(|b| b.is_ascii_hexdigit())
    };
    parts[..hi].iter().all(hextet) && parts[parts.len() - lo..].iter().all(hextet)
}

// ------------------------------------------------------------------ draw grammar

/// Text that asks the user for a password or code: never drawn.
pub fn asks_for_secret(text: &str) -> bool {
    patterns().asks_secret.is_match(text)
}

/// Markdown links and autolinks become their plain text.
pub fn strip_links(text: &str) -> String {
    let p = patterns();
    let s = regex_replace_group(&p.md_link, text, 1);
    regex_replace_group(&p.autolink, &s, 1)
}

fn draw_num_count(verb: &str) -> Option<usize> {
    Some(match verb {
        "box" | "highlight" | "ellipse" | "line" | "arrow" => 4,
        "circle" => 3,
        "label" | "card" | "text" => 2,
        _ => return None,
    })
}

fn draw_needs(verb: &str) -> &'static str {
    match verb {
        "box" => "box needs X Y W H or #N",
        "highlight" => "highlight needs X Y W H",
        "ellipse" => "ellipse needs X Y W H or #N",
        "circle" => "circle needs X Y R",
        "line" => "line needs X1 Y1 X2 Y2",
        "arrow" => "arrow needs X1 Y1 X2 Y2",
        "label" => "label needs X Y \"text\" or #N \"text\"",
        "card" => "card needs X Y \"text\" or #N \"text\"",
        "text" => "text needs X Y \"text\"",
        "stroke" => "stroke needs 2-48 points: X1 Y1 X2 Y2 ...",
        "pen" => "pen needs X Y then moves DX DY",
        "marker" => "marker needs X Y then moves DX DY",
        "step" => "step needs K X Y or K #N",
        "erase" => "erase needs @id or X Y W H",
        "answer" => "answer needs \"text\" (answer \"...\", answer #N \"...\", answer X Y \"...\")",
        _ => "",
    }
}

/// Split on spaces and commas outside quotes. A quote that never closes is an error.
fn draw_tokens(rest: &str) -> Result<Vec<String>, &'static str> {
    let mut out = vec![];
    let mut i = 0;
    let len = rest.len();
    loop {
        while i < len {
            let c = rest[i..].chars().next().unwrap();
            if is_space(c) || c == ',' {
                i += c.len_utf8();
            } else {
                break;
            }
        }
        if i >= len {
            return Ok(out);
        }
        let start = i;
        let q = rest[i..].chars().next().unwrap();
        if q == '"' || q == '\'' {
            i += 1;
            loop {
                match rest[i..].chars().next() {
                    None => return Err("unterminated quoted string"),
                    Some(c) if c == q => {
                        i += 1;
                        break;
                    }
                    Some('\\') => match rest[i + 1..].chars().next() {
                        Some(n) if n != '\n' => i += 1 + n.len_utf8(),
                        _ => return Err("unterminated quoted string"),
                    },
                    Some(c) => i += c.len_utf8(),
                }
            }
        } else {
            while i < len {
                let c = rest[i..].chars().next().unwrap();
                if is_space(c) || matches!(c, ',' | '"' | '\'') {
                    break;
                }
                i += c.len_utf8();
            }
        }
        out.push(rest[start..i].to_string());
    }
}

fn draw_text(raw: &str, verb: &str) -> Result<String, String> {
    let mut t = unquote(raw);
    if verb == "card" || verb == "answer" {
        let limit = if verb == "card" {
            DRAW_MAX_CARD
        } else {
            DRAW_MAX_ANSWER
        };
        t = strip(&t).to_string();
        if t.is_empty() {
            return Err(format!("{verb} needs text"));
        }
        if char_len(&t) > limit {
            return Err(format!("{verb} text longer than {limit} chars"));
        }
        if t.chars()
            .any(|c| !(is_printable_char(c) || c == '\n' || c == '\t'))
        {
            return Err(format!("{verb} text has control characters"));
        }
        t = strip_links(&t);
    } else {
        t = squash(&t);
        let limit = if verb == "text" {
            DRAW_MAX_TEXT
        } else {
            DRAW_MAX_LABEL
        };
        if DRAW_NEEDS_TEXT.contains(&verb) && t.is_empty() {
            return Err(format!("{verb} needs text"));
        }
        if char_len(&t) > limit || !is_printable(&t) {
            return Err(format!(
                "{verb} text must be 1-{limit} printable chars on one line"
            ));
        }
    }
    if asks_for_secret(&t) {
        return Err(format!(
            "{verb} text asks for a password or code: Freefall never asks for one on screen"
        ));
    }
    Ok(t)
}

fn draw_options(verb: &str, opts: &[String]) -> Result<ArgMap, String> {
    let mut out = ArgMap::new();
    for o in opts {
        let (key, eq, value) = match o.split_once('=') {
            Some((k, v)) => (k, true, v),
            None => (o.as_str(), false, ""),
        };
        let key = lower(key);
        if o.starts_with('@') || (key == "id" && eq) {
            let name = o.strip_prefix('@').unwrap_or(value);
            if !is_draw_id(name) {
                return Err(format!(
                    "bad id {}: 1-24 letters, digits, - or _",
                    py_repr(o)
                ));
            }
            out.insert("id".into(), ArgValue::from(name));
        } else if key == "keep" && !eq {
            out.insert("keep".into(), ArgValue::Bool(true));
        } else if key == "straight" && !eq && verb == "arrow" {
            out.insert("straight".into(), ArgValue::Bool(true));
        } else if ((key == "color" || key == "colour") && eq)
            || (!eq && DRAW_COLORS.contains(&key.as_str()))
        {
            let c = if eq { value.to_string() } else { key };
            let cl = lower(&c);
            if DRAW_COLORS.contains(&cl.as_str()) {
                out.insert("color".into(), ArgValue::String(cl));
            } else if is_draw_hex(&c) {
                if c.len() == 9 && i64::from_str_radix(&c[7..], 16).unwrap_or(0) < DRAW_MIN_ALPHA {
                    return Err(format!(
                        "color {} is nearly invisible: alpha at least {DRAW_MIN_ALPHA:02x}",
                        py_repr(&c)
                    ));
                }
                out.insert("color".into(), ArgValue::String(cl));
            } else {
                return Err(format!(
                    "unknown color {}: use a name ({}...) or #RRGGBB",
                    py_repr(&c),
                    DRAW_COLORS[..6].join(", ")
                ));
            }
        } else if key == "icon" && eq && DRAW_ICONS.contains(&verb) {
            if !is_draw_icon(value) {
                return Err(format!(
                    "bad icon {}: an SF Symbol name like star.fill",
                    py_repr(value)
                ));
            }
            if DRAW_REFUSED_ICONS.contains(&value) {
                return Err(format!(
                    "icon {} is not allowed: a drawing never wears the system's marks",
                    py_repr(value)
                ));
            }
            out.insert("icon".into(), ArgValue::from(value));
        } else if key == "width" && eq && DRAW_WIDTHS.contains(&verb) {
            match number(value) {
                Some(w) if (1..=DRAW_MAX_WIDTH).contains(&w) => {
                    out.insert("width".into(), ArgValue::Int(w));
                }
                _ => return Err(format!("width must be 1-{DRAW_MAX_WIDTH}")),
            }
        } else if key == "speed" && eq && DRAW_PACED.contains(&verb) {
            let s = match lower(value).as_str() {
                "slow" => Some(300),
                "normal" => Some(700),
                "fast" => Some(1600),
                _ => number(value),
            };
            match s {
                Some(s) if (DRAW_MIN_SPEED..=DRAW_MAX_SPEED).contains(&s) => {
                    out.insert("speed".into(), ArgValue::Int(s));
                }
                _ => {
                    return Err(format!(
                        "speed must be slow, normal, fast or {DRAW_MIN_SPEED}-{DRAW_MAX_SPEED}"
                    ));
                }
            }
        } else {
            return Err(format!("unknown {verb} option {}", py_repr(o)));
        }
    }
    Ok(out)
}

fn draw_parse(
    verb: &str,
    verb_word: &str,
    rest: &str,
    raw: &str,
    index: i64,
    bounds: Bounds,
    elements: Option<&Elements>,
) -> Option<Parsed> {
    let prose_ok = first_upper(verb_word);
    let bad = |reason: String| {
        if prose_ok {
            None
        } else {
            rejected(raw, reason, index)
        }
    };
    if verb == "clear" {
        if !rest.is_empty() {
            return None;
        }
        let mut c = Command::new("clear", ArgMap::new(), "clear", index);
        if raw != "clear" {
            c.source = Some(raw.into());
        }
        return Some(Parsed::Command(c));
    }
    let mut toks = match draw_tokens(rest) {
        Ok(t) => t,
        Err(e) => return bad(e.into()),
    };
    if verb == "answer" && toks.first().is_some_and(|t| t.starts_with(':')) {
        toks[0] = toks[0][1..].to_string();
        if toks[0].is_empty() {
            toks.remove(0);
        }
    }
    let first = toks.first().cloned().unwrap_or_default();
    let mut starts = !first.is_empty()
        && (number(&first).is_some()
            || parse_draw_elem(&first).is_some()
            || quoted(&first)
            || (verb == "erase" && first.starts_with('@')));
    if verb == "answer" && !toks.is_empty() && !starts && !prose_ok {
        let body = strip(rest.trim_start_matches(':')).replace('"', "\\\"");
        toks = vec![format!("\"{body}\"")];
        starts = true;
    }
    if !starts {
        return None;
    }
    let mut a = ArgMap::new();
    let mut i = 0;
    let mut element = None;
    let mut nums_vec: Vec<i64> = vec![];
    if verb == "step" {
        let Some(k) = number(&first) else {
            return bad(draw_needs("step").into());
        };
        if !(1..=DRAW_MAX_STEP).contains(&k) {
            return bad(format!("step number must be 1-{DRAW_MAX_STEP}"));
        }
        a.insert("n".into(), ArgValue::Int(k));
        i = 1;
    }
    if let Some(el_id) = toks.get(i).and_then(|t| parse_draw_elem(t)) {
        if !ELEMENT_SHAPES.contains(&verb) {
            return bad(format!("{verb} takes coordinates, not #N"));
        }
        element = Some(el_id);
        i += 1;
    } else {
        while let Some(v) = toks.get(i).and_then(|t| number(t)) {
            nums_vec.push(v);
            i += 1;
        }
    }
    let mut text_arg = None;
    if i < toks.len() && quoted(&toks[i]) {
        match draw_text(&toks[i], verb) {
            Ok(t) => text_arg = Some(t),
            Err(e) => return bad(e),
        }
        if !DRAW_LABELED.contains(&verb) && !DRAW_NEEDS_TEXT.contains(&verb) {
            return bad(format!("{verb} takes no text"));
        }
        i += 1;
    }
    let opts = match draw_options(verb, &toks[i..]) {
        Ok(o) => o,
        Err(e) => return bad(e),
    };
    if DRAW_NEEDS_TEXT.contains(&verb) && text_arg.is_none() {
        return bad(draw_needs(verb).into());
    }
    let (w, h) = (bounds.width, bounds.height);
    let inside = |x: i64, y: i64| bounds.contains(x, y);
    let kind;
    if let Some(el_id) = element {
        let Some(elements) = elements else {
            return bad("no element table this turn; use coordinates".into());
        };
        let el = match elements.get(el_id) {
            Some(el @ ArgValue::Object(_)) => el.clone(),
            _ => return bad(format!("no element #{el_id} in the table")),
        };
        a.insert("el".into(), ArgValue::Int(el_id));
        a.insert("element".into(), el);
        a.insert("table".into(), elements.table.clone());
        kind = format!("el_{verb}");
    } else {
        kind = verb.to_string();
        let n = nums_vec.len();
        if let Some(c) = draw_num_count(verb) {
            if n != c {
                return bad(draw_needs(verb).into());
            }
        } else if verb == "step" {
            if n != 2 {
                return bad(draw_needs("step").into());
            }
        } else if verb == "stroke" {
            if n % 2 != 0 || !(4..=2 * DRAW_MAX_STROKE_POINTS).contains(&n) {
                return bad(draw_needs("stroke").into());
            }
        } else if verb == "pen" || verb == "marker" {
            if n % 2 != 0 || !(4..=2 + 2 * DRAW_MAX_INK_MOVES).contains(&n) {
                return bad(format!(
                    "{verb} needs X Y then 1-{DRAW_MAX_INK_MOVES} moves DX DY"
                ));
            }
        } else if verb == "erase" {
            if n == 0 && opts.contains_key("id") && opts.len() == 1 {
                // valid erase @id
            } else if n != 4 || !opts.is_empty() {
                return bad(draw_needs("erase").into());
            }
        } else if verb == "answer" && n != 0 && n != 2 {
            return bad(draw_needs("answer").into());
        }

        if ["box", "highlight", "ellipse"].contains(&verb) || (verb == "erase" && n == 4) {
            let (x, y, bw, bh) = (nums_vec[0], nums_vec[1], nums_vec[2], nums_vec[3]);
            if !inside(x, y) {
                return bad(format!("{verb} corner {x},{y} outside screenshot"));
            }
            if bw <= 0 || bh <= 0 {
                return bad(format!("{verb} needs positive W H"));
            }
            if let (Some(w), Some(h)) = (w, h)
                && (x + bw > w || y + bh > h)
            {
                return bad(format!("{verb} {x},{y} {bw}x{bh} runs outside screenshot"));
            }
            a.extend(args! {"x" => x, "y" => y, "w" => bw, "h" => bh});
        } else if verb == "circle" {
            let (x, y, rr) = (nums_vec[0], nums_vec[1], nums_vec[2]);
            if !inside(x, y) {
                return bad(format!("circle centre {x},{y} outside screenshot"));
            }
            if rr <= 0 {
                return bad("circle needs a positive R".into());
            }
            if let (Some(w), Some(h)) = (w, h)
                && rr > w.max(h)
            {
                return bad("circle R larger than the screenshot".into());
            }
            a.extend(args! {"x" => x, "y" => y, "r" => rr});
        } else if verb == "line" || verb == "arrow" {
            let (x1, y1, x2, y2) = (nums_vec[0], nums_vec[1], nums_vec[2], nums_vec[3]);
            if !(inside(x1, y1) && inside(x2, y2)) {
                return bad(format!("{verb} point outside screenshot"));
            }
            if (x1, y1) == (x2, y2) {
                return bad(format!("{verb} needs two different points"));
            }
            a.extend(args! {"x1" => x1, "y1" => y1, "x2" => x2, "y2" => y2});
        } else if verb == "stroke" {
            let pts: Vec<[i64; 2]> = nums_vec.chunks(2).map(|p| [p[0], p[1]]).collect();
            if !pts.iter().all(|p| inside(p[0], p[1])) {
                return bad("stroke point outside screenshot".into());
            }
            a.insert("pts".into(), ArgValue::from(pts));
        } else if verb == "pen" || verb == "marker" {
            let (x, y) = (nums_vec[0], nums_vec[1]);
            let moves: Vec<[i64; 2]> = nums_vec[2..].chunks(2).map(|p| [p[0], p[1]]).collect();
            if !inside(x, y) {
                return bad(format!("{verb} start {x},{y} outside screenshot"));
            }
            let (mut cx, mut cy) = (x, y);
            for m in &moves {
                cx += m[0];
                cy += m[1];
                if !inside(cx, cy) {
                    return bad(format!("{verb} runs outside screenshot at {cx},{cy}"));
                }
            }
            a.extend(args! {"x" => x, "y" => y, "moves" => moves});
        } else if n == 2 {
            let (x, y) = (nums_vec[0], nums_vec[1]);
            if !inside(x, y) {
                return bad(format!("{verb} {x},{y} outside screenshot"));
            }
            a.extend(args! {"x" => x, "y" => y});
        }
    }
    if let Some(t) = text_arg {
        let key = if DRAW_NEEDS_TEXT.contains(&verb) {
            "text"
        } else {
            "label"
        };
        a.insert(key.into(), ArgValue::String(t));
    }
    a.extend(opts);
    let mut cmd = Command::new(&kind, a, raw, index);
    cmd.raw = draw_format_line(&cmd);
    if cmd.raw != raw {
        cmd.source = Some(raw.into());
    }
    Some(Parsed::Command(cmd))
}

fn draw_format_line(cmd: &Command) -> String {
    let a = &cmd.args;
    let verb = draw_base_verb(&cmd.verb);
    let get = |k: &str| a.get(k).map(ArgValue::display_scalar).unwrap_or_default();
    let mut parts = vec![verb.to_string()];
    if verb == "step" {
        parts.push(get("n"));
    }
    if a.contains_key("el") {
        parts.push(format!("#{}", get("el")));
    } else if ["box", "highlight", "ellipse", "erase"].contains(&verb) && a.contains_key("w") {
        parts.extend(["x", "y", "w", "h"].map(get));
    } else if verb == "circle" {
        parts.extend(["x", "y", "r"].map(get));
    } else if verb == "line" || verb == "arrow" {
        parts.extend(["x1", "y1", "x2", "y2"].map(get));
    } else if verb == "stroke" {
        for p in a
            .get("pts")
            .and_then(ArgValue::as_array)
            .into_iter()
            .flatten()
        {
            for v in p.as_array().into_iter().flatten() {
                parts.push(v.display_scalar());
            }
        }
    } else if verb == "pen" || verb == "marker" {
        parts.push(get("x"));
        parts.push(get("y"));
        for m in a
            .get("moves")
            .and_then(ArgValue::as_array)
            .into_iter()
            .flatten()
        {
            for v in m.as_array().into_iter().flatten() {
                parts.push(v.display_scalar());
            }
        }
    } else if a.contains_key("x") {
        parts.push(get("x"));
        parts.push(get("y"));
    }
    for key in ["label", "text"] {
        if a.get(key).is_some_and(ArgValue::is_truthy) {
            parts.push(quote(&get(key)));
        }
    }
    if a.contains_key("id") {
        parts.push(format!("@{}", get("id")));
    }
    for key in ["color", "icon", "width", "speed"] {
        if a.contains_key(key) {
            parts.push(format!("{key}={}", get(key)));
        }
    }
    if a.get("straight").is_some_and(ArgValue::is_truthy) {
        parts.push("straight".into());
    }
    if a.get("keep").is_some_and(ArgValue::is_truthy) {
        parts.push("keep".into());
    }
    parts.join(" ")
}

fn map_int(a: &ArgMap, k: &str) -> i64 {
    a.get(k).and_then(ArgValue::as_i64).unwrap_or(0)
}

fn draw_to_frame(cmd: Command, width: i64, height: i64) -> Parsed {
    if !is_draw_verb(&cmd.verb) {
        return Parsed::Command(cmd);
    }
    let mut a = cmd.args.clone();
    for (kx, ky) in [("x", "y"), ("x1", "y1"), ("x2", "y2")] {
        if a.contains_key(kx) {
            let (x, y) = (map_int(&a, kx), map_int(&a, ky));
            a.insert(kx.into(), ArgValue::Int(grid_to_px(x, width)));
            a.insert(ky.into(), ArgValue::Int(grid_to_px(y, height)));
        }
    }
    let reject = |reason: String| {
        Parsed::Rejected(Rejected {
            raw: cmd.as_written().into(),
            reason,
            index: cmd.index,
        })
    };
    if (cmd.verb == "line" || cmd.verb == "arrow")
        && (map_int(&a, "x1"), map_int(&a, "y1")) == (map_int(&a, "x2"), map_int(&a, "y2"))
    {
        return reject(format!("{} needs two different points in pixels", cmd.verb));
    }
    if a.contains_key("w") {
        let w = grid_len_to_px(map_int(&a, "w"), width).min(width - map_int(&a, "x"));
        let h = grid_len_to_px(map_int(&a, "h"), height).min(height - map_int(&a, "y"));
        a.insert("w".into(), ArgValue::Int(w));
        a.insert("h".into(), ArgValue::Int(h));
    }
    if a.contains_key("r") {
        let r = grid_len_to_px(map_int(&a, "r"), py_round((width + height) as f64 / 2.0));
        a.insert("r".into(), ArgValue::Int(r));
    }
    let px = a.get("pts").and_then(ArgValue::as_array).map(|pts| {
        pts.iter()
            .map(|p| {
                let pair = p.as_array().unwrap_or(&[]);
                let x = pair.first().and_then(ArgValue::as_i64).unwrap_or(0);
                let y = pair.get(1).and_then(ArgValue::as_i64).unwrap_or(0);
                [grid_to_px(x, width), grid_to_px(y, height)]
            })
            .collect::<Vec<[i64; 2]>>()
    });
    if let Some(px) = px {
        a.insert("pts".into(), ArgValue::from(px));
    }
    if let Some(moves) = cmd.args.get("moves").and_then(ArgValue::as_array) {
        let (mut gx, mut gy) = (map_int(&cmd.args, "x"), map_int(&cmd.args, "y"));
        let (mut x, mut y) = (map_int(&a, "x"), map_int(&a, "y"));
        let mut out = Vec::with_capacity(moves.len());
        for m in moves {
            let pair = m.as_array().unwrap_or(&[]);
            gx += pair.first().and_then(ArgValue::as_i64).unwrap_or(0);
            gy += pair.get(1).and_then(ArgValue::as_i64).unwrap_or(0);
            let (nx, ny) = (grid_to_px(gx, width), grid_to_px(gy, height));
            out.push([nx - x, ny - y]);
            (x, y) = (nx, ny);
        }
        if !out.iter().any(|m| m[0] != 0 || m[1] != 0) {
            return reject(format!("{} needs a path longer than one pixel", cmd.verb));
        }
        a.insert("moves".into(), ArgValue::from(out));
    }
    let mut out = Command::new(&cmd.verb, a, &cmd.raw, cmd.index);
    out.source = Some(cmd.source.unwrap_or(cmd.raw));
    out.raw = draw_format_line(&out);
    Parsed::Command(out)
}

// ------------------------------------------------------------------ element lines

#[allow(clippy::too_many_arguments)]
fn element_line(
    verb: &str,
    verb_raw: &str,
    verb_word: &str,
    rest: &str,
    raw: &str,
    index: i64,
    elements: Option<&Elements>,
) -> Option<Parsed> {
    let bad = |reason: String| rejected(raw, reason, index);
    let p = patterns();
    let mut caps = p.element.create_captures();
    p.element.captures(rest, &mut caps);
    if !caps.is_match() {
        return if first_upper(verb_word) {
            None
        } else {
            bad(format!("{verb} needs #N (an element id from the table)"))
        };
    }
    let id_str = caps.get_group(1).map(|sp| &rest[sp.range()])?;
    let n = id_str.parse::<i64>().ok()?;
    let tail = strip(caps.get_group(2).map_or("", |sp| &rest[sp.range()]));
    if !(1..=MAX_ELEMENT_ID).contains(&n) {
        return bad(format!("no element #{n} in the table"));
    }
    let mut text_arg = None;
    let mut point_label = None;
    let kind;
    if verb == "point" {
        match label(tail) {
            Some(l) => point_label = Some(l),
            None => {
                return bad("point #N takes an optional quoted label: point #N \"label\"".into());
            }
        }
        kind = "el_point";
    } else if verb == "press" || verb == "click" {
        if verb_raw == "rightclick" || verb_raw == "right_click" || !tail.is_empty() {
            return bad(
                "press #N takes no options; use coordinates for right or multiple clicks".into(),
            );
        }
        kind = "el_press";
    } else if verb == "focus" {
        if !tail.is_empty() {
            return bad("focus #N takes no options".into());
        }
        kind = "el_focus";
    } else {
        let mut tail = tail;
        if let Some(t) = tail.strip_prefix(':') {
            tail = strip(t);
        }
        if !quoted(tail) {
            return bad("type #N needs quoted text: type #N \"text\"".into());
        }
        let t = unquote(tail);
        if t.is_empty() {
            return bad("type needs text".into());
        }
        if char_len(&t) > MAX_TYPE_CHARS {
            return bad(format!("type text longer than {MAX_TYPE_CHARS} chars"));
        }
        text_arg = Some(t);
        kind = "el_type";
    }
    let Some(elements) = elements else {
        return bad("no element table this turn; use coordinates".into());
    };
    let el = match elements.get(n) {
        Some(el @ ArgValue::Object(_)) => el.clone(),
        _ => return bad(format!("no element #{n} in the table")),
    };
    if kind != "el_focus" && kind != "el_point" && el.get("enabled") == Some(&ArgValue::Bool(false))
    {
        return bad(format!("element #{n} is disabled"));
    }
    let mut a = args! {
        "el" => n,
        "element" => el.clone(),
        "table" => elements.table.clone(),
    };
    let line = if kind == "el_point" {
        let l = point_label.unwrap_or_default();
        let shown = if l.is_empty() {
            char_prefix(&element_name(&el), MAX_LABEL_CHARS).to_string()
        } else {
            l.clone()
        };
        a.insert("label".into(), ArgValue::String(shown));
        format!("point #{n}")
            + &if l.is_empty() {
                String::new()
            } else {
                format!(" {}", quote(&l))
            }
    } else if let Some(t) = text_arg {
        let line = format!("type #{n} {}", quote(&t));
        a.insert("text".into(), ArgValue::String(t));
        line
    } else {
        format!(
            "{} #{n}",
            if kind == "el_focus" { "focus" } else { "press" }
        )
    };
    let mut cmd = Command::new(kind, a, &line, index);
    if raw != line {
        cmd.source = Some(raw.into());
    }
    Some(Parsed::Command(cmd))
}

// ------------------------------------------------------------------ parse_line

/// Parse one line: `None` for blank lines and prose. `elements`: the table
/// the model was shown this turn; without it element lines are rejected.
/// `windows_keys`: the brain reads key names as on Windows.
pub fn parse_line(
    line: &str,
    width: Option<i64>,
    height: Option<i64>,
    index: i64,
    elements: Option<&Elements>,
    windows_keys: bool,
) -> Option<Parsed> {
    let p = patterns();
    let s = clean(line);
    if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
        return None;
    }
    let mut verb_caps = p.verb.create_captures();
    p.verb.captures(&s, &mut verb_caps);
    if !verb_caps.is_match() {
        return None;
    }
    let verb_word = verb_caps.get_group(1).map(|sp| &s[sp.range()])?;
    let verb_raw = verb_word.to_ascii_lowercase();
    let sub_low_owned: String;
    let mut verb = alias(&verb_raw);
    let mut rest = strip(verb_caps.get_group(2).map_or("", |sp| &s[sp.range()]));
    if !VERBS.contains(&verb) && !is_draw_verb(verb) {
        return None;
    }
    let raw = s.as_str();
    let bad = |reason: String| rejected(raw, reason, index);
    let bounds = Bounds { width, height };

    if verb == "ink" {
        let mut sub_caps = p.verb.create_captures();
        p.verb.captures(rest, &mut sub_caps);
        let sub_verb = if sub_caps.is_match() {
            let sub_word = sub_caps.get_group(1).map_or("", |sp| &rest[sp.range()]);
            sub_low_owned = lower(sub_word);
            draw_alias(&sub_low_owned)
        } else {
            ""
        };
        if !is_draw_verb(sub_verb) {
            return if first_upper(verb_word) {
                None
            } else {
                bad("ink needs a shape: box, circle, arrow, line, pen, clear...".into())
            };
        }
        rest = strip(sub_caps.get_group(2).map_or("", |sp| &rest[sp.range()]));
        verb = sub_verb;
    }

    if verb == "focus"
        || (["press", "click", "type", "point"].contains(&verb) && rest.starts_with('#'))
    {
        return element_line(verb, &verb_raw, verb_word, rest, raw, index, elements);
    }

    if verb == "point" && starts_with_num(rest) {
        let mut pm = p.point.create_captures();
        p.point.captures(rest, &mut pm);
        let xy = if pm.is_match() {
            let gx = pm.get_group(1).map_or("", |sp| &rest[sp.range()]);
            let gy = pm.get_group(2).map_or("", |sp| &rest[sp.range()]);
            nums(&[gx, gy], 2)
        } else {
            None
        };
        let Some(xy) = xy else {
            return bad("point needs X Y: point X Y \"label\"".into());
        };
        if !bounds.contains(xy[0], xy[1]) {
            return bad(format!("point {},{} outside screenshot", xy[0], xy[1]));
        }
        let tail = pm.get_group(3).map_or("", |sp| &rest[sp.range()]);
        let Some(l) = label(tail) else {
            return bad("point X Y takes an optional quoted label: point X Y \"label\"".into());
        };
        return Some(Parsed::Command(Command::new(
            "point_at",
            args! {"x" => xy[0], "y" => xy[1], "label" => l},
            raw,
            index,
        )));
    }

    if is_draw_verb(verb) {
        return draw_parse(verb, verb_word, rest, raw, index, bounds, elements);
    }

    if STRING_VERBS.contains(&verb) {
        let is_quoted = quoted(rest);
        if !is_quoted && first_upper(verb_word) {
            return None; // "Type the query into..." is prose, not a command
        }
        if let Some(t) = rest.strip_prefix(':') {
            rest = strip(t);
        }
        if unterminated_quote(rest) {
            return bad("unterminated quoted string".into());
        }
        let t = unquote(rest);
        if verb == "type" && t.is_empty() {
            return bad("type needs text".into());
        }
        if verb == "type" && char_len(&t) > MAX_TYPE_CHARS {
            return bad(format!("type text longer than {MAX_TYPE_CHARS} chars"));
        }
        if verb == "point"
            && !(!strip(&t).is_empty() && char_len(&t) <= MAX_POINT_CHARS && is_printable(&t))
        {
            return bad(format!(
                "point needs one short instruction (1-{MAX_POINT_CHARS} printable chars)"
            ));
        }
        if verb == "open" {
            if !(!strip(&t).is_empty() && char_len(&t) <= MAX_OPEN_CHARS && is_printable(&t)) {
                return bad(format!(
                    "open needs an app, folder or link (1-{MAX_OPEN_CHARS} printable chars)"
                ));
            }
            if let Some(error) = link_error(&t) {
                return bad(error.to_string());
            }
        }
        return Some(Parsed::Command(Command::new(
            verb,
            args! {"text" => t},
            raw,
            index,
        )));
    }

    let tokens: Vec<&str> = rest
        .split(|c: char| is_space(c) || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    let first_is_num = tokens.first().is_some_and(|t| starts_with_num(t));
    let cmd = |verb: &str, a: ArgMap| Some(Parsed::Command(Command::new(verb, a, raw, index)));

    match verb {
        "move" | "double" => {
            let Some(xy) = nums(&tokens, 2) else {
                return if first_is_num {
                    bad(format!("{verb} needs X Y"))
                } else {
                    None
                };
            };
            if !bounds.contains(xy[0], xy[1]) {
                return bad(format!("point {},{} outside screenshot", xy[0], xy[1]));
            }
            cmd(verb, args! {"x" => xy[0], "y" => xy[1]})
        }
        "click" => {
            let Some(xy) = nums(&tokens, 2) else {
                return if first_is_num {
                    bad("click needs X Y".into())
                } else {
                    None
                };
            };
            if !bounds.contains(xy[0], xy[1]) {
                return bad(format!("point {},{} outside screenshot", xy[0], xy[1]));
            }
            let mut button = if verb_raw == "rightclick" || verb_raw == "right_click" {
                "right".to_string()
            } else {
                "left".to_string()
            };
            let mut count = 1i64;
            for t in &tokens[2..] {
                let tl = lower(t);
                if ["left", "right", "middle"].contains(&tl.as_str()) {
                    button = tl;
                } else if matches!(tl.as_str(), "x1" | "x2" | "x3") {
                    count = char_suffix(&tl, 1).parse::<i64>().unwrap_or(0);
                } else {
                    return bad(format!("unknown click option {}", py_repr(t)));
                }
            }
            if !(1..=3).contains(&count) {
                return bad("click count must be 1-3".into());
            }
            cmd(
                "click",
                args! {"x" => xy[0], "y" => xy[1], "button" => button, "count" => count},
            )
        }
        "drag" => {
            let Some(v) = nums(&tokens, 4) else {
                return bad("drag needs X1 Y1 X2 Y2".into());
            };
            if !(bounds.contains(v[0], v[1]) && bounds.contains(v[2], v[3])) {
                return bad("drag point outside screenshot".into());
            }
            cmd(
                "drag",
                args! {"x1" => v[0], "y1" => v[1], "x2" => v[2], "y2" => v[3]},
            )
        }
        "scroll" => {
            let Some(v) = nums(&tokens, 4) else {
                return bad("scroll needs X Y DX DY".into());
            };
            if !bounds.contains(v[0], v[1]) {
                return bad("scroll point outside screenshot".into());
            }
            cmd(
                "scroll",
                args! {"x" => v[0], "y" => v[1], "dx" => v[2], "dy" => v[3]},
            )
        }
        "inspect" => {
            let Some(v) = nums(&tokens, 4) else {
                return bad("inspect needs X Y W H".into());
            };
            if v[2] <= 0 || v[3] <= 0 {
                return bad("inspect needs positive W H".into());
            }
            cmd(
                "inspect",
                args! {"x" => v[0], "y" => v[1], "w" => v[2], "h" => v[3]},
            )
        }
        "copy" => {
            let Some(v) = nums(&tokens, 4) else {
                return bad("copy needs X Y W H".into());
            };
            if v[2] < MIN_COPY_PX || v[3] < MIN_COPY_PX {
                return bad(format!("copy needs W and H of at least {MIN_COPY_PX}"));
            }
            if !bounds.contains(v[0], v[1]) {
                return bad("copy region starts outside screenshot".into());
            }
            cmd(
                "copy",
                args! {"x" => v[0], "y" => v[1], "w" => v[2], "h" => v[3]},
            )
        }
        "press" => {
            if tokens.is_empty() {
                return bad("press needs KEY[+KEY]".into());
            }
            let combo = if rest.contains('+') {
                parse_combo(&rest.replace(' ', ""), windows_keys)
            } else {
                parse_combo(tokens[0], windows_keys)
            };
            match combo {
                Some(keys) => cmd("press", args! {"keys" => keys}),
                None => bad(format!("unknown key in {}", py_repr(rest))),
            }
        }
        "hold" | "release" => {
            if tokens.is_empty() {
                return bad(format!("{verb} needs KEY"));
            }
            if lower(tokens[0]) == "mouse" {
                let button = tokens.get(1).map_or("left".to_string(), |b| lower(b));
                if !["left", "right", "middle"].contains(&button.as_str()) {
                    return bad(format!("unknown mouse button {}", py_repr(tokens[1])));
                }
                return cmd(
                    verb,
                    args! {"key" => "mouse", "button" => button, "modifier" => false},
                );
            }
            match normalize_key(tokens[0], windows_keys) {
                Some(key) => {
                    let m = is_modifier(&key);
                    cmd(verb, args! {"key" => key, "modifier" => m})
                }
                None if verb == "release" && lower(tokens[0]) == "all" => {
                    cmd("release", args! {"key" => "all"})
                }
                None => bad(format!("unknown key {}", py_repr(tokens[0]))),
            }
        }
        "wait" => {
            let Some(v) = nums(&tokens, 1) else {
                return bad("wait needs MS".into());
            };
            if !(0..=MAX_WAIT_MS).contains(&v[0]) {
                return bad(format!("wait must be 0-{MAX_WAIT_MS} ms"));
            }
            cmd("wait", args! {"ms" => v[0]})
        }
        "task" => {
            let (sub, tail) = rest.split_once(' ').unwrap_or((rest, ""));
            let sub = lower(sub);
            if sub == "add" {
                if unterminated_quote(tail) {
                    return bad("unterminated quoted string".into());
                }
                let t = unquote(tail);
                if t.is_empty() {
                    return bad("task add needs text".into());
                }
                return cmd("task", args! {"op" => "add", "text" => t});
            }
            if sub == "activate" || sub == "done" {
                let tid = strip(tail).trim_matches('"');
                if !is_task_id(tid) {
                    return bad(format!("task {sub} needs a numeric ID"));
                }
                return cmd(
                    "task",
                    args! {"op" => sub, "id" => tid.parse::<i64>().ok()?},
                );
            }
            bad("task needs add|activate|done".into())
        }
        _ => None,
    }
}

// ------------------------------------------------------------------ coordinates

/// 0-1000 grid -> `[0, size - 1]` pixels (same rule as Gemini computer use).
pub fn grid_to_px(value: i64, size: i64) -> i64 {
    let v = value.clamp(0, GRID - 1);
    ((v as f64 / GRID as f64 * size as f64) as i64)
        .min(size - 1)
        .max(0)
}

/// A width or height on the grid -> pixels, at least 1.
pub fn grid_len_to_px(value: i64, size: i64) -> i64 {
    py_round(value.clamp(0, GRID) as f64 / GRID as f64 * size as f64).max(1)
}

/// Canonical line for a pointer or draw command (used after a coordinate change).
pub fn format_command(cmd: &Command) -> String {
    if is_any_draw_verb(&cmd.verb) {
        return draw_format_line(cmd);
    }
    let a = |k: &str| cmd.int(k);
    match cmd.verb.as_str() {
        "move" | "double" => format!("{} {} {}", cmd.verb, a("x"), a("y")),
        "click" => {
            let button = cmd
                .args
                .get("button")
                .and_then(ArgValue::as_str)
                .unwrap_or("");
            let count = a("count");
            let tail = format!(" {button}")
                + &if count > 1 {
                    format!(" x{count}")
                } else {
                    String::new()
                };
            format!("click {} {}{tail}", a("x"), a("y"))
        }
        "drag" => format!("drag {} {} {} {}", a("x1"), a("y1"), a("x2"), a("y2")),
        "scroll" => format!("scroll {} {} {} {}", a("x"), a("y"), a("dx"), a("dy")),
        v if RECT_VERBS.contains(&v) => format!("{v} {} {} {} {}", a("x"), a("y"), a("w"), a("h")),
        "point_at" => {
            let l = cmd
                .args
                .get("label")
                .and_then(ArgValue::as_str)
                .unwrap_or("");
            format!("point {} {}", a("x"), a("y"))
                + &if l.is_empty() {
                    String::new()
                } else {
                    format!(" {}", quote(l))
                }
        }
        _ => cmd.raw.clone(),
    }
}

/// A command written on the 0-1000 grid, in frame pixels.
pub fn grid_to_frame(cmd: Command, width: i64, height: i64) -> Parsed {
    if is_any_draw_verb(&cmd.verb) {
        return draw_to_frame(cmd, width, height);
    }
    if !is_coord_verb(&cmd.verb) {
        return Parsed::Command(cmd);
    }
    let mut a = cmd.args.clone();
    for (kx, ky) in [("x", "y"), ("x1", "y1"), ("x2", "y2")] {
        if let (Some(x), Some(y)) = (
            a.get(kx).and_then(ArgValue::as_i64),
            a.get(ky).and_then(ArgValue::as_i64),
        ) {
            a.insert(kx.into(), ArgValue::Int(grid_to_px(x, width)));
            a.insert(ky.into(), ArgValue::Int(grid_to_px(y, height)));
        }
    }
    if RECT_VERBS.contains(&cmd.verb.as_str()) {
        let w = a.get("w").and_then(ArgValue::as_i64).unwrap_or(0);
        let h = a.get("h").and_then(ArgValue::as_i64).unwrap_or(0);
        a.insert("w".into(), ArgValue::Int(grid_len_to_px(w, width)));
        a.insert("h".into(), ArgValue::Int(grid_len_to_px(h, height)));
    }
    let mut out = Command::new(&cmd.verb, a, &cmd.raw, cmd.index);
    out.source = Some(cmd.raw);
    out.raw = format_command(&out);
    Parsed::Command(out)
}

// ------------------------------------------------------------------ streaming LineParser

/// Feed streamed text; get complete, validated commands back immediately.
#[derive(Debug, Clone)]
pub struct LineParser {
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub buffer: String,
    pub count: i64,
    pub in_fence: bool,
    /// Inside a thinking block (`THINK_OPEN`): not the reply.
    pub thinking: bool,
    pub prose: Vec<String>,
    pub space: String,
    pub elements: Option<Elements>,
    pub windows_keys: bool,
}

impl LineParser {
    pub fn new(
        width: Option<i64>,
        height: Option<i64>,
        space: &str,
        elements: Option<Elements>,
        windows_keys: bool,
    ) -> Result<LineParser, String> {
        if space != PIXELS && space != NORM1000 {
            return Err(format!(
                "unknown coordinate space {}; use one of ('pixels', 'norm1000')",
                py_repr(space)
            ));
        }
        if space == NORM1000 && !matches!((width, height), (Some(w), Some(h)) if w > 0 && h > 0) {
            let show = |v: Option<i64>| v.map_or("None".to_string(), |v| v.to_string());
            return Err(format!(
                "norm1000 needs the frame width and height, got {}x{}",
                show(width),
                show(height)
            ));
        }
        Ok(LineParser {
            width,
            height,
            buffer: String::new(),
            count: 0,
            in_fence: false,
            thinking: false,
            prose: vec![],
            space: space.into(),
            elements,
            windows_keys,
        })
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<Parsed> {
        self.buffer.push_str(chunk);
        if !self.buffer.contains('\n') {
            return vec![];
        }
        let buf = std::mem::take(&mut self.buffer);
        let mut out = vec![];
        let mut consumed = 0;
        while let Some(rel) = buf[consumed..].find('\n') {
            let i = consumed + rel;
            out.extend(self.line(&buf[consumed..i]));
            consumed = i + 1;
        }
        if consumed < buf.len() {
            self.buffer.push_str(&buf[consumed..]);
        }
        out
    }

    pub fn flush(&mut self) -> Vec<Parsed> {
        let line = std::mem::take(&mut self.buffer);
        let mut out = if strip(&line).is_empty() {
            vec![]
        } else {
            self.line(&line)
        };
        if self.thinking {
            // The reply ended inside its thinking (cut off at the output
            // limit, or never closed). Nothing of the block ran; the model is
            // told why, like for any other line it cannot use.
            self.thinking = false;
            out.push(Parsed::Rejected(Rejected {
                raw: THINK_OPEN.into(),
                reason: THINK_UNCLOSED.into(),
                index: self.count,
            }));
            self.count += 1;
        }
        out
    }

    fn line(&mut self, line: &str) -> Vec<Parsed> {
        let mut rest = line;
        while self.thinking || lstrip(rest).starts_with(THINK_OPEN) {
            // Thinking is skipped whole: not run, not rejected, not prose.
            // Text after the closing tag on the same line is read as a line.
            match rest.find(THINK_CLOSE) {
                None => {
                    self.thinking = true;
                    return vec![];
                }
                Some(end) => {
                    self.thinking = false;
                    rest = &rest[end + THINK_CLOSE.len()..];
                }
            }
        }
        let stripped = strip(rest);
        let mut line = rest;
        if stripped.starts_with("```") {
            self.in_fence = !self.in_fence;
            let after = strip(stripped.trim_start_matches('`'));
            // ```text -> language tag, ignore; ```click 1 2``` -> command
            if after.is_empty()
                || (is_fence_tag(after)
                    && !VERBS.iter().any(|v| v.eq_ignore_ascii_case(after))
                    && !after.eq_ignore_ascii_case("clear"))
            {
                return vec![];
            }
            line = after;
        }
        let p = if self.space == NORM1000 {
            let p = parse_line(
                line,
                Some(GRID + 1),
                Some(GRID + 1),
                self.count,
                self.elements.as_ref(),
                self.windows_keys,
            );
            match p {
                Some(Parsed::Command(c)) => {
                    Some(grid_to_frame(c, self.width.unwrap(), self.height.unwrap()))
                }
                other => other,
            }
        } else {
            parse_line(
                line,
                self.width,
                self.height,
                self.count,
                self.elements.as_ref(),
                self.windows_keys,
            )
        };
        match p {
            None => {
                if !stripped.is_empty() {
                    self.prose.push(stripped.to_string());
                }
                vec![]
            }
            Some(p) => {
                self.count += 1;
                vec![p]
            }
        }
    }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_elements() -> Elements {
        let mut items = BTreeMap::new();
        items.insert(
            1,
            ArgValue::Object(args! {
                "title" => "Submit",
                "enabled" => true,
            }),
        );
        items.insert(
            2,
            ArgValue::Object(args! {
                "label" => "Search",
                "enabled" => false,
            }),
        );
        items.insert(
            3,
            ArgValue::Object(args! {
                "placeholder" => "Enter email",
            }),
        );
        Elements::new("t1", items)
    }

    fn expect_cmd(p: Option<Parsed>) -> Command {
        match p {
            Some(Parsed::Command(c)) => c,
            other => panic!("expected Command, got {other:?}"),
        }
    }

    fn expect_rej(p: Option<Parsed>) -> Rejected {
        match p {
            Some(Parsed::Rejected(r)) => r,
            other => panic!("expected Rejected, got {other:?}"),
        }
    }

    #[test]
    fn quote_and_unquote_roundtrip() {
        let original = "hello \"world\"\nline\t2\\end";
        let q = quote(original);
        assert_eq!(q, "\"hello \\\"world\\\"\\nline\\t2\\\\end\"");
        assert_eq!(unquote(&q), original);
        assert_eq!(unquote("'it\\'s ok'"), "it's ok");
        assert_eq!(unquote("  plain text  "), "plain text");
        assert_eq!(unquote("\"\\z\""), "\\z");
    }

    #[test]
    fn cleaning_prefixes_calls_and_smart_quotes() {
        let c = expect_cmd(parse_line(
            "1. `click(10, 20);`",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(c.verb, "click");
        assert_eq!(c.int("x"), 10);
        assert_eq!(c.int("y"), 20);

        let c = expect_cmd(parse_line(
            "  - hover 12.6, 19.5",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(c.verb, "move");
        assert_eq!(c.int("x"), 13);
        assert_eq!(c.int("y"), 20); // 19.5 rounds ties to even -> 20

        let c = expect_cmd(parse_line("• type “hello”", None, None, 0, None, false));
        assert_eq!(c.verb, "type");
        assert_eq!(c.str_arg("text"), Some("hello"));

        assert!(parse_line("# comment", None, None, 0, None, false).is_none());
        assert!(parse_line("// comment", None, None, 0, None, false).is_none());
        assert!(parse_line("   ", None, None, 0, None, false).is_none());
    }

    #[test]
    fn pointer_verbs_and_bounds() {
        let c = expect_cmd(parse_line(
            "click 50 60 right x2",
            Some(100),
            Some(100),
            1,
            None,
            false,
        ));
        assert_eq!(c.verb, "click");
        assert_eq!(c.str_arg("button"), Some("right"));
        assert_eq!(c.int("count"), 2);
        assert_eq!(format_command(&c), "click 50 60 right x2");

        let rc = expect_cmd(parse_line(
            "rightclick 10 20",
            Some(100),
            Some(100),
            2,
            None,
            false,
        ));
        assert_eq!(rc.verb, "click");
        assert_eq!(rc.str_arg("button"), Some("right"));
        assert_eq!(rc.int("count"), 1);

        let r = expect_rej(parse_line(
            "click 100 50",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(r.reason, "point 100,50 outside screenshot");

        let r = expect_rej(parse_line(
            "click 10 20 bogus",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(r.reason, "unknown click option 'bogus'");

        // Prose starting with a pointer verb without numbers is ignored
        let prose = parse_line(
            "Click the save button",
            Some(100),
            Some(100),
            0,
            None,
            false,
        );
        assert!(prose.is_none());
        assert!(parse_line("move forward", Some(100), Some(100), 0, None, false).is_none());

        // Single number after click is rejected
        let r = expect_rej(parse_line("click 10", Some(100), Some(100), 0, None, false));
        assert_eq!(r.reason, "click needs X Y");

        let d = expect_cmd(parse_line(
            "doubleclick 10 20",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(d.verb, "double");

        let drag = expect_cmd(parse_line(
            "drag 1 2 30 40",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(format_command(&drag), "drag 1 2 30 40");

        let scr = expect_cmd(parse_line(
            "scroll 10 20 0 -120",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(scr.int("dy"), -120);
        assert_eq!(format_command(&scr), "scroll 10 20 0 -120");
    }

    #[test]
    fn inspect_and_copy_verbs() {
        let ins = expect_cmd(parse_line(
            "inspect 10 20 30 40",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(format_command(&ins), "inspect 10 20 30 40");

        let bad_ins = expect_rej(parse_line(
            "inspect 10 20 0 40",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(bad_ins.reason, "inspect needs positive W H");

        let cp = expect_cmd(parse_line(
            "copy 10 20 16 16",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(format_command(&cp), "copy 10 20 16 16");

        let small_cp = expect_rej(parse_line(
            "copy 10 20 4 16",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(small_cp.reason, "copy needs W and H of at least 8");

        let oob_cp = expect_rej(parse_line(
            "copy 100 20 16 16",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(oob_cp.reason, "copy region starts outside screenshot");
    }

    #[test]
    fn string_verbs_and_prose_filtering() {
        assert!(parse_line("Type the query into the box", None, None, 0, None, false).is_none());
        assert!(parse_line("Done with everything.", None, None, 0, None, false).is_none());

        // Quoted capitalized verb IS a command
        let c = expect_cmd(parse_line("Type \"hello\"", None, None, 0, None, false));
        assert_eq!(c.verb, "type");
        assert_eq!(c.str_arg("text"), Some("hello"));

        let c = expect_cmd(parse_line("write: \"abc\"", None, None, 0, None, false));
        assert_eq!(c.verb, "type");
        assert_eq!(c.str_arg("text"), Some("abc"));

        let r = expect_rej(parse_line(
            "type \"unterminated",
            None,
            None,
            0,
            None,
            false,
        ));
        assert_eq!(r.reason, "unterminated quoted string");

        let r = expect_rej(parse_line("type \"\"", None, None, 0, None, false));
        assert_eq!(r.reason, "type needs text");

        let too_long = format!("type \"{}\"", "a".repeat(MAX_TYPE_CHARS + 1));
        let r = expect_rej(parse_line(&too_long, None, None, 0, None, false));
        assert!(r.reason.contains("longer than"));

        let fin = expect_cmd(parse_line("finish: all set", None, None, 0, None, false));
        assert_eq!(fin.verb, "done");
        assert_eq!(fin.str_arg("text"), Some("all set"));

        let pt_xy = expect_cmd(parse_line(
            "point 10 20 \"Save button\"",
            Some(100),
            Some(100),
            0,
            None,
            false,
        ));
        assert_eq!(pt_xy.verb, "point_at");
        assert_eq!(pt_xy.str_arg("label"), Some("Save button"));
        assert_eq!(format_command(&pt_xy), "point 10 20 \"Save button\"");

        let pt_txt = expect_cmd(parse_line("point click here", None, None, 0, None, false));
        assert_eq!(pt_txt.verb, "point");
        assert_eq!(pt_txt.str_arg("text"), Some("click here"));
    }

    #[test]
    fn keys_press_hold_release_and_windows_mode() {
        let c = expect_cmd(parse_line(
            "hotkey cmd + shift + t",
            None,
            None,
            0,
            None,
            false,
        ));
        assert_eq!(c.verb, "press");
        assert_eq!(
            c.args.get("keys"),
            Some(&ArgValue::from(vec!["cmd", "shift", "t"]))
        );

        let plus = expect_cmd(parse_line("press cmd++", None, None, 0, None, false));
        assert_eq!(
            plus.args.get("keys"),
            Some(&ArgValue::from(vec!["cmd", "+"]))
        );

        let del_mac = expect_cmd(parse_line("press delete", None, None, 0, None, false));
        assert_eq!(
            del_mac.args.get("keys"),
            Some(&ArgValue::from(vec!["delete"]))
        );

        let del_win = expect_cmd(parse_line("press delete", None, None, 0, None, true));
        assert_eq!(
            del_win.args.get("keys"),
            Some(&ArgValue::from(vec!["forwarddelete"]))
        );

        let hold_mod = expect_cmd(parse_line("hold ctrl", None, None, 0, None, false));
        assert_eq!(hold_mod.str_arg("key"), Some("control"));
        assert_eq!(hold_mod.args.get("modifier"), Some(&ArgValue::Bool(true)));

        let hold_mouse = expect_cmd(parse_line("hold mouse right", None, None, 0, None, false));
        assert_eq!(hold_mouse.str_arg("key"), Some("mouse"));
        assert_eq!(hold_mouse.str_arg("button"), Some("right"));

        let rel_all = expect_cmd(parse_line("release all", None, None, 0, None, false));
        assert_eq!(rel_all.str_arg("key"), Some("all"));

        let bad_key = expect_rej(parse_line("press cmd+nope", None, None, 0, None, false));
        assert!(bad_key.reason.starts_with("unknown key in"));
    }

    #[test]
    fn wait_and_task_verbs() {
        let w = expect_cmd(parse_line("sleep 500", None, None, 0, None, false));
        assert_eq!(w.verb, "wait");
        assert_eq!(w.int("ms"), 500);

        let bad_w = expect_rej(parse_line("wait 15000", None, None, 0, None, false));
        assert_eq!(bad_w.reason, "wait must be 0-10000 ms");

        let ta = expect_cmd(parse_line(
            "task add \"Check inbox\"",
            None,
            None,
            0,
            None,
            false,
        ));
        assert_eq!(ta.str_arg("op"), Some("add"));
        assert_eq!(ta.str_arg("text"), Some("Check inbox"));

        let td = expect_cmd(parse_line("task done \"42\"", None, None, 0, None, false));
        assert_eq!(td.str_arg("op"), Some("done"));
        assert_eq!(td.int("id"), 42);

        let bad_t = expect_rej(parse_line("task done abc", None, None, 0, None, false));
        assert_eq!(bad_t.reason, "task done needs a numeric ID");
    }

    #[test]
    fn element_verbs_and_disabled_checks() {
        let els = sample_elements();

        let p = expect_cmd(parse_line("click #1", None, None, 0, Some(&els), false));
        assert_eq!(p.verb, "el_press");
        assert_eq!(p.raw, "press #1");
        assert_eq!(p.source.as_deref(), Some("click #1"));

        // Disabled element cannot be pressed, but CAN be focused or pointed at
        let dis = expect_rej(parse_line("press #2", None, None, 0, Some(&els), false));
        assert_eq!(dis.reason, "element #2 is disabled");

        let foc = expect_cmd(parse_line("focus #2", None, None, 0, Some(&els), false));
        assert_eq!(foc.verb, "el_focus");
        assert_eq!(foc.raw, "focus #2");

        let pt = expect_cmd(parse_line("point #3", None, None, 0, Some(&els), false));
        assert_eq!(pt.verb, "el_point");
        assert_eq!(pt.str_arg("label"), Some("Enter email"));

        let ty = expect_cmd(parse_line(
            "type #3: \"hi@example.com\"",
            None,
            None,
            0,
            Some(&els),
            false,
        ));
        assert_eq!(ty.verb, "el_type");
        assert_eq!(ty.str_arg("text"), Some("hi@example.com"));
        assert_eq!(ty.raw, "type #3 \"hi@example.com\"");

        let no_table = expect_rej(parse_line("press #1", None, None, 0, None, false));
        assert_eq!(
            no_table.reason,
            "no element table this turn; use coordinates"
        );

        let rc_el = expect_rej(parse_line(
            "rightclick #1",
            None,
            None,
            0,
            Some(&els),
            false,
        ));
        assert!(rc_el.reason.contains("press #N takes no options"));
    }

    #[test]
    fn open_link_validation() {
        for ok in [
            "open Safari",
            "open /Applications",
            "open https://example.org/a?b=c#d",
            "open https://[::1]/",
            "open https://[::ffff:1.2.3.4]:443/x",
            "open https://[v1.x]/",
            "open mailto:a@example.org?subject=Hi%20there&body=x",
            "open ~/Downloads",
        ] {
            let c = expect_cmd(parse_line(ok, None, None, 0, None, false));
            assert_eq!(c.verb, "open", "{ok}");
        }

        for (line, expected) in [
            ("open file:///etc/passwd", LINK_SCHEME_REFUSED),
            ("open javascript:alert(1)", LINK_SCHEME_REFUSED),
            (r"open C:\Windows\System32\cmd.exe", LINK_SCHEME_REFUSED),
            ("open https://example.org:0", LINK_INVALID_URL),
            ("open https://example.org:65536", LINK_INVALID_URL),
            ("open https://u@example.org", LINK_INVALID_URL),
            ("open https://ex\u{ff0f}ample.org", LINK_INVALID_URL),
            (
                "open mailto:a@example.org?cc=b@example.org",
                LINK_INVALID_URL,
            ),
            ("open ~/Downloads/setup.exe", LINK_PATH_REFUSED),
            (r"open \\server\share", LINK_PATH_REFUSED),
        ] {
            let r = expect_rej(parse_line(line, None, None, 0, None, false));
            assert_eq!(r.reason, expected, "{line}");
        }
    }

    #[test]
    fn draw_commands_and_ink_prefix() {
        let els = sample_elements();

        let b = expect_cmd(parse_line(
            "ink rect 10 20 30 40 \"Here\" @b1 red width=3 keep",
            Some(200),
            Some(200),
            0,
            None,
            false,
        ));
        assert_eq!(b.verb, "box");
        assert_eq!(b.str_arg("label"), Some("Here"));
        assert_eq!(b.str_arg("id"), Some("b1"));
        assert_eq!(b.str_arg("color"), Some("red"));
        assert_eq!(b.int("width"), 3);
        assert_eq!(b.args.get("keep"), Some(&ArgValue::Bool(true)));
        assert_eq!(b.raw, "box 10 20 30 40 \"Here\" @b1 color=red width=3 keep");

        let el_box = expect_cmd(parse_line(
            "box #1 blue",
            Some(200),
            Some(200),
            0,
            Some(&els),
            false,
        ));
        assert_eq!(el_box.verb, "el_box");
        assert_eq!(el_box.raw, "box #1 color=blue");

        // Secret refusal
        let secret = expect_rej(parse_line(
            "card 10 20 \"Please enter your password\"",
            Some(200),
            Some(200),
            0,
            None,
            false,
        ));
        assert!(secret.reason.contains("asks for a password or code"));

        // Markdown link stripping in answer
        let ans = expect_cmd(parse_line(
            "answer \"Visit [Docs](https://example.org) and <https://a.test>\"",
            Some(200),
            Some(200),
            0,
            None,
            false,
        ));
        assert_eq!(ans.verb, "answer");
        assert_eq!(ans.str_arg("text"), Some("Visit Docs and https://a.test"));

        // Low alpha hex color rejected
        let faint = expect_rej(parse_line(
            "circle 50 50 10 color=#ff000010",
            Some(200),
            Some(200),
            0,
            None,
            false,
        ));
        assert!(faint.reason.contains("nearly invisible"));

        // Refused Apple logo icon
        let bad_icon = expect_rej(parse_line(
            "label 10 20 \"Hi\" icon=apple.logo",
            Some(200),
            Some(200),
            0,
            None,
            false,
        ));
        assert!(bad_icon.reason.contains("not allowed"));

        // Clear
        let clr = expect_cmd(parse_line("ink clear", None, None, 0, None, false));
        assert_eq!(clr.verb, "clear");
        assert_eq!(clr.raw, "clear");
        assert_eq!(clr.source.as_deref(), Some("ink clear"));
    }

    #[test]
    fn norm1000_streaming_fences_and_thinking() {
        assert!(LineParser::new(None, None, NORM1000, None, false).is_err());
        assert!(LineParser::new(Some(100), Some(100), "bad", None, false).is_err());

        let mut lp = LineParser::new(Some(1000), Some(500), NORM1000, None, false).unwrap();
        let mut got = lp.feed("<think>\nclick 10 10\n</think>click 500 500\n");
        got.extend(lp.feed("```text\n"));
        got.extend(lp.feed("Some prose explanation\n"));
        got.extend(lp.feed("```move 250 500```\n"));
        got.extend(lp.feed("```"));
        got.extend(lp.flush());

        assert_eq!(got.len(), 2);
        let c0 = match &got[0] {
            Parsed::Command(c) => c,
            other => panic!("expected command 0, got {other:?}"),
        };
        assert_eq!(c0.verb, "click");
        assert_eq!(c0.int("x"), 500);
        assert_eq!(c0.int("y"), 250);
        assert_eq!(c0.index, 0);
        assert_eq!(c0.source.as_deref(), Some("click 500 500"));
        assert_eq!(c0.raw, "click 500 250 left");

        let c1 = match &got[1] {
            Parsed::Command(c) => c,
            other => panic!("expected command 1, got {other:?}"),
        };
        assert_eq!(c1.verb, "move");
        assert_eq!(c1.int("x"), 250);
        assert_eq!(c1.int("y"), 250);
        assert_eq!(c1.index, 1);

        assert_eq!(lp.prose, vec!["Some prose explanation"]);
    }

    #[test]
    fn unclosed_thinking_block_rejected_on_flush() {
        let mut lp = LineParser::new(Some(100), Some(100), PIXELS, None, false).unwrap();
        assert!(lp.feed("<think>\nstill thinking\nclick 10 10\n").is_empty());
        let flushed = lp.flush();
        assert_eq!(flushed.len(), 1);
        match &flushed[0] {
            Parsed::Rejected(r) => {
                assert_eq!(r.raw, THINK_OPEN);
                assert_eq!(r.reason, THINK_UNCLOSED);
                assert_eq!(r.index, 0);
            }
            other => panic!("expected Rejected, got {other:?}"),
        }
    }

    #[test]
    fn draw_grid_to_frame_rejects_collapsed_line_and_pen() {
        let line_cmd = expect_cmd(parse_line(
            "line 500 500 501 500",
            Some(1001),
            Some(1001),
            0,
            None,
            false,
        ));
        let collapsed = grid_to_frame(line_cmd, 100, 100);
        assert!(collapsed.is_rejected());

        let pen_cmd = expect_cmd(parse_line(
            "pen 500 500 1 0",
            Some(1001),
            Some(1001),
            0,
            None,
            false,
        ));
        let collapsed_pen = grid_to_frame(pen_cmd, 100, 100);
        assert!(collapsed_pen.is_rejected());
    }

    #[test]
    fn parsed_to_map_shape() {
        let p = parse_line("wait 250", None, None, 7, None, false).unwrap();
        let m = p.to_map();
        assert_eq!(m.get("verb"), Some(&ArgValue::from("wait")));
        assert_eq!(m.get("index"), Some(&ArgValue::Int(7)));
        assert_eq!(m.get("source"), Some(&ArgValue::Null));

        let r = parse_line("wait -5", None, None, 8, None, false).unwrap();
        let rm = r.to_map();
        assert_eq!(rm.get("rejected"), Some(&ArgValue::Bool(true)));
        assert_eq!(rm.get("index"), Some(&ArgValue::Int(8)));
    }
}
