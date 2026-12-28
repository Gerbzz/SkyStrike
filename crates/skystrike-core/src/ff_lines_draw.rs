//! Draw lines: shapes, ink, and the answer card on the client's overlay.
//!
//! Pure-Rust, self-contained port of Freefall's `freefall-lines/src/draw.rs`
//! screen-drawing DSL parser (`box`, `highlight`, `circle`, `ellipse`, `line`,
//! `arrow`, `stroke`, `step`, `label`, `card`, `text`, `pen`, `marker`, `erase`,
//! `answer`, `clear`), element-anchored forms (`el_*`), canonical line
//! formatting (`format_line`), 0–1000 grid-to-pixel projection (`to_frame`),
//! secret-prompt refusal (`asks_for_secret`), markdown link stripping
//! (`strip_links`), and per-turn / sliding-window rate & retention accounting
//! (`DrawBudget`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Coordinate grid resolution used by normalized model coordinates (`0..=1000`).
pub const GRID: i64 = 1000;

/// All drawing shape verbs accepted by the DSL (`clear` is handled separately).
pub const SHAPES: &[&str] = &[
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

/// Aliases normalized to canonical drawing verbs before parsing.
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

/// Shapes that may anchor to a numbered UI element (`#N` -> `el_<shape>`).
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

pub const MAX_LABEL: usize = 120;
pub const MAX_TEXT: usize = 120;
pub const MAX_CARD: usize = 600;
pub const MAX_ANSWER: usize = 4000;
pub const MAX_STROKE_POINTS: usize = 48;
pub const MAX_INK_MOVES: usize = 64;
pub const MAX_STEP: i64 = 99;
pub const MAX_WIDTH: i64 = 24;
pub const MIN_SPEED: i64 = 50;
pub const MAX_SPEED: i64 = 4000;

pub const COLORS: &[&str] = &[
    "red", "orange", "yellow", "green", "mint", "teal", "cyan", "blue", "indigo", "purple", "pink",
    "brown", "gray", "white", "black",
];

pub const REFUSED_ICONS: &[&str] = &["apple.logo", "applelogo"];
pub const MIN_ALPHA: i64 = 0x40;

const LABELED: &[&str] = &["box", "highlight", "circle", "ellipse", "arrow", "step"];
const NEEDS_TEXT: &[&str] = &["label", "card", "text", "answer"];
const WIDTHS: &[&str] = &[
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
const ICONS: &[&str] = &["label", "card", "step", "answer"];
const PACED: &[&str] = &["stroke", "pen", "marker"];

// ------------------------------------------------------------------ data types

/// Self-contained JSON-like value used in parsed drawing command arguments and
/// element tables without pulling in external JSON crate dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DrawValue {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Array(Vec<DrawValue>),
    Object(BTreeMap<String, DrawValue>),
}

impl DrawValue {
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[DrawValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, DrawValue>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    #[must_use]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null | Self::Bool(false) => false,
            Self::Bool(true) => true,
            Self::Int(n) => *n != 0,
            Self::Str(s) => !s.is_empty(),
            Self::Array(a) => !a.is_empty(),
            Self::Object(o) => !o.is_empty(),
        }
    }

    #[must_use]
    pub fn show(&self) -> String {
        let mut out = String::new();
        self.write_show(&mut out);
        out
    }

    fn write_show(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Str(s) => out.push_str(s),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_show(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_quote(out, k);
                    out.push(':');
                    v.write_show(out);
                }
                out.push('}');
            }
        }
    }
}

impl From<bool> for DrawValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for DrawValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<&str> for DrawValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_string())
    }
}

impl From<String> for DrawValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

impl From<[i64; 2]> for DrawValue {
    fn from(p: [i64; 2]) -> Self {
        Self::Array(vec![Self::Int(p[0]), Self::Int(p[1])])
    }
}

impl From<Vec<[i64; 2]>> for DrawValue {
    fn from(pts: Vec<[i64; 2]>) -> Self {
        Self::Array(pts.into_iter().map(Self::from).collect())
    }
}

impl From<BTreeMap<String, DrawValue>> for DrawValue {
    fn from(map: BTreeMap<String, DrawValue>) -> Self {
        Self::Object(map)
    }
}

/// Argument map attached to a [`DrawCommand`].
pub type DrawArgs = BTreeMap<String, DrawValue>;

/// The screenshot bounds a coordinate must fall in (`None`: any non-negative point).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DrawBounds {
    pub width: Option<i64>,
    pub height: Option<i64>,
}

impl DrawBounds {
    #[must_use]
    pub const fn new(width: i64, height: i64) -> Self {
        Self {
            width: Some(width),
            height: Some(height),
        }
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            width: None,
            height: None,
        }
    }

    /// Inclusive `0..=1000` normalized grid bounds (`width = 1001, height = 1001`).
    #[must_use]
    pub const fn grid_1000() -> Self {
        Self {
            width: Some(GRID + 1),
            height: Some(GRID + 1),
        }
    }

    #[must_use]
    pub fn contains(&self, x: i64, y: i64) -> bool {
        match (self.width, self.height) {
            (Some(w), Some(h)) => 0 <= x && x < w && 0 <= y && y < h,
            _ => x >= 0 && y >= 0,
        }
    }
}

/// The element table shown to the model this turn: `table` is its id
/// (`DrawValue::Null` for a plain map) and `items` holds elements by number.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DrawElements {
    pub table: DrawValue,
    pub items: BTreeMap<i64, DrawValue>,
}

impl DrawElements {
    #[must_use]
    pub fn new(table: DrawValue, items: BTreeMap<i64, DrawValue>) -> Self {
        Self { table, items }
    }

    #[must_use]
    pub fn get(&self, n: i64) -> Option<&DrawValue> {
        self.items.get(&n)
    }
}

/// A validated drawing command ready to emit to the client overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawCommand {
    pub verb: String,
    pub args: DrawArgs,
    pub raw: String,
    pub index: i64,
    /// The line as the model wrote it, when `raw` was canonicalized or projected.
    pub source: Option<String>,
}

impl DrawCommand {
    #[must_use]
    pub fn new(verb: &str, args: DrawArgs, raw: &str, index: i64) -> Self {
        Self {
            verb: verb.to_string(),
            args,
            raw: raw.to_string(),
            index,
            source: None,
        }
    }

    #[must_use]
    pub fn as_written(&self) -> &str {
        self.source.as_deref().unwrap_or(&self.raw)
    }

    #[must_use]
    pub fn int(&self, k: &str) -> i64 {
        self.args.get(k).and_then(DrawValue::as_i64).unwrap_or(0)
    }

    #[must_use]
    pub fn str_arg(&self, k: &str) -> Option<&str> {
        self.args.get(k).and_then(DrawValue::as_str)
    }

    #[must_use]
    pub fn bool_arg(&self, k: &str) -> bool {
        truthy(self.args.get(k))
    }

    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.str_arg("id")
    }

    #[must_use]
    pub fn color(&self) -> Option<&str> {
        self.str_arg("color")
    }

    #[must_use]
    pub fn icon(&self) -> Option<&str> {
        self.str_arg("icon")
    }

    #[must_use]
    pub fn width(&self) -> Option<i64> {
        self.args.get("width").and_then(DrawValue::as_i64)
    }

    #[must_use]
    pub fn speed(&self) -> Option<i64> {
        self.args.get("speed").and_then(DrawValue::as_i64)
    }

    #[must_use]
    pub fn keep(&self) -> bool {
        self.bool_arg("keep")
    }

    #[must_use]
    pub fn straight(&self) -> bool {
        self.bool_arg("straight")
    }

    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.str_arg("label")
    }

    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.str_arg("text")
    }

    #[must_use]
    pub fn element_id(&self) -> Option<i64> {
        self.args.get("el").and_then(DrawValue::as_i64)
    }

    #[must_use]
    pub fn points(&self) -> Option<Vec<[i64; 2]>> {
        pairs_arg(&self.args, "pts")
    }

    #[must_use]
    pub fn moves(&self) -> Option<Vec<[i64; 2]>> {
        pairs_arg(&self.args, "moves")
    }
}

/// A malformed or refused draw line with the exact reason returned to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawRejected {
    pub raw: String,
    pub reason: String,
    pub index: i64,
}

/// Result of parsing or projecting a draw line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawParsed {
    Command(DrawCommand),
    Rejected(DrawRejected),
}

impl DrawParsed {
    #[must_use]
    pub fn as_command(&self) -> Option<&DrawCommand> {
        match self {
            Self::Command(c) => Some(c),
            Self::Rejected(_) => None,
        }
    }

    #[must_use]
    pub fn as_rejected(&self) -> Option<&DrawRejected> {
        match self {
            Self::Command(_) => None,
            Self::Rejected(r) => Some(r),
        }
    }

    #[must_use]
    pub fn is_command(&self) -> bool {
        matches!(self, Self::Command(_))
    }

    #[must_use]
    pub fn is_rejected(&self) -> bool {
        matches!(self, Self::Rejected(_))
    }
}

fn rejected(raw: &str, reason: impl Into<String>, index: i64) -> Option<DrawParsed> {
    Some(DrawParsed::Rejected(DrawRejected {
        raw: raw.to_string(),
        reason: reason.into(),
        index,
    }))
}

fn pairs_arg(args: &DrawArgs, key: &str) -> Option<Vec<[i64; 2]>> {
    let arr = args.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() != 2 {
            return None;
        }
        out.push([pair[0].as_i64()?, pair[1].as_i64()?]);
    }
    Some(out)
}

// ------------------------------------------------------------------ verb helpers

/// A drawing verb the model writes (`clear` included).
#[must_use]
pub fn is_draw_verb(v: &str) -> bool {
    SHAPES.contains(&v) || v == "clear"
}

/// A drawing verb or its element form (`el_box`, ...).
#[must_use]
pub fn is_any_draw_verb(v: &str) -> bool {
    is_draw_verb(v)
        || v.strip_prefix("el_")
            .is_some_and(|s| ELEMENT_SHAPES.contains(&s))
}

/// Resolve drawing verb aliases (`rect` -> `box`, `callout` -> `card`, etc.).
#[must_use]
pub fn alias(v: &str) -> String {
    DRAW_ALIASES
        .iter()
        .find(|(a, _)| *a == v)
        .map_or_else(|| v.to_string(), |(_, b)| (*b).to_string())
}

/// Strip the `el_` prefix from an element-anchored drawing verb.
#[must_use]
pub fn base_verb(verb: &str) -> &str {
    match verb.strip_prefix("el_") {
        Some(s) if ELEMENT_SHAPES.contains(&s) => s,
        _ => verb,
    }
}

fn num_count(verb: &str) -> Option<usize> {
    Some(match verb {
        "box" | "highlight" | "ellipse" | "line" | "arrow" => 4,
        "circle" => 3,
        "label" | "card" | "text" => 2,
        _ => return None,
    })
}

fn needs(verb: &str) -> &'static str {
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

// ------------------------------------------------------------------ text & regex helpers

struct Patterns {
    asks_secret: Regex,
    md_link: Regex,
    autolink: Regex,
    prefix: Regex,
    call: Regex,
    verb: Regex,
}

fn patterns() -> &'static Patterns {
    static PATS: OnceLock<Patterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_lines_draw regex pattern");
        Patterns {
            asks_secret: rx(concat!(
                r"(?i)\b(?:enter|type|give|send|share|tell|provide|paste|input|write|re-?enter|confirm|submit|say|read out|",
                r"what(?:'s| is))\b[^.\n]{0,30}?\b(?:password|passcode|passphrase|pin|",
                r"(?:verification|security|one[- ]time|2fa|login|sms|authentication) code)s?\b"
            )),
            md_link: rx(r"\[([^\]\n]*)\]\(([^)\n]*)\)"),
            autolink: rx(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>"),
            prefix: rx(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?"),
            call: rx(r"^([A-Za-z_]+)\((.*)\)\s*;?$"),
            verb: rx(r"^([A-Za-z_]+)\b(.*)$"),
        }
    })
}

fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

fn is_format_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x00ad
            | 0x061c
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x206f
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0xe0001
            | 0xe0020..=0xe007f
    )
}

fn is_printable_char(c: char) -> bool {
    let cp = c as u32;
    if cp <= 0x7f {
        (0x20..=0x7e).contains(&cp)
    } else {
        !c.is_control() && !is_space(c) && !is_format_char(c)
    }
}

fn is_printable(s: &str) -> bool {
    s.chars().all(is_printable_char)
}

fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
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

fn lower(s: &str) -> String {
    s.to_lowercase()
}

fn round_ties_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            _ if c == q || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            _ if c.is_ascii() || is_printable_char(c) => out.push(c),
            _ if (c as u32) <= 0xff => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            _ if (c as u32) <= 0xffff => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            _ => {
                let _ = write!(out, "\\U{:08x}", c as u32);
            }
        }
    }
    out.push(q);
    out
}

fn is_valid_id(s: &str) -> bool {
    (1..=24).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_valid_hex(s: &str) -> bool {
    let Some(rest) = s.strip_prefix('#') else {
        return false;
    };
    (rest.len() == 6 || rest.len() == 8) && rest.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_valid_icon(s: &str) -> bool {
    (1..=48).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.')
}

fn parse_elem(t: &str) -> Option<i64> {
    let rest = t.strip_prefix('#')?;
    if !(1..=6).contains(&rest.len()) || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<i64>().ok()
}

fn is_number_token(t: &str) -> bool {
    let bytes = t.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = usize::from(bytes[0] == b'-');
    let int_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == int_start {
        return false;
    }
    if i == bytes.len() {
        return true;
    }
    if bytes[i] != b'.' {
        return false;
    }
    i += 1;
    let frac_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > frac_start && i == bytes.len()
}

fn number(t: &str) -> Option<i64> {
    if !is_number_token(t) {
        return None;
    }
    let v = t.parse::<f64>().ok()?;
    if !(-(2f64.powi(31))..=2f64.powi(31) - 1.0).contains(&v) {
        return None;
    }
    Some(round_ties_even(v))
}

fn replace_group1(re: &Regex, text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for caps in re.captures_iter(text) {
        let Some(whole) = caps.get_match() else {
            continue;
        };
        out.push_str(&text[last..whole.start()]);
        if let Some(g1) = caps.get_group(1) {
            out.push_str(&text[g1.range()]);
        }
        last = whole.end();
    }
    out.push_str(&text[last..]);
    out
}

fn write_quote(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

/// Double-quoted string with the escapes [`unquote`] and client parsers read.
#[must_use]
pub fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_quote(&mut out, text);
    out
}

fn quoted(t: &str) -> bool {
    let bytes = t.as_bytes();
    bytes.len() >= 2
        && (bytes[0] == b'"' || bytes[0] == b'\'')
        && bytes[bytes.len() - 1] == bytes[0]
}

/// Strip outer whitespace, drop matching quotes, and expand backslash escapes.
#[must_use]
pub fn unquote(text: &str) -> String {
    let s = strip(text);
    if !quoted(s) {
        return s.to_string();
    }
    let inner = &s[1..s.len() - 1];
    if !inner.contains('\\') {
        return inner.to_string();
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
            continue;
        }
        out.push(ch);
    }
    out
}

/// Text that asks the user for a password or code: never drawn.
#[must_use]
pub fn asks_for_secret(text: &str) -> bool {
    patterns().asks_secret.is_match(text)
}

/// Markdown links and autolinks become their plain text.
#[must_use]
pub fn strip_links(text: &str) -> String {
    let p = patterns();
    let s = replace_group1(&p.md_link, text);
    replace_group1(&p.autolink, &s)
}

/// Split on spaces and commas outside quotes. A quote that never closes is an error.
pub fn tokens(rest: &str) -> Result<Vec<String>, &'static str> {
    let mut out = Vec::new();
    let mut chars = rest.char_indices().peekable();
    loop {
        while let Some(&(_, c)) = chars.peek() {
            if is_space(c) || c == ',' {
                chars.next();
            } else {
                break;
            }
        }
        let Some(&(start, q)) = chars.peek() else {
            return Ok(out);
        };
        let end = if q == '"' || q == '\'' {
            chars.next();
            loop {
                match chars.next() {
                    None => return Err("unterminated quoted string"),
                    Some((idx, c)) if c == q => break idx + c.len_utf8(),
                    Some((_, '\\')) => match chars.next() {
                        Some((_, n)) if n != '\n' => {}
                        _ => return Err("unterminated quoted string"),
                    },
                    Some(_) => {}
                }
            }
        } else {
            loop {
                match chars.peek() {
                    Some(&(idx, c)) if is_space(c) || matches!(c, ',' | '"' | '\'') => {
                        break idx;
                    }
                    Some(_) => {
                        chars.next();
                    }
                    None => break rest.len(),
                }
            }
        };
        out.push(rest[start..end].to_string());
    }
}

fn draw_text(raw: &str, verb: &str) -> Result<String, String> {
    let mut t = unquote(raw);
    if verb == "card" || verb == "answer" {
        let limit = if verb == "card" { MAX_CARD } else { MAX_ANSWER };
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
        let limit = if verb == "text" { MAX_TEXT } else { MAX_LABEL };
        if NEEDS_TEXT.contains(&verb) && t.is_empty() {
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

fn options(verb: &str, opts: &[String]) -> Result<DrawArgs, String> {
    let mut out = DrawArgs::new();
    for o in opts {
        let (key, eq, value) = match o.split_once('=') {
            Some((k, v)) => (k, true, v),
            None => (o.as_str(), false, ""),
        };
        if o.starts_with('@') || key.eq_ignore_ascii_case("id") && eq {
            let name = o.strip_prefix('@').unwrap_or(value);
            if !is_valid_id(name) {
                return Err(format!("bad id {}: 1-24 letters, digits, - or _", repr(o)));
            }
            out.insert("id".into(), DrawValue::from(name));
        } else if key.eq_ignore_ascii_case("keep") && !eq {
            out.insert("keep".into(), DrawValue::Bool(true));
        } else if key.eq_ignore_ascii_case("straight") && !eq && verb == "arrow" {
            out.insert("straight".into(), DrawValue::Bool(true));
        } else if (key.eq_ignore_ascii_case("color") || key.eq_ignore_ascii_case("colour")) && eq
            || !eq && COLORS.iter().any(|c| c.eq_ignore_ascii_case(key))
        {
            let c = if eq { value } else { key };
            if let Some(&known) = COLORS.iter().find(|nc| nc.eq_ignore_ascii_case(c)) {
                out.insert("color".into(), DrawValue::Str(known.to_string()));
            } else if is_valid_hex(c) {
                if c.len() == 9 && i64::from_str_radix(&c[7..], 16).unwrap_or(0) < MIN_ALPHA {
                    return Err(format!(
                        "color {} is nearly invisible: alpha at least {MIN_ALPHA:02x}",
                        repr(c)
                    ));
                }
                out.insert("color".into(), DrawValue::Str(c.to_ascii_lowercase()));
            } else {
                return Err(format!(
                    "unknown color {}: use a name ({}...) or #RRGGBB",
                    repr(c),
                    COLORS[..6].join(", ")
                ));
            }
        } else if key.eq_ignore_ascii_case("icon") && eq && ICONS.contains(&verb) {
            if !is_valid_icon(value) {
                return Err(format!(
                    "bad icon {}: an SF Symbol name like star.fill",
                    repr(value)
                ));
            }
            if REFUSED_ICONS.contains(&value) {
                return Err(format!(
                    "icon {} is not allowed: a drawing never wears the system's marks",
                    repr(value)
                ));
            }
            out.insert("icon".into(), DrawValue::from(value));
        } else if key.eq_ignore_ascii_case("width") && eq && WIDTHS.contains(&verb) {
            match number(value) {
                Some(w) if (1..=MAX_WIDTH).contains(&w) => {
                    out.insert("width".into(), DrawValue::Int(w));
                }
                _ => return Err(format!("width must be 1-{MAX_WIDTH}")),
            }
        } else if key.eq_ignore_ascii_case("speed") && eq && PACED.contains(&verb) {
            let s = if value.eq_ignore_ascii_case("slow") {
                Some(300)
            } else if value.eq_ignore_ascii_case("normal") {
                Some(700)
            } else if value.eq_ignore_ascii_case("fast") {
                Some(1600)
            } else {
                number(value)
            };
            match s {
                Some(s) if (MIN_SPEED..=MAX_SPEED).contains(&s) => {
                    out.insert("speed".into(), DrawValue::Int(s));
                }
                _ => {
                    return Err(format!(
                        "speed must be slow, normal, fast or {MIN_SPEED}-{MAX_SPEED}"
                    ));
                }
            }
        } else {
            return Err(format!("unknown {verb} option {}", repr(o)));
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ parser

/// Parse one draw line (after the caller extracted `verb` and `rest`),
/// or return `None` for prose (`"Label the field"`, `"Step 1: open it"`).
pub fn parse(
    verb: &str,
    verb_word: &str,
    rest: &str,
    raw: &str,
    index: i64,
    bounds: DrawBounds,
    elements: Option<&DrawElements>,
) -> Option<DrawParsed> {
    let prose_ok = verb_word
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase());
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
        let mut c = DrawCommand::new("clear", DrawArgs::new(), "clear", index);
        if raw != "clear" {
            c.source = Some(raw.to_string());
        }
        return Some(DrawParsed::Command(c));
    }
    let mut toks = match tokens(rest) {
        Ok(t) => t,
        Err(e) => return bad(e.into()),
    };
    if verb == "answer" && toks.first().is_some_and(|t| t.starts_with(':')) {
        toks[0] = toks[0][1..].to_string();
        if toks[0].is_empty() {
            toks.remove(0);
        }
    }
    let mut starts = toks.first().is_some_and(|first| {
        !first.is_empty()
            && (number(first).is_some()
                || parse_elem(first).is_some()
                || quoted(first)
                || (verb == "erase" && first.starts_with('@')))
    });
    if verb == "answer" && !toks.is_empty() && !starts && !prose_ok {
        // `answer The menu is at the top` (lowercase verb): the rest is the text.
        let body = strip(rest.trim_start_matches(':')).replace('"', "\\\"");
        toks = vec![format!("\"{body}\"")];
        starts = true;
    }
    if !starts {
        return None;
    }
    let first = toks.first().map(String::as_str).unwrap_or("");
    let mut a = DrawArgs::new();
    let mut i = 0;
    let mut element = None;
    let mut nums: Vec<i64> = vec![];
    if verb == "step" {
        let Some(k) = number(first) else {
            return bad(needs("step").into());
        };
        if !(1..=MAX_STEP).contains(&k) {
            return bad(format!("step number must be 1-{MAX_STEP}"));
        }
        a.insert("n".into(), DrawValue::Int(k));
        i = 1;
    }
    if let Some(el_num) = toks.get(i).and_then(|t| parse_elem(t)) {
        if !ELEMENT_SHAPES.contains(&verb) {
            return bad(format!("{verb} takes coordinates, not #N"));
        }
        element = Some(el_num);
        i += 1;
    } else {
        while let Some(v) = toks.get(i).and_then(|t| number(t)) {
            nums.push(v);
            i += 1;
        }
    }
    let mut text_arg = None;
    if i < toks.len() && quoted(&toks[i]) {
        match draw_text(&toks[i], verb) {
            Ok(t) => text_arg = Some(t),
            Err(e) => return bad(e),
        }
        if !LABELED.contains(&verb) && !NEEDS_TEXT.contains(&verb) {
            return bad(format!("{verb} takes no text"));
        }
        i += 1;
    }
    let opts = match options(verb, &toks[i..]) {
        Ok(o) => o,
        Err(e) => return bad(e),
    };
    if NEEDS_TEXT.contains(&verb) && text_arg.is_none() {
        return bad(needs(verb).into());
    }
    let (w, h) = (bounds.width, bounds.height);
    let inside = |x: i64, y: i64| bounds.contains(x, y);
    let kind;
    if let Some(element) = element {
        let Some(elements) = elements else {
            return bad("no element table this turn; use coordinates".into());
        };
        let el = match elements.get(element) {
            Some(el @ DrawValue::Object(_)) => el.clone(),
            _ => return bad(format!("no element #{element} in the table")),
        };
        a.insert("el".into(), DrawValue::Int(element));
        a.insert("element".into(), el);
        a.insert("table".into(), elements.table.clone());
        kind = format!("el_{verb}");
    } else {
        kind = verb.to_string();
        let n = nums.len();
        if let Some(c) = num_count(verb) {
            if n != c {
                return bad(needs(verb).into());
            }
        } else if verb == "step" {
            if n != 2 {
                return bad(needs("step").into());
            }
        } else if verb == "stroke" {
            if n % 2 != 0 || !(4..=2 * MAX_STROKE_POINTS).contains(&n) {
                return bad(needs("stroke").into());
            }
        } else if verb == "pen" || verb == "marker" {
            if n % 2 != 0 || !(4..=2 + 2 * MAX_INK_MOVES).contains(&n) {
                return bad(format!(
                    "{verb} needs X Y then 1-{MAX_INK_MOVES} moves DX DY"
                ));
            }
        } else if verb == "erase" {
            if n == 0 && opts.contains_key("id") && opts.len() == 1 {
            } else if n != 4 || !opts.is_empty() {
                return bad(needs("erase").into());
            }
        } else if verb == "answer" && n != 0 && n != 2 {
            return bad(needs("answer").into());
        }

        if ["box", "highlight", "ellipse"].contains(&verb) || verb == "erase" && n == 4 {
            let (x, y, bw, bh) = (nums[0], nums[1], nums[2], nums[3]);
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
            a.insert("x".into(), DrawValue::Int(x));
            a.insert("y".into(), DrawValue::Int(y));
            a.insert("w".into(), DrawValue::Int(bw));
            a.insert("h".into(), DrawValue::Int(bh));
        } else if verb == "circle" {
            let (x, y, rr) = (nums[0], nums[1], nums[2]);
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
            a.insert("x".into(), DrawValue::Int(x));
            a.insert("y".into(), DrawValue::Int(y));
            a.insert("r".into(), DrawValue::Int(rr));
        } else if verb == "line" || verb == "arrow" {
            let (x1, y1, x2, y2) = (nums[0], nums[1], nums[2], nums[3]);
            if !(inside(x1, y1) && inside(x2, y2)) {
                return bad(format!("{verb} point outside screenshot"));
            }
            if (x1, y1) == (x2, y2) {
                return bad(format!("{verb} needs two different points"));
            }
            a.insert("x1".into(), DrawValue::Int(x1));
            a.insert("y1".into(), DrawValue::Int(y1));
            a.insert("x2".into(), DrawValue::Int(x2));
            a.insert("y2".into(), DrawValue::Int(y2));
        } else if verb == "stroke" {
            let pts: Vec<[i64; 2]> = nums.chunks(2).map(|p| [p[0], p[1]]).collect();
            if !pts.iter().all(|p| inside(p[0], p[1])) {
                return bad("stroke point outside screenshot".into());
            }
            a.insert("pts".into(), DrawValue::from(pts));
        } else if verb == "pen" || verb == "marker" {
            let (x, y) = (nums[0], nums[1]);
            let moves: Vec<[i64; 2]> = nums[2..].chunks(2).map(|p| [p[0], p[1]]).collect();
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
            a.insert("x".into(), DrawValue::Int(x));
            a.insert("y".into(), DrawValue::Int(y));
            a.insert("moves".into(), DrawValue::from(moves));
        } else if n == 2 {
            let (x, y) = (nums[0], nums[1]);
            if !inside(x, y) {
                return bad(format!("{verb} {x},{y} outside screenshot"));
            }
            a.insert("x".into(), DrawValue::Int(x));
            a.insert("y".into(), DrawValue::Int(y));
        }
    }
    if let Some(t) = text_arg {
        let key = if NEEDS_TEXT.contains(&verb) {
            "text"
        } else {
            "label"
        };
        a.insert(key.into(), DrawValue::Str(t));
    }
    a.extend(opts);
    let mut cmd = DrawCommand {
        verb: kind,
        args: a,
        raw: String::new(),
        index,
        source: None,
    };
    cmd.raw = format_line(&cmd);
    if cmd.raw != raw {
        cmd.source = Some(raw.to_string());
    }
    Some(DrawParsed::Command(cmd))
}

fn clean_line(line: &str) -> String {
    let normalized;
    let src = if line.contains(['“', '”', '„', '‘', '’']) {
        normalized = line
            .chars()
            .map(|c| match c {
                '“' | '”' | '„' => '"',
                '‘' | '’' => '\'',
                c => c,
            })
            .collect::<String>();
        normalized.as_str()
    } else {
        line
    };
    let p = patterns();
    let mut s = strip(src);
    if let Some(m) = p.prefix.find(s) {
        s = &s[m.end()..];
    }
    let s = strip(s.trim_end_matches('`'));
    let mut caps = p.call.create_captures();
    p.call.captures(s, &mut caps);
    if caps.is_match() {
        let g1 = caps.get_group(1).map(|sp| &s[sp.range()]).unwrap_or("");
        let g2 = caps.get_group(2).map(|sp| &s[sp.range()]).unwrap_or("");
        let mut out = String::with_capacity(g1.len() + 1 + g2.len());
        out.push_str(g1);
        out.push(' ');
        out.push_str(g2);
        return out;
    }
    s.to_string()
}

/// Convenience entry point that cleans a raw model line (smart quotes, list
/// bullets, backticks, `verb(...)` call syntax, optional `ink <shape>` prefix,
/// and [`DRAW_ALIASES`]) and parses it as a drawing command.
///
/// Returns `None` for blank lines, comments (`#`, `//`), prose, or non-draw verbs.
pub fn parse_draw_line(
    line: &str,
    bounds: DrawBounds,
    index: i64,
    elements: Option<&DrawElements>,
) -> Option<DrawParsed> {
    let s = clean_line(line);
    if s.is_empty() || s.starts_with('#') || s.starts_with("//") {
        return None;
    }
    let p = patterns();
    let mut caps = p.verb.create_captures();
    p.verb.captures(&s, &mut caps);
    if !caps.is_match() {
        return None;
    }
    let verb_word = caps.get_group(1).map(|sp| &s[sp.range()]).unwrap_or("");
    let mut verb = alias(&verb_word.to_ascii_lowercase());
    let mut rest = caps
        .get_group(2)
        .map(|sp| strip(&s[sp.range()]))
        .unwrap_or("");

    if verb == "ink" {
        let mut sub_caps = p.verb.create_captures();
        p.verb.captures(rest, &mut sub_caps);
        let sub_verb = if sub_caps.is_match() {
            sub_caps
                .get_group(1)
                .map(|sp| alias(&lower(&rest[sp.range()])))
                .unwrap_or_default()
        } else {
            String::new()
        };
        if !is_draw_verb(&sub_verb) {
            return if verb_word
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
            {
                None
            } else {
                rejected(
                    &s,
                    "ink needs a shape: box, circle, arrow, line, pen, clear...",
                    index,
                )
            };
        }
        let new_rest = sub_caps
            .get_group(2)
            .map(|sp| strip(&rest[sp.range()]))
            .unwrap_or("");
        verb = sub_verb;
        rest = new_rest;
    }

    if !is_draw_verb(&verb) {
        return None;
    }
    parse(&verb, verb_word, rest, &s, index, bounds, elements)
}

// ------------------------------------------------------------------ formatting & projection

fn truthy(v: Option<&DrawValue>) -> bool {
    v.is_some_and(DrawValue::is_truthy)
}

/// Canonical text of a draw line (what the client overlay parses).
#[must_use]
pub fn format_line(cmd: &DrawCommand) -> String {
    let a = &cmd.args;
    let verb = base_verb(&cmd.verb);
    let mut out = String::with_capacity(64);
    out.push_str(verb);
    let push_val = |out: &mut String, k: &str| {
        out.push(' ');
        if let Some(v) = a.get(k) {
            v.write_show(out);
        }
    };
    if verb == "step" {
        push_val(&mut out, "n");
    }
    if a.contains_key("el") {
        out.push_str(" #");
        if let Some(v) = a.get("el") {
            v.write_show(&mut out);
        }
    } else if ["box", "highlight", "ellipse", "erase"].contains(&verb) && a.contains_key("w") {
        for k in ["x", "y", "w", "h"] {
            push_val(&mut out, k);
        }
    } else if verb == "circle" {
        for k in ["x", "y", "r"] {
            push_val(&mut out, k);
        }
    } else if verb == "line" || verb == "arrow" {
        for k in ["x1", "y1", "x2", "y2"] {
            push_val(&mut out, k);
        }
    } else if verb == "stroke" {
        for p in a
            .get("pts")
            .and_then(DrawValue::as_array)
            .into_iter()
            .flatten()
        {
            for v in p.as_array().into_iter().flatten() {
                out.push(' ');
                v.write_show(&mut out);
            }
        }
    } else if verb == "pen" || verb == "marker" {
        push_val(&mut out, "x");
        push_val(&mut out, "y");
        for m in a
            .get("moves")
            .and_then(DrawValue::as_array)
            .into_iter()
            .flatten()
        {
            for v in m.as_array().into_iter().flatten() {
                out.push(' ');
                v.write_show(&mut out);
            }
        }
    } else if a.contains_key("x") {
        push_val(&mut out, "x");
        push_val(&mut out, "y");
    }
    for key in ["label", "text"] {
        if let Some(v) = a.get(key)
            && v.is_truthy()
        {
            out.push(' ');
            if let Some(s) = v.as_str() {
                write_quote(&mut out, s);
            } else {
                write_quote(&mut out, &v.show());
            }
        }
    }
    if a.contains_key("id") {
        out.push_str(" @");
        if let Some(v) = a.get("id") {
            v.write_show(&mut out);
        }
    }
    for key in ["color", "icon", "width", "speed"] {
        if let Some(v) = a.get(key) {
            out.push(' ');
            out.push_str(key);
            out.push('=');
            v.write_show(&mut out);
        }
    }
    if truthy(a.get("straight")) {
        out.push_str(" straight");
    }
    if truthy(a.get("keep")) {
        out.push_str(" keep");
    }
    out
}

/// 0–1000 grid coordinate -> `[0, size - 1]` pixels (Gemini computer-use rule).
#[must_use]
pub fn grid_to_px(value: i64, size: i64) -> i64 {
    let v = value.clamp(0, GRID - 1);
    ((v as f64 / GRID as f64 * size as f64) as i64)
        .min(size - 1)
        .max(0)
}

/// A width, height, or radius on the 0–1000 grid -> pixels, at least `1`.
#[must_use]
pub fn grid_len_to_px(value: i64, size: i64) -> i64 {
    round_ties_even(value.clamp(0, GRID) as f64 / GRID as f64 * size as f64).max(1)
}

fn int_arg(a: &DrawArgs, k: &str) -> i64 {
    a.get(k).and_then(DrawValue::as_i64).unwrap_or(0)
}

/// Project a draw line written on the 0–1000 grid into frame pixels.
#[must_use]
pub fn to_frame(cmd: DrawCommand, width: i64, height: i64) -> DrawParsed {
    if !is_draw_verb(&cmd.verb) {
        return DrawParsed::Command(cmd); // element shapes carry no coordinates
    }
    let (orig_gx, orig_gy) = (int_arg(&cmd.args, "x"), int_arg(&cmd.args, "y"));
    let mut a = cmd.args;
    for (kx, ky) in [("x", "y"), ("x1", "y1"), ("x2", "y2")] {
        if a.contains_key(kx) {
            let (x, y) = (int_arg(&a, kx), int_arg(&a, ky));
            a.insert(kx.into(), DrawValue::Int(grid_to_px(x, width)));
            a.insert(ky.into(), DrawValue::Int(grid_to_px(y, height)));
        }
    }
    if (cmd.verb == "line" || cmd.verb == "arrow")
        && (int_arg(&a, "x1"), int_arg(&a, "y1")) == (int_arg(&a, "x2"), int_arg(&a, "y2"))
    {
        return DrawParsed::Rejected(DrawRejected {
            raw: cmd.source.unwrap_or(cmd.raw),
            reason: format!("{} needs two different points in pixels", cmd.verb),
            index: cmd.index,
        });
    }
    if a.contains_key("w") {
        let w = grid_len_to_px(int_arg(&a, "w"), width).min(width - int_arg(&a, "x"));
        let h = grid_len_to_px(int_arg(&a, "h"), height).min(height - int_arg(&a, "y"));
        a.insert("w".into(), DrawValue::Int(w));
        a.insert("h".into(), DrawValue::Int(h));
    }
    if a.contains_key("r") {
        let r = grid_len_to_px(
            int_arg(&a, "r"),
            round_ties_even((width + height) as f64 / 2.0),
        );
        a.insert("r".into(), DrawValue::Int(r));
    }
    if let Some(pts) = pairs_arg(&a, "pts") {
        let px: Vec<[i64; 2]> = pts
            .iter()
            .map(|p| [grid_to_px(p[0], width), grid_to_px(p[1], height)])
            .collect();
        a.insert("pts".into(), DrawValue::from(px));
    }
    if let Some(moves) = pairs_arg(&a, "moves") {
        let (mut gx, mut gy) = (orig_gx, orig_gy);
        let (mut x, mut y) = (int_arg(&a, "x"), int_arg(&a, "y"));
        let mut out = Vec::with_capacity(moves.len());
        for m in &moves {
            gx += m[0];
            gy += m[1];
            let (nx, ny) = (grid_to_px(gx, width), grid_to_px(gy, height));
            out.push([nx - x, ny - y]);
            (x, y) = (nx, ny);
        }
        if !out.iter().any(|m| m[0] != 0 || m[1] != 0) {
            return DrawParsed::Rejected(DrawRejected {
                raw: cmd.source.unwrap_or(cmd.raw),
                reason: format!("{} needs a path longer than one pixel", cmd.verb),
                index: cmd.index,
            });
        }
        a.insert("moves".into(), DrawValue::from(out));
    }
    let mut out = DrawCommand {
        verb: cmd.verb,
        args: a,
        raw: String::new(),
        index: cmd.index,
        source: Some(cmd.source.unwrap_or(cmd.raw)),
    };
    out.raw = format_line(&out);
    DrawParsed::Command(out)
}

// ------------------------------------------------------------------ budget

/// What the brain lets a model draw before any line reaches the client:
/// `per_turn` draw lines in one model turn, `per_window` in any `window_s`
/// seconds (a stuck model cannot flood), `max_kept` kept drawings at once
/// (`clear` and `erase` free them), and `answers_per_turn` answer cards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawBudget {
    pub per_turn: i64,
    pub per_window: i64,
    pub window_s: f64,
    pub max_kept: i64,
    pub answers_per_turn: i64,
    pub times: Vec<f64>,
    pub turn_count: i64,
    pub turn_answers: i64,
    /// Named kept drawings (a set: order does not matter).
    pub kept: BTreeSet<String>,
    pub kept_anonymous: i64,
}

impl Default for DrawBudget {
    fn default() -> Self {
        Self {
            per_turn: 12,
            per_window: 24,
            window_s: 10.0,
            max_kept: 8,
            answers_per_turn: 2,
            times: vec![],
            turn_count: 0,
            turn_answers: 0,
            kept: BTreeSet::new(),
            kept_anonymous: 0,
        }
    }
}

fn id_of(args: &DrawArgs) -> Option<&str> {
    args.get("id").and_then(DrawValue::as_str)
}

impl DrawBudget {
    pub fn new_turn(&mut self) {
        self.turn_count = 0;
        self.turn_answers = 0;
    }

    /// Returns `None` when the line may go out (and counts it), or `Some(reason)`
    /// explaining why the budget refused it.
    pub fn check(&mut self, verb: &str, args: &DrawArgs, now: f64) -> Option<String> {
        let verb = base_verb(verb);
        if verb == "clear" {
            self.kept.clear();
            self.kept_anonymous = 0;
            return None;
        }
        if verb == "erase" {
            if let Some(id) = id_of(args) {
                self.kept.remove(id);
            }
            return None;
        }
        let window = self.window_s;
        self.times.retain(|t| now - t < window);
        if self.turn_count >= self.per_turn {
            return Some(format!(
                "too many drawings this turn (at most {}); clear or erase first",
                self.per_turn
            ));
        }
        if self.times.len() as i64 >= self.per_window {
            return Some(format!(
                "drawing too fast (at most {} in {:.0} s)",
                self.per_window, self.window_s
            ));
        }
        if verb == "answer" && self.turn_answers >= self.answers_per_turn {
            return Some(format!(
                "at most {} answer cards per turn",
                self.answers_per_turn
            ));
        }
        let name = id_of(args).filter(|n| !n.is_empty());
        if truthy(args.get("keep")) {
            let known = name.is_some_and(|n| self.kept.contains(n));
            if !known && self.kept.len() as i64 + self.kept_anonymous >= self.max_kept {
                return Some(format!(
                    "at most {} kept drawings; erase or clear first",
                    self.max_kept
                ));
            }
            match name {
                Some(n) => {
                    if !known {
                        self.kept.insert(n.to_string());
                    }
                }
                None => self.kept_anonymous += 1,
            }
        } else if let Some(n) = name {
            self.kept.remove(n); // redrawn without keep: it fades now
        }
        self.turn_count += 1;
        self.turn_answers += i64::from(verb == "answer");
        self.times.push(now);
        None
    }

    /// The user wiped the drawings; nothing is kept any more.
    pub fn cleared(&mut self) {
        self.kept.clear();
        self.kept_anonymous = 0;
    }

    /// A kept line counted by [`check`](Self::check) never stayed on screen
    /// (the gate or client refused it); its kept slot is free again.
    pub fn release(&mut self, verb: &str, args: &DrawArgs) {
        if !truthy(args.get("keep")) || matches!(base_verb(verb), "clear" | "erase") {
            return;
        }
        match id_of(args).filter(|n| !n.is_empty()) {
            Some(n) => {
                self.kept.remove(n);
            }
            None if self.kept_anonymous > 0 => self.kept_anonymous -= 1,
            None => {}
        }
    }

    /// Named drawings free their kept slot; an empty list frees one unnamed slot.
    pub fn dismissed(&mut self, ids: &[String]) {
        if !ids.is_empty() {
            for id in ids {
                self.kept.remove(id);
            }
        } else if self.kept_anonymous > 0 {
            self.kept_anonymous -= 1;
        }
    }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_elements() -> DrawElements {
        let mut el = BTreeMap::new();
        el.insert("title".into(), DrawValue::from("Submit"));
        el.insert("role".into(), DrawValue::from("button"));
        let mut items = BTreeMap::new();
        items.insert(1, DrawValue::Object(el));
        DrawElements::new(DrawValue::from("t1"), items)
    }

    fn bounds_1000() -> DrawBounds {
        DrawBounds::new(1000, 1000)
    }

    #[test]
    fn verbs_aliases_and_base_verb() {
        assert!(is_draw_verb("box"));
        assert!(is_draw_verb("arrow"));
        assert!(is_draw_verb("circle"));
        assert!(is_draw_verb("card"));
        assert!(is_draw_verb("clear"));
        assert!(!is_draw_verb("click"));
        assert!(!is_draw_verb("el_box"));

        assert!(is_any_draw_verb("el_box"));
        assert!(is_any_draw_verb("el_arrow"));
        assert!(is_any_draw_verb("el_card"));
        assert!(!is_any_draw_verb("el_line"));
        assert!(!is_any_draw_verb("el_stroke"));

        assert_eq!(alias("rect"), "box");
        assert_eq!(alias("rectangle"), "box");
        assert_eq!(alias("oval"), "ellipse");
        assert_eq!(alias("polyline"), "stroke");
        assert_eq!(alias("highlighter"), "marker");
        assert_eq!(alias("badge"), "step");
        assert_eq!(alias("eraser"), "erase");
        assert_eq!(alias("callout"), "card");
        assert_eq!(alias("arrow"), "arrow");

        assert_eq!(base_verb("el_box"), "box");
        assert_eq!(base_verb("el_card"), "card");
        assert_eq!(base_verb("el_line"), "el_line");
        assert_eq!(base_verb("circle"), "circle");
    }

    #[test]
    fn tokenizer_handles_quotes_commas_and_escapes() {
        assert_eq!(
            tokens(r#"10, 20, "hello \"world\"", @box1 color=red"#).unwrap(),
            vec!["10", "20", r#""hello \"world\"""#, "@box1", "color=red"]
        );
        assert_eq!(
            tokens("10,20,'single\\'s' keep").unwrap(),
            vec!["10", "20", "'single\\'s'", "keep"]
        );
        assert_eq!(tokens("\"unterminated"), Err("unterminated quoted string"));
        assert_eq!(
            tokens("\"bad\\\nescape\""),
            Err("unterminated quoted string")
        );
    }

    #[test]
    fn quote_and_unquote_roundtrip() {
        let original = "line 1\nline 2\t\"quoted\" \\slash";
        let q = quote(original);
        assert_eq!(q, r#""line 1\nline 2\t\"quoted\" \\slash""#);
        assert_eq!(unquote(&q), original);
        assert_eq!(unquote("  'it\\'s ok'  "), "it's ok");
        assert_eq!(unquote("plain"), "plain");
    }

    #[test]
    fn parse_box_circle_arrow_card_and_format_line() {
        let p = parse_draw_line(
            r#"rect 10 20 100 50 "Click here" @btn1 blue width=4 keep"#,
            bounds_1000(),
            0,
            None,
        )
        .unwrap();
        let cmd = p.as_command().expect("valid box");
        assert_eq!(cmd.verb, "box");
        assert_eq!(cmd.int("x"), 10);
        assert_eq!(cmd.int("y"), 20);
        assert_eq!(cmd.int("w"), 100);
        assert_eq!(cmd.int("h"), 50);
        assert_eq!(cmd.label(), Some("Click here"));
        assert_eq!(cmd.id(), Some("btn1"));
        assert_eq!(cmd.color(), Some("blue"));
        assert_eq!(cmd.width(), Some(4));
        assert!(cmd.keep());
        assert_eq!(
            cmd.raw,
            r#"box 10 20 100 50 "Click here" @btn1 color=blue width=4 keep"#
        );
        assert!(cmd.source.is_some());

        let c = parse_draw_line("circle 200 300 40 color=#FF8800", bounds_1000(), 1, None).unwrap();
        let cmd = c.as_command().expect("valid circle");
        assert_eq!(cmd.verb, "circle");
        assert_eq!(cmd.int("r"), 40);
        assert_eq!(cmd.color(), Some("#ff8800"));
        assert_eq!(cmd.raw, "circle 200 300 40 color=#ff8800");

        // Bare hex without `color=` is rejected just like Freefall's `options()`.
        let bare_hex =
            parse_draw_line("circle 200 300 40 #FF8800", bounds_1000(), 1, None).unwrap();
        assert_eq!(
            bare_hex.as_rejected().unwrap().reason,
            "unknown circle option '#FF8800'"
        );

        let a = parse_draw_line(
            r#"arrow(10, 20, 300, 400, "Go here", straight, colour=#112233CC, width=3)"#,
            bounds_1000(),
            2,
            None,
        )
        .unwrap();
        let cmd = a.as_command().expect("valid arrow");
        assert_eq!(cmd.verb, "arrow");
        assert!(cmd.straight());
        assert_eq!(cmd.color(), Some("#112233cc"));
        assert_eq!(
            cmd.raw,
            r#"arrow 10 20 300 400 "Go here" color=#112233cc width=3 straight"#
        );

        let card = parse_draw_line(
            r#"callout 50 60 "See [docs](https://example.com) and <https://a.test>" icon=star.fill keep"#,
            bounds_1000(),
            3,
            None,
        )
        .unwrap();
        let cmd = card.as_command().expect("valid card");
        assert_eq!(cmd.verb, "card");
        assert_eq!(cmd.text(), Some("See docs and https://a.test"));
        assert_eq!(cmd.icon(), Some("star.fill"));
        assert_eq!(
            cmd.raw,
            r#"card 50 60 "See docs and https://a.test" icon=star.fill keep"#
        );
    }

    #[test]
    fn parse_stroke_pen_marker_step_erase_clear_and_answer() {
        let s = parse_draw_line(
            "polyline 10 10 50 50 90 10 speed=fast width=5",
            bounds_1000(),
            0,
            None,
        )
        .unwrap();
        let cmd = s.as_command().expect("valid stroke");
        assert_eq!(cmd.verb, "stroke");
        assert_eq!(cmd.points(), Some(vec![[10, 10], [50, 50], [90, 10]]));
        assert_eq!(cmd.speed(), Some(1600));
        assert_eq!(cmd.raw, "stroke 10 10 50 50 90 10 width=5 speed=1600");

        let pen =
            parse_draw_line("pen 100 100 10 20 -5 15 speed=slow", bounds_1000(), 1, None).unwrap();
        let cmd = pen.as_command().expect("valid pen");
        assert_eq!(cmd.verb, "pen");
        assert_eq!(cmd.moves(), Some(vec![[10, 20], [-5, 15]]));
        assert_eq!(cmd.speed(), Some(300));
        assert_eq!(cmd.raw, "pen 100 100 10 20 -5 15 speed=300");

        let step = parse_draw_line(
            r#"badge 2 150 250 "Open menu" icon=1.circle"#,
            bounds_1000(),
            2,
            None,
        )
        .unwrap();
        let cmd = step.as_command().expect("valid step");
        assert_eq!(cmd.verb, "step");
        assert_eq!(cmd.int("n"), 2);
        assert_eq!(cmd.raw, r#"step 2 150 250 "Open menu" icon=1.circle"#);

        let e_id = parse_draw_line("erase @btn1", bounds_1000(), 3, None).unwrap();
        assert_eq!(e_id.as_command().unwrap().raw, "erase @btn1");

        let e_rect = parse_draw_line("eraser 10 20 30 40", bounds_1000(), 4, None).unwrap();
        assert_eq!(e_rect.as_command().unwrap().raw, "erase 10 20 30 40");

        let clr = parse_draw_line("ink clear", bounds_1000(), 5, None).unwrap();
        let cmd = clr.as_command().expect("valid clear");
        assert_eq!(cmd.verb, "clear");
        assert_eq!(cmd.raw, "clear");
        assert_eq!(cmd.source.as_deref(), Some("ink clear"));

        let ans_bare =
            parse_draw_line("answer: The file is on Desktop", bounds_1000(), 6, None).unwrap();
        let cmd = ans_bare.as_command().expect("bare answer");
        assert_eq!(cmd.verb, "answer");
        assert_eq!(cmd.text(), Some("The file is on Desktop"));
        assert_eq!(cmd.raw, r#"answer "The file is on Desktop""#);
    }

    #[test]
    fn element_anchored_shapes_and_errors() {
        let els = sample_elements();
        let p = parse_draw_line(
            r#"box #1 "Primary" color=green"#,
            bounds_1000(),
            0,
            Some(&els),
        )
        .unwrap();
        let cmd = p.as_command().expect("valid el_box");
        assert_eq!(cmd.verb, "el_box");
        assert_eq!(cmd.element_id(), Some(1));
        assert_eq!(cmd.raw, r#"box #1 "Primary" color=green"#);

        let step_el = parse_draw_line("step 3 #1", bounds_1000(), 1, Some(&els)).unwrap();
        let cmd = step_el.as_command().expect("valid el_step");
        assert_eq!(cmd.verb, "el_step");
        assert_eq!(cmd.raw, "step 3 #1");

        // Missing element table
        let no_table = parse_draw_line("box #1", bounds_1000(), 2, None).unwrap();
        assert_eq!(
            no_table.as_rejected().unwrap().reason,
            "no element table this turn; use coordinates"
        );

        // Unknown element id
        let missing = parse_draw_line("box #99", bounds_1000(), 3, Some(&els)).unwrap();
        assert_eq!(
            missing.as_rejected().unwrap().reason,
            "no element #99 in the table"
        );

        // Shape that does not allow #N
        let bad_shape = parse_draw_line("line #1", bounds_1000(), 4, Some(&els)).unwrap();
        assert_eq!(
            bad_shape.as_rejected().unwrap().reason,
            "line takes coordinates, not #N"
        );
    }

    #[test]
    fn prose_rejection_and_validation_rules() {
        // Capitalized prose returns None instead of Rejected
        assert!(parse_draw_line("Label the field carefully", bounds_1000(), 0, None).is_none());
        assert!(parse_draw_line("Step 1: open settings", bounds_1000(), 0, None).is_none());
        assert!(parse_draw_line("Clear the cache first", bounds_1000(), 0, None).is_none());
        assert!(parse_draw_line("Answer: see above", bounds_1000(), 0, None).is_none());

        // Bounds checks
        let oob = parse_draw_line("box 950 950 100 100", bounds_1000(), 1, None).unwrap();
        let oob_reason = &oob.as_rejected().unwrap().reason;
        assert!(oob_reason.contains("runs outside screenshot"));

        let same_pt = parse_draw_line("arrow 50 50 50 50", bounds_1000(), 2, None).unwrap();
        assert_eq!(
            same_pt.as_rejected().unwrap().reason,
            "arrow needs two different points"
        );

        let pen_oob = parse_draw_line("pen 990 10 20 0", bounds_1000(), 3, None).unwrap();
        let pen_reason = &pen_oob.as_rejected().unwrap().reason;
        assert!(pen_reason.contains("runs outside screenshot"));

        // Nearly invisible alpha
        let low_alpha =
            parse_draw_line("circle 100 100 20 color=#ff000020", bounds_1000(), 4, None).unwrap();
        let alpha_reason = &low_alpha.as_rejected().unwrap().reason;
        assert!(alpha_reason.contains("nearly invisible"));

        // Minimum allowed alpha (0x40) passes
        let min_alpha =
            parse_draw_line("circle 100 100 20 color=#ff000040", bounds_1000(), 4, None).unwrap();
        assert_eq!(min_alpha.as_command().unwrap().color(), Some("#ff000040"));

        // Refused Apple icons
        let bad_icon = parse_draw_line(
            r#"label 10 10 "hi" icon=apple.logo"#,
            bounds_1000(),
            5,
            None,
        )
        .unwrap();
        let icon_reason = &bad_icon.as_rejected().unwrap().reason;
        assert!(icon_reason.contains("not allowed"));

        // Option only valid on arrow
        let bad_straight =
            parse_draw_line("line 10 10 20 20 straight", bounds_1000(), 6, None).unwrap();
        let straight_reason = &bad_straight.as_rejected().unwrap().reason;
        assert!(straight_reason.contains("unknown line option"));

        // Floating-point coordinates round ties to even
        let rounded = parse_draw_line("circle 2.5 3.5 10.5", bounds_1000(), 7, None).unwrap();
        let cmd = rounded.as_command().expect("rounded circle");
        assert_eq!(cmd.int("x"), 2);
        assert_eq!(cmd.int("y"), 4);
        assert_eq!(cmd.int("r"), 10);

        // Card allows newlines/tabs, rejects control characters, and enforces MAX_CARD
        let multiline_card =
            parse_draw_line(r#"card 10 20 "Line 1\n\tLine 2""#, bounds_1000(), 8, None).unwrap();
        assert_eq!(
            multiline_card.as_command().unwrap().text(),
            Some("Line 1\n\tLine 2")
        );
        let ctrl_card = parse(
            "card",
            "card",
            "10 20 \"bad\x07bell\"",
            "card 10 20 \"bad\x07bell\"",
            9,
            bounds_1000(),
            None,
        )
        .unwrap();
        assert_eq!(
            ctrl_card.as_rejected().unwrap().reason,
            "card text has control characters"
        );

        // Text-forbidden shape rejects quoted text
        let line_text =
            parse_draw_line(r#"line 10 10 20 20 "nope""#, bounds_1000(), 10, None).unwrap();
        assert_eq!(
            line_text.as_rejected().unwrap().reason,
            "line takes no text"
        );

        // Erase rejects options on rect form and extra options on @id form
        let erase_bad = parse_draw_line("erase @a keep", bounds_1000(), 11, None).unwrap();
        assert_eq!(
            erase_bad.as_rejected().unwrap().reason,
            "erase needs @id or X Y W H"
        );
        let erase_rect_opt =
            parse_draw_line("erase 10 10 20 20 keep", bounds_1000(), 12, None).unwrap();
        assert_eq!(
            erase_rect_opt.as_rejected().unwrap().reason,
            "erase needs @id or X Y W H"
        );

        // Speed and width bounds
        let bad_width =
            parse_draw_line("box 10 10 20 20 width=25", bounds_1000(), 13, None).unwrap();
        assert_eq!(
            bad_width.as_rejected().unwrap().reason,
            "width must be 1-24"
        );
        let bad_speed = parse_draw_line("pen 10 10 5 5 speed=10", bounds_1000(), 14, None).unwrap();
        assert_eq!(
            bad_speed.as_rejected().unwrap().reason,
            "speed must be slow, normal, fast or 50-4000"
        );
    }

    #[test]
    fn secret_prompt_refusal_and_link_stripping() {
        assert!(asks_for_secret("Please enter your password now"));
        assert!(asks_for_secret("What's the 2FA code?"));
        assert!(asks_for_secret("Type your one-time code here"));
        assert!(!asks_for_secret("Click the password manager icon"));

        let secret_card = parse_draw_line(
            r#"card 100 100 "Please enter your verification code""#,
            bounds_1000(),
            0,
            None,
        )
        .unwrap();
        let secret_reason = &secret_card.as_rejected().unwrap().reason;
        assert!(secret_reason.contains("asks for a password or code"));

        assert_eq!(
            strip_links("Visit [OpenAI](https://openai.com) or <https://example.org/docs>."),
            "Visit OpenAI or https://example.org/docs."
        );
    }

    #[test]
    fn to_frame_projects_grid_coordinates_and_rejects_degenerate_shapes() {
        let b = DrawBounds::grid_1000();

        let p = parse_draw_line("box 500 250 100 200", b, 0, None).unwrap();
        let projected = to_frame(p.as_command().unwrap().clone(), 1920, 1080);
        let cmd = projected.as_command().expect("projected box");
        assert_eq!(cmd.int("x"), 960);
        assert_eq!(cmd.int("y"), 270);
        assert_eq!(cmd.int("w"), 192);
        assert_eq!(cmd.int("h"), 216);
        assert_eq!(cmd.raw, "box 960 270 192 216");
        assert_eq!(cmd.source.as_deref(), Some("box 500 250 100 200"));

        // Circle radius uses mean of width & height (round ties to even)
        let c = parse_draw_line("circle 500 500 100", b, 1, None).unwrap();
        let projected = to_frame(c.as_command().unwrap().clone(), 1000, 2000);
        let cmd = projected.as_command().expect("projected circle");
        assert_eq!(cmd.int("r"), 150);

        // Degenerate arrow collapses to same pixel on tiny frame
        let a = parse_draw_line("arrow 0 0 1 0", b, 2, None).unwrap();
        let projected = to_frame(a.as_command().unwrap().clone(), 100, 100);
        assert_eq!(
            projected.as_rejected().unwrap().reason,
            "arrow needs two different points in pixels"
        );

        // Degenerate pen path collapses to zero pixel movement
        let pen = parse_draw_line("pen 0 0 1 0", b, 3, None).unwrap();
        let projected = to_frame(pen.as_command().unwrap().clone(), 100, 100);
        assert_eq!(
            projected.as_rejected().unwrap().reason,
            "pen needs a path longer than one pixel"
        );

        // Element shapes pass through untouched
        let els = sample_elements();
        let el_cmd = parse_draw_line("box #1", b, 4, Some(&els)).unwrap();
        let original = el_cmd.as_command().unwrap().clone();
        let projected = to_frame(original.clone(), 1920, 1080);
        assert_eq!(projected.as_command(), Some(&original));
    }

    #[test]
    fn draw_budget_enforces_limits_and_releases_kept_slots() {
        let mut budget = DrawBudget {
            per_turn: 3,
            per_window: 4,
            window_s: 10.0,
            max_kept: 2,
            answers_per_turn: 1,
            ..DrawBudget::default()
        };

        let mut kept_a = DrawArgs::new();
        kept_a.insert("id".into(), DrawValue::from("a"));
        kept_a.insert("keep".into(), DrawValue::Bool(true));

        let mut kept_anon = DrawArgs::new();
        kept_anon.insert("keep".into(), DrawValue::Bool(true));

        let mut kept_b = DrawArgs::new();
        kept_b.insert("id".into(), DrawValue::from("b"));
        kept_b.insert("keep".into(), DrawValue::Bool(true));

        assert_eq!(budget.check("box", &kept_a, 1.0), None);
        // Redrawing an already-known kept id does not consume another kept slot.
        assert_eq!(budget.check("box", &kept_a, 1.5), None);
        assert_eq!(budget.check("circle", &kept_anon, 2.0), None);

        // Exceeds per_turn (3)
        assert!(budget.check("box", &DrawArgs::new(), 2.5).is_some());

        budget.new_turn();
        // Exceeds max_kept (2: "a" + 1 anon)
        assert!(budget.check("box", &kept_b, 3.0).is_some());

        // Erase frees named kept slot "a"
        let mut erase_a = DrawArgs::new();
        erase_a.insert("id".into(), DrawValue::from("a"));
        assert_eq!(budget.check("erase", &erase_a, 3.1), None);
        assert_eq!(budget.check("box", &kept_b, 3.2), None);

        // Release frees "b" if client refused it
        budget.release("box", &kept_b);
        assert!(!budget.kept.contains("b"));

        // Dismissed with empty slice frees one anonymous kept slot
        budget.dismissed(&[]);
        assert_eq!(budget.kept_anonymous, 0);

        // Sliding window expired at t = 15.0; test answer limit
        budget.new_turn();
        assert_eq!(budget.check("answer", &DrawArgs::new(), 15.0), None);
        assert!(budget.check("answer", &DrawArgs::new(), 15.1).is_some());

        // Clear resets all kept drawings
        budget.cleared();
        assert!(budget.kept.is_empty());
        assert_eq!(budget.kept_anonymous, 0);
    }
}
