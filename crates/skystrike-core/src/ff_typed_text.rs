//! Typed-text redaction and scrubbing engine (clean-room Rust port of Freefall's `typed_text.py`).
//!
//! Typed text never reaches a file or a log: only its character length and a kind.
//!
//! Every log, run event, task note, or console stream goes through [`scrub`] (or a dedicated
//! [`TypedTextScrubber`]) first. Scrubbing replaces:
//!
//! 1. The text of every quoted `type` / `write` line anywhere in a string
//!    (`type "..."`, `type #N "..."`, `write: “...”`, including unterminated quotes and refused lines),
//! 2. Unquoted `type` / `write` lines (`type x`, `type: x`, `type #3 x`, `- write hi`) where a
//!    command line stands (start of line after optional bullet/quote prefix, after `": "`, or after
//!    `"  "`), and
//! 3. Every value remembered via [`remember`] (up to [`MAX_VALUES`] most recent values in memory),
//!    wherever it appears — with values shorter than [`MIN_VALUE_CHARS`] scrubbed only inside
//!    `type`/`write` lines, and values shorter than [`WORD_ONLY_BELOW`] scrubbed only as whole words.
//!
//! Each redacted value is replaced with `[typed N chars: kind]` (or `[typed 1 char: kind]`), where
//! `kind` is [`TypedKind::CardNumber`] for 13–19 digits passing the Luhn checksum, or the strongest
//! remembered/hinted [`TypedKind`] otherwise.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{self, Write};
use std::sync::{Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};

/// Maximum number of distinct typed values kept in memory (oldest evicted first).
pub const MAX_VALUES: usize = 512;

/// Values shorter than this (in Unicode scalar values) are scrubbed only inside `type`/`write`
/// lines, never globally, so short tokens like `"ok"` or `"42"` do not corrupt ordinary text.
pub const MIN_VALUE_CHARS: usize = 3;

/// Values shorter than this (in Unicode scalar values) are scrubbed only on whole-word boundaries
/// so a typed `"done"` does not eat the middle of `"undone"`. Longer values are scrubbed anywhere.
pub const WORD_ONLY_BELOW: usize = 6;

/// Sensitivity classification of a typed value, ordered weakest to strongest.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum TypedKind {
    /// Ordinary typed text.
    #[default]
    #[serde(rename = "text")]
    Text,
    /// Value flagged by a payment rule (e.g. CVV, billing field).
    #[serde(rename = "payment")]
    Payment,
    /// Value flagged by a credential rule (e.g. username, API key).
    #[serde(rename = "credential")]
    Credential,
    /// Value typed into a password / secure field.
    #[serde(rename = "password")]
    Password,
    /// 13–19 digits passing the Luhn card checksum.
    #[serde(rename = "card number")]
    CardNumber,
}

impl TypedKind {
    /// All kinds in ascending strength order (weakest first).
    pub const ALL: [Self; 5] = [
        Self::Text,
        Self::Payment,
        Self::Credential,
        Self::Password,
        Self::CardNumber,
    ];

    /// Canonical wire/placeholder label for this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Payment => "payment",
            Self::Credential => "credential",
            Self::Password => "password",
            Self::CardNumber => "card number",
        }
    }

    /// Parses a kind name, falling back to [`TypedKind::Text`] for unrecognized names.
    #[must_use]
    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "payment" => Self::Payment,
            "credential" => Self::Credential,
            "password" => Self::Password,
            "card number" => Self::CardNumber,
            _ => Self::Text,
        }
    }
}

impl fmt::Display for TypedKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns `true` if `digits` is non-empty, contains only ASCII digits, and passes the Luhn
/// checksum.
#[must_use]
pub fn is_valid_luhn(digits: &str) -> bool {
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut total: u32 = 0;
    for (i, b) in digits.bytes().rev().enumerate() {
        let mut d = u32::from(b - b'0');
        if i % 2 == 1 {
            d = if d > 4 { d * 2 - 9 } else { d * 2 };
        }
        total += d;
    }
    total % 10 == 0
}

/// Determines the kind a placeholder names: [`TypedKind::CardNumber`] if `value` has the shape of
/// a Luhn-valid 13–19 digit card number (ignoring whitespace and hyphens), otherwise `hint`.
#[must_use]
pub fn kind_of(value: &str, hint: TypedKind) -> TypedKind {
    let mut digits = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_whitespace() || ch == '-' {
            continue;
        }
        if !ch.is_ascii_digit() {
            return hint;
        }
        digits.push(ch);
    }
    if (13..=19).contains(&digits.len()) && is_valid_luhn(&digits) {
        TypedKind::CardNumber
    } else {
        hint
    }
}

/// Convenience wrapper around [`kind_of`] that accepts a string hint.
#[must_use]
pub fn kind_of_str(value: &str, hint: &str) -> TypedKind {
    kind_of(value, TypedKind::from_str_lossy(hint))
}

/// Formats the redaction placeholder for `value` with an explicit `kind`.
///
/// Examples:
/// - `format_placeholder("hunter2", TypedKind::Text)` -> `"[typed 7 chars: text]"`
/// - `format_placeholder("x", TypedKind::Text)` -> `"[typed 1 char: text]"`
#[must_use]
pub fn format_placeholder(value: &str, kind: TypedKind) -> String {
    let n = value.chars().count();
    let unit = if n == 1 { "char" } else { "chars" };
    format!("[typed {n} {unit}: {kind}]")
}

/// Returns `true` if `s` is already an exact redaction placeholder matching
/// `\[typed \d+ chars?: [a-z ]+\]`.
#[must_use]
pub fn is_placeholder(s: &str) -> bool {
    let Some(inner) = s.strip_prefix("[typed ").and_then(|r| r.strip_suffix(']')) else {
        return false;
    };
    let bytes = inner.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == 0 {
        return false;
    }
    let rest = &inner[idx..];
    let kind_part = if let Some(r) = rest.strip_prefix(" chars: ") {
        r
    } else if let Some(r) = rest.strip_prefix(" char: ") {
        r
    } else {
        return false;
    };
    !kind_part.is_empty()
        && kind_part
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b' ')
}

/// A structured value (JSON-like tree) that can be recursively scrubbed via
/// [`TypedTextScrubber::scrub_value`] or [`scrub_value`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ScrubValue {
    /// Null / unit value.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed integer value.
    Int(i64),
    /// Floating-point value.
    Float(f64),
    /// String value (scrubbed unless under a kept object key).
    String(String),
    /// Sequence of nested values.
    Array(Vec<ScrubValue>),
    /// Key-value mapping (keys are preserved verbatim; values of keys in `keep` are untouched).
    Object(BTreeMap<String, ScrubValue>),
}

impl From<&str> for ScrubValue {
    fn from(s: &str) -> Self {
        Self::String(s.to_owned())
    }
}

impl From<String> for ScrubValue {
    fn from(s: String) -> Self {
        Self::String(s)
    }
}

impl From<i64> for ScrubValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<bool> for ScrubValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

#[derive(Debug, Clone)]
struct CompiledNeedle {
    value: String,
    word_only: bool,
}

#[derive(Debug)]
struct ScrubberState {
    max_values: usize,
    /// Insertion-ordered (oldest at front, newest at back) remembered values and their strongest
    /// kind.
    values: VecDeque<(String, TypedKind)>,
    /// Cached needles for global replacement, sorted longest (by char count) first.
    /// `None` when invalidated by `remember` or `forget_all`.
    needles: Option<CompiledNeedles>,
}

#[derive(Debug, Clone)]
struct CompiledNeedles {
    /// Needles bucketed by their first UTF-8 byte, each bucket sorted longest-first.
    buckets: Vec<Vec<CompiledNeedle>>,
    /// Fast check whether there are any global needles at all.
    has_any: bool,
}

impl CompiledNeedles {
    fn build(values: &VecDeque<(String, TypedKind)>) -> Self {
        let mut eligible: Vec<(&str, usize)> = values
            .iter()
            .filter_map(|(v, _)| {
                let char_len = v.chars().count();
                (char_len >= MIN_VALUE_CHARS).then_some((v.as_str(), char_len))
            })
            .collect();

        if eligible.is_empty() {
            return Self {
                buckets: Vec::new(),
                has_any: false,
            };
        }

        // Longest first (by Unicode char count, matching Python `sorted(..., key=len, reverse=True)`),
        // so a value containing a shorter one is replaced whole.
        eligible.sort_by_key(|a| std::cmp::Reverse(a.1));

        let mut buckets: Vec<Vec<CompiledNeedle>> = vec![Vec::new(); 256];
        for (v, char_len) in eligible {
            if let Some(&first_byte) = v.as_bytes().first() {
                buckets[usize::from(first_byte)].push(CompiledNeedle {
                    value: v.to_owned(),
                    word_only: char_len < WORD_ONLY_BELOW,
                });
            }
        }

        Self {
            buckets,
            has_any: true,
        }
    }
}

/// Thread-safe, in-memory typed-text scrubber.
///
/// Holds up to `max_values` (default [`MAX_VALUES`]) recently typed values in process memory only
/// and scrubs them from strings, structured values, and `Write` streams.
#[derive(Debug)]
pub struct TypedTextScrubber {
    state: Mutex<ScrubberState>,
}

impl Default for TypedTextScrubber {
    fn default() -> Self {
        Self::new()
    }
}

impl TypedTextScrubber {
    /// Creates a new scrubber with capacity [`MAX_VALUES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_values(MAX_VALUES)
    }

    /// Creates a new scrubber with a custom maximum number of remembered values.
    #[must_use]
    pub fn with_max_values(max_values: usize) -> Self {
        Self {
            state: Mutex::new(ScrubberState {
                max_values,
                values: VecDeque::new(),
                needles: None,
            }),
        }
    }

    /// Remembers `value` so it will be scrubbed from all subsequent outputs.
    ///
    /// A stronger [`TypedKind`] (e.g. [`TypedKind::Password`]) replaces a weaker one (e.g.
    /// [`TypedKind::Text`]) for the same value, never the reverse. Re-remembering refreshes the
    /// value's recency for LRU eviction. Empty strings are ignored.
    pub fn remember(&self, value: &str, kind: TypedKind) {
        if value.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut effective_kind = kind;
        if let Some(pos) = guard.values.iter().position(|(v, _)| v == value)
            && let Some((_, old_kind)) = guard.values.remove(pos)
            && old_kind > effective_kind
        {
            effective_kind = old_kind;
        }
        if guard.max_values > 0 {
            guard.values.push_back((value.to_owned(), effective_kind));
            while guard.values.len() > guard.max_values {
                guard.values.pop_front();
            }
        }
        guard.needles = None;
    }

    /// Drops every remembered value (primarily for tests or session teardown).
    pub fn forget_all(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.values.clear();
        guard.needles = None;
    }

    /// Returns the number of currently remembered distinct values.
    #[must_use]
    pub fn remembered_count(&self) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.values.len()
    }

    /// Resolves the effective [`TypedKind`] for `value` using remembered hints and Luhn detection.
    #[must_use]
    pub fn known_kind(&self, value: &str) -> TypedKind {
        let hint = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .values
                .iter()
                .rev()
                .find(|(v, _)| v == value)
                .map_or(TypedKind::Text, |(_, k)| *k)
        };
        kind_of(value, hint)
    }

    /// Formats the placeholder for `value`, using `kind` if provided or [`Self::known_kind`]
    /// otherwise.
    #[must_use]
    pub fn placeholder(&self, value: &str, kind: Option<TypedKind>) -> String {
        let resolved = kind.unwrap_or_else(|| self.known_kind(value));
        format_placeholder(value, resolved)
    }

    /// Returns `text` with every typed value (quoted `type`/`write` lines, unquoted command-style
    /// `type`/`write` lines, and remembered values) replaced by its placeholder.
    #[must_use]
    pub fn scrub(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let pass1 = self.scrub_quoted_type_lines(text);
        let pass2 = self.scrub_bare_type_lines(&pass1);
        self.scrub_remembered_values(&pass2)
    }

    /// Recursively scrubs every [`ScrubValue::String`] in `value`.
    ///
    /// Object keys are preserved verbatim, and values whose object key is listed in `keep` are
    /// returned untouched (for example, user task titles).
    #[must_use]
    pub fn scrub_value(&self, value: &ScrubValue, keep: &[&str]) -> ScrubValue {
        match value {
            ScrubValue::String(s) => ScrubValue::String(self.scrub(s)),
            ScrubValue::Array(items) => {
                ScrubValue::Array(items.iter().map(|v| self.scrub_value(v, keep)).collect())
            }
            ScrubValue::Object(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    if keep.contains(&k.as_str()) {
                        out.insert(k.clone(), v.clone());
                    } else {
                        out.insert(k.clone(), self.scrub_value(v, keep));
                    }
                }
                ScrubValue::Object(out)
            }
            other => other.clone(),
        }
    }

    /// Pass 1: quoted `type` / `write` lines (`_TYPE_LINE`).
    ///
    /// Mirrors:
    /// `r"""\b(type|write)(\s*#\s*\d+)?(?:\s+|\s*:\s*)(["'“”‘’`])([^\r\n]*)"""` (case-insensitive).
    fn scrub_quoted_type_lines(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;

        while pos < text.len() {
            if let Some(m) = match_quoted_type_line(text, pos) {
                let closing = closing_quote(m.quote);
                let (value, tail) = match m.body.rfind(closing) {
                    Some(end) => (&m.body[..end], &m.body[end + closing.len_utf8()..]),
                    None => (m.body, ""),
                };
                if is_placeholder(value.trim()) {
                    out.push_str(&text[pos..m.end]);
                } else {
                    out.push_str(m.verb);
                    out.push_str(m.element);
                    out.push(' ');
                    out.push_str(&self.placeholder(value, None));
                    out.push_str(tail);
                }
                pos = m.end;
            } else {
                let ch = text[pos..].chars().next().expect("pos < text.len()");
                out.push(ch);
                pos += ch.len_utf8();
            }
        }

        out
    }

    /// Pass 2: unquoted `type` / `write` lines where a command line stands (`_TYPE_BARE`).
    ///
    /// Mirrors:
    /// `r"""(?:^|(?<=: )|(?<=  ))([\s>*`-]*)(type|write)(\s*#\s*\d+)?(?:\s*:\s*|\s+)(?![\[#"'“”‘’`])([^\r\n]+)"""`
    /// (case-sensitive, multiline).
    fn scrub_bare_type_lines(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;

        while pos < text.len() {
            if let Some(m) = match_bare_type_line(text, pos) {
                out.push_str(m.prefix);
                out.push_str(m.verb);
                out.push_str(m.element);
                out.push(' ');
                out.push_str(&self.placeholder(m.value, None));
                pos = m.end;
            } else {
                let ch = text[pos..].chars().next().expect("pos < text.len()");
                out.push(ch);
                pos += ch.len_utf8();
            }
        }

        out
    }

    /// Pass 3: global replacement of remembered values (`_value_pattern`).
    fn scrub_remembered_values(&self, text: &str) -> String {
        let compiled = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.needles.is_none() {
                guard.needles = Some(CompiledNeedles::build(&guard.values));
            }
            guard.needles.clone().expect("just populated")
        };

        if !compiled.has_any {
            return text.to_owned();
        }

        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;

        while pos < bytes.len() {
            let bucket = &compiled.buckets[usize::from(bytes[pos])];
            let mut matched: Option<&str> = None;

            if !bucket.is_empty() {
                let rest = &text[pos..];
                for needle in bucket {
                    if !rest.starts_with(&needle.value) {
                        continue;
                    }
                    if needle.word_only {
                        let prev_is_word =
                            text[..pos].chars().next_back().is_some_and(is_word_char);
                        let next_is_word = rest[needle.value.len()..]
                            .chars()
                            .next()
                            .is_some_and(is_word_char);
                        if prev_is_word || next_is_word {
                            continue;
                        }
                    }
                    matched = Some(&needle.value);
                    break;
                }
            }

            if let Some(val) = matched {
                out.push_str(&self.placeholder(val, None));
                pos += val.len();
            } else {
                let ch = text[pos..].chars().next().expect("pos < bytes.len()");
                out.push(ch);
                pos += ch.len_utf8();
            }
        }

        out
    }
}

/// Process-global scrubber matching Freefall's module-level `typed_text` API.
static GLOBAL_SCRUBBER: LazyLock<TypedTextScrubber> = LazyLock::new(TypedTextScrubber::new);

/// Remembers `value` in the process-global scrubber.
pub fn remember(value: &str, kind: TypedKind) {
    GLOBAL_SCRUBBER.remember(value, kind);
}

/// Drops every remembered value from the process-global scrubber (primarily for tests).
pub fn forget_all() {
    GLOBAL_SCRUBBER.forget_all();
}

/// Returns the placeholder for `value` using the process-global scrubber.
#[must_use]
pub fn placeholder(value: &str, kind: Option<TypedKind>) -> String {
    GLOBAL_SCRUBBER.placeholder(value, kind)
}

/// Scrubs `text` using the process-global scrubber.
#[must_use]
pub fn scrub(text: &str) -> String {
    GLOBAL_SCRUBBER.scrub(text)
}

/// Scrubs an optional string using the process-global scrubber, preserving `None`.
#[must_use]
pub fn scrub_opt(text: Option<&str>) -> Option<String> {
    text.map(scrub)
}

/// Recursively scrubs a [`ScrubValue`] using the process-global scrubber.
#[must_use]
pub fn scrub_value(value: &ScrubValue, keep: &[&str]) -> ScrubValue {
    GLOBAL_SCRUBBER.scrub_value(value, keep)
}

/// A [`Write`] wrapper that scrubs everything written to it before forwarding to `inner`.
///
/// Rust counterpart to Freefall's `ScrubbedStream` (used to protect console / `brain.log` output).
#[derive(Debug)]
pub struct ScrubbedWriter<W> {
    inner: W,
    scrubber: Option<Arc<TypedTextScrubber>>,
}

impl<W> ScrubbedWriter<W> {
    /// Wraps `inner`, scrubbing all writes through the process-global scrubber.
    #[must_use]
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            scrubber: None,
        }
    }

    /// Wraps `inner`, scrubbing all writes through a dedicated [`TypedTextScrubber`].
    #[must_use]
    pub fn with_scrubber(inner: W, scrubber: Arc<TypedTextScrubber>) -> Self {
        Self {
            inner,
            scrubber: Some(scrubber),
        }
    }

    /// Returns a shared reference to the underlying writer.
    #[must_use]
    pub fn inner(&self) -> &W {
        &self.inner
    }

    /// Returns a mutable reference to the underlying writer.
    #[must_use]
    pub fn inner_mut(&mut self) -> &mut W {
        &mut self.inner
    }

    /// Consumes the wrapper and returns the underlying writer.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.inner
    }

    fn scrub_str(&self, s: &str) -> String {
        match &self.scrubber {
            Some(scrubber) => scrubber.scrub(s),
            None => scrub(s),
        }
    }
}

impl<W: Write> ScrubbedWriter<W> {
    /// Scrubs `s`, writes the scrubbed bytes to `inner`, and returns the original byte length of
    /// `s` (matching Python's `ScrubbedStream.write`).
    pub fn write_str_scrubbed(&mut self, s: &str) -> io::Result<usize> {
        let scrubbed = self.scrub_str(s);
        self.inner.write_all(scrubbed.as_bytes())?;
        Ok(s.len())
    }
}

impl<W: Write> Write for ScrubbedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        let scrubbed = self.scrub_str(&text);
        self.inner.write_all(scrubbed.as_bytes())?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// ---------------------------------------------------------------------------
// Internal scanner helpers
// ---------------------------------------------------------------------------

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

#[inline]
fn is_opening_quote(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '“' | '”' | '‘' | '’' | '`')
}

#[inline]
fn closing_quote(opening: char) -> char {
    match opening {
        '"' => '"',
        '\'' => '\'',
        '“' | '”' => '”',
        '‘' | '’' => '’',
        '`' => '`',
        other => other,
    }
}

#[inline]
fn is_bare_disallowed_start(ch: char) -> bool {
    matches!(ch, '[' | '#' | '"' | '\'' | '“' | '”' | '‘' | '’' | '`')
}

#[inline]
fn is_horizontal_ws(ch: char) -> bool {
    ch.is_whitespace() && ch != '\r' && ch != '\n'
}

struct QuotedMatch<'a> {
    verb: &'a str,
    element: &'a str,
    quote: char,
    body: &'a str,
    end: usize,
}

fn match_quoted_type_line(text: &str, start: usize) -> Option<QuotedMatch<'_>> {
    // Word boundary `\b` before `type` or `write`.
    if start > 0 && text[..start].chars().next_back().is_some_and(is_word_char) {
        return None;
    }

    let rest = &text[start..];
    let verb_len = if rest
        .get(..4)
        .is_some_and(|s| s.eq_ignore_ascii_case("type"))
    {
        4
    } else if rest
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("write"))
    {
        5
    } else {
        return None;
    };

    let verb = &text[start..start + verb_len];
    let mut cursor = start + verb_len;

    // Optional element id: `(\s*#\s*\d+)?`
    let el_start = cursor;
    if let Some(el_end) = consume_element_id(text, cursor) {
        cursor = el_end;
    }
    let element = &text[el_start..cursor];

    // Separator: `(?:\s+|\s*:\s*)`
    let sep_end = consume_separator(text, cursor)?;
    cursor = sep_end;

    // Opening quote: `(["'“”‘’`])`
    let quote = text[cursor..].chars().next()?;
    if !is_opening_quote(quote) {
        return None;
    }
    let body_start = cursor + quote.len_utf8();

    // Body: `([^\r\n]*)`
    let body_end = text[body_start..]
        .find(['\r', '\n'])
        .map_or(text.len(), |off| body_start + off);
    let body = &text[body_start..body_end];

    Some(QuotedMatch {
        verb,
        element,
        quote,
        body,
        end: body_end,
    })
}

struct BareMatch<'a> {
    prefix: &'a str,
    verb: &'a str,
    element: &'a str,
    value: &'a str,
    end: usize,
}

fn match_bare_type_line(text: &str, start: usize) -> Option<BareMatch<'_>> {
    // Anchor: `(?:^|(?<=: )|(?<=  ))` with multiline `^`.
    let bytes = text.as_bytes();
    let anchored = start == 0
        || bytes[start - 1] == b'\n'
        || bytes[..start].ends_with(b": ")
        || bytes[..start].ends_with(b"  ");
    if !anchored {
        return None;
    }

    // Prefix: `([\s>*`-]*` (horizontal whitespace + bullet/quote markers on the current line).
    let mut cursor = start;
    for (off, ch) in text[start..].char_indices() {
        if is_horizontal_ws(ch) || matches!(ch, '>' | '*' | '`' | '-') {
            cursor = start + off + ch.len_utf8();
        } else {
            break;
        }
    }
    let prefix = &text[start..cursor];

    // Case-sensitive `(type|write)`.
    let rest = &text[cursor..];
    let verb_len = if rest.starts_with("type") {
        4
    } else if rest.starts_with("write") {
        5
    } else {
        return None;
    };
    let verb = &text[cursor..cursor + verb_len];
    cursor += verb_len;

    // Optional element id: `(\s*#\s*\d+)?`
    let el_start = cursor;
    if let Some(el_end) = consume_element_id(text, cursor) {
        cursor = el_end;
    }
    let element = &text[el_start..cursor];

    // Separator: `(?:\s*:\s*|\s+)`
    let sep_end = consume_separator(text, cursor)?;
    cursor = sep_end;

    // Negative lookahead: `(?![\[#"'“”‘’`])`
    let first_val_char = text[cursor..].chars().next()?;
    if first_val_char == '\r' || first_val_char == '\n' || is_bare_disallowed_start(first_val_char)
    {
        return None;
    }

    // Value: `([^\r\n]+)`
    let value_end = text[cursor..]
        .find(['\r', '\n'])
        .map_or(text.len(), |off| cursor + off);
    if value_end == cursor {
        return None;
    }

    Some(BareMatch {
        prefix,
        verb,
        element,
        value: &text[cursor..value_end],
        end: value_end,
    })
}

/// Consumes `(\s*#\s*\d+)` on the current line, returning the new byte offset if matched.
fn consume_element_id(text: &str, start: usize) -> Option<usize> {
    let mut cursor = skip_horizontal_ws(text, start);
    if !text[cursor..].starts_with('#') {
        return None;
    }
    cursor += 1;
    cursor = skip_horizontal_ws(text, cursor);

    let digit_start = cursor;
    for (off, ch) in text[cursor..].char_indices() {
        if ch.is_ascii_digit() {
            cursor = digit_start + off + ch.len_utf8();
        } else {
            break;
        }
    }
    if cursor == digit_start {
        return None;
    }
    Some(cursor)
}

/// Consumes `(?:\s*:\s*|\s+)` on the current line, returning the new byte offset if matched.
fn consume_separator(text: &str, start: usize) -> Option<usize> {
    let after_ws = skip_horizontal_ws(text, start);
    if text[after_ws..].starts_with(':') {
        let after_colon = after_ws + 1;
        return Some(skip_horizontal_ws(text, after_colon));
    }
    if after_ws > start {
        return Some(after_ws);
    }
    None
}

fn skip_horizontal_ws(text: &str, start: usize) -> usize {
    let mut cursor = start;
    for (off, ch) in text[start..].char_indices() {
        if is_horizontal_ws(ch) {
            cursor = start + off + ch.len_utf8();
        } else {
            break;
        }
    }
    cursor
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASSWORD: &str = "Tr0ub4dor&3-horse";
    const CARD: &str = "4111 1111 1111 1111";
    const PLAIN: &str = "lunch with Priya at noon";

    #[test]
    fn type_lines_keep_only_length_and_kind() {
        let scrubber = TypedTextScrubber::new();
        assert_eq!(
            scrubber.scrub(r#"type "hunter2""#),
            "type [typed 7 chars: text]"
        );
        assert_eq!(
            scrubber.scrub(r#"type #3 "hunter2" (ok)"#),
            "type #3 [typed 7 chars: text] (ok)"
        );
        assert_eq!(
            scrubber.scrub("write: “smart quotes”"),
            "write [typed 12 chars: text]"
        );
        assert_eq!(
            scrubber.scrub(r#"cmd 1.2  type "unterminated"#),
            "cmd 1.2  type [typed 12 chars: text]"
        );
        assert_eq!(
            scrubber.scrub(&format!(r#"type "{CARD}""#)),
            "type [typed 19 chars: card number]"
        );
        assert_eq!(
            scrubber.scrub(r#"rejected: 'type "abc"' (too long)"#),
            "rejected: 'type [typed 3 chars: text]' (too long)"
        );
        assert_eq!(scrubber.scrub("press cmd+t"), "press cmd+t");
        assert_eq!(scrubber.scrub(""), "");
        assert_eq!(scrub_opt(None), None);
        // Already scrubbed text stays as it is.
        assert_eq!(
            scrubber.scrub("type [typed 7 chars: text]"),
            "type [typed 7 chars: text]"
        );
        assert_eq!(
            scrubber.scrub(r#"type "[typed 7 chars: text]""#),
            r#"type "[typed 7 chars: text]""#
        );
    }

    #[test]
    fn json_keys_are_not_scrubbed() {
        let scrubber = TypedTextScrubber::new();
        let json = r#"{"type": "object", "write": "always"}"#;
        assert_eq!(scrubber.scrub(json), json);
    }

    #[test]
    fn unquoted_type_lines_are_scrubbed_where_command_stands() {
        let scrubber = TypedTextScrubber::new();
        assert_eq!(
            scrubber.scrub("type hunter2x"),
            "type [typed 8 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("type: hunter2x"),
            "type [typed 8 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("type #3 hunter2x"),
            "type #3 [typed 8 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("confirm: type hunter2x"),
            "confirm: type [typed 8 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("cmd 1.2  type ok"),
            "cmd 1.2  type [typed 2 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("- write hi"),
            "- write [typed 2 chars: text]"
        );
        assert_eq!(
            scrubber.scrub("line 1\n  > - type secret123"),
            "line 1\n  > - type [typed 9 chars: text]"
        );

        // Prose and already-scrubbed lines stay untouched.
        for kept in [
            "Type the query into the box",
            "the type of field is unknown",
            "type [typed 7 chars: text]",
            "type #notanumber",
        ] {
            assert_eq!(scrubber.scrub(kept), kept);
        }
    }

    #[test]
    fn remembered_value_is_scrubbed_everywhere_and_stronger_kind_wins() {
        let scrubber = TypedTextScrubber::new();
        scrubber.remember(PASSWORD, TypedKind::Password);

        let out = scrubber.scrub(&format!(
            "done: signed in with {PASSWORD}, then {PASSWORD}!"
        ));
        assert!(!out.contains(PASSWORD));
        assert_eq!(out.matches("[typed 17 chars: password]").count(), 2);

        // A weaker kind never replaces a stronger one for the same value.
        scrubber.remember(PASSWORD, TypedKind::Text);
        assert_eq!(scrubber.scrub(PASSWORD), "[typed 17 chars: password]");

        // A stronger kind upgrades a weaker one.
        scrubber.remember("my-api-secret", TypedKind::Text);
        assert_eq!(scrubber.scrub("my-api-secret"), "[typed 13 chars: text]");
        scrubber.remember("my-api-secret", TypedKind::Credential);
        assert_eq!(
            scrubber.scrub("my-api-secret"),
            "[typed 13 chars: credential]"
        );
    }

    #[test]
    fn short_values_respect_min_chars_and_word_boundaries() {
        let scrubber = TypedTextScrubber::new();
        scrubber.remember("done", TypedKind::Text);
        scrubber.remember("ok", TypedKind::Password);

        // 3..=5 char values match whole words only.
        assert_eq!(
            scrubber.scrub("undone, done."),
            "undone, [typed 4 chars: text]."
        );
        // < 3 char values are NOT scrubbed globally, but ARE recognized inside type lines.
        assert_eq!(scrubber.scrub("ok then"), "ok then");
        assert_eq!(
            scrubber.scrub(r#"type "ok""#),
            "type [typed 2 chars: password]"
        );
    }

    #[test]
    fn longest_remembered_value_wins_over_substring() {
        let scrubber = TypedTextScrubber::new();
        scrubber.remember("secret", TypedKind::Text);
        scrubber.remember("secret-password", TypedKind::Password);

        assert_eq!(
            scrubber.scrub("used secret-password and secret"),
            "used [typed 15 chars: password] and [typed 6 chars: text]"
        );
    }

    #[test]
    fn luhn_and_kind_of_detection() {
        assert!(is_valid_luhn("4111111111111111"));
        assert!(!is_valid_luhn("4111111111111112"));
        assert!(!is_valid_luhn(""));
        assert!(!is_valid_luhn("4111a11111111111"));

        assert_eq!(kind_of(CARD, TypedKind::Text), TypedKind::CardNumber);
        assert_eq!(
            kind_of("4111-1111-1111-1111", TypedKind::Password),
            TypedKind::CardNumber
        );
        assert_eq!(
            kind_of("4111 1111 1111 1112", TypedKind::Text),
            TypedKind::Text
        );
        assert_eq!(
            kind_of("4111 1111 1111 1112", TypedKind::Payment),
            TypedKind::Payment
        );
        // Too short (< 13 digits) even if Luhn-valid ("0" is Luhn-valid, "79927398713" is 11 digits).
        assert_eq!(kind_of("79927398713", TypedKind::Text), TypedKind::Text);
        assert_eq!(kind_of_str("hello", "unknown"), TypedKind::Text);
        assert_eq!(kind_of_str("hello", "credential"), TypedKind::Credential);
    }

    #[test]
    fn placeholder_singular_plural_and_unicode_char_count() {
        assert_eq!(
            format_placeholder("x", TypedKind::Text),
            "[typed 1 char: text]"
        );
        assert_eq!(
            format_placeholder("", TypedKind::Text),
            "[typed 0 chars: text]"
        );
        // "café" is 4 Unicode scalar values (5 UTF-8 bytes).
        assert_eq!(
            format_placeholder("café", TypedKind::Text),
            "[typed 4 chars: text]"
        );
        let scrubber = TypedTextScrubber::new();
        assert_eq!(
            scrubber.scrub(r#"type "café""#),
            "type [typed 4 chars: text]"
        );
        assert!(is_placeholder("[typed 1 char: text]"));
        assert!(is_placeholder("[typed 19 chars: card number]"));
        assert!(!is_placeholder("[typed 19 chars: UPPER]"));
        assert!(!is_placeholder("[typed chars: text]"));
    }

    #[test]
    fn lru_eviction_respects_max_values() {
        let scrubber = TypedTextScrubber::with_max_values(2);
        scrubber.remember("alpha-val", TypedKind::Text);
        scrubber.remember("beta-val", TypedKind::Text);
        // Touch alpha-val so beta-val becomes the oldest.
        scrubber.remember("alpha-val", TypedKind::Password);
        scrubber.remember("gamma-val", TypedKind::Text);

        assert_eq!(scrubber.remembered_count(), 2);
        assert_eq!(scrubber.scrub("alpha-val"), "[typed 9 chars: password]");
        assert_eq!(scrubber.scrub("gamma-val"), "[typed 9 chars: text]");
        // beta-val was evicted.
        assert_eq!(scrubber.scrub("beta-val"), "beta-val");

        scrubber.forget_all();
        assert_eq!(scrubber.remembered_count(), 0);
        assert_eq!(scrubber.scrub("alpha-val"), "alpha-val");
    }

    #[test]
    fn scrub_value_recursively_scrubs_and_honors_keep() {
        let scrubber = TypedTextScrubber::new();
        scrubber.remember(PASSWORD, TypedKind::Password);

        let mut obj = BTreeMap::new();
        obj.insert(
            "a".to_owned(),
            ScrubValue::Array(vec![
                ScrubValue::from(PASSWORD),
                ScrubValue::from(3),
                ScrubValue::Array(vec![ScrubValue::from("x"), ScrubValue::from(PASSWORD)]),
            ]),
        );
        obj.insert(
            "title".to_owned(),
            ScrubValue::from(format!("keep {PASSWORD} in title")),
        );

        let scrubbed = scrubber.scrub_value(&ScrubValue::Object(obj), &["title"]);
        let ScrubValue::Object(out_map) = scrubbed else {
            panic!("expected object");
        };
        assert_eq!(
            out_map.get("title"),
            Some(&ScrubValue::from(format!("keep {PASSWORD} in title")))
        );
        assert_eq!(
            out_map.get("a"),
            Some(&ScrubValue::Array(vec![
                ScrubValue::from("[typed 17 chars: password]"),
                ScrubValue::from(3),
                ScrubValue::Array(vec![
                    ScrubValue::from("x"),
                    ScrubValue::from("[typed 17 chars: password]"),
                ]),
            ]))
        );
    }

    #[test]
    fn scrubbed_writer_passes_text_without_values() {
        let scrubber = Arc::new(TypedTextScrubber::new());
        let mut writer = ScrubbedWriter::with_scrubber(Vec::<u8>::new(), Arc::clone(&scrubber));

        let line = format!("cmd 1.1  type \"{PLAIN}\"\n");
        let n = writer.write_str_scrubbed(&line).expect("write succeeds");
        assert_eq!(n, line.len());
        writer.flush().expect("flush succeeds");

        let rendered = String::from_utf8(writer.into_inner()).expect("valid utf8");
        assert_eq!(rendered, "cmd 1.1  type [typed 24 chars: text]\n");
    }

    #[test]
    fn scrubbed_writer_io_write_trait() {
        let scrubber = Arc::new(TypedTextScrubber::new());
        scrubber.remember(PASSWORD, TypedKind::Password);
        let mut writer = ScrubbedWriter::with_scrubber(Vec::<u8>::new(), Arc::clone(&scrubber));

        writeln!(writer, "logged {PASSWORD}").expect("writeln succeeds");
        let rendered = String::from_utf8(writer.into_inner()).expect("valid utf8");
        assert_eq!(rendered, "logged [typed 17 chars: password]\n");
    }

    #[test]
    fn single_and_backtick_and_curly_single_quotes() {
        let scrubber = TypedTextScrubber::new();
        assert_eq!(scrubber.scrub("type 'hello'"), "type [typed 5 chars: text]");
        assert_eq!(scrubber.scrub("type `hello`"), "type [typed 5 chars: text]");
        assert_eq!(scrubber.scrub("type ‘hello’"), "type [typed 5 chars: text]");
        assert_eq!(
            scrubber.scrub("TYPE #12 \"Secret!\""),
            "TYPE #12 [typed 7 chars: text]"
        );
    }
}
