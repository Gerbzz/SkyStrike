//! Clean-room pure-Rust port of OpenSky's multi-step desktop workflow store,
//! compiler, parameterized `{{field}}` binder, privacy-preserving `WorkflowLesson`
//! recorder, UIA label/state matcher, and window-pinned replay guard
//! (`opensky/app/workflows.js` + `opensky/app/workflow-learning.js`).

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::{ActionCommand, CoordinateSpace, MouseButton, UiElement, WindowIdentity};

/// Maximum steps allowed in a saved or learned OpenSky workflow (`maxSteps = 8`).
pub const MAX_OS_WORKFLOW_STEPS: usize = 8;
/// Maximum length of a normalized workflow slug (`[a-z][a-z0-9-]{0,47}`).
pub const MAX_WORKFLOW_NAME_LEN: usize = 48;
/// Maximum UTF-16 code units allowed in a control label (`96`).
pub const MAX_CONTROL_NAME_UTF16: usize = 96;
/// Maximum UTF-16 code units allowed in a command line or bound input (`5000`).
pub const MAX_COMMAND_TEXT_UTF16: usize = 5_000;
/// Maximum scroll magnitude allowed per workflow step (`-3000..=3000`).
pub const MAX_SCROLL_DELTA: i32 = 3_000;
/// Duration of an explicit `"wait"` workflow step (`400 ms`).
pub const WAIT_STEP_MS: u64 = 400;
/// Maximum wait timeout for `"wait for <target>"` (`4000 ms`).
pub const WAIT_FOR_TIMEOUT_MS: u64 = 4_000;
/// Poll interval between `"wait for <target>"` snapshots (`150 ms`).
pub const WAIT_FOR_POLL_MS: u64 = 150;
/// Maximum slice duration between takeover/abort checks during pauses (`50 ms`).
pub const PAUSE_SLICE_MS: u64 = 50;
/// Maximum control count in a full named UIA snapshot before refusing uniqueness inference.
pub const MAX_NAMED_SNAPSHOT_CONTROLS: usize = 512;
/// Maximum control count retained in an unnamed snapshot.
pub const MAX_UNNAMED_SNAPSHOT_CONTROLS: usize = 128;
/// Default persisted workflow store filename inside the profile directory.
pub const WORKFLOWS_FILENAME: &str = "workflows.json";

const MAX_JSON_DEPTH: usize = 64;

/// Errors returned by workflow command parsing, compilation, binding, persistence, and replay.
///
/// Display strings match OpenSky's user-facing diagnostics verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OsWorkflowError {
    #[error("Type workflow learning commands in the bar.")]
    LearningRequiresBar,
    #[error("Type changes to saved workflows in the bar.")]
    ChangesRequireBar,
    #[error("Check the workflow JSON.")]
    InvalidJson,
    #[error("Check the saved workflows.")]
    InvalidSavedWorkflows,
    #[error("Check the workflow name and arguments.")]
    InvalidNameOrArgs,
    #[error("Use a short workflow name with letters, numbers or hyphens.")]
    InvalidWorkflowName,
    #[error("This workflow already exists.")]
    AlreadyExists,
    #[error("Workflow not found.")]
    NotFound,
    #[error("Specify only a workflow name.")]
    DeleteTakesOnlyName,
    #[error("Expected 1\u{2013}{MAX_OS_WORKFLOW_STEPS} workflow steps.")]
    InvalidStepCount,
    #[error("Expected a local command.")]
    ExpectedLocalCommand,
    #[error("Unknown workflow step.")]
    UnknownStep,
    #[error("Expected a control name up to 96 characters.")]
    InvalidControlNameLength,
    #[error("Use a separate input such as type {{{{query}}}}.")]
    RequiresSeparateInput,
    #[error("Expected inputs \u{00b7} {0}")]
    ExpectedInputs(String),
    #[error("This workflow takes no inputs.")]
    TakesNoInputs,
    #[error("The active window changed.")]
    ActiveWindowChanged,
    #[error("The workflow target changed.")]
    TargetChanged,
    #[error("Expected one matching control in the active window.")]
    ExpectedOneMatchingControl,
    #[error("No current screen. Paused.")]
    NoCurrentScreen,
    #[error("Unsupported action")]
    UnsupportedAction,
    #[error("Invalid text")]
    InvalidText,
    #[error("Unsupported app")]
    UnsupportedApp,
    #[error("Unsupported shortcut")]
    UnsupportedShortcut,
    #[error("Invalid scroll amount")]
    InvalidScrollAmount,
    #[error("Record 1\u{2013}15 seconds")]
    InvalidRecordDuration,
    #[error("Invalid position")]
    InvalidPosition,
    #[error("Invalid region")]
    InvalidRegion,
    #[error("Workflow aborted.")]
    Aborted,
    #[error("{0}")]
    Custom(String),
}

// ---------------------------------------------------------------------------
// Precompiled regex-automata patterns
// ---------------------------------------------------------------------------

struct WorkflowPatterns {
    prefix_greeting: Regex,
    prefix_can_you: Regex,
    prefix_please: Regex,
    manages_wf: Regex,
    run_wf_prefix: Regex,
    learning_prefix: Regex,
    cancel_wf: Regex,
    review_wf: Regex,
    learn_wf: Regex,
    list_wf: Regex,
    save_wf_draft: Regex,
    wf_command_primary: Regex,
    wf_trailing_with: Regex,
    wf_command_bare: Regex,
    wf_valid_name: Regex,
    step_target: Regex,
    field_placeholder: Regex,
    chord_only: Regex,
    modifier_only: Regex,
    clean_secret_prefix: Regex,
    clean_secret_token: Regex,
    open_cmd: Regex,
    relative_tab: Regex,
    numbered_tab: Regex,
    arrow_key: Regex,
    scroll_cmd: Regex,
    modified_click: Regex,
    screenshot_cmd: Regex,
    record_cmd: Regex,
    zh_open_chrome: Regex,
    zh_press_arrow: Regex,
}

fn patterns() -> &'static WorkflowPatterns {
    static PATS: OnceLock<WorkflowPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static os_workflows regex pattern");
        WorkflowPatterns {
            prefix_greeting: rx(r"(?i)^(?:hey,?\s+)?(?:open\s*sky|sky\s*strike)[,.!]?\s+"),
            prefix_can_you: rx(r"(?i)^(?:please,?\s+)?(?:can|could)\s+you\s+"),
            prefix_please: rx(r"(?i)^please,?\s+"),
            manages_wf: rx(r"(?i)^(?:(?:save|delete)\s+workflow|list\s+workflows)\b"),
            run_wf_prefix: rx(r"(?i)^run\s+workflow\b"),
            learning_prefix: rx(r"(?i)^(?:learn|review|cancel)\s+workflows?\b"),
            cancel_wf: rx(r"(?i)^cancel\s+workflow$"),
            review_wf: rx(r"(?i)^review\s+workflow$"),
            learn_wf: rx(r"(?i)^learn\s+workflow\s+([a-z][a-z0-9 -]*)$"),
            list_wf: rx(r"(?i)^list\s+workflows(?:,?\s+please)?$"),
            save_wf_draft: rx(r"(?i)^save\s+workflow\s+"),
            wf_command_primary: rx(
                r"(?i)^(save|delete|run)\s+workflow\s+([a-z][a-z0-9 -]*?)(?: (?:with (.+)|([\[\{].*)))?$",
            ),
            wf_trailing_with: rx(r"(?i)\swith(?:\s|$)"),
            wf_command_bare: rx(r"(?i)^(run|delete)\s+workflow\s+([a-z][a-z0-9 -]*)$"),
            wf_valid_name: rx(r"^[a-z][a-z0-9-]{0,47}$"),
            step_target: rx(r"(?i)^(click|wait for|expect) (.+)$"),
            field_placeholder: rx(r"(?i)^\{\{([a-z][a-z0-9_]{0,31})\}\}$"),
            chord_only: rx(
                r"(?i)^(?:(?:primary|ctrl|alt|shift|meta)\s*\+\s*){0,4}(?:[a-z0-9,./=\[\]\-]|space|enter|tab|escape|backspace|delete|home|end|left|right|up|down|pageup|pagedown)$",
            ),
            modifier_only: rx(r"^(?:primary|ctrl|alt|shift|meta)$"),
            clean_secret_prefix: rx(r"(?i)\b(?:sk-|gh[pousr]_|xox[baprs]-|bearer\b|otp\b)"),
            clean_secret_token: rx(
                r"(?i)(?:@|://|www\.|\b(?:password|passcode|secret|token|api[ _-]?key|verification code)\b|[a-z0-9_\-]{26}|(?:[0-9][ \-]?){6})",
            ),
            open_cmd: rx(r"^open (?:up )?(?:(?:my|the) )?([a-z ]+?)(?: (app|folder))?$"),
            relative_tab: rx(r"^(?:go|switch) to (?:the )?((?:next|previous|last) tab)$"),
            numbered_tab: rx(r"^(?:go to |switch to )?tab ([1-9])$"),
            arrow_key: rx(r"^press (?:the )?(left|right|up|down) arrow(?: key)?$"),
            scroll_cmd: rx(
                r"^scroll (up|down)(?: (a (?:little(?: bit)?|bit)(?: more)?|more|again|[0-9]+))?$",
            ),
            modified_click: rx(r"^(?:right|double)[ \-]click$"),
            screenshot_cmd: rx(r"^(?:take a |copy a )?screenshot$"),
            record_cmd: rx(r"^record ([0-9]+)(?: seconds?)?$"),
            zh_open_chrome: rx(r"(?i)^(?:打开|打開|开启|開啟) *(?:Google +)?Chrome[。！.!]?$"),
            zh_press_arrow: rx(r"^按下?向([左右上下])[键鍵][。！.!]?$"),
        }
    })
}

#[inline]
fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

fn collapse_ascii_whitespace(s: &str) -> String {
    let mut words = s.split_whitespace();
    let Some(first) = words.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    out.push_str(first);
    for word in words {
        out.push(' ');
        out.push_str(word);
    }
    out
}

// ---------------------------------------------------------------------------
// Embedded zero-dependency RFC 8259 JSON parser & compact serializer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<JsonValue, OsWorkflowError> {
        self.skip_ws();
        let val = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(OsWorkflowError::InvalidJson);
        }
        Ok(val)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, OsWorkflowError> {
        if depth > MAX_JSON_DEPTH {
            return Err(OsWorkflowError::InvalidJson);
        }
        self.skip_ws();
        match self.peek().ok_or(OsWorkflowError::InvalidJson)? {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(OsWorkflowError::InvalidJson),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), OsWorkflowError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(OsWorkflowError::InvalidJson)
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, OsWorkflowError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or(OsWorkflowError::InvalidJson)?;
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(OsWorkflowError::InvalidJson),
            };
            val = (val << 4) | u16::from(digit);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, OsWorkflowError> {
        if self.peek() != Some(b'"') {
            return Err(OsWorkflowError::InvalidJson);
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let chunk = &self.src[chunk_start..self.pos];
                self.pos += 1;
                if out.is_empty() {
                    return Ok(chunk.to_string());
                }
                out.push_str(chunk);
                return Ok(out);
            }
            if b < 0x20 {
                return Err(OsWorkflowError::InvalidJson);
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let esc = self.peek().ok_or(OsWorkflowError::InvalidJson)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate requires an immediately following `\uDC00..=\uDFFF`.
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(OsWorkflowError::InvalidJson);
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(OsWorkflowError::InvalidJson);
                            }
                            let combined = 0x1_0000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch =
                                char::from_u32(combined).ok_or(OsWorkflowError::InvalidJson)?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(OsWorkflowError::InvalidJson);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or(OsWorkflowError::InvalidJson)?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(OsWorkflowError::InvalidJson),
                }
                chunk_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err(OsWorkflowError::InvalidJson)
    }

    fn parse_number(&mut self) -> Result<JsonValue, OsWorkflowError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(OsWorkflowError::InvalidJson);
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(OsWorkflowError::InvalidJson),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(OsWorkflowError::InvalidJson);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(OsWorkflowError::InvalidJson);
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.src[start..self.pos];
        if !is_float && let Ok(int_val) = raw.parse::<i64>() {
            return Ok(JsonValue::Int(int_val));
        }
        let float_val = raw
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or(OsWorkflowError::InvalidJson)?;
        Ok(JsonValue::Float(float_val))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, OsWorkflowError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(OsWorkflowError::InvalidJson),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, OsWorkflowError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(OsWorkflowError::InvalidJson);
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if let Some(existing) = entries.iter_mut().find(|(k, _)| *k == key) {
                existing.1 = val;
            } else {
                entries.push((key, val));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(OsWorkflowError::InvalidJson),
            }
        }
    }
}

fn parse_json(text: &str) -> Result<JsonValue, OsWorkflowError> {
    JsonParser::new(text).parse_root()
}

fn push_escaped_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((code >> 4) & 0xF) as usize] as char);
                out.push(hex[(code & 0xF) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn encode_json_object_into(out: &mut String, entries: &[(String, JsonValue)]) {
    out.push('{');
    for (idx, (k, v)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_escaped_json_str(out, k);
        out.push(':');
        encode_json_into(out, v);
    }
    out.push('}');
}

fn encode_json_into(out: &mut String, val: &JsonValue) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(i) => {
            let _ = std::fmt::Write::write_fmt(out, format_args!("{i}"));
        }
        JsonValue::Float(f) => {
            if f.is_finite() {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{f}"));
            } else {
                out.push_str("null");
            }
        }
        JsonValue::Str(s) => push_escaped_json_str(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                encode_json_into(out, item);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => encode_json_object_into(out, entries),
    }
}

fn encode_json_string_array(lines: &[String]) -> String {
    let cap = 2 + lines.iter().map(|s| s.len() + 3).sum::<usize>();
    let mut out = String::with_capacity(cap);
    out.push('[');
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_escaped_json_str(&mut out, line);
    }
    out.push(']');
    out
}

// ---------------------------------------------------------------------------
// Command prefix & transcript cleaning (`commands.js` + `languages.js`)
// ---------------------------------------------------------------------------

fn strip_command_prefix(input: &str) -> &str {
    let pats = patterns();
    let mut s = input;
    if let Some(m) = pats.prefix_greeting.find(s) {
        s = &s[m.end()..];
    }
    if let Some(m) = pats.prefix_can_you.find(s) {
        s = &s[m.end()..];
    }
    if let Some(m) = pats.prefix_please.find(s) {
        s = &s[m.end()..];
    }
    s
}

/// Strips polite assistant wake-words (`"Hey OpenSky, "`, `"Hey SkyStrike, "`,
/// `"can you "`, `"could you "`, `"please "`) while preserving original case
/// and internal whitespace in workflow arguments.
pub fn without_command_prefix(input: &str) -> String {
    strip_command_prefix(input).to_string()
}

/// Strips sentence-ending punctuation across Latin, CJK, Arabic, Devanagari, and Ethiopic scripts.
pub fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(['。', '.', '!', '！', '?', '？', '؟', '۔', '।', '።'])
}

fn spoken_form(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    let depunct = without_trailing_punctuation(&lowered).trim();
    let collapsed = collapse_ascii_whitespace(depunct);
    let unprefixed = strip_command_prefix(&collapsed);
    let trimmed = unprefixed
        .strip_suffix(", please")
        .or_else(|| unprefixed.strip_suffix(" please"))
        .unwrap_or(unprefixed);
    if trimmed.len() == collapsed.len() {
        collapsed
    } else {
        trimmed.to_string()
    }
}

/// Cleans a spoken voice transcript before workflow parsing, preserving literal `.` shortcut keys
/// and refusing to strip ellipsis after `"run workflow <name> with ..."` (which would turn `"with"`
/// into part of the workflow name).
pub fn clean_transcript(input: &str) -> String {
    let line = input.trim();
    if line.len() >= 2 {
        let prev = line[..line.len() - 1].chars().next_back();
        if line.ends_with('.')
            && prev.is_some_and(|c| c == '+' || c.is_whitespace())
            && let Some(OsWorkflowAction::Press { text }) = parse_local_command(line)
            && text.ends_with('.')
        {
            return line.to_string();
        }
    }
    let cleaned = line.trim_end_matches(['.', '!', '?', '。']).trim_end();
    let ends_with_with = cleaned.len() >= 5 && {
        let tail = &cleaned.as_bytes()[cleaned.len() - 5..];
        (tail[0] == b' ' || tail[0] == b'\t') && tail[1..].eq_ignore_ascii_case(b"with")
    };
    if ends_with_with
        && patterns()
            .run_wf_prefix
            .is_match(strip_command_prefix(cleaned))
    {
        return line.to_string();
    }
    cleaned.to_string()
}

fn request_body(text: &str) -> &str {
    strip_command_prefix(text.trim())
}

/// Workflow learning bar command (`learn workflow <name>`, `review workflow`, `cancel workflow`).
///
/// Malformed `learn`/`review`/`cancel workflow` inputs still return `Some(LearningCommand::Invalid)`
/// so they are reserved locally and never forwarded to a remote model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LearningCommand {
    Learn { name: String },
    Review,
    Cancel,
    Invalid,
}

/// Parses a workflow learning command (`opensky/app/workflow-learning.js`).
pub fn learning_command(text: &str) -> Option<LearningCommand> {
    let pats = patterns();
    let line = request_body(text);
    if !pats.learning_prefix.is_match(line) {
        return None;
    }
    if pats.cancel_wf.is_match(line) {
        return Some(LearningCommand::Cancel);
    }
    if pats.review_wf.is_match(line) {
        return Some(LearningCommand::Review);
    }
    let mut caps = pats.learn_wf.create_captures();
    pats.learn_wf.captures(line, &mut caps);
    if !caps.is_match() {
        return Some(LearningCommand::Invalid);
    }
    let Some(sp) = caps.get_group(1) else {
        return Some(LearningCommand::Invalid);
    };
    let raw_name = &line[sp.range()];
    let mut slug = String::with_capacity(raw_name.len());
    let mut prev_space = false;
    for ch in raw_name.chars() {
        if ch == ' ' {
            if !prev_space {
                slug.push('-');
                prev_space = true;
            }
        } else {
            slug.push(ch.to_ascii_lowercase());
            prev_space = false;
        }
    }
    if slug.is_empty() || slug.len() > MAX_WORKFLOW_NAME_LEN {
        return Some(LearningCommand::Invalid);
    }
    Some(LearningCommand::Learn { name: slug })
}

/// Returns `true` if `text` manages workflows (`learn`/`review`/`cancel`/`save`/`delete`/`list`),
/// reserving the prefix even when arguments are malformed.
pub fn manages_workflows(text: &str) -> bool {
    let pats = patterns();
    let line = request_body(text);
    pats.learning_prefix.is_match(line) || pats.manages_wf.is_match(line)
}

/// Returns `true` if `text` is any workflow management or `run workflow` command.
///
/// Reserved prefixes never fall through to an LLM provider even on typos or missing workflows.
pub fn is_workflow(text: &str) -> bool {
    let pats = patterns();
    let line = request_body(text);
    pats.learning_prefix.is_match(line)
        || pats.manages_wf.is_match(line)
        || pats.run_wf_prefix.is_match(line)
}

// ---------------------------------------------------------------------------
// OpenSky local desktop actions, shortcuts, app catalog & validator
// ---------------------------------------------------------------------------

/// Normalized desktop action emitted by OpenSky's local command parser and workflow replayer.
///
/// Note: matching OpenSky's coordinate & wheel conventions, `x`/`y`/`w`/`h` are in `[0..=1000]`
/// normalized view units and `Scroll.dy > 0` scrolls down while `Scroll.dy < 0` scrolls up.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OsWorkflowAction {
    Open {
        text: String,
    },
    Move {
        x: i32,
        y: i32,
    },
    Click {
        x: Option<i32>,
        y: Option<i32>,
    },
    DoubleClick {
        x: Option<i32>,
        y: Option<i32>,
    },
    RightClick {
        x: Option<i32>,
        y: Option<i32>,
    },
    Scroll {
        dy: i32,
        x: Option<i32>,
        y: Option<i32>,
    },
    Press {
        text: String,
    },
    Type {
        text: String,
    },
    Label {
        text: String,
        x: i32,
        y: i32,
    },
    Box {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    Line {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    CopyRegion {
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    Record {
        seconds: u32,
    },
    Wait,
}

impl OsWorkflowAction {
    /// Converts this normalized OpenSky workflow action into a SkyStrike [`ActionCommand`]
    /// for a target frame of `(frame_w, frame_h)` pixels.
    pub fn to_action_command(
        &self,
        frame_w: u32,
        frame_h: u32,
        cursor_pos: Option<(i32, i32)>,
    ) -> Option<ActionCommand> {
        let map_pt = |nx: i32, ny: i32| {
            CoordinateSpace::Norm1000.to_pixels(nx, ny, frame_w.max(1), frame_h.max(1))
        };
        match self {
            Self::Open { text } => {
                if text == "browser" {
                    Some(ActionCommand::OpenUrl {
                        url: "https://www.google.com".into(),
                    })
                } else {
                    Some(ActionCommand::LaunchApp {
                        target: text.clone(),
                    })
                }
            }
            Self::Move { x, y } => {
                let (px, py) = map_pt(*x, *y);
                Some(ActionCommand::Move { x: px, y: py })
            }
            Self::Click { x, y } => {
                let (px, py) = match (*x, *y) {
                    (Some(nx), Some(ny)) => map_pt(nx, ny),
                    _ => cursor_pos?,
                };
                Some(ActionCommand::Click {
                    x: px,
                    y: py,
                    button: MouseButton::Left,
                    count: 1,
                })
            }
            Self::DoubleClick { x, y } => {
                let (px, py) = match (*x, *y) {
                    (Some(nx), Some(ny)) => map_pt(nx, ny),
                    _ => cursor_pos?,
                };
                Some(ActionCommand::DoubleClick { x: px, y: py })
            }
            Self::RightClick { x, y } => {
                let (px, py) = match (*x, *y) {
                    (Some(nx), Some(ny)) => map_pt(nx, ny),
                    _ => cursor_pos?,
                };
                Some(ActionCommand::RightClick { x: px, y: py })
            }
            Self::Scroll { dy, x, y } => {
                let mapped = match (*x, *y) {
                    (Some(nx), Some(ny)) => {
                        let (px, py) = map_pt(nx, ny);
                        (Some(px), Some(py))
                    }
                    _ => (None, None),
                };
                // OpenSky positive `dy` scrolls down; Win32 positive wheel delta scrolls up.
                Some(ActionCommand::Scroll {
                    x: mapped.0,
                    y: mapped.1,
                    dx: 0,
                    dy: -(*dy),
                })
            }
            Self::Press { text } => {
                let mut win_combo = String::with_capacity(text.len());
                for (idx, part) in text.split('+').enumerate() {
                    if idx > 0 {
                        win_combo.push('+');
                    }
                    win_combo.push_str(match part {
                        "primary" => "ctrl",
                        "meta" => "win",
                        "escape" => "esc",
                        "delete" => "del",
                        other => other,
                    });
                }
                Some(ActionCommand::Press { combo: win_combo })
            }
            Self::Type { text } => Some(ActionCommand::Type { text: text.clone() }),
            Self::Label { text, .. } => Some(ActionCommand::Say { text: text.clone() }),
            Self::Wait => Some(ActionCommand::Wait { ms: WAIT_STEP_MS }),
            Self::Box { .. }
            | Self::Line { .. }
            | Self::CopyRegion { .. }
            | Self::Record { .. } => None,
        }
    }

    /// Converts a SkyStrike [`ActionCommand`] into an [`OsWorkflowAction`] suitable for
    /// `WorkflowLesson` recording.
    pub fn from_action_command(cmd: &ActionCommand) -> Option<Self> {
        match cmd {
            ActionCommand::Type { text } | ActionCommand::TypeElement { text, .. } => {
                Some(Self::Type { text: text.clone() })
            }
            ActionCommand::Click {
                button: MouseButton::Left,
                count: 1,
                ..
            }
            | ActionCommand::ClickElement { .. }
            | ActionCommand::InvokeElement { .. } => Some(Self::Click { x: None, y: None }),
            ActionCommand::DoubleClick { x, y } => Some(Self::DoubleClick {
                x: Some(*x),
                y: Some(*y),
            }),
            ActionCommand::RightClick { x, y } => Some(Self::RightClick {
                x: Some(*x),
                y: Some(*y),
            }),
            ActionCommand::Scroll { x, y, dx: 0, dy } => Some(Self::Scroll {
                dy: -(*dy),
                x: *x,
                y: *y,
            }),
            ActionCommand::Press { combo } => {
                let norm = normalize_os_shortcut(combo);
                // Map `ctrl+<browser/edit key>` onto OpenSky's `primary+...` when applicable so
                // recorded SkyStrike shortcuts match `WorkflowLesson`'s fixed safe vocabulary.
                let mapped = match norm.as_str() {
                    "ctrl+f" => "primary+f".into(),
                    "ctrl+t" => "primary+t".into(),
                    "ctrl+9" => "primary+9".into(),
                    "ctrl+l" => "primary+l".into(),
                    "ctrl+=" => "primary+=".into(),
                    "ctrl+-" => "primary+-".into(),
                    "ctrl+0" => "primary+0".into(),
                    "ctrl+a" => "primary+a".into(),
                    _ => norm,
                };
                Some(Self::Press { text: mapped })
            }
            ActionCommand::LaunchApp { target } => Some(Self::Open {
                text: resolve_os_app_name(target),
            }),
            ActionCommand::OpenUrl { url } if url == "https://www.google.com" => Some(Self::Open {
                text: "browser".into(),
            }),
            ActionCommand::Wait { .. } => Some(Self::Wait),
            _ => None,
        }
    }
}

const OS_FOLDERS: &[&str] = &["desktop", "downloads", "documents", "pictures", "videos"];

const OS_PROGRAMS: &[&str] = &[
    "calendar",
    "mail",
    "calculator",
    "notes",
    "files",
    "browser",
    "settings",
    "music",
    "camera",
    "spotify",
    "chrome",
    "slack",
    "discord",
    "textedit",
    "notepad",
];

const OS_WINDOWS_APPS: &[&str] = &[
    "chrome", "edge", "word", "excel", "vscode", "whatsapp", "teams",
];

/// Resolves common application and folder aliases onto OpenSky's canonical target name.
pub fn resolve_os_app_name(text: &str) -> String {
    let collapsed = collapse_ascii_whitespace(&text.trim().to_lowercase());
    let name = collapsed.strip_suffix(".app").unwrap_or(&collapsed);
    match name {
        "safari" | "web browser" | "default browser" => "browser".into(),
        "google chrome" => "chrome".into(),
        "microsoft edge" => "edge".into(),
        "microsoft word" => "word".into(),
        "microsoft excel" => "excel".into(),
        "microsoft teams" => "teams".into(),
        "visual studio code" | "vs code" => "vscode".into(),
        "finder" | "file explorer" => "files".into(),
        "system settings" | "system preferences" => "settings".into(),
        "photo booth" => "camera".into(),
        "apple music" => "music".into(),
        _ => name.to_string(),
    }
}

fn is_known_os_app_or_folder(name: &str) -> bool {
    OS_PROGRAMS.contains(&name) || OS_FOLDERS.contains(&name) || OS_WINDOWS_APPS.contains(&name)
}

fn alias_key(part: &str) -> &str {
    match part {
        "control" | "ctl" => "ctrl",
        "cmd" | "command" => "primary",
        "win" | "windows" | "super" | "os" | "gui" => "meta",
        "option" | "opt" => "alt",
        "return" | "cr" => "enter",
        "esc" => "escape",
        "del" => "delete",
        "bs" => "backspace",
        "spacebar" | "space bar" => "space",
        "arrowup" | "arrow_up" | "arrow up" => "up",
        "arrowdown" | "arrow_down" | "arrow down" => "down",
        "arrowleft" | "arrow_left" | "arrow left" => "left",
        "arrowright" | "arrow_right" | "arrow right" => "right",
        "pgup" | "page_up" | "page up" | "prior" => "pageup",
        "pgdn" | "page_down" | "page down" | "next" => "pagedown",
        "equal" | "equals" => "=",
        "minus" | "dash" | "hyphen" => "-",
        "comma" => ",",
        "period" | "dot" => ".",
        "slash" | "forwardslash" => "/",
        "bracketleft" | "leftbracket" => "[",
        "bracketright" | "rightbracket" => "]",
        other => other,
    }
}

/// Normalizes a `+`-separated key chord onto OpenSky's canonical chord grammar.
///
/// Preserves empty components so malformed chords (`"+delete"`, `"ctrl++a"`, `"ctrl+enter+"`)
/// stay invalid and get rejected by chord validation.
pub fn normalize_os_shortcut(value: &str) -> String {
    let collapsed = collapse_ascii_whitespace(&value.to_lowercase());
    let mut out = String::with_capacity(collapsed.len());
    for (idx, seg) in collapsed.split('+').enumerate() {
        if idx > 0 {
            out.push('+');
        }
        out.push_str(alias_key(seg.trim()));
    }
    out
}

fn split_word_hyphens(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'-'
            && i > 0
            && bytes[i - 1].is_ascii_alphabetic()
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_alphanumeric()
        {
            out.push(' ');
            i += 1;
        } else {
            let ch = s[i..].chars().next().expect("valid char boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn lookup_phrase_shortcut(text: &str) -> Option<OsWorkflowAction> {
    let press = |combo: &str| {
        Some(OsWorkflowAction::Press {
            text: combo.to_string(),
        })
    };
    // Windows (`platform !== "darwin"`) navigation bindings from `shortcuts.js`.
    match text {
        "go back" => return press("alt+left"),
        "go forward" => return press("alt+right"),
        "switch apps" => return press("alt+tab"),
        "scroll to the top" => return press("ctrl+home"),
        "scroll to the bottom" => return press("ctrl+end"),
        "start of line" => return press("home"),
        "end of line" => return press("end"),
        "select to the start of the line" => return press("shift+home"),
        "select to the end of the line" => return press("shift+end"),
        "select previous word" => return press("ctrl+shift+left"),
        "select next word" => return press("ctrl+shift+right"),
        "new tab" | "open a new tab" | "open new tab" => return press("primary+t"),
        "next tab" => return press("ctrl+tab"),
        "previous tab" => return press("ctrl+shift+tab"),
        "last tab" => return press("primary+9"),
        "reopen closed tab" | "reopen the last tab" => return press("primary+shift+t"),
        "address bar" | "select the address bar" | "focus the address bar" => {
            return press("primary+l");
        }
        "find on page" | "find on this page" => return press("primary+f"),
        "zoom in" => return press("primary+="),
        "zoom out" => return press("primary+-"),
        "reset zoom" | "actual size" => return press("primary+0"),
        "page down" => return press("pagedown"),
        "page up" => return press("pageup"),
        "select all" => return press("primary+a"),
        "copy selection" | "copy the selection" | "copy selected text" => {
            return press("primary+c");
        }
        "bold the selection" | "bold selected text" => return press("primary+b"),
        "italicize the selection" | "italicize selected text" => return press("primary+i"),
        "underline the selection" | "underline selected text" => return press("primary+u"),
        _ => {}
    }

    let pats = patterns();
    let mut caps = pats.relative_tab.create_captures();
    pats.relative_tab.captures(text, &mut caps);
    if caps.is_match()
        && let Some(sp) = caps.get_group(1)
    {
        return lookup_phrase_shortcut(&text[sp.range()]);
    }

    let mut caps = pats.numbered_tab.create_captures();
    pats.numbered_tab.captures(text, &mut caps);
    if caps.is_match()
        && let Some(sp) = caps.get_group(1)
    {
        return press(&format!("primary+{}", &text[sp.range()]));
    }

    let mut caps = pats.arrow_key.create_captures();
    pats.arrow_key.captures(text, &mut caps);
    if caps.is_match()
        && let Some(sp) = caps.get_group(1)
    {
        return press(&text[sp.range()]);
    }

    let mut caps = pats.scroll_cmd.create_captures();
    pats.scroll_cmd.captures(text, &mut caps);
    if caps.is_match()
        && let Some(dir_sp) = caps.get_group(1)
    {
        let direction = &text[dir_sp.range()];
        let amount = caps.get_group(2).map(|sp| &text[sp.range()]);
        let dy: i32 = match amount {
            Some(a) if a.starts_with("a ") => 200,
            None | Some("more" | "again") => 600,
            Some(num) => num.parse::<i32>().ok()?,
        };
        return Some(OsWorkflowAction::Scroll {
            dy: if direction == "up" { -dy } else { dy },
            x: None,
            y: None,
        });
    }

    if pats.modified_click.is_match(text) {
        return Some(if text.starts_with("right") {
            OsWorkflowAction::RightClick { x: None, y: None }
        } else {
            OsWorkflowAction::DoubleClick { x: None, y: None }
        });
    }

    if pats.screenshot_cmd.is_match(text) {
        return Some(OsWorkflowAction::CopyRegion {
            x: 0,
            y: 0,
            w: 1000,
            h: 1000,
        });
    }

    None
}

fn quick_phrasebook_command(input: &str) -> Option<OsWorkflowAction> {
    let norm = without_trailing_punctuation(&collapse_ascii_whitespace(&input.to_lowercase()))
        .trim()
        .replace('\u{2019}', "'");
    match norm.as_str() {
        "向上滚动" | "向上滾動" | "向上捲動" | "위로 스크롤" | "上にスクロール" => {
            Some(OsWorkflowAction::Scroll {
                dy: -600,
                x: None,
                y: None,
            })
        }
        "向下滚动" | "向下滾動" | "向下捲動" | "아래로 스크롤" | "下にスクロール" => {
            Some(OsWorkflowAction::Scroll {
                dy: 600,
                x: None,
                y: None,
            })
        }
        "打开计算器" | "打開計算機" | "계산기 열기" | "電卓を開く" => {
            Some(OsWorkflowAction::Open {
                text: "calculator".into(),
            })
        }
        "打开浏览器" | "打開瀏覽器" | "브라우저 열기" | "ブラウザを開く" => {
            Some(OsWorkflowAction::Open {
                text: "browser".into(),
            })
        }
        _ => None,
    }
}

/// Parses a single local desktop command line (`local(input, "auto", "win32")` in `commands.js`).
pub fn parse_local_command(input: &str) -> Option<OsWorkflowAction> {
    let trimmed_start = input.trim_start();
    if trimmed_start.len() > 5
        && trimmed_start
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("type "))
    {
        let payload = &trimmed_start[5..];
        if !payload.trim().is_empty() {
            return Some(OsWorkflowAction::Type {
                text: payload.to_string(),
            });
        }
    }

    let trimmed = input.trim();
    if trimmed.len() > 6
        && trimmed
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("label "))
    {
        return Some(OsWorkflowAction::Label {
            text: trimmed[6..].to_string(),
            x: 500,
            y: 400,
        });
    }

    let pats = patterns();
    if pats.zh_open_chrome.is_match(trimmed) {
        return Some(OsWorkflowAction::Open {
            text: "chrome".into(),
        });
    }
    let mut caps = pats.zh_press_arrow.create_captures();
    pats.zh_press_arrow.captures(trimmed, &mut caps);
    if caps.is_match()
        && let Some(sp) = caps.get_group(1)
    {
        let dir = match &trimmed[sp.range()] {
            "左" => "left",
            "右" => "right",
            "上" => "up",
            "下" => "down",
            _ => return None,
        };
        return Some(OsWorkflowAction::Press {
            text: dir.to_string(),
        });
    }

    let text = spoken_form(input);

    let mut caps = pats.open_cmd.create_captures();
    pats.open_cmd.captures(&text, &mut caps);
    if caps.is_match()
        && let Some(name_sp) = caps.get_group(1)
    {
        let name = resolve_os_app_name(&text[name_sp.range()]);
        let kind = caps.get_group(2).map(|sp| &text[sp.range()]);
        let is_folder_ok = kind != Some("app") && OS_FOLDERS.contains(&name.as_str());
        let is_app_ok = kind != Some("folder")
            && (OS_PROGRAMS.contains(&name.as_str()) || OS_WINDOWS_APPS.contains(&name.as_str()));
        if is_folder_ok || is_app_ok {
            return Some(OsWorkflowAction::Open { text: name });
        }
    }

    if let Some(step) = lookup_phrase_shortcut(&text) {
        return Some(step);
    }

    let spaced = collapse_ascii_whitespace(trimmed);
    let unprefixed = strip_command_prefix(&spaced);
    for candidate in [trimmed, unprefixed, text.as_str()] {
        if candidate.len() > 6
            && candidate
                .get(..6)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("press "))
        {
            let chord_body = &candidate[6..];
            let dehyphenated = split_word_hyphens(chord_body);
            let mut press = normalize_os_shortcut(&dehyphenated);
            if !press.contains('+') && press.contains(' ') {
                let words: Vec<&str> = press.split(' ').collect();
                let mut modifiers: Vec<String> = Vec::new();
                let mut word_idx = 0;
                while modifiers.len() < 4 && words.len() - word_idx > 1 {
                    let key = normalize_os_shortcut(words[word_idx]);
                    if !pats.modifier_only.is_match(&key) {
                        break;
                    }
                    modifiers.push(key);
                    word_idx += 1;
                }
                let tail = normalize_os_shortcut(&words[word_idx..].join(" "));
                modifiers.push(tail);
                press = modifiers.join("+");
            }
            if pats.chord_only.is_match(&press) {
                return Some(OsWorkflowAction::Press { text: press });
            }
        }
    }

    if text == "click" {
        return Some(OsWorkflowAction::Click { x: None, y: None });
    }

    let mut caps = pats.record_cmd.create_captures();
    pats.record_cmd.captures(&text, &mut caps);
    if caps.is_match()
        && let Some(sp) = caps.get_group(1)
        && let Ok(seconds) = text[sp.range()].parse::<u32>()
    {
        return Some(OsWorkflowAction::Record { seconds });
    }

    quick_phrasebook_command(input)
}

/// Validates 1..=`MAX_OS_WORKFLOW_STEPS` normalized OpenSky actions (`validate` in `commands.js`).
pub fn validate_os_actions(steps: &[OsWorkflowAction]) -> Result<(), OsWorkflowError> {
    if steps.is_empty() || steps.len() > MAX_OS_WORKFLOW_STEPS {
        return Err(OsWorkflowError::InvalidStepCount);
    }
    let pats = patterns();
    let check_coord = |n: i32| -> Result<(), OsWorkflowError> {
        if (0..=1000).contains(&n) {
            Ok(())
        } else {
            Err(OsWorkflowError::InvalidPosition)
        }
    };
    let check_text = |s: &str| -> Result<(), OsWorkflowError> {
        if s.is_empty() || utf16_len(s) > MAX_COMMAND_TEXT_UTF16 {
            Err(OsWorkflowError::InvalidText)
        } else {
            Ok(())
        }
    };

    for step in steps {
        match step {
            OsWorkflowAction::Open { text } => {
                check_text(text)?;
                let resolved = resolve_os_app_name(text);
                if !is_known_os_app_or_folder(&resolved) {
                    return Err(OsWorkflowError::UnsupportedApp);
                }
            }
            OsWorkflowAction::Type { text } => {
                check_text(text)?;
            }
            OsWorkflowAction::Press { text } => {
                check_text(text)?;
                let norm = normalize_os_shortcut(text);
                if !pats.chord_only.is_match(&norm) {
                    return Err(OsWorkflowError::UnsupportedShortcut);
                }
            }
            OsWorkflowAction::Label { text, x, y } => {
                check_text(text)?;
                check_coord(*x)?;
                check_coord(*y)?;
            }
            OsWorkflowAction::Move { x, y } => {
                check_coord(*x)?;
                check_coord(*y)?;
            }
            OsWorkflowAction::Click { x, y }
            | OsWorkflowAction::DoubleClick { x, y }
            | OsWorkflowAction::RightClick { x, y } => {
                if x.is_some() || y.is_some() {
                    let (Some(px), Some(py)) = (*x, *y) else {
                        return Err(OsWorkflowError::InvalidPosition);
                    };
                    check_coord(px)?;
                    check_coord(py)?;
                }
            }
            OsWorkflowAction::Scroll { dy, x, y } => {
                if dy.abs() > MAX_SCROLL_DELTA {
                    return Err(OsWorkflowError::InvalidScrollAmount);
                }
                if x.is_some() || y.is_some() {
                    let (Some(px), Some(py)) = (*x, *y) else {
                        return Err(OsWorkflowError::InvalidPosition);
                    };
                    check_coord(px)?;
                    check_coord(py)?;
                }
            }
            OsWorkflowAction::Record { seconds } => {
                if !(1..=15).contains(seconds) {
                    return Err(OsWorkflowError::InvalidRecordDuration);
                }
            }
            OsWorkflowAction::Box { x, y, w, h }
            | OsWorkflowAction::Line { x, y, w, h }
            | OsWorkflowAction::CopyRegion { x, y, w, h } => {
                check_coord(*x)?;
                check_coord(*y)?;
                if *w <= 0 || *h <= 0 || x + w > 1000 || y + h > 1000 {
                    return Err(OsWorkflowError::InvalidRegion);
                }
            }
            OsWorkflowAction::Wait => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Privacy-preserving WorkflowLesson (`workflow-learning.js`)
// ---------------------------------------------------------------------------

const SAFE_LEARNING_PHRASES: &[&str] = &[
    "find on page",
    "new tab",
    "next tab",
    "previous tab",
    "last tab",
    "address bar",
    "go back",
    "go forward",
    "zoom in",
    "zoom out",
    "reset zoom",
    "page up",
    "page down",
    "select all",
    "scroll to the top",
    "scroll to the bottom",
    "press tab",
    "press shift+tab",
    "press enter",
    "press escape",
    "press up",
    "press down",
    "press left",
    "press right",
];

fn safe_learning_shortcuts() -> &'static HashMap<String, &'static str> {
    static MAP: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(SAFE_LEARNING_PHRASES.len());
        for &phrase in SAFE_LEARNING_PHRASES {
            if let Some(OsWorkflowAction::Press { text }) = parse_local_command(phrase) {
                map.insert(text, phrase);
            }
        }
        map
    })
}

/// Records normalized desktop actions into a parameterized `save workflow` draft without ever
/// retaining typed values, UIA control labels, element refs, or screen coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowLesson {
    name: String,
    lines: Vec<String>,
    text_fields: usize,
    control_fields: usize,
    failed: bool,
}

impl WorkflowLesson {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            lines: Vec::new(),
            text_fields: 0,
            control_fields: 0,
            failed: false,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    fn next_field(&mut self, kind: &str) -> String {
        let count = match kind {
            "text" => {
                self.text_fields += 1;
                self.text_fields
            }
            "control" => {
                self.control_fields += 1;
                self.control_fields
            }
            _ => unreachable!("only text and control fields exist"),
        };
        if count == 1 {
            format!("{{{{{kind}}}}}")
        } else {
            format!("{{{{{kind}{count}}}}}")
        }
    }

    fn template(&mut self, step: &OsWorkflowAction) -> Option<String> {
        match step {
            OsWorkflowAction::Type { .. } => Some(format!("type {}", self.next_field("text"))),
            OsWorkflowAction::Click { .. } => Some(format!("click {}", self.next_field("control"))),
            OsWorkflowAction::Press { text } => safe_learning_shortcuts()
                .get(text.as_str())
                .map(|&phrase| phrase.to_string()),
            OsWorkflowAction::Open { text } => {
                let command = format!("open {text}");
                if let Some(OsWorkflowAction::Open { text: parsed_text }) =
                    parse_local_command(&command)
                    && parsed_text == *text
                {
                    return Some(command);
                }
                None
            }
            OsWorkflowAction::Scroll {
                dy,
                x: None,
                y: None,
            } if *dy != 0 && dy.abs() <= MAX_SCROLL_DELTA => {
                let prefix = if *dy < 0 {
                    "scroll up "
                } else {
                    "scroll down "
                };
                Some(format!("{prefix}{}", dy.abs()))
            }
            OsWorkflowAction::Wait => Some("wait".to_string()),
            _ => None,
        }
    }

    /// Appends normalized actions to the lesson. If any step is unsafe/unsupported or exceeds
    /// [`MAX_OS_WORKFLOW_STEPS`], clears all recorded lines and permanently marks the lesson failed.
    pub fn add(&mut self, steps: &[OsWorkflowAction]) {
        if self.failed {
            return;
        }
        for step in steps {
            let Some(line) = self.template(step) else {
                self.lines.clear();
                self.failed = true;
                return;
            };
            if self.lines.len() == MAX_OS_WORKFLOW_STEPS {
                self.lines.clear();
                self.failed = true;
                return;
            }
            self.lines.push(line);
        }
    }

    /// Convenience adapter recording SkyStrike [`ActionCommand`] batches directly.
    pub fn add_action_commands(&mut self, commands: &[ActionCommand]) {
        if self.failed {
            return;
        }
        for cmd in commands {
            let Some(action) = OsWorkflowAction::from_action_command(cmd) else {
                self.lines.clear();
                self.failed = true;
                return;
            };
            self.add(std::slice::from_ref(&action));
            if self.failed {
                return;
            }
        }
    }

    /// Produces a reviewable `save workflow <name> [...]` draft command, or `None` if the lesson
    /// failed or contains no substantive (non-`wait`) steps.
    pub fn draft(&self) -> Option<String> {
        if self.failed || !self.lines.iter().any(|line| line != "wait") {
            return None;
        }
        Some(format!(
            "save workflow {} {}",
            self.name,
            encode_json_string_array(&self.lines)
        ))
    }
}

// ---------------------------------------------------------------------------
// Native UIA state conditions, compiler & binder (`workflows.js`)
// ---------------------------------------------------------------------------

/// Native UI control state assertion for `wait for` and `expect` workflow steps.
///
/// States are verified strictly against native accessibility roles & boolean states;
/// a control label that merely contains the word `"checked"` never satisfies a condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OsUiCondition {
    Selected,
    Unselected,
    Checked,
    Unchecked,
    Expanded,
    Collapsed,
}

impl OsUiCondition {
    pub fn from_keyword(word: &str) -> Option<Self> {
        match word {
            "selected" => Some(Self::Selected),
            "unselected" => Some(Self::Unselected),
            "checked" => Some(Self::Checked),
            "unchecked" => Some(Self::Unchecked),
            "expanded" => Some(Self::Expanded),
            "collapsed" => Some(Self::Collapsed),
            _ => None,
        }
    }

    pub fn roles(self) -> &'static [&'static str] {
        match self {
            Self::Selected | Self::Unselected => &["tab", "radio"],
            Self::Checked | Self::Unchecked => &["checkbox", "switch"],
            Self::Expanded | Self::Collapsed => &["menuitem"],
        }
    }

    pub fn expected_value(self) -> bool {
        matches!(self, Self::Selected | Self::Checked | Self::Expanded)
    }

    pub fn satisfied_by(self, item: &MappedControl) -> bool {
        self.roles().contains(&item.role.as_str()) && item.state == Some(self.expected_value())
    }

    pub fn satisfied_by_uia(self, el: &UiElement) -> bool {
        let Some(role) = canonical_control_role(&el.control_type) else {
            return false;
        };
        if !self.roles().contains(&role) {
            return false;
        }
        let state = match self {
            Self::Selected | Self::Unselected => el.is_selected,
            Self::Checked | Self::Unchecked => el.is_checked,
            Self::Expanded | Self::Collapsed => el.is_expanded,
        };
        state == Some(self.expected_value())
    }
}

/// One compiled step inside a [`CompiledOsWorkflow`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompiledOsStep {
    Wait,
    ClickLabel {
        text: String,
        field: Option<String>,
    },
    WaitFor {
        text: String,
        field: Option<String>,
        condition: Option<OsUiCondition>,
    },
    Expect {
        text: String,
        field: Option<String>,
        condition: Option<OsUiCondition>,
    },
    TypeField {
        field: String,
    },
    Local(OsWorkflowAction),
}

/// Compiled workflow template with insertion-ordered `{{field}}` parameters and v2 state flag.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledOsWorkflow {
    pub steps: Vec<CompiledOsStep>,
    pub fields: Vec<String>,
    pub uses_states: bool,
}

/// Concrete bound step ready for window-pinned desktop replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundOsStep {
    Wait,
    ClickLabel {
        text: String,
    },
    WaitFor {
        text: String,
        condition: Option<OsUiCondition>,
    },
    Expect {
        text: String,
        condition: Option<OsUiCondition>,
    },
    Action(OsWorkflowAction),
}

impl BoundOsStep {
    fn target_text(&self) -> Option<&str> {
        match self {
            Self::ClickLabel { text } | Self::WaitFor { text, .. } | Self::Expect { text, .. } => {
                Some(text.as_str())
            }
            _ => None,
        }
    }

    fn condition(&self) -> Option<OsUiCondition> {
        match self {
            Self::WaitFor { condition, .. } | Self::Expect { condition, .. } => *condition,
            _ => None,
        }
    }
}

fn push_unique_field(fields: &mut Vec<String>, name: &str) {
    if !fields.iter().any(|f| f == name) {
        fields.push(name.to_string());
    }
}

fn extract_field_name(text: &str) -> Option<String> {
    let pats = patterns();
    let mut caps = pats.field_placeholder.create_captures();
    pats.field_placeholder.captures(text, &mut caps);
    if caps.is_match() {
        caps.get_group(1).map(|sp| text[sp.range()].to_string())
    } else {
        None
    }
}

/// Compiles human-readable workflow lines into a [`CompiledOsWorkflow`].
///
/// When `allow_states` is `true` (used when saving new workflows or loading `version: 2` workflows),
/// leading state keywords (`selected`, `unselected`, `checked`, `unchecked`, `expanded`,
/// `collapsed`, `named`) are parsed on `wait for` and `expect` steps. Legacy `v1` array workflows
/// pass `allow_states = false` so pre-existing literal labels like `"Selected photos"` keep their
/// exact meaning.
pub fn compile_os_workflow(
    lines: &[String],
    allow_states: bool,
) -> Result<CompiledOsWorkflow, OsWorkflowError> {
    if lines.is_empty() || lines.len() > MAX_OS_WORKFLOW_STEPS {
        return Err(OsWorkflowError::InvalidStepCount);
    }
    let pats = patterns();
    let mut fields: Vec<String> = Vec::new();
    let mut uses_states = false;
    let mut steps = Vec::with_capacity(lines.len());

    for line in lines {
        if utf16_len(line) > MAX_COMMAND_TEXT_UTF16 {
            return Err(OsWorkflowError::ExpectedLocalCommand);
        }
        let command = line.trim();
        if command.eq_ignore_ascii_case("wait") {
            steps.push(CompiledOsStep::Wait);
            continue;
        }

        let mut caps = pats.step_target.create_captures();
        pats.step_target.captures(command, &mut caps);
        if caps.is_match() {
            let verb_raw = &command[caps.get_group(1).expect("verb group").range()];
            let mut target_slice = command[caps.get_group(2).expect("target group").range()].trim();
            let mut condition = None;

            if allow_states && !verb_raw.eq_ignore_ascii_case("click") {
                let first_word_end = target_slice
                    .find(char::is_whitespace)
                    .unwrap_or(target_slice.len());
                let first_word = &target_slice[..first_word_end];
                let parsed_cond = if first_word.eq_ignore_ascii_case("selected") {
                    Some(OsUiCondition::Selected)
                } else if first_word.eq_ignore_ascii_case("unselected") {
                    Some(OsUiCondition::Unselected)
                } else if first_word.eq_ignore_ascii_case("checked") {
                    Some(OsUiCondition::Checked)
                } else if first_word.eq_ignore_ascii_case("unchecked") {
                    Some(OsUiCondition::Unchecked)
                } else if first_word.eq_ignore_ascii_case("expanded") {
                    Some(OsUiCondition::Expanded)
                } else if first_word.eq_ignore_ascii_case("collapsed") {
                    Some(OsUiCondition::Collapsed)
                } else {
                    None
                };
                if let Some(cond) = parsed_cond {
                    uses_states = true;
                    target_slice = target_slice[first_word_end..].trim();
                    condition = Some(cond);
                } else if first_word.eq_ignore_ascii_case("named") {
                    uses_states = true;
                    target_slice = target_slice[first_word_end..].trim();
                }
            }

            if target_slice.is_empty() || utf16_len(target_slice) > MAX_CONTROL_NAME_UTF16 {
                return Err(OsWorkflowError::InvalidControlNameLength);
            }

            let field = extract_field_name(target_slice);
            if let Some(ref f) = field {
                push_unique_field(&mut fields, f);
            } else if line.contains('{') || line.contains('}') {
                return Err(OsWorkflowError::RequiresSeparateInput);
            }

            let target_text = target_slice.to_string();
            if verb_raw.eq_ignore_ascii_case("click") {
                steps.push(CompiledOsStep::ClickLabel {
                    text: target_text,
                    field,
                });
            } else if verb_raw.eq_ignore_ascii_case("wait for") {
                steps.push(CompiledOsStep::WaitFor {
                    text: target_text,
                    field,
                    condition,
                });
            } else if verb_raw.eq_ignore_ascii_case("expect") {
                steps.push(CompiledOsStep::Expect {
                    text: target_text,
                    field,
                    condition,
                });
            } else {
                unreachable!("step_target regex only matches click | wait for | expect");
            }
            continue;
        }

        let local_step = parse_local_command(command).ok_or(OsWorkflowError::UnknownStep)?;
        if let OsWorkflowAction::Type { ref text } = local_step {
            let Some(field) = extract_field_name(text) else {
                return Err(OsWorkflowError::RequiresSeparateInput);
            };
            push_unique_field(&mut fields, &field);
            validate_os_actions(std::slice::from_ref(&local_step))?;
            steps.push(CompiledOsStep::TypeField { field });
        } else {
            if line.contains('{') || line.contains('}') {
                return Err(OsWorkflowError::RequiresSeparateInput);
            }
            validate_os_actions(std::slice::from_ref(&local_step))?;
            steps.push(CompiledOsStep::Local(local_step));
        }
    }

    Ok(CompiledOsWorkflow {
        steps,
        fields,
        uses_states,
    })
}

fn input_mismatch_error(fields: &[String]) -> OsWorkflowError {
    if fields.is_empty() {
        OsWorkflowError::TakesNoInputs
    } else {
        OsWorkflowError::ExpectedInputs(fields.join(", "))
    }
}

/// Binds runtime values (either a JSON object `argument` or a `with <single>` shorthand) strictly
/// against `template.fields`.
///
/// Commands are already compiled before binding: runtime values can only populate their designated
/// text/label slot and can never inject new commands, state keywords, or recursive `{{field}}`
/// expansions.
pub fn bind_os_workflow(
    template: &CompiledOsWorkflow,
    argument: Option<&str>,
    single: Option<&str>,
) -> Result<Vec<BoundOsStep>, OsWorkflowError> {
    let mut inputs: HashMap<String, String> = HashMap::with_capacity(template.fields.len());
    if let Some(single_val) = single {
        if template.fields.len() != 1 {
            return Err(input_mismatch_error(&template.fields));
        }
        inputs.insert(template.fields[0].clone(), single_val.to_string());
    } else if let Some(arg_json) = argument {
        let parsed = parse_json(arg_json)?;
        let JsonValue::Object(entries) = parsed else {
            return Err(input_mismatch_error(&template.fields));
        };
        if entries.len() != template.fields.len() {
            return Err(input_mismatch_error(&template.fields));
        }
        for (k, v) in entries {
            let JsonValue::Str(s) = v else {
                return Err(input_mismatch_error(&template.fields));
            };
            inputs.insert(k, s);
        }
    }

    bind_os_workflow_map(template, &inputs)
}

/// Binds an explicit `HashMap<String, String>` of inputs against `template`.
pub fn bind_os_workflow_map(
    template: &CompiledOsWorkflow,
    inputs: &HashMap<String, String>,
) -> Result<Vec<BoundOsStep>, OsWorkflowError> {
    if inputs.len() != template.fields.len()
        || template.fields.iter().any(|k| {
            inputs
                .get(k)
                .is_none_or(|v| v.trim().is_empty() || utf16_len(v) > MAX_COMMAND_TEXT_UTF16)
        })
    {
        return Err(input_mismatch_error(&template.fields));
    }

    let resolve_control_text =
        |literal: &str, field: Option<&String>| -> Result<String, OsWorkflowError> {
            let resolved = match field {
                Some(f) => inputs.get(f).cloned().unwrap_or_default(),
                None => literal.to_string(),
            };
            if resolved.trim().is_empty() || utf16_len(&resolved) > MAX_CONTROL_NAME_UTF16 {
                return Err(OsWorkflowError::InvalidControlNameLength);
            }
            Ok(resolved)
        };

    let mut bound = Vec::with_capacity(template.steps.len());
    for step in &template.steps {
        match step {
            CompiledOsStep::Wait => bound.push(BoundOsStep::Wait),
            CompiledOsStep::ClickLabel { text, field } => bound.push(BoundOsStep::ClickLabel {
                text: resolve_control_text(text, field.as_ref())?,
            }),
            CompiledOsStep::WaitFor {
                text,
                field,
                condition,
            } => bound.push(BoundOsStep::WaitFor {
                text: resolve_control_text(text, field.as_ref())?,
                condition: *condition,
            }),
            CompiledOsStep::Expect {
                text,
                field,
                condition,
            } => bound.push(BoundOsStep::Expect {
                text: resolve_control_text(text, field.as_ref())?,
                condition: *condition,
            }),
            CompiledOsStep::TypeField { field } => {
                let text = inputs.get(field).cloned().unwrap_or_default();
                bound.push(BoundOsStep::Action(OsWorkflowAction::Type { text }));
            }
            CompiledOsStep::Local(action) => bound.push(BoundOsStep::Action(action.clone())),
        }
    }
    Ok(bound)
}

// ---------------------------------------------------------------------------
// Control map, label sanitization, role mapping & overlap hit-testing (`controls/map.js`)
// ---------------------------------------------------------------------------

const ALLOWED_CONTROL_ROLES: &[&str] = &[
    "button", "link", "tab", "radio", "checkbox", "menuitem", "switch", "listitem",
];

/// Maps a native Windows UIA `ControlType` or OpenSky role name onto one of OpenSky's 8 canonical
/// interactive control roles.
pub fn canonical_control_role(raw_role: &str) -> Option<&'static str> {
    let trimmed = raw_role.trim();
    if trimmed.eq_ignore_ascii_case("button") || trimmed.eq_ignore_ascii_case("splitbutton") {
        Some("button")
    } else if trimmed.eq_ignore_ascii_case("link") || trimmed.eq_ignore_ascii_case("hyperlink") {
        Some("link")
    } else if trimmed.eq_ignore_ascii_case("tab") || trimmed.eq_ignore_ascii_case("tabitem") {
        Some("tab")
    } else if trimmed.eq_ignore_ascii_case("radio") || trimmed.eq_ignore_ascii_case("radiobutton") {
        Some("radio")
    } else if trimmed.eq_ignore_ascii_case("checkbox") {
        Some("checkbox")
    } else if trimmed.eq_ignore_ascii_case("menuitem") {
        Some("menuitem")
    } else if trimmed.eq_ignore_ascii_case("switch") || trimmed.eq_ignore_ascii_case("toggleswitch")
    {
        Some("switch")
    } else if trimmed.eq_ignore_ascii_case("listitem") {
        Some("listitem")
    } else {
        None
    }
}

fn is_unicode_control_or_format(c: char) -> bool {
    if c.is_control() {
        return true;
    }
    let u = c as u32;
    matches!(
        u,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

/// Sanitizes a UIA control name (`cleanName` in `controls/map.js`), redacting labels that exceed
/// 96 UTF-16 units, contain control/bidi-format characters, or look like secrets, API tokens,
/// emails, URLs, passwords, or 6-digit OTP codes.
pub fn clean_control_name(name: &str) -> String {
    let pats = patterns();
    if utf16_len(name) > MAX_CONTROL_NAME_UTF16
        || name.chars().any(is_unicode_control_or_format)
        || pats.clean_secret_prefix.is_match(name)
        || pats.clean_secret_token.is_match(name)
    {
        return String::new();
    }
    collapse_ascii_whitespace(name)
}

/// Bounding rectangle of the captured desktop/window view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Raw accessibility control record reported by the UIA snapshot helper.
#[derive(Debug, Clone, PartialEq)]
pub struct RawControl {
    pub id: String,
    pub name: String,
    pub role: String,
    pub state: Option<bool>,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Raw accessibility snapshot of the active window.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlSnapshot {
    pub window: String,
    pub controls: Vec<RawControl>,
    pub truncated: bool,
}

/// Normalized `[0..1000]` interactive control ready for `find_label` and `hit_control` checks.
#[derive(Debug, Clone, PartialEq)]
pub struct MappedControl {
    pub name: String,
    pub role: String,
    pub left: f64,
    pub top: f64,
    pub w: f64,
    pub h: f64,
    pub x: i32,
    pub y: i32,
    pub window: String,
    pub control_id: String,
    pub state: Option<bool>,
}

#[inline]
fn js_math_round(v: f64) -> i32 {
    (v + 0.5).floor() as i32
}

/// Projects a [`ControlSnapshot`] into normalized `[0..1000]` [`MappedControl`] items
/// (`controlMap` in `controls/map.js`).
///
/// When `named` is `true`, refuses partial scans (`snapshot.truncated` or `> 512` controls)
/// by returning an empty vector so uniqueness is never inferred from a truncated UIA tree.
pub fn build_control_map(
    snapshot: &ControlSnapshot,
    bounds: ControlBounds,
    named: bool,
) -> Vec<MappedControl> {
    let mut items = Vec::new();
    if snapshot.window.is_empty()
        || !bounds.x.is_finite()
        || !bounds.y.is_finite()
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
        || bounds.width <= 0.0
        || bounds.height <= 0.0
        || (named && (snapshot.truncated || snapshot.controls.len() > MAX_NAMED_SNAPSHOT_CONTROLS))
    {
        return items;
    }

    let limit = if named {
        snapshot.controls.len()
    } else {
        snapshot.controls.len().min(MAX_UNNAMED_SNAPSHOT_CONTROLS)
    };
    items.reserve(limit);

    for control in &snapshot.controls[..limit] {
        if !ALLOWED_CONTROL_ROLES.contains(&control.role.as_str())
            || control.id.is_empty()
            || !control.x.is_finite()
            || !control.y.is_finite()
            || !control.width.is_finite()
            || !control.height.is_finite()
            || control.width < 3.0
            || control.height < 3.0
            || control.x < bounds.x
            || control.y < bounds.y
            || control.x + control.width > bounds.x + bounds.width
            || control.y + control.height > bounds.y + bounds.height
        {
            continue;
        }
        let name = clean_control_name(&control.name);
        if name.is_empty() {
            continue;
        }
        let left = ((control.x - bounds.x) * 1000.0) / bounds.width;
        let top = ((control.y - bounds.y) * 1000.0) / bounds.height;
        let w = (control.width * 1000.0) / bounds.width;
        let h = (control.height * 1000.0) / bounds.height;
        items.push(MappedControl {
            name,
            role: control.role.clone(),
            left,
            top,
            w,
            h,
            x: js_math_round(left + w / 2.0),
            y: js_math_round(top + h / 2.0),
            window: snapshot.window.clone(),
            control_id: control.id.clone(),
            state: control.state,
        });
    }
    items
}

/// Converts a SkyStrike [`WindowIdentity`] + [`UiElement`] slice into an OpenSky [`ControlSnapshot`].
pub fn control_snapshot_from_uia(
    window: WindowIdentity,
    elements: &[UiElement],
    truncated: bool,
) -> ControlSnapshot {
    let window_token = format!(
        "hwnd:{}:pid:{}:t:{}",
        window.hwnd, window.pid, window.creation_time_100ns
    );
    let mut controls = Vec::with_capacity(elements.len());
    for el in elements {
        if !el.is_enabled || el.is_password || el.runtime_id.is_empty() {
            continue;
        }
        let Some(role) = canonical_control_role(&el.control_type) else {
            continue;
        };
        let mut id = String::with_capacity(el.runtime_id.len() * 6);
        for (idx, part) in el.runtime_id.iter().enumerate() {
            if idx > 0 {
                id.push('.');
            }
            let _ = std::fmt::Write::write_fmt(&mut id, format_args!("{part}"));
        }
        let state = match role {
            "tab" | "radio" => el.is_selected,
            "checkbox" | "switch" => el.is_checked,
            "menuitem" => el.is_expanded,
            _ => None,
        };
        let [l, t, r, b] = el.bounds;
        controls.push(RawControl {
            id,
            name: el.name.clone(),
            role: role.to_string(),
            state,
            x: f64::from(l),
            y: f64::from(t),
            width: f64::from(r - l),
            height: f64::from(b - t),
        });
    }
    ControlSnapshot {
        window: window_token,
        controls,
        truncated,
    }
}

fn select_unique_index(
    items: &[MappedControl],
    mut matches: impl Iterator<Item = usize>,
) -> Option<usize> {
    let first = matches.next()?;
    let Some(second) = matches.next() else {
        return Some(first);
    };
    let mut non_listitem: Option<usize> = None;
    for idx in [first, second].into_iter().chain(matches) {
        if items[idx].role != "listitem" {
            if non_listitem.is_some() {
                return None;
            }
            non_listitem = Some(idx);
        }
    }
    non_listitem
}

fn hit_index(items: &[MappedControl], x: f64, y: f64) -> Option<usize> {
    let matches = items
        .iter()
        .enumerate()
        .filter(|(_, c)| x >= c.left && y >= c.top && x < c.left + c.w && y < c.top + c.h)
        .map(|(i, _)| i);
    select_unique_index(items, matches)
}

/// Returns the unique interactive control covering `(x, y)` (preferring concrete controls over
/// an enclosing `listitem`, and returning `None` if multiple sibling controls overlap).
pub fn hit_control(items: &[MappedControl], x: f64, y: f64) -> Option<&MappedControl> {
    hit_index(items, x, y).map(|idx| &items[idx])
}

#[inline]
fn eq_lowercase(raw: &str, lowered_target: &str) -> bool {
    if raw.is_ascii() {
        raw.eq_ignore_ascii_case(lowered_target)
    } else {
        raw.to_lowercase() == lowered_target
    }
}

fn find_label_index(items: &[MappedControl], label: &str, button: Option<&str>) -> Option<usize> {
    let query = label.to_lowercase();
    let query = query.trim();
    let short_name = button.map(str::to_lowercase);
    let matches = items
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            if let Some(ref short) = short_name {
                item.role == "button"
                    && (eq_lowercase(&item.name, short) || eq_lowercase(&item.name, query))
            } else {
                eq_lowercase(&item.name, query)
                    || query
                        .strip_suffix(item.role.as_str())
                        .and_then(|rest| rest.strip_suffix(' '))
                        .is_some_and(|prefix| eq_lowercase(&item.name, prefix))
            }
        })
        .map(|(i, _)| i);
    select_unique_index(items, matches)
}

/// Finds the single unique interactive control matching `label` (or `"<label> <role>"`).
pub fn find_label<'a>(items: &'a [MappedControl], label: &str) -> Option<&'a MappedControl> {
    find_label_index(items, label, None).map(|idx| &items[idx])
}

/// Finds the single unique interactive control matching `label` with an optional button short-name.
pub fn find_label_with_button<'a>(
    items: &'a [MappedControl],
    label: &str,
    button: Option<&str>,
) -> Option<&'a MappedControl> {
    find_label_index(items, label, button).map(|idx| &items[idx])
}

// ---------------------------------------------------------------------------
// Window-pinned workflow replay engine (`replay` in `workflows.js`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct PendingCondition {
    step: BoundOsStep,
    original: MappedControl,
}

/// Read-only prerequisite re-verifier attached to the guard before executing an action.
///
/// If the user spends time reviewing a confirmation prompt, the guard calls [`RecheckConditions::verify`]
/// right before injecting input to ensure every prior state condition and target control identity
/// still holds on the live window.
#[derive(Debug, Clone, PartialEq)]
pub struct RecheckConditions {
    required: Vec<PendingCondition>,
}

impl RecheckConditions {
    pub fn verify<G: WorkflowReplayGuard + ?Sized>(
        &self,
        guard: &mut G,
    ) -> Result<(), OsWorkflowError> {
        ensure_not_aborted(guard)?;
        let current = guard.map_controls(true)?;
        ensure_not_aborted(guard)?;
        guard.check_takeover()?;
        ensure_not_aborted(guard)?;
        for control in require_conditions(&current, &self.required)? {
            confirm_control(guard, &control)?;
        }
        Ok(())
    }
}

fn monotonic_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let start = EPOCH.get_or_init(Instant::now);
    Instant::now().duration_since(*start).as_millis() as u64
}

/// Desktop observation, target-verification, and takeover guard used by [`replay_os_workflow`].
pub trait WorkflowReplayGuard {
    /// Returns `true` when Stop/Esc/abort has been triggered.
    fn is_aborted(&self) -> bool {
        false
    }

    /// Monotonic clock in milliseconds (overrideable for deterministic virtual-clock tests).
    fn now_ms(&self) -> u64 {
        monotonic_ms()
    }

    /// Sleeps for up to `ms` milliseconds (overrideable for deterministic virtual-clock tests).
    fn sleep_ms(&mut self, ms: u64) -> Result<(), OsWorkflowError> {
        if self.is_aborted() {
            return Err(OsWorkflowError::Aborted);
        }
        std::thread::sleep(Duration::from_millis(ms));
        if self.is_aborted() {
            return Err(OsWorkflowError::Aborted);
        }
        Ok(())
    }

    /// Checks whether the user physically took over mouse/keyboard control.
    fn check_takeover(&mut self) -> Result<(), OsWorkflowError> {
        Ok(())
    }

    /// Captures the current screen frame identifier/token (`None` pauses with `NoCurrentScreen`).
    fn read_frame(&mut self) -> Result<Option<String>, OsWorkflowError>;

    /// Notifies the session tracker of the captured frame.
    fn saw_frame(&mut self, _frame_id: &str) {}

    /// Reads the live active-window control map (`named = true` requests an untruncated scan).
    fn map_controls(&mut self, named: bool) -> Result<Vec<MappedControl>, OsWorkflowError>;

    /// Active window identifier seen during the last scan even when its controls have not loaded yet.
    fn looked_window(&mut self) -> Option<String> {
        None
    }

    /// Records an observation for `frame_id` before an action step.
    fn observe_frame(&mut self, frame_id: &str, named: bool) -> Result<(), OsWorkflowError>;

    /// Returns the control map associated with the latest `observe_frame` call.
    fn observed_map(&mut self) -> Result<Vec<MappedControl>, OsWorkflowError>;

    /// Stores or clears the pre-input `recheckConditions` verifier for approval prompts.
    fn set_recheck_conditions(&mut self, _recheck: Option<RecheckConditions>) {}

    /// Live native accessibility handle check (`access.run("matches", item.target)`).
    fn matches_target(&mut self, target: &MappedControl) -> Result<bool, OsWorkflowError>;

    /// Returns `true` if the most recent executed step could not be post-verified.
    fn is_unverified(&self) -> bool {
        false
    }
}

#[inline]
fn ensure_not_aborted<G: WorkflowReplayGuard + ?Sized>(guard: &G) -> Result<(), OsWorkflowError> {
    if guard.is_aborted() {
        Err(OsWorkflowError::Aborted)
    } else {
        Ok(())
    }
}

fn pause_guarded<G: WorkflowReplayGuard + ?Sized>(
    guard: &mut G,
    ms: u64,
) -> Result<(), OsWorkflowError> {
    let until = guard.now_ms().saturating_add(ms);
    let mut left = ms;
    while left > 0 {
        ensure_not_aborted(guard)?;
        let slice = left.min(PAUSE_SLICE_MS);
        guard.sleep_ms(slice)?;
        ensure_not_aborted(guard)?;
        guard.check_takeover()?;
        ensure_not_aborted(guard)?;
        let now = guard.now_ms();
        if now >= until {
            break;
        }
        left = until - now;
    }
    Ok(())
}

fn same_window(
    expected_window: Option<&str>,
    items: &[MappedControl],
) -> Result<(), OsWorkflowError> {
    if let Some(exp) = expected_window
        && items.iter().any(|item| item.window != exp)
    {
        return Err(OsWorkflowError::ActiveWindowChanged);
    }
    Ok(())
}

fn confirm_control<G: WorkflowReplayGuard + ?Sized>(
    guard: &mut G,
    item: &MappedControl,
) -> Result<(), OsWorkflowError> {
    ensure_not_aborted(guard)?;
    if !guard.matches_target(item)? {
        return Err(OsWorkflowError::TargetChanged);
    }
    ensure_not_aborted(guard)?;
    guard.check_takeover()?;
    ensure_not_aborted(guard)?;
    Ok(())
}

fn require_conditions(
    items: &[MappedControl],
    required: &[PendingCondition],
) -> Result<Vec<MappedControl>, OsWorkflowError> {
    let mut states = Vec::new();
    for PendingCondition { step, original } in required {
        let Some(label) = step.target_text() else {
            return Err(OsWorkflowError::TargetChanged);
        };
        let Some(item_idx) = find_label_index(items, label, None) else {
            return Err(OsWorkflowError::TargetChanged);
        };
        let item = &items[item_idx];
        let valid_state_or_hit = if let Some(cond) = step.condition() {
            cond.satisfied_by(item)
        } else {
            hit_index(items, f64::from(original.x), f64::from(original.y)) == Some(item_idx)
        };
        if item.window != original.window
            || item.control_id != original.control_id
            || item.role != original.role
            || !valid_state_or_hit
        {
            return Err(OsWorkflowError::TargetChanged);
        }
        if step.condition().is_some() {
            states.push(item.clone());
        }
    }
    Ok(states)
}

/// Replays bound workflow steps against `guard`, dispatching concrete [`OsWorkflowAction`]s to
/// `dispatch` only after window identity, prerequisite states, and unique control hit-testing pass.
pub fn replay_os_workflow<G, F>(
    steps: &[BoundOsStep],
    guard: &mut G,
    mut dispatch: F,
) -> Result<String, OsWorkflowError>
where
    G: WorkflowReplayGuard + ?Sized,
    F: FnMut(&mut G, OsWorkflowAction) -> Result<(), OsWorkflowError>,
{
    let mut expected_window: Option<String> = None;
    let mut pending: Vec<PendingCondition> = Vec::new();

    for step in steps {
        ensure_not_aborted(guard)?;
        guard.set_recheck_conditions(None);

        match step {
            BoundOsStep::Wait => {
                pause_guarded(guard, WAIT_STEP_MS)?;
                if guard.is_unverified() {
                    break;
                }
                continue;
            }
            BoundOsStep::WaitFor { text, condition } | BoundOsStep::Expect { text, condition } => {
                let waiting = matches!(step, BoundOsStep::WaitFor { .. });
                let until = guard.now_ms().saturating_add(WAIT_FOR_TIMEOUT_MS);
                loop {
                    let items = guard.map_controls(true)?;
                    ensure_not_aborted(guard)?;
                    guard.check_takeover()?;
                    ensure_not_aborted(guard)?;

                    if condition.is_some() {
                        let window = items
                            .first()
                            .map(|i| i.window.clone())
                            .or_else(|| guard.looked_window());
                        ensure_not_aborted(guard)?;
                        if let (Some(w), Some(exp)) = (&window, &expected_window)
                            && w != exp
                        {
                            return Err(OsWorkflowError::ActiveWindowChanged);
                        }
                        if expected_window.is_none() {
                            expected_window = window;
                        }
                    }

                    same_window(expected_window.as_deref(), &items)?;
                    require_conditions(&items, &pending)?;

                    if let Some(item) = find_label(&items, text)
                        && condition.is_none_or(|c| c.satisfied_by(item))
                    {
                        confirm_control(guard, item)?;
                        if expected_window.is_none() {
                            expected_window = Some(item.window.clone());
                        }
                        if condition.is_some() {
                            pending.push(PendingCondition {
                                step: step.clone(),
                                original: item.clone(),
                            });
                        }
                        break;
                    }

                    if !waiting || guard.now_ms() >= until {
                        return Err(OsWorkflowError::ExpectedOneMatchingControl);
                    }
                    pause_guarded(guard, WAIT_FOR_POLL_MS)?;
                }
                if guard.is_unverified() {
                    break;
                }
                continue;
            }
            BoundOsStep::Action(OsWorkflowAction::Label { text, x, y }) => {
                dispatch(
                    guard,
                    OsWorkflowAction::Label {
                        text: text.clone(),
                        x: *x,
                        y: *y,
                    },
                )?;
                if guard.is_unverified() {
                    break;
                }
                continue;
            }
            BoundOsStep::ClickLabel { .. } | BoundOsStep::Action(_) => {
                let named = matches!(step, BoundOsStep::ClickLabel { .. });
                let Some(frame) = guard.read_frame()? else {
                    return Err(OsWorkflowError::NoCurrentScreen);
                };
                ensure_not_aborted(guard)?;
                guard.saw_frame(&frame);
                guard.observe_frame(&frame, named || !pending.is_empty())?;
                ensure_not_aborted(guard)?;

                let action = if named || expected_window.is_some() {
                    let items = guard.observed_map()?;
                    ensure_not_aborted(guard)?;
                    same_window(expected_window.as_deref(), &items)?;
                    if expected_window.is_some() && items.is_empty() {
                        return Err(OsWorkflowError::ActiveWindowChanged);
                    }
                    expected_window = None;
                    let mut required = std::mem::take(&mut pending);
                    require_conditions(&items, &required)?;

                    let mut resolved_click = None;
                    if let BoundOsStep::ClickLabel { text } = step {
                        let Some(item_idx) = find_label_index(&items, text, None) else {
                            return Err(OsWorkflowError::ExpectedOneMatchingControl);
                        };
                        let item = &items[item_idx];
                        if hit_index(&items, f64::from(item.x), f64::from(item.y)) != Some(item_idx)
                        {
                            return Err(OsWorkflowError::ExpectedOneMatchingControl);
                        }
                        confirm_control(guard, item)?;
                        required.push(PendingCondition {
                            step: step.clone(),
                            original: item.clone(),
                        });
                        resolved_click = Some(OsWorkflowAction::Click {
                            x: Some(item.x),
                            y: Some(item.y),
                        });
                    }

                    if !required.is_empty() {
                        guard.set_recheck_conditions(Some(RecheckConditions { required }));
                    }

                    match resolved_click {
                        Some(click) => click,
                        None => match step {
                            BoundOsStep::Action(act) => act.clone(),
                            _ => unreachable!("named was false"),
                        },
                    }
                } else {
                    match step {
                        BoundOsStep::Action(act) => act.clone(),
                        _ => unreachable!("named was false"),
                    }
                };

                dispatch(guard, action)?;
                if guard.is_unverified() {
                    break;
                }
            }
        }
    }

    ensure_not_aborted(guard)?;
    Ok(if guard.is_unverified() {
        "Couldn\u{2019}t confirm the result. Workflow paused.".to_string()
    } else {
        "Workflow complete".to_string()
    })
}

// ---------------------------------------------------------------------------
// Atomic file persistence & workflow store (`save-file.js` + `workflows.js`)
// ---------------------------------------------------------------------------

/// Atomically writes `data` to `file` via a sibling exclusive temporary file, `fsync`s before
/// rename so a power cut cannot leave a zero-filled file, and cleans up on failure.
pub fn save_workflow_file(file: &Path, data: &[u8]) -> Result<(), OsWorkflowError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let file_name = file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(WORKFLOWS_FILENAME);
    let tmp_name = format!("{file_name}.{pid}.{nanos}.{seq}.tmp");
    let tmp_path = match file.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            fs::create_dir_all(parent).map_err(|e| OsWorkflowError::Custom(e.to_string()))?;
            parent.join(tmp_name)
        }
        _ => PathBuf::from(tmp_name),
    };

    let write_and_rename = || -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        {
            let mut handle = opts.open(&tmp_path)?;
            handle.write_all(data)?;
            if let Err(sync_err) = handle.sync_all() {
                // Network shares that reject fsync still proceed safely like `save-file.js`.
                if !matches!(
                    sync_err.kind(),
                    std::io::ErrorKind::InvalidInput
                        | std::io::ErrorKind::Unsupported
                        | std::io::ErrorKind::PermissionDenied
                ) {
                    return Err(sync_err);
                }
            }
        }
        fs::rename(&tmp_path, file)
    };

    if let Err(err) = write_and_rename() {
        let _ = fs::remove_file(&tmp_path);
        return Err(OsWorkflowError::Custom(err.to_string()));
    }
    Ok(())
}

/// Persisted representation of a saved workflow inside `workflows.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StoredWorkflow {
    /// Legacy / plain-label format (`["step 1", "step 2"]`) compiled with `allow_states = false`.
    V1(Vec<String>),
    /// State-aware format (`{"version": 2, "steps": [...]}`) compiled with `allow_states = true`.
    V2 { steps: Vec<String> },
}

impl StoredWorkflow {
    pub fn compile(&self) -> Result<CompiledOsWorkflow, OsWorkflowError> {
        match self {
            Self::V1(lines) => compile_os_workflow(lines, false),
            Self::V2 { steps } => compile_os_workflow(steps, true),
        }
    }
}

/// Disk-backed or in-memory store of named OpenSky workflows (`workflows.json`).
#[derive(Debug, Clone, Default)]
pub struct OsWorkflowStore {
    entries: Vec<(String, JsonValue)>,
}

impl OsWorkflowStore {
    pub fn load_from_dir(directory: &Path) -> Result<Self, OsWorkflowError> {
        Self::load_from_file(&directory.join(WORKFLOWS_FILENAME))
    }

    pub fn load_from_file(file: &Path) -> Result<Self, OsWorkflowError> {
        if !file.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(file).map_err(|e| OsWorkflowError::Custom(e.to_string()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, OsWorkflowError> {
        let parsed = parse_json(raw)?;
        let JsonValue::Object(entries) = parsed else {
            return Err(OsWorkflowError::InvalidSavedWorkflows);
        };
        Ok(Self { entries })
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        encode_json_object_into(&mut out, &self.entries);
        out
    }

    pub fn save_to_dir(&self, directory: &Path) -> Result<(), OsWorkflowError> {
        self.save_to_file(&directory.join(WORKFLOWS_FILENAME))
    }

    pub fn save_to_file(&self, file: &Path) -> Result<(), OsWorkflowError> {
        save_workflow_file(file, self.to_json_string().as_bytes())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == name)
    }

    pub fn sorted_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.entries.iter().map(|(k, _)| k.clone()).collect();
        names.sort();
        names
    }

    pub fn insert_compiled(
        &mut self,
        name: String,
        lines: Vec<String>,
        uses_states: bool,
    ) -> Result<(), OsWorkflowError> {
        if self.contains(&name) {
            return Err(OsWorkflowError::AlreadyExists);
        }
        let steps_json = JsonValue::Array(lines.into_iter().map(JsonValue::Str).collect());
        let value = if uses_states {
            JsonValue::Object(vec![
                ("version".to_string(), JsonValue::Int(2)),
                ("steps".to_string(), steps_json),
            ])
        } else {
            steps_json
        };
        self.entries.push((name, value));
        Ok(())
    }

    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|(k, _)| k != name);
        self.entries.len() != before
    }

    pub fn compile_entry(&self, name: &str) -> Result<CompiledOsWorkflow, OsWorkflowError> {
        let Some((_, raw_val)) = self.entries.iter().find(|(k, _)| k == name) else {
            return Err(OsWorkflowError::NotFound);
        };
        match raw_val {
            JsonValue::Object(obj) => {
                let is_v2 = obj
                    .iter()
                    .find(|(k, _)| k == "version")
                    .is_some_and(|(_, v)| *v == JsonValue::Int(2));
                if !is_v2 {
                    return Err(OsWorkflowError::InvalidStepCount);
                }
                let Some((_, steps_val)) = obj.iter().find(|(k, _)| k == "steps") else {
                    return Err(OsWorkflowError::InvalidStepCount);
                };
                let lines = decode_step_lines(steps_val)?;
                compile_os_workflow(&lines, true)
            }
            other => {
                let lines = decode_step_lines(other)?;
                compile_os_workflow(&lines, false)
            }
        }
    }
}

fn decode_step_lines(val: &JsonValue) -> Result<Vec<String>, OsWorkflowError> {
    let JsonValue::Array(items) = val else {
        return Err(OsWorkflowError::InvalidStepCount);
    };
    if items.is_empty() || items.len() > MAX_OS_WORKFLOW_STEPS {
        return Err(OsWorkflowError::InvalidStepCount);
    }
    let mut lines = Vec::with_capacity(items.len());
    for item in items {
        let JsonValue::Str(s) = item else {
            return Err(OsWorkflowError::ExpectedLocalCommand);
        };
        lines.push(s.clone());
    }
    Ok(lines)
}

/// Execution context for [`execute_workflow_command`].
#[derive(Debug, Clone)]
pub struct WorkflowOptions {
    pub directory: PathBuf,
    pub voice: bool,
    pub draft: bool,
}

impl WorkflowOptions {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
            voice: false,
            draft: false,
        }
    }

    pub fn with_voice(mut self, voice: bool) -> Self {
        self.voice = voice;
        self
    }

    pub fn with_draft(mut self, draft: bool) -> Self {
        self.draft = draft;
        self
    }
}

/// Executes a top-level workflow command (`list workflows`, `save workflow`, `delete workflow`,
/// `run workflow`) with full voice/bar/draft safety enforcement (`workflow()` in `workflows.js`).
pub fn execute_workflow_command<G, F>(
    text: &str,
    options: &WorkflowOptions,
    guard: &mut G,
    dispatch: F,
) -> Result<String, OsWorkflowError>
where
    G: WorkflowReplayGuard + ?Sized,
    F: FnMut(&mut G, OsWorkflowAction) -> Result<(), OsWorkflowError>,
{
    execute_workflow_command_with_tr(text, options, guard, dispatch, |title| {
        format!("Saved {title}")
    })
}

/// Same as [`execute_workflow_command`], with a custom localization formatter for `"Saved {title}"`.
pub fn execute_workflow_command_with_tr<G, F, T>(
    text: &str,
    options: &WorkflowOptions,
    guard: &mut G,
    dispatch: F,
    tr_saved: T,
) -> Result<String, OsWorkflowError>
where
    G: WorkflowReplayGuard + ?Sized,
    F: FnMut(&mut G, OsWorkflowAction) -> Result<(), OsWorkflowError>,
    T: FnOnce(&str) -> String,
{
    if learning_command(text).is_some() {
        return Err(OsWorkflowError::LearningRequiresBar);
    }

    let pats = patterns();
    let raw = request_body(text);
    let line_owned;
    let line: &str = if options.voice {
        line_owned = clean_transcript(raw);
        &line_owned
    } else {
        raw
    };
    let command = without_trailing_punctuation(line).trim_end();

    if options.draft && !pats.save_wf_draft.is_match(line) {
        return Err(OsWorkflowError::InvalidNameOrArgs);
    }

    let mut store = OsWorkflowStore::load_from_dir(&options.directory)?;

    if pats.list_wf.is_match(command) {
        let names = store.sorted_names();
        return Ok(if names.is_empty() {
            "No saved workflows".to_string()
        } else {
            names.join(", ")
        });
    }

    let mut primary_caps = pats.wf_command_primary.create_captures();
    pats.wf_command_primary.captures(line, &mut primary_caps);

    let (operation, words, single, argument): (&str, &str, Option<&str>, Option<&str>) =
        if primary_caps.is_match() {
            let op = &line[primary_caps.get_group(1).expect("op").range()];
            let w = &line[primary_caps.get_group(2).expect("words").range()];
            let s = primary_caps.get_group(3).map(|sp| &line[sp.range()]);
            let a = primary_caps.get_group(4).map(|sp| &line[sp.range()]);
            (op, w, s, a)
        } else if !pats.wf_trailing_with.is_match(command) {
            let mut bare_caps = pats.wf_command_bare.create_captures();
            pats.wf_command_bare.captures(command, &mut bare_caps);
            if !bare_caps.is_match() {
                return Err(OsWorkflowError::InvalidNameOrArgs);
            }
            let op = &command[bare_caps.get_group(1).expect("op").range()];
            let w = &command[bare_caps.get_group(2).expect("words").range()];
            (op, w, None, None)
        } else {
            return Err(OsWorkflowError::InvalidNameOrArgs);
        };

    if options.voice && !operation.eq_ignore_ascii_case("run") {
        return Err(OsWorkflowError::ChangesRequireBar);
    }

    let trimmed_words = words.trim();
    let mut name = String::with_capacity(trimmed_words.len());
    for (idx, part) in trimmed_words.split_whitespace().enumerate() {
        if idx > 0 {
            name.push('-');
        }
        for ch in part.chars() {
            name.push(ch.to_ascii_lowercase());
        }
    }
    if !pats.wf_valid_name.is_match(&name) {
        return Err(OsWorkflowError::InvalidWorkflowName);
    }

    let exists = store.contains(&name);
    if operation.eq_ignore_ascii_case("save") {
        if exists {
            return Err(OsWorkflowError::AlreadyExists);
        }
        let raw_arg = argument.ok_or(OsWorkflowError::InvalidJson)?;
        let parsed_json = parse_json(raw_arg)?;
        let lines = decode_step_lines(&parsed_json)?;
        let compiled = compile_os_workflow(&lines, true)?;
        store.insert_compiled(name.clone(), lines, compiled.uses_states)?;
        store.save_to_dir(&options.directory)?;
        let mut title = name;
        for field in &compiled.fields {
            title.push_str(" \u{00b7} ");
            title.push_str(field);
        }
        return Ok(tr_saved(&title));
    }

    if !exists {
        return Err(OsWorkflowError::NotFound);
    }

    if operation.eq_ignore_ascii_case("delete") {
        if single.is_some() || argument.is_some() {
            return Err(OsWorkflowError::DeleteTakesOnlyName);
        }
        store.remove(&name);
        store.save_to_dir(&options.directory)?;
        return Ok(format!("Deleted {name}"));
    }

    let template = store.compile_entry(&name)?;
    let bound = bind_os_workflow(&template, argument, single)?;
    replay_os_workflow(&bound, guard, dispatch)
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests porting `opensky/test/workflows.test.js`
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "skystrike-os-workflows-{tag}-{}-{nanos}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn workflows_file(&self) -> PathBuf {
            self.path.join(WORKFLOWS_FILENAME)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct MockGuard {
        clock_ms: u64,
        aborted: bool,
        unverified: bool,
        frame_counter: u64,
        no_frame: bool,
        snapshots: VecDeque<Vec<MappedControl>>,
        default_map: Vec<MappedControl>,
        observed: Vec<MappedControl>,
        looked: Option<String>,
        looked_queue: VecDeque<Option<String>>,
        matches_ok: bool,
        abort_on_matches: bool,
        takeover_on_matches: bool,
        takeover_error: Option<String>,
        seen_matches: Vec<Option<bool>>,
        seen_windows: Vec<String>,
        seen_named_scans: Vec<bool>,
        recheck: Option<RecheckConditions>,
    }

    impl Default for MockGuard {
        fn default() -> Self {
            Self {
                clock_ms: 0,
                aborted: false,
                unverified: false,
                frame_counter: 0,
                no_frame: false,
                snapshots: VecDeque::new(),
                default_map: Vec::new(),
                observed: Vec::new(),
                looked: None,
                looked_queue: VecDeque::new(),
                matches_ok: true,
                abort_on_matches: false,
                takeover_on_matches: false,
                takeover_error: None,
                seen_matches: Vec::new(),
                seen_windows: Vec::new(),
                seen_named_scans: Vec::new(),
                recheck: None,
            }
        }
    }

    impl WorkflowReplayGuard for MockGuard {
        fn is_aborted(&self) -> bool {
            self.aborted
        }

        fn now_ms(&self) -> u64 {
            self.clock_ms
        }

        fn sleep_ms(&mut self, ms: u64) -> Result<(), OsWorkflowError> {
            if self.aborted {
                return Err(OsWorkflowError::Aborted);
            }
            self.clock_ms += ms;
            Ok(())
        }

        fn check_takeover(&mut self) -> Result<(), OsWorkflowError> {
            if let Some(ref msg) = self.takeover_error {
                return Err(OsWorkflowError::Custom(msg.clone()));
            }
            Ok(())
        }

        fn read_frame(&mut self) -> Result<Option<String>, OsWorkflowError> {
            if self.no_frame {
                return Ok(None);
            }
            self.frame_counter += 1;
            Ok(Some(self.frame_counter.to_string()))
        }

        fn map_controls(&mut self, named: bool) -> Result<Vec<MappedControl>, OsWorkflowError> {
            self.seen_named_scans.push(named);
            if let Some(next_looked) = self.looked_queue.pop_front() {
                self.looked = next_looked;
            }
            if let Some(next) = self.snapshots.pop_front() {
                Ok(next)
            } else {
                Ok(self.default_map.clone())
            }
        }

        fn looked_window(&mut self) -> Option<String> {
            self.looked.clone()
        }

        fn observe_frame(&mut self, _frame_id: &str, named: bool) -> Result<(), OsWorkflowError> {
            self.observed = self.map_controls(named)?;
            Ok(())
        }

        fn observed_map(&mut self) -> Result<Vec<MappedControl>, OsWorkflowError> {
            Ok(self.observed.clone())
        }

        fn set_recheck_conditions(&mut self, recheck: Option<RecheckConditions>) {
            self.recheck = recheck;
        }

        fn matches_target(&mut self, target: &MappedControl) -> Result<bool, OsWorkflowError> {
            self.seen_matches.push(target.state);
            self.seen_windows.push(target.window.clone());
            if self.abort_on_matches {
                self.aborted = true;
            }
            if self.takeover_on_matches {
                self.takeover_error = Some("Paused \u{00b7} You took control".into());
            }
            Ok(self.matches_ok)
        }

        fn is_unverified(&self) -> bool {
            self.unverified
        }
    }

    fn button(x: i32) -> MappedControl {
        MappedControl {
            name: "Reports".into(),
            role: "button".into(),
            left: f64::from(x - 4),
            top: 30.0,
            w: 8.0,
            h: 20.0,
            x,
            y: 40,
            window: "main".into(),
            control_id: x.to_string(),
            state: None,
        }
    }

    fn named_ctrl(name: &str, role: &str, state: Option<bool>, x: i32) -> MappedControl {
        MappedControl {
            name: name.into(),
            role: role.into(),
            state,
            ..button(x)
        }
    }

    fn run_cmd(
        dir: &Path,
        guard: &mut MockGuard,
        actions: &mut Vec<OsWorkflowAction>,
        text: &str,
        voice: bool,
    ) -> Result<String, OsWorkflowError> {
        let opts = WorkflowOptions::new(dir).with_voice(voice);
        execute_workflow_command(text, &opts, guard, |_g, act| {
            actions.push(act);
            Ok(())
        })
    }

    #[test]
    fn definitions_survive_reload_without_persisting_replay_inputs() {
        let tmp = TempDirGuard::new("reload");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        assert_eq!(
            run_cmd(&tmp.path, &mut guard, &mut actions, "list workflows", false).unwrap(),
            "No saved workflows"
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                r#"save workflow find-text ["find on page","type {{query}}"]"#,
                false
            )
            .unwrap(),
            "Saved find-text \u{00b7} query"
        );
        let before = fs::read_to_string(tmp.workflows_file()).unwrap();
        assert!(actions.is_empty());

        assert_eq!(
            run_cmd(&tmp.path, &mut guard, &mut actions, "List workflows.", true).unwrap(),
            "find-text"
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "Run workflow find text with Apples then press Enter.",
                true
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            actions,
            vec![
                OsWorkflowAction::Press {
                    text: "primary+f".into()
                },
                OsWorkflowAction::Type {
                    text: "Apples then press Enter".into()
                },
            ]
        );
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);

        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                r#"save workflow find-text ["scroll down"]"#,
                false
            ),
            Err(OsWorkflowError::AlreadyExists)
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "delete workflow find-text",
                true
            ),
            Err(OsWorkflowError::ChangesRequireBar)
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "delete workflow find-text",
                false
            )
            .unwrap(),
            "Deleted find-text"
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow find-text",
                false
            ),
            Err(OsWorkflowError::NotFound)
        );
    }

    #[test]
    fn learning_editing_and_discarding_need_the_bar_even_on_a_typo() {
        let tmp = TempDirGuard::new("learning-bar");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        for input in [
            "learn workflow find text",
            "learn workflow",
            "review workflow",
            "please review workflow {oops",
            "cancel workflow",
            "Hey, Open Sky, could you learn workflow a!",
            "Hey SkyStrike, please learn workflow a!",
        ] {
            assert!(is_workflow(input), "{input}");
            assert_eq!(
                run_cmd(&tmp.path, &mut guard, &mut actions, input, true),
                Err(OsWorkflowError::LearningRequiresBar),
                "{input}"
            );
        }
        assert!(actions.is_empty());
        assert!(!tmp.workflows_file().exists());
    }

    #[test]
    fn lesson_keeps_only_local_template_and_replay_binds_new_controls_and_values() {
        let tmp = TempDirGuard::new("lesson");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let cmd = learning_command("Please learn workflow Select View");
        assert_eq!(
            cmd,
            Some(LearningCommand::Learn {
                name: "select-view".into()
            })
        );
        for bad in ["", "../file", &"a".repeat(49), "8-view", "x !"] {
            assert_eq!(
                learning_command(&format!("learn workflow {bad}")),
                Some(LearningCommand::Invalid),
                "{bad}"
            );
        }
        assert_eq!(learning_command("Explain how I can learn workflows"), None);

        let mut lesson = WorkflowLesson::new("select-view");
        assert_eq!(lesson.draft(), None);
        lesson.add(&[
            OsWorkflowAction::Click {
                x: Some(121),
                y: Some(87),
            },
            OsWorkflowAction::Type {
                text: "private input".into(),
            },
        ]);
        lesson.add(&[
            OsWorkflowAction::Click {
                x: Some(311),
                y: Some(504),
            },
            OsWorkflowAction::Type {
                text: "private second input".into(),
            },
        ]);
        let draft = lesson.draft().unwrap();
        assert_eq!(
            draft,
            r#"save workflow select-view ["click {{control}}","type {{text}}","click {{control2}}","type {{text2}}"]"#
        );
        let debug_repr = format!("{lesson:?}");
        assert!(!debug_repr.contains("private"));
        assert!(!debug_repr.contains("121"));
        assert!(!debug_repr.contains("311"));
        assert!(!tmp.workflows_file().exists());

        let edited = draft
            .replace("select-view", "my-report")
            .replace("{{text}}", "{{query}}");
        let draft_opts = WorkflowOptions::new(&tmp.path).with_draft(true);
        execute_workflow_command(&edited, &draft_opts, &mut guard, |_g, act| {
            actions.push(act);
            Ok(())
        })
        .unwrap();

        let saved = fs::read_to_string(tmp.workflows_file()).unwrap();
        assert!(!saved.contains("private"));
        assert!(actions.is_empty());

        let replay = r#"run workflow my-report {"control":"Reports","query":"press enter","control2":"Search","text2":"new value"}"#;
        guard.default_map = vec![button(42), button(72)];
        assert_eq!(
            run_cmd(&tmp.path, &mut guard, &mut actions, replay, false),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert!(actions.is_empty());

        guard.default_map = vec![button(42), named_ctrl("Search", "button", None, 820)];
        assert_eq!(
            run_cmd(&tmp.path, &mut guard, &mut actions, replay, false).unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            actions,
            vec![
                OsWorkflowAction::Click {
                    x: Some(42),
                    y: Some(40)
                },
                OsWorkflowAction::Type {
                    text: "press enter".into()
                },
                OsWorkflowAction::Click {
                    x: Some(820),
                    y: Some(40)
                },
                OsWorkflowAction::Type {
                    text: "new value".into()
                },
            ]
        );
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), saved);
    }

    #[test]
    fn safe_shortcuts_launches_waits_and_scrolls_survive_round_trip() {
        let tmp = TempDirGuard::new("roundtrip");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let mut lesson = WorkflowLesson::new("travel");
        let steps = vec![
            parse_local_command("open browser").unwrap(),
            OsWorkflowAction::Wait,
            parse_local_command("find on page").unwrap(),
            OsWorkflowAction::Type {
                text: "original".into(),
            },
            parse_local_command("press enter").unwrap(),
            parse_local_command("scroll up 212").unwrap(),
            parse_local_command("scroll down").unwrap(),
            parse_local_command("press tab").unwrap(),
        ];
        lesson.add(&steps);
        let draft = lesson.draft().unwrap();
        run_cmd(&tmp.path, &mut guard, &mut actions, &draft, false).unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow travel with new text",
            false,
        )
        .unwrap();

        let expected: Vec<OsWorkflowAction> = steps
            .into_iter()
            .filter(|s| *s != OsWorkflowAction::Wait)
            .map(|s| match s {
                OsWorkflowAction::Type { .. } => OsWorkflowAction::Type {
                    text: "new text".into(),
                },
                other => other,
            })
            .collect();
        assert_eq!(actions, expected);
    }

    #[test]
    fn saved_press_next_and_prior_mean_pagedown_and_pageup() {
        let tmp = TempDirGuard::new("next-prior");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow reading ["press next","press prior"]"#,
            false,
        )
        .unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            "run workflow reading",
            false,
        )
        .unwrap();
        assert_eq!(
            actions,
            vec![
                OsWorkflowAction::Press {
                    text: "pagedown".into()
                },
                OsWorkflowAction::Press {
                    text: "pageup".into()
                },
            ]
        );
    }

    #[test]
    fn failed_partial_unsafe_or_overlong_lesson_cannot_become_draft() {
        let first = parse_local_command("new tab").unwrap();
        let unsupported_cases = vec![
            OsWorkflowAction::CopyRegion {
                x: 0,
                y: 0,
                w: 100,
                h: 100,
            },
            OsWorkflowAction::Press { text: "1".into() },
            OsWorkflowAction::Press { text: "a".into() },
            OsWorkflowAction::Scroll {
                dy: 600,
                x: Some(123),
                y: Some(456),
            },
            OsWorkflowAction::Scroll {
                dy: 3001,
                x: None,
                y: None,
            },
            OsWorkflowAction::Open {
                text: "unknown private app".into(),
            },
            OsWorkflowAction::Label {
                text: "private".into(),
                x: 500,
                y: 400,
            },
            OsWorkflowAction::DoubleClick {
                x: Some(10),
                y: Some(20),
            },
            OsWorkflowAction::Record { seconds: 5 },
        ];

        for bad in unsupported_cases {
            let mut lesson = WorkflowLesson::new("sample");
            lesson.add(&[first.clone(), bad, first.clone()]);
            lesson.add(std::slice::from_ref(&first));
            assert!(lesson.is_failed());
            assert_eq!(lesson.draft(), None);
            assert!(lesson.lines().is_empty());
            assert!(!format!("{lesson:?}").contains("private"));
        }

        let mut lesson = WorkflowLesson::new("sample");
        lesson.add(&[OsWorkflowAction::Wait]);
        assert_eq!(lesson.draft(), None);
        let fill: Vec<OsWorkflowAction> = vec![first.clone(); MAX_OS_WORKFLOW_STEPS - 1];
        lesson.add(&fill);
        assert!(lesson.draft().is_some());
        lesson.add(std::slice::from_ref(&first));
        assert_eq!(lesson.draft(), None);
    }

    #[test]
    fn draft_edit_is_save_only_never_run_deletion_or_overwrite() {
        let tmp = TempDirGuard::new("draft-only");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow sample ["new tab"]"#,
            false,
        )
        .unwrap();
        let before = fs::read_to_string(tmp.workflows_file()).unwrap();
        let draft_opts = WorkflowOptions::new(&tmp.path).with_draft(true);

        for edit in [
            "run workflow sample",
            "list workflows",
            "delete workflow sample",
            "save workflow new [",
            r#"save workflow sample ["press enter"]"#,
            r#"save workflow new ["type private"]"#,
            r#"save workflow new ["new tab","unknown"]"#,
        ] {
            let res = execute_workflow_command(edit, &draft_opts, &mut guard, |_g, act| {
                actions.push(act);
                Ok(())
            });
            assert!(res.is_err(), "{edit}");
            assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);
            assert!(actions.is_empty());
        }
    }

    #[test]
    fn bad_definitions_and_missing_or_extra_inputs_fail_before_first_action() {
        let tmp = TempDirGuard::new("validation");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let overlong = format!(
            "save workflow sample {}",
            encode_json_string_array(&vec!["wait".to_string(); MAX_OS_WORKFLOW_STEPS + 1])
        );
        for text in [
            "save workflow ../notes []",
            "save workflow sample [",
            r#"save workflow sample ["zoom in","unknown"]"#,
            r#"save workflow sample ["type store me"]"#,
            r#"save workflow sample ["type {{bad name}}"]"#,
            r#"save workflow sample ["press {{key}}"]"#,
            r#"save workflow sample ["scroll down 4000"]"#,
            overlong.as_str(),
        ] {
            assert!(is_workflow(text), "{text}");
            assert!(
                run_cmd(&tmp.path, &mut guard, &mut actions, text, false).is_err(),
                "{text}"
            );
        }
        assert!(!is_workflow("Explain how to run workflow examples"));
        assert!(!tmp.workflows_file().exists());

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow sample ["new tab","type {{one}}","type {{two}}"]"#,
            false,
        )
        .unwrap();

        for suffix in [
            "",
            " with yes",
            r#" {"one":"x","two":3}"#,
            r#" {"one":"x","two":"y","z":"a"}"#,
            r#" {"one":"x","__proto__":"z"}"#,
        ] {
            let cmd = format!("run workflow sample{suffix}");
            assert!(
                run_cmd(&tmp.path, &mut guard, &mut actions, &cmd, false).is_err(),
                "{cmd}"
            );
        }
        assert!(actions.is_empty());

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"run workflow sample {"one":"{{two}}","two":"click"}"#,
            false,
        )
        .unwrap();
        assert_eq!(
            actions[1..],
            [
                OsWorkflowAction::Type {
                    text: "{{two}}".into()
                },
                OsWorkflowAction::Type {
                    text: "click".into()
                },
            ]
        );

        fs::write(tmp.workflows_file(), "{").unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "delete workflow sample",
                false
            ),
            Err(OsWorkflowError::InvalidJson)
        );
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), "{");
    }

    #[test]
    fn control_name_must_fit_96_chars_at_save_and_bind_time() {
        let tmp = TempDirGuard::new("len96");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let label = format!("{}April", "Report ".repeat(13));
        assert_eq!(utf16_len(&label), 96);
        guard.default_map = vec![named_ctrl(&label, "button", None, 100)];

        for verb in ["click", "expect", "wait for"] {
            let name = verb.replace(' ', "-");
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!(r#"save workflow {name} ["{verb} {label}"]"#),
                false,
            )
            .unwrap();
            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!("run workflow {name}"),
                    false
                )
                .unwrap(),
                "Workflow complete"
            );
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                &format!(r#"save workflow by-{name} ["new tab","{verb} {{{{target}}}}"]"#),
                false,
            )
            .unwrap();
            let before = fs::read_to_string(tmp.workflows_file()).unwrap();

            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!(r#"save workflow invalid ["{verb} {label}!"]"#),
                    false
                ),
                Err(OsWorkflowError::InvalidControlNameLength)
            );
            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!("run workflow by-{name} with {label}!"),
                    false
                ),
                Err(OsWorkflowError::InvalidControlNameLength)
            );
            assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);
        }
        assert_eq!(
            actions,
            vec![OsWorkflowAction::Click {
                x: Some(100),
                y: Some(40)
            }]
        );
    }

    #[test]
    fn each_state_requires_one_control_of_right_kind_with_explicit_boolean() {
        let tmp = TempDirGuard::new("states");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        for (role, yes, no) in [
            ("tab", "selected", "unselected"),
            ("radio", "selected", "unselected"),
            ("checkbox", "checked", "unchecked"),
            ("switch", "checked", "unchecked"),
            ("menuitem", "expanded", "collapsed"),
        ] {
            for (word, expected) in [(yes, true), (no, false)] {
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!(r#"save workflow sample ["expect {word} Preview","scroll down"]"#),
                    false,
                )
                .unwrap();
                let right = named_ctrl("Preview", role, Some(expected), 100);
                let bad_lists = vec![
                    vec![named_ctrl("Preview", role, Some(!expected), 100)],
                    vec![named_ctrl("Preview", role, None, 100)],
                    vec![named_ctrl("Preview", "button", Some(expected), 100)],
                    vec![
                        right.clone(),
                        named_ctrl("Preview", role, Some(!expected), 200),
                    ],
                    vec![right.clone(), named_ctrl("Preview", "button", None, 200)],
                    vec![named_ctrl(
                        &format!("{word} Preview"),
                        role,
                        Some(expected),
                        100,
                    )],
                ];
                for list in bad_lists {
                    guard.default_map = list;
                    assert_eq!(
                        run_cmd(
                            &tmp.path,
                            &mut guard,
                            &mut actions,
                            "run workflow sample",
                            false
                        ),
                        Err(OsWorkflowError::ExpectedOneMatchingControl)
                    );
                    assert!(actions.is_empty());
                }

                guard.default_map = vec![right];
                assert_eq!(
                    run_cmd(
                        &tmp.path,
                        &mut guard,
                        &mut actions,
                        "run workflow sample",
                        false
                    )
                    .unwrap(),
                    "Workflow complete"
                );
                assert_eq!(actions.drain(..).count(), 1);
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    "delete workflow sample",
                    false,
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn existing_labels_explicit_names_and_input_values_keep_literal_meaning() {
        let tmp = TempDirGuard::new("literal-labels");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        fs::write(
            tmp.workflows_file(),
            r#"{"old":["expect Selected photos"]}"#,
        )
        .unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow literal ["expect named Selected photos"]"#,
            false,
        )
        .unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow parameter ["expect {{label}}"]"#,
            false,
        )
        .unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow selected ["expect selected {{label}}"]"#,
            false,
        )
        .unwrap();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow click ["click Selected photos"]"#,
            false,
        )
        .unwrap();

        let before = fs::read_to_string(tmp.workflows_file()).unwrap();
        guard.default_map = vec![named_ctrl("Selected photos", "button", None, 200)];
        for suffix in ["old", "literal", "parameter with Selected photos", "click"] {
            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!("run workflow {suffix}"),
                    false
                )
                .unwrap(),
                "Workflow complete"
            );
        }
        assert_eq!(
            actions,
            vec![OsWorkflowAction::Click {
                x: Some(200),
                y: Some(40)
            }]
        );

        guard.default_map = vec![named_ctrl("Travel", "tab", Some(true), 120)];
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow parameter with selected Travel",
                false
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow selected with Travel",
                true
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(fs::read_to_string(tmp.workflows_file()).unwrap(), before);

        guard.default_map = vec![named_ctrl("photos", "tab", Some(true), 120)];
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow old",
                false
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow literal",
                false
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
    }

    #[test]
    fn broken_conditions_and_unknown_versions_fail_before_first_step() {
        let tmp = TempDirGuard::new("broken-cond");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let over96 = format!("expect checked {}", "a".repeat(97));
        for cond in [
            "expect selected",
            "expect named",
            "wait for expanded {{bad key}}",
            over96.as_str(),
        ] {
            let payload = encode_json_string_array(&["scroll down".into(), cond.into()]);
            assert!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    &format!("save workflow bad {payload}"),
                    false
                )
                .is_err(),
                "{cond}"
            );
        }

        fs::write(
            tmp.workflows_file(),
            r#"{"bad":{"version":3,"steps":["scroll down"]}}"#,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow bad",
                false
            ),
            Err(OsWorkflowError::InvalidStepCount)
        );
        assert!(actions.is_empty());
    }

    #[test]
    fn wait_for_state_pins_window_and_empty_first_scan_binds_looked_window() {
        let tmp = TempDirGuard::new("window-pin");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let off = named_ctrl("Wi-Fi", "switch", Some(false), 130);
        let on = named_ctrl("Wi-Fi", "switch", Some(true), 130);
        let mut other_win = on.clone();
        other_win.window = "other".into();

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow connect ["wait for checked Wi-Fi","scroll down"]"#,
            false,
        )
        .unwrap();

        guard.snapshots = VecDeque::from([
            vec![off.clone()],
            vec![other_win],
            vec![off],
            vec![on.clone()],
            vec![on],
        ]);
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow connect",
                false
            ),
            Err(OsWorkflowError::ActiveWindowChanged)
        );
        assert!(actions.is_empty());

        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow connect",
                false
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(guard.seen_matches, vec![Some(true)]);
        assert_eq!(guard.seen_windows, vec!["main".to_string()]);
        assert!(!guard.seen_named_scans.is_empty() && guard.seen_named_scans.iter().all(|&n| n));
        assert_eq!(actions.len(), 1);

        // Empty first scan still binds `expected_window` via `looked_window()`.
        actions.clear();
        let mut replacement = named_ctrl("Preview", "checkbox", Some(false), 240);
        replacement.window = "replacement".into();
        guard.snapshots = VecDeque::from([vec![], vec![replacement]]);
        guard.looked_queue = VecDeque::from([Some("main".into()), Some("replacement".into())]);
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow inspect ["wait for unchecked Preview","scroll down"]"#,
            false,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow inspect",
                false
            ),
            Err(OsWorkflowError::ActiveWindowChanged)
        );
        assert!(actions.is_empty());
    }

    #[test]
    fn stale_replaced_or_post_resolution_changed_prerequisite_blocks_action() {
        let tmp = TempDirGuard::new("prereq");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        let preview = named_ctrl("Preview", "checkbox", Some(true), 200);
        let export_btn = named_ctrl("Export", "button", None, 320);
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow publish ["expect checked Preview","click Export"]"#,
            false,
        )
        .unwrap();

        let mutations = vec![
            vec![],
            vec![named_ctrl("Preview", "checkbox", Some(false), 200)],
            vec![named_ctrl("Preview", "checkbox", Some(true), 240)],
            vec![named_ctrl("Preview", "switch", Some(true), 200)],
            vec![
                preview.clone(),
                named_ctrl("Preview", "checkbox", Some(false), 240),
            ],
        ];
        for mut second in mutations {
            second.push(export_btn.clone());
            guard.snapshots = VecDeque::from([vec![preview.clone(), export_btn.clone()], second]);
            assert_eq!(
                run_cmd(
                    &tmp.path,
                    &mut guard,
                    &mut actions,
                    "run workflow publish",
                    false
                ),
                Err(OsWorkflowError::TargetChanged)
            );
            assert!(actions.is_empty());
        }

        // Also verify `RecheckConditions` blocks an action when a prerequisite flips during review.
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow review ["expect selected Page 1","scroll down"]"#,
            false,
        )
        .unwrap();
        let selected_tab = named_ctrl("Page 1", "tab", Some(true), 80);
        let unselected_tab = named_ctrl("Page 1", "tab", Some(false), 80);
        guard.snapshots = VecDeque::from([
            vec![selected_tab.clone()],
            vec![selected_tab],
            vec![unselected_tab],
        ]);
        let opts = WorkflowOptions::new(&tmp.path);
        let res = execute_workflow_command("run workflow review", &opts, &mut guard, |g, act| {
            if let Some(recheck) = g.recheck.clone() {
                recheck.verify(g)?;
            }
            actions.push(act);
            Ok(())
        });
        assert_eq!(res, Err(OsWorkflowError::TargetChanged));
        assert!(actions.is_empty());
    }

    #[test]
    fn abort_takeover_truncation_overlap_and_unverified_guards_stop_replay() {
        let tmp = TempDirGuard::new("guards");
        let mut actions = Vec::new();

        // 1. Overlapping controls at the same coordinates fail `hit_control` uniqueness.
        let mut guard = MockGuard::default();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow choose ["click Reports","next tab"]"#,
            false,
        )
        .unwrap();
        let mut overlapping = button(50);
        overlapping.name = "Other".into();
        overlapping.control_id = "other".into();
        guard.default_map = vec![button(50), overlapping];
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow choose",
                false
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert!(actions.is_empty());

        // Stale native handle (`matches_target == false`) and missing screen (`no_frame == true`).
        guard.default_map = vec![button(50)];
        guard.matches_ok = false;
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow choose",
                false
            ),
            Err(OsWorkflowError::TargetChanged)
        );
        guard.matches_ok = true;
        guard.no_frame = true;
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow choose",
                false
            ),
            Err(OsWorkflowError::NoCurrentScreen)
        );
        assert!(actions.is_empty());

        // 2. Truncated UIA snapshot returns empty control map on `named = true`.
        let raw_controls: Vec<RawControl> = (0..130)
            .map(|i| RawControl {
                id: i.to_string(),
                name: if i == 129 {
                    "Save".into()
                } else {
                    format!("Item {i}")
                },
                role: "button".into(),
                state: None,
                x: f64::from((i % 20) * 50),
                y: f64::from((i / 20) * 50),
                width: 40.0,
                height: 40.0,
            })
            .collect();
        let bounds = ControlBounds {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 1000.0,
        };
        let truncated_snap = ControlSnapshot {
            window: "main".into(),
            controls: raw_controls[..64].to_vec(),
            truncated: true,
        };
        assert!(build_control_map(&truncated_snap, bounds, true).is_empty());
        let full_snap = ControlSnapshot {
            window: "main".into(),
            controls: raw_controls,
            truncated: false,
        };
        let mapped = build_control_map(&full_snap, bounds, true);
        let save_ctrl = find_label(&mapped, "Save").unwrap();
        assert_eq!((save_ctrl.x, save_ctrl.y), (470, 320));

        // 3. Abort & takeover during `confirm` halt before later input.
        for do_abort in [true, false] {
            let mut g = MockGuard {
                default_map: vec![named_ctrl("File", "menuitem", Some(true), 200)],
                abort_on_matches: do_abort,
                takeover_on_matches: !do_abort,
                ..Default::default()
            };
            run_cmd(
                &tmp.path,
                &mut g,
                &mut actions,
                &format!(
                    r#"save workflow pub-{} ["expect expanded File","scroll down"]"#,
                    if do_abort { "a" } else { "t" }
                ),
                false,
            )
            .unwrap();
            let err = run_cmd(
                &tmp.path,
                &mut g,
                &mut actions,
                &format!("run workflow pub-{}", if do_abort { "a" } else { "t" }),
                false,
            )
            .unwrap_err();
            if do_abort {
                assert_eq!(err, OsWorkflowError::Aborted);
            } else {
                assert!(err.to_string().contains("took control"));
            }
            assert!(actions.is_empty());
        }

        // 4. Unverified step halts remaining steps and reports paused confirmation message.
        let mut g = MockGuard {
            default_map: vec![button(20)],
            ..Default::default()
        };
        run_cmd(
            &tmp.path,
            &mut g,
            &mut actions,
            r#"save workflow inspect ["expect Reports","next tab","zoom in"]"#,
            false,
        )
        .unwrap();
        let opts = WorkflowOptions::new(&tmp.path);
        let msg = execute_workflow_command("run workflow inspect", &opts, &mut g, |g_ref, act| {
            actions.push(act);
            g_ref.unverified = true;
            Ok(())
        })
        .unwrap();
        assert_eq!(msg, "Couldn\u{2019}t confirm the result. Workflow paused.");
        assert_eq!(
            actions,
            vec![OsWorkflowAction::Press {
                text: "ctrl+tab".into()
            }]
        );
    }

    #[test]
    fn voice_greetings_preserve_internal_spaces_and_uia_bridge_redacts_secrets() {
        let tmp = TempDirGuard::new("voice-and-uia");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow sample ["type {{value}}"]"#,
            false,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "Hey, Open Sky, can you please run workflow sample with My  File?",
                true
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "Hey SkyStrike, could you run workflow sample with Apples?",
                true
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            actions,
            vec![
                OsWorkflowAction::Type {
                    text: "My  File".into()
                },
                OsWorkflowAction::Type {
                    text: "Apples".into()
                },
            ]
        );

        // Verify secret & bidi redaction in `clean_control_name` + `control_snapshot_from_uia`.
        for secret in [
            "sk-live-123456",
            "ghp_abcdef123456",
            "Bearer eyJhbGci",
            "user@example.com",
            "https://internal.corp",
            "Enter password",
            "Code 123 456",
            "Spoof\u{202E}Save",
        ] {
            assert_eq!(clean_control_name(secret), "", "{secret}");
        }

        let win = WindowIdentity {
            hwnd: 0x1020,
            pid: 4242,
            creation_time_100ns: 999,
        };
        let uia_elements = vec![
            UiElement {
                runtime_id: vec![42, 1],
                name: "Auto-Save".into(),
                control_type: "CheckBox".into(),
                bounds: [100, 50, 200, 90],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: Some(true),
                is_expanded: None,
            },
            UiElement {
                runtime_id: vec![42, 2],
                name: "API Key".into(),
                control_type: "Button".into(),
                bounds: [300, 50, 400, 90],
                is_enabled: true,
                is_password: false,
                is_selected: None,
                is_checked: None,
                is_expanded: None,
            },
        ];
        assert!(OsUiCondition::Checked.satisfied_by_uia(&uia_elements[0]));
        let snap = control_snapshot_from_uia(win, &uia_elements, false);
        let mapped = build_control_map(
            &snap,
            ControlBounds {
                x: 0.0,
                y: 0.0,
                width: 1000.0,
                height: 1000.0,
            },
            true,
        );
        // "API Key" is redacted by `clean_control_name`, leaving only "Auto-Save".
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].name, "Auto-Save");
        assert!(OsUiCondition::Checked.satisfied_by(&mapped[0]));

        let click_cmd = OsWorkflowAction::Click {
            x: Some(500),
            y: Some(250),
        }
        .to_action_command(1920, 1080, None)
        .unwrap();
        assert_eq!(
            click_cmd,
            ActionCommand::Click {
                x: 960,
                y: 270,
                button: MouseButton::Left,
                count: 1,
            }
        );
    }

    #[test]
    fn delayed_control_re_resolves_after_movement_and_page_advance_guards_selected_tab() {
        let tmp = TempDirGuard::new("delayed-and-advance");
        let mut guard = MockGuard::default();
        let mut actions = Vec::new();

        // Delayed appearance during `wait for`, followed by coordinate shift before `click`.
        guard.snapshots = VecDeque::from([vec![], vec![button(80)], vec![button(100)]]);
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow choose ["wait for {{label}}","click {{label}}"]"#,
            false,
        )
        .unwrap();
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow choose with reports",
                false
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            actions,
            vec![OsWorkflowAction::Click {
                x: Some(100),
                y: Some(40)
            }]
        );
        assert!(guard.snapshots.is_empty());

        // `expect selected Page 1` -> `click Next` -> `expect selected Page 2` succeeds on Page 1
        // and refuses to advance past Page 2 on a second run.
        actions.clear();
        run_cmd(
            &tmp.path,
            &mut guard,
            &mut actions,
            r#"save workflow advance ["expect selected Page 1","click Next","expect selected Page 2"]"#,
            false,
        )
        .unwrap();
        let page_snapshot = |selected_page: i32| -> Vec<MappedControl> {
            vec![
                named_ctrl("Page 1", "tab", Some(selected_page == 1), 100),
                named_ctrl("Page 2", "tab", Some(selected_page == 2), 200),
                named_ctrl("Page 3", "tab", Some(selected_page == 3), 300),
                named_ctrl("Next", "button", None, 400),
            ]
        };
        guard.snapshots = VecDeque::from([page_snapshot(1), page_snapshot(1), page_snapshot(2)]);
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow advance",
                false
            )
            .unwrap(),
            "Workflow complete"
        );
        assert_eq!(
            std::mem::take(&mut actions),
            vec![OsWorkflowAction::Click {
                x: Some(400),
                y: Some(40)
            }]
        );

        // Already on Page 2: fails at step 1 before clicking Next.
        guard.snapshots = VecDeque::from([page_snapshot(2)]);
        assert_eq!(
            run_cmd(
                &tmp.path,
                &mut guard,
                &mut actions,
                "run workflow advance",
                false
            ),
            Err(OsWorkflowError::ExpectedOneMatchingControl)
        );
        assert!(actions.is_empty());
    }
}
