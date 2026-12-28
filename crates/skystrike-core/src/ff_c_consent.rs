//! Consent and recipient scope verification before the first frame of a real run.
//!
//! Pure-Rust port of Freefall's `clients/core/src/consent.rs` (`Disclosure.Consent`
//! equivalent for headless/terminal runs): the user sees every recipient that will
//! receive the screen, typed text, and app text, and must say yes before anything
//! is captured.
//!
//! Accepted recipient sets are persisted as JSON in `~/.freefall/client-consent.json`
//! (with `USERPROFILE` checked before `HOME` on Windows). A later run whose
//! recipients are all in the previously accepted set proceeds without prompting;
//! any newly introduced recipient (such as another model provider or hosted safety
//! check) triggers a fresh prompt naming what changed. Local-only runs with no
//! hosted recipients still require an initial yes.
//!
//! `--fake` runs send only a fixture frame and never construct a consent gate.
//!
//! Self-contained within `skystrike-core`: uses only `std`, `serde`, and `thiserror`,
//! with a strict RFC 8259 JSON encoder/decoder for the stored consent file so no
//! `serde_json` dependency is required.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fmt;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::channel;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The file accepted recipients are stored in, under `~/.freefall`.
pub const FILE: &str = "client-consent.json";

/// Default directory name under the user's home folder.
pub const DEFAULT_DIR: &str = ".freefall";

/// How long the terminal question waits for a line before calling `idle`.
pub const IDLE_EVERY: Duration = Duration::from_millis(50);

/// Maximum JSON nesting depth allowed when skipping unknown fields in a consent file.
const MAX_JSON_DEPTH: usize = 64;

/// Shows the question and reads the answer; returns `None` when no one can answer.
///
/// While waiting for an answer, implementations call `idle` repeatedly so the
/// runner can keep servicing the brain socket's keepalive pings and a user who
/// takes a minute to read the prompt does not lose the session (Freefall #2555).
pub type Ask = Box<dyn FnMut(&str, &mut dyn FnMut()) -> Option<String>>;

/// Errors returned when parsing a stored consent JSON document.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConsentJsonError {
    #[error("unexpected end of JSON input")]
    UnexpectedEof,
    #[error("unexpected byte {found:?} at offset {offset}")]
    UnexpectedByte { found: u8, offset: usize },
    #[error("invalid JSON string escape at offset {offset}")]
    InvalidEscape { offset: usize },
    #[error("invalid UTF-8 in JSON string at offset {offset}")]
    InvalidUtf8 { offset: usize },
    #[error("invalid JSON number at offset {offset}")]
    InvalidNumber { offset: usize },
    #[error("JSON nesting depth exceeded")]
    DepthExceeded,
    #[error("duplicate field `{0}` in consent JSON")]
    DuplicateField(String),
    #[error("missing required `accepted` field in consent JSON")]
    MissingAccepted,
    #[error("trailing non-whitespace content at offset {offset}")]
    TrailingData { offset: usize },
}

/// Persisted set of recipient names the user has already consented to.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stored {
    pub accepted: BTreeSet<String>,
}

impl Stored {
    /// Serializes the accepted recipient set as pretty-printed JSON matching
    /// `serde_json::to_string_pretty`.
    pub fn to_json_pretty(&self) -> String {
        if self.accepted.is_empty() {
            return "{\n  \"accepted\": []\n}".to_string();
        }
        let mut out = String::from("{\n  \"accepted\": [\n");
        let len = self.accepted.len();
        for (idx, name) in self.accepted.iter().enumerate() {
            out.push_str("    ");
            write_json_string(&mut out, name);
            if idx + 1 < len {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ]\n}");
        out
    }

    /// Parses a stored consent JSON document containing an `"accepted"` array of strings.
    pub fn from_json(input: &str) -> Result<Self, ConsentJsonError> {
        let mut parser = JsonParser::new(input);
        let stored = parser.parse_stored()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(ConsentJsonError::TrailingData { offset: parser.pos });
        }
        Ok(stored)
    }
}

/// Names the recipients and asks for a yes, once per recipient set.
pub struct Gate {
    /// Where the accepted set is kept. `None` means nothing is remembered (no home dir).
    path: Option<PathBuf>,
    /// `--yes`: the user accepted on the command line.
    yes: bool,
    /// Shows the question and reads the answer. `None`: no one can answer
    /// (no terminal, end of input).
    ask: Ask,
    /// What is shared and how to stop, printed once the user says yes.
    sharing: Option<String>,
}

impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("path", &self.path)
            .field("yes", &self.yes)
            .field("sharing", &self.sharing)
            .finish_non_exhaustive()
    }
}

impl Gate {
    /// Creates a consent gate backed by `path` with an explicit `ask` callback.
    pub fn new(path: Option<PathBuf>, yes: bool, ask: Ask) -> Self {
        Gate {
            path,
            yes,
            ask,
            sharing: None,
        }
    }

    /// Prints `line` (what is shared, how to stop) after the yes, never before
    /// the question or on refusal.
    pub fn sharing(mut self, line: String) -> Self {
        self.sharing = Some(line);
        self
    }

    /// The gate of a real run in a terminal: `~/.freefall/client-consent.json`,
    /// asking on stderr and reading the answer from stdin.
    pub fn terminal(yes: bool) -> Self {
        Gate::new(default_path(), yes, Box::new(ask_terminal))
    }

    /// Returns the consent file path, if persistence is enabled.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns whether `--yes` auto-acceptance is enabled on this gate.
    pub fn is_yes(&self) -> bool {
        self.yes
    }

    /// Returns the recipients accepted so far, or `None` before the first yes
    /// (or if the file is missing/unreadable/corrupt).
    pub fn accepted_recipients(&self) -> Option<BTreeSet<String>> {
        self.accepted()
    }

    /// The recipients accepted so far; `None` before the first yes.
    fn accepted(&self) -> Option<BTreeSet<String>> {
        let text = std::fs::read_to_string(self.path.as_ref()?).ok()?;
        Stored::from_json(&text).ok().map(|s| s.accepted)
    }

    fn remember(&self, accepted: BTreeSet<String>) -> Result<(), String> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            create_private_dir(dir)
                .map_err(|e| format!("cannot keep the consent in {}: {e}", dir.display()))?;
        }
        let text = Stored { accepted }.to_json_pretty();
        write_private_file(path, text.as_bytes())
            .map_err(|e| format!("cannot keep the consent in {}: {e}", path.display()))
    }

    /// Returns `Ok(())` once the user accepted every name in `recipients` (now or
    /// on an earlier run); returns `Err` (and captures no frame) otherwise.
    ///
    /// `output` receives status lines explaining the outcome (and the optional
    /// sharing notice once accepted). `idle` runs while the question waits for an
    /// answer (see [`Ask`]).
    pub fn check(
        &mut self,
        recipients: &[String],
        output: &mut dyn FnMut(String),
        idle: &mut dyn FnMut(),
    ) -> Result<(), String> {
        let before = self.accepted();
        let new = unaccepted_recipients(before.as_ref(), recipients);
        if before.is_some() && new.is_empty() {
            output("consent: accepted on an earlier run for these recipients".into());
            output_sharing(&self.sharing, output);
            return Ok(());
        }
        let whom = format_recipients(recipients);
        if self.yes {
            output(format!("consent: accepted with --yes for {whom}"));
        } else {
            let changed = if before.is_some() {
                let names: Vec<&str> = new.iter().map(|s| s.as_str()).collect();
                format!(
                    " The recipients changed since you last accepted: {} is new.",
                    names.join(", ")
                )
            } else {
                String::new()
            };
            let question = format!(
                "SkyStrike sends your screen, the text you type and the text of the app you use to {whom}, \
                 while this run lasts.{changed} No screen is sent before you accept. \
                 Press Enter to accept, or type n and Enter to stop: "
            );
            let answer = (self.ask)(&question, idle);
            let yes = answer.as_deref().is_some_and(is_affirmative);
            if !yes {
                return Err(match answer {
                    None => {
                        "no screen sent: SkyStrike needs your yes before the first frame, and no one could \
                         answer (no terminal). Run it in a terminal, or add --yes to accept the recipients \
                         it names."
                            .into()
                    }
                    Some(_) => "no screen sent: you did not accept".into(),
                });
            }
            output(format!("consent: accepted for {whom}"));
        }
        let mut accepted = before.unwrap_or_default();
        accepted.extend(recipients.iter().cloned());
        self.remember(accepted)?;
        output_sharing(&self.sharing, output);
        Ok(())
    }
}

/// Returns whether a terminal consent response counts as acceptance
/// (empty/Enter, `y`, or `yes`, ignoring surrounding whitespace and ASCII case).
pub fn is_affirmative(answer: &str) -> bool {
    let trimmed = answer.trim().to_ascii_lowercase();
    trimmed.is_empty() || trimmed == "y" || trimmed == "yes"
}

/// Returns recipients in `recipients` that are not yet present in `accepted`,
/// preserving their first-seen order without duplicates.
pub fn unaccepted_recipients<'a>(
    accepted: Option<&BTreeSet<String>>,
    recipients: &'a [String],
) -> Vec<&'a String> {
    let mut seen = BTreeSet::new();
    recipients
        .iter()
        .filter(|r| !accepted.is_some_and(|a| a.contains(*r)))
        .filter(|r| seen.insert(r.as_str()))
        .collect()
}

fn format_recipients(recipients: &[String]) -> String {
    if recipients.is_empty() {
        "the brain on this computer; it names no hosted service".to_string()
    } else {
        let mut seen = BTreeSet::new();
        let unique: Vec<&str> = recipients
            .iter()
            .map(String::as_str)
            .filter(|r| seen.insert(*r))
            .collect();
        unique.join(", ")
    }
}

fn output_sharing(sharing: &Option<String>, output: &mut dyn FnMut(String)) {
    if let Some(line) = sharing {
        output(line.clone());
    }
}

/// `~/.freefall/client-consent.json`: the user's home, `USERPROFILE` first on
/// Windows (a `HOME` set by Git Bash or MSYS may point elsewhere), `HOME` first
/// everywhere else.
pub fn default_path() -> Option<PathBuf> {
    default_path_in(DEFAULT_DIR)
}

/// `<home>/<dir_name>/client-consent.json` using the platform home precedence.
pub fn default_path_in(dir_name: &str) -> Option<PathBuf> {
    default_path_with(dir_name, cfg!(windows), |name| std::env::var_os(name))
}

fn default_path_with<F>(dir_name: &str, prefer_userprofile: bool, mut env_var: F) -> Option<PathBuf>
where
    F: FnMut(&str) -> Option<OsString>,
{
    let order = if prefer_userprofile {
        ["USERPROFILE", "HOME"]
    } else {
        ["HOME", "USERPROFILE"]
    };
    let home = order
        .iter()
        .find_map(|name| env_var(name).filter(|h| !h.is_empty()))?;
    Some(Path::new(&home).join(dir_name).join(FILE))
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir)
    }
}

fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        file.write_all(bytes)
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, bytes)
    }
}

/// Prints the question on stderr and reads the answer from stdin; returns `None`
/// when stdin is not a terminal (a menu entry, a pipe) or at end of input.
///
/// Reading happens on a dedicated thread so `idle` keeps firing while the user
/// reads the prompt.
fn ask_terminal(question: &str, idle: &mut dyn FnMut()) -> Option<String> {
    if !std::io::stdin().is_terminal() {
        return None;
    }
    eprint!("{question}");
    let _ = std::io::stderr().flush();
    let (tx, rx) = channel();
    std::thread::Builder::new()
        .name("consent-answer".into())
        .spawn(move || {
            let mut line = String::new();
            let answer = match std::io::stdin().lock().read_line(&mut line) {
                Ok(0) | Err(_) => None,
                Ok(_) => Some(line),
            };
            let _ = tx.send(answer);
        })
        .ok()?;
    wait_for_answer(&rx, idle)
}

/// Waits for the answer on `rx`, calling `idle` every [`IDLE_EVERY`] until it arrives.
fn wait_for_answer(rx: &Receiver<Option<String>>, idle: &mut dyn FnMut()) -> Option<String> {
    loop {
        match rx.recv_timeout(IDLE_EVERY) {
            Ok(answer) => return answer,
            Err(RecvTimeoutError::Timeout) => idle(),
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

// ---------------------------------------------------------------------------
// Self-contained RFC 8259 JSON encoder / decoder for `Stored`
// ---------------------------------------------------------------------------

fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Result<u8, ConsentJsonError> {
        let b = self.peek().ok_or(ConsentJsonError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ConsentJsonError> {
        self.skip_ws();
        let offset = self.pos;
        let found = self.bump()?;
        if found == expected {
            Ok(())
        } else {
            Err(ConsentJsonError::UnexpectedByte { found, offset })
        }
    }

    fn parse_stored(&mut self) -> Result<Stored, ConsentJsonError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut accepted: Option<BTreeSet<String>> = None;

        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Err(ConsentJsonError::MissingAccepted);
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            if key == "accepted" {
                if accepted.is_some() {
                    return Err(ConsentJsonError::DuplicateField(key));
                }
                accepted = Some(self.parse_string_set()?);
            } else {
                self.skip_value(0)?;
            }
            self.skip_ws();
            let offset = self.pos;
            match self.bump()? {
                b',' => continue,
                b'}' => break,
                found => return Err(ConsentJsonError::UnexpectedByte { found, offset }),
            }
        }

        let accepted = accepted.ok_or(ConsentJsonError::MissingAccepted)?;
        Ok(Stored { accepted })
    }

    fn parse_string_set(&mut self) -> Result<BTreeSet<String>, ConsentJsonError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut set = BTreeSet::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(set);
        }
        loop {
            self.skip_ws();
            let item = self.parse_string()?;
            set.insert(item);
            self.skip_ws();
            let offset = self.pos;
            match self.bump()? {
                b',' => continue,
                b']' => break,
                found => return Err(ConsentJsonError::UnexpectedByte { found, offset }),
            }
        }
        Ok(set)
    }

    fn parse_string(&mut self) -> Result<String, ConsentJsonError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    let slice =
                        std::str::from_utf8(&self.bytes[chunk_start..self.pos]).map_err(|_| {
                            ConsentJsonError::InvalidUtf8 {
                                offset: chunk_start,
                            }
                        })?;
                    out.push_str(slice);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let slice =
                        std::str::from_utf8(&self.bytes[chunk_start..self.pos]).map_err(|_| {
                            ConsentJsonError::InvalidUtf8 {
                                offset: chunk_start,
                            }
                        })?;
                    out.push_str(slice);
                    let esc_offset = self.pos;
                    self.pos += 1;
                    let esc = self.bump()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4(esc_offset)?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate: must be followed by \uXXXX low surrogate.
                                if self.peek() != Some(b'\\') {
                                    return Err(ConsentJsonError::InvalidEscape {
                                        offset: esc_offset,
                                    });
                                }
                                self.pos += 1;
                                if self.bump()? != b'u' {
                                    return Err(ConsentJsonError::InvalidEscape {
                                        offset: esc_offset,
                                    });
                                }
                                let low = self.parse_hex4(esc_offset)?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(ConsentJsonError::InvalidEscape {
                                        offset: esc_offset,
                                    });
                                }
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(combined)
                                    .ok_or(ConsentJsonError::InvalidEscape { offset: esc_offset })?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(ConsentJsonError::InvalidEscape { offset: esc_offset });
                            } else {
                                char::from_u32(code as u32)
                                    .ok_or(ConsentJsonError::InvalidEscape { offset: esc_offset })?
                            };
                            out.push(ch);
                        }
                        _ => return Err(ConsentJsonError::InvalidEscape { offset: esc_offset }),
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(ConsentJsonError::UnexpectedByte {
                        found: b,
                        offset: self.pos,
                    });
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err(ConsentJsonError::UnexpectedEof)
    }

    fn parse_hex4(&mut self, err_offset: usize) -> Result<u16, ConsentJsonError> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bump()?;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(ConsentJsonError::InvalidEscape { offset: err_offset }),
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ConsentJsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(ConsentJsonError::DepthExceeded);
        }
        self.skip_ws();
        let offset = self.pos;
        match self.peek().ok_or(ConsentJsonError::UnexpectedEof)? {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    let sep_offset = self.pos;
                    match self.bump()? {
                        b',' => continue,
                        b'}' => return Ok(()),
                        found => {
                            return Err(ConsentJsonError::UnexpectedByte {
                                found,
                                offset: sep_offset,
                            });
                        }
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    let sep_offset = self.pos;
                    match self.bump()? {
                        b',' => continue,
                        b']' => return Ok(()),
                        found => {
                            return Err(ConsentJsonError::UnexpectedByte {
                                found,
                                offset: sep_offset,
                            });
                        }
                    }
                }
            }
            b't' => self.expect_literal(b"true"),
            b'f' => self.expect_literal(b"false"),
            b'n' => self.expect_literal(b"null"),
            b'-' | b'0'..=b'9' => self.skip_number(),
            found => Err(ConsentJsonError::UnexpectedByte { found, offset }),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), ConsentJsonError> {
        for &expected in lit {
            let offset = self.pos;
            let found = self.bump()?;
            if found != expected {
                return Err(ConsentJsonError::UnexpectedByte { found, offset });
            }
        }
        Ok(())
    }

    fn skip_number(&mut self) -> Result<(), ConsentJsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(ConsentJsonError::InvalidNumber { offset: start }),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ConsentJsonError::InvalidNumber { offset: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ConsentJsonError::InvalidNumber { offset: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn dir(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("skystrike-consent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// A gate that answers `answers` in order and records each question.
    fn gate(path: &Path, yes: bool, answers: &[Option<&str>]) -> (Gate, Rc<RefCell<Vec<String>>>) {
        let asked = Rc::new(RefCell::new(Vec::new()));
        let log = asked.clone();
        let mut answers: Vec<Option<String>> =
            answers.iter().map(|a| a.map(String::from)).collect();
        answers.reverse();
        let ask = Box::new(move |q: &str, _idle: &mut dyn FnMut()| {
            log.borrow_mut().push(q.to_string());
            answers.pop().flatten()
        });
        (Gate::new(Some(path.to_path_buf()), yes, ask), asked)
    }

    #[test]
    fn enter_accepts_once_per_recipient_set_and_a_new_company_asks_again() {
        let d = dir("sets");
        let path = d.join(".freefall").join(FILE);
        let mut out = Vec::new();
        let (mut g, asked) = gate(&path, false, &[Some("\n"), Some("")]);
        g.check(&names(&["Anthropic"]), &mut |l| out.push(l), &mut || {})
            .unwrap();
        assert_eq!(asked.borrow().len(), 1);
        assert!(
            asked.borrow()[0].contains("to Anthropic"),
            "{:?}",
            asked.borrow()
        );
        // The same set on a later run: no question.
        g.check(&names(&["Anthropic"]), &mut |l| out.push(l), &mut || {})
            .unwrap();
        assert_eq!(asked.borrow().len(), 1);
        // A hosted safety check adds OpenAI: ask again, naming what is new.
        g.check(
            &names(&["Anthropic", "OpenAI"]),
            &mut |l| out.push(l),
            &mut || {},
        )
        .unwrap();
        assert_eq!(asked.borrow().len(), 2);
        assert!(
            asked.borrow()[1].contains("OpenAI is new"),
            "{:?}",
            asked.borrow()
        );
        // A subset of what was accepted is covered.
        g.check(&names(&["OpenAI"]), &mut |l| out.push(l), &mut || {})
            .unwrap();
        assert_eq!(asked.borrow().len(), 2);
        assert!(
            out[0].starts_with("consent: accepted for Anthropic"),
            "{out:?}"
        );
        assert!(out[1].contains("earlier run"), "{out:?}");
        let stored = std::fs::read_to_string(&path).unwrap();
        assert!(
            stored.contains("Anthropic") && stored.contains("OpenAI"),
            "{stored}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0, "~/.freefall stays private");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn no_answer_or_a_no_sends_nothing_and_remembers_nothing() {
        let d = dir("refuse");
        let path = d.join(FILE);
        let (mut g, _) = gate(&path, false, &[None, Some("n\n")]);
        let err = g
            .check(&names(&["OpenAI"]), &mut |_| {}, &mut || {})
            .unwrap_err();
        assert!(
            err.starts_with("no screen sent") && err.contains("--yes"),
            "{err}"
        );
        let err = g
            .check(&names(&["OpenAI"]), &mut |_| {}, &mut || {})
            .unwrap_err();
        assert_eq!(err, "no screen sent: you did not accept");
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn everything_local_still_needs_the_first_yes() {
        let d = dir("local");
        let path = d.join(FILE);
        let (mut g, asked) = gate(&path, false, &[None]);
        assert!(g.check(&[], &mut |_| {}, &mut || {}).is_err());
        assert!(asked.borrow()[0].contains("names no hosted service"));
        let (mut g, _) = gate(&path, false, &[Some("y\n")]);
        g.check(&[], &mut |_| {}, &mut || {}).unwrap();
        let (mut g, asked) = gate(&path, false, &[]);
        g.check(&[], &mut |_| {}, &mut || {}).unwrap();
        assert!(asked.borrow().is_empty(), "accepted once");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn yes_on_the_command_line_accepts_without_asking_and_is_kept() {
        let d = dir("yes");
        let path = d.join(FILE);
        let (mut g, asked) = gate(&path, true, &[]);
        let mut out = Vec::new();
        g.check(&names(&["Google"]), &mut |l| out.push(l), &mut || {})
            .unwrap();
        assert!(asked.borrow().is_empty());
        assert_eq!(out, ["consent: accepted with --yes for Google"]);
        let (mut g, asked) = gate(&path, false, &[]);
        g.check(&names(&["Google"]), &mut |_| {}, &mut || {})
            .unwrap();
        assert!(asked.borrow().is_empty());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_corrupt_consent_file_asks_again_and_is_replaced() {
        let d = dir("corrupt");
        let path = d.join(FILE);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(&path, b"{not json").unwrap();
        let (mut g, asked) = gate(&path, false, &[None]);
        let res = g.check(&names(&["OpenAI"]), &mut |_| {}, &mut || {});
        assert!(res.is_err());
        assert_eq!(asked.borrow().len(), 1, "an unreadable file is no yes");
        let (mut g, _) = gate(&path, false, &[Some("")]);
        g.check(&names(&["OpenAI"]), &mut |_| {}, &mut || {})
            .unwrap();
        let (mut g, asked) = gate(&path, false, &[]);
        g.check(&names(&["OpenAI"]), &mut |_| {}, &mut || {})
            .unwrap();
        assert!(asked.borrow().is_empty(), "the new yes replaced it");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_sharing_line_comes_after_the_yes_only() {
        let d = dir("sharing");
        let path = d.join(FILE);
        let mut out = Vec::new();
        let (g, asked) = gate(&path, false, &[None, Some("")]);
        let mut g = g.sharing("SkyStrike is sharing your full screen".into());
        let res = g.check(&names(&["OpenAI"]), &mut |l| out.push(l), &mut || {});
        assert!(res.is_err());
        assert!(out.is_empty(), "{out:?}");
        assert!(asked.borrow()[0].contains("No screen is sent before you accept"));
        g.check(&names(&["OpenAI"]), &mut |l| out.push(l), &mut || {})
            .unwrap();
        assert_eq!(
            out,
            [
                "consent: accepted for OpenAI",
                "SkyStrike is sharing your full screen"
            ]
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_slow_answer_keeps_calling_idle_until_it_comes() {
        // Freefall #2555: the terminal question used to block in read_line, so
        // nothing read the brain socket and its keepalive closed the session.
        // The answer comes only once idle has run 4 times while it is pending
        // (counted, not 4 calls in a 400 ms window, which a busy runner can
        // shrink to 3). Should idle stop running, the 10 s guard answers and
        // the count below fails.
        let (tx, rx) = channel();
        let (idled, idle_calls) = channel::<()>();
        let answer = std::thread::spawn(move || {
            for _ in 0..4 {
                if idle_calls.recv_timeout(Duration::from_secs(10)).is_err() {
                    break;
                }
            }
            tx.send(Some("\n".to_string())).unwrap();
        });
        let mut idles = 0;
        let mut idle = || {
            idles += 1;
            let _ = idled.send(());
        };
        assert_eq!(wait_for_answer(&rx, &mut idle).as_deref(), Some("\n"));
        answer.join().unwrap();
        assert!(idles >= 4, "idle ran {idles} times before the answer");
        // The reader thread gone without an answer: no one answered.
        let (tx, rx) = channel::<Option<String>>();
        drop(tx);
        assert_eq!(wait_for_answer(&rx, &mut || {}), None);
    }

    #[test]
    fn none_path_asks_each_run_without_persisting() {
        let asked = Rc::new(RefCell::new(0usize));
        let log = asked.clone();
        let mut g = Gate::new(
            None,
            false,
            Box::new(move |_q, _idle| {
                *log.borrow_mut() += 1;
                Some("yes\n".to_string())
            }),
        );
        assert!(g.path().is_none());
        assert!(!g.is_yes());
        assert!(g.accepted_recipients().is_none());
        g.check(&names(&["Anthropic"]), &mut |_| {}, &mut || {})
            .unwrap();
        g.check(&names(&["Anthropic"]), &mut |_| {}, &mut || {})
            .unwrap();
        assert_eq!(*asked.borrow(), 2);
    }

    #[test]
    fn affirmative_answers_accept_and_others_reject() {
        for ok in ["", "\n", "\r\n", "  \t ", "y", "Y", "yes", "YES", "  YeS\n"] {
            assert!(is_affirmative(ok), "expected {ok:?} to accept");
        }
        for no in ["n", "N", "no", "NO", "yep", "yeah", "true", "1", "y n"] {
            assert!(!is_affirmative(no), "expected {no:?} to reject");
        }
    }

    #[test]
    fn default_path_respects_platform_env_precedence() {
        let win = default_path_with(DEFAULT_DIR, true, |k| match k {
            "USERPROFILE" => Some(OsString::from(r"C:\Users\Alice")),
            "HOME" => Some(OsString::from("/c/Users/GitBash")),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            win,
            Path::new(r"C:\Users\Alice").join(".freefall").join(FILE)
        );

        let unix = default_path_with(DEFAULT_DIR, false, |k| match k {
            "USERPROFILE" => Some(OsString::from("/ignored")),
            "HOME" => Some(OsString::from("/home/alice")),
            _ => None,
        })
        .unwrap();
        assert_eq!(unix, Path::new("/home/alice").join(".freefall").join(FILE));

        let fallback = default_path_with(".skystrike", true, |k| match k {
            "USERPROFILE" => Some(OsString::new()),
            "HOME" => Some(OsString::from("/home/fallback")),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            fallback,
            Path::new("/home/fallback").join(".skystrike").join(FILE)
        );

        let missing = default_path_with(DEFAULT_DIR, false, |_| None);
        assert!(missing.is_none());
    }

    #[test]
    fn stored_json_roundtrips_escapes_unicode_and_rejects_malformed() {
        let mut accepted = BTreeSet::new();
        accepted.insert("Anthropic".to_string());
        accepted.insert("Quote \"Slash\\Line\nTab\tCtrl\x07".to_string());
        accepted.insert("Emoji \u{1F680} Café".to_string());
        let stored = Stored { accepted };
        let encoded = stored.to_json_pretty();
        let decoded = Stored::from_json(&encoded).unwrap();
        assert_eq!(decoded, stored);

        // Empty set roundtrips cleanly.
        let empty = Stored::default();
        assert_eq!(empty.to_json_pretty(), "{\n  \"accepted\": []\n}");
        assert_eq!(Stored::from_json(&empty.to_json_pretty()).unwrap(), empty);

        // Surrogate pairs and unknown extra fields are accepted per RFC 8259.
        let with_extras = r#"{
            "version": 1.5e+2,
            "meta": {"nested": [true, false, null, -42]},
            "accepted": ["OpenAI", "\uD83D\uDE80", "a\/b"]
        }"#;
        let parsed = Stored::from_json(with_extras).unwrap();
        assert!(parsed.accepted.contains("OpenAI"));
        assert!(parsed.accepted.contains("\u{1F680}"));
        assert!(parsed.accepted.contains("a/b"));

        // Invalid inputs must fail cleanly.
        for bad in [
            "",
            "{}",
            "{not json",
            r#"{"accepted": ["OpenAI",]}"#,
            r#"{"accepted": [123]}"#,
            r#"{"accepted": "OpenAI"}"#,
            r#"{"accepted": []} trailing"#,
            r#"{"accepted": [], "accepted": []}"#,
            "{\"accepted\": [\"bad\ncontrol\"]}",
            r#"{"accepted": ["\uD800"]}"#,
        ] {
            assert!(
                Stored::from_json(bad).is_err(),
                "expected invalid JSON to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn duplicate_new_recipients_are_deduplicated_in_prompt_message() {
        let d = dir("dedup");
        let path = d.join(FILE);
        let (mut g, asked) = gate(&path, false, &[Some(""), Some("")]);
        g.check(&names(&["Anthropic"]), &mut |_| {}, &mut || {})
            .unwrap();
        g.check(
            &names(&["Anthropic", "OpenAI", "OpenAI"]),
            &mut |_| {},
            &mut || {},
        )
        .unwrap();
        assert!(
            asked.borrow()[1].contains("OpenAI is new."),
            "{:?}",
            asked.borrow()
        );
        assert!(
            !asked.borrow()[1].contains("OpenAI, OpenAI"),
            "{:?}",
            asked.borrow()
        );
        std::fs::remove_dir_all(&d).unwrap();
    }
}
