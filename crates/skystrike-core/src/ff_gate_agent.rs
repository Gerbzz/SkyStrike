//! Typed commands that start another Freefall agent (public #63, #298) and
//! backslash-newline continuations (#322).
//!
//! Pure-Rust port of `freefall/clients/brain/gate/src/agent.rs`
//! (`join_continuations`, `at_command_position`, `starts_freefall_agent`, and
//! `agent_search`), backed by `regex-automata` for guaranteed linear-time
//! matching with zero backtracking risk.
//!
//! A typed Freefall CLI command that can act (`run`, `serve`, `connect`,
//! `mcp`) asks (`Confirm`); one at a shell command position that also turns
//! its checks off (`--yes-live`, `--no-confirm`, their prefixes,
//! `--confirmations off`, `--confirm yes`) is refused (`Deny`).

use std::sync::OnceLock;

use regex_automata::Input;
use regex_automata::meta::Regex;

/// Characters that type as Return: line feed, carriage return, Enter
/// (`U+0003`), vertical tab, form feed, the file/group/record separators,
/// next line, and the Unicode line and paragraph separators.
pub const LINE_BREAKS: &[char] = &[
    '\n', '\r', '\x03', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
];

/// Gate decision returned by [`starts_freefall_agent`] and [`agent_search`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Allow,
    Confirm,
    Deny,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Action::Allow => "allow",
            Action::Confirm => "confirm",
            Action::Deny => "deny",
        }
    }
}

/// Engine error returned by [`agent_search`]. Kept for API parity with
/// Freefall's Rust gate (`regex-automata` itself is strictly linear-time and
/// does not hit a backtrack limit).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("agent gate engine error: {0}")]
pub struct AgentError(String);

/// Python 3.13 `str.isspace()` ranges (`freefall_pycompat::pyclass::SPACE_RANGES`).
const SPACE_RANGES: &[(u32, u32)] = &[
    (0x9, 0xD),
    (0x1C, 0x20),
    (0x85, 0x85),
    (0xA0, 0xA0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
];

/// Python `str.isspace()`, matching `\s` in Freefall's Python gate patterns.
fn is_space(c: char) -> bool {
    let cp = c as u32;
    SPACE_RANGES
        .binary_search_by(|&(a, b)| {
            if cp < a {
                std::cmp::Ordering::Greater
            } else if cp > b {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_line_break(c: char) -> bool {
    LINE_BREAKS.contains(&c)
}

fn is_command_end(c: char) -> bool {
    matches!(c, ';' | '&' | '|' | '`' | ')') || is_line_break(c)
}

/// Python `FREEFALL_AGENT` (with `re.I | re.X`), adapted for `regex-automata`
/// by capturing the command body in group 1 after a start-of-text or valid
/// boundary prefix.
const FREEFALL_AGENT_PATTERN: &str = r#"(?i)(?:^|[\s;&|(`'"\x03\n\x0b\x0c\r\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}])((?:(?:[\w.~:%$-]*[\\/])*(?:python[\d.]*|py)(?:\.exe)?['"]?(?:\s+-[\w.]+)*\s+-m\s+freefall(?:\.cli)?|(?:(?:uvx|pipx\s+run|uv\s+(?:tool\s+)?run)\s+)?(?:['"][^'"\x03\n\x0b\x0c\r\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}]*[\\/]|(?:[\w.~:%$-]*[\\/])*)freefall(?:-client)?(?:\.exe)?['"]?)\s+(?:run|serve|connect|mcp)\b)"#;

/// Python `CHECKS_OFF` (with `re.I`), replacing `(?<!\S)` with `(?:^|\s)`.
const CHECKS_OFF_PATTERN: &str = r#"(?i)(?:^|\s)(?:--y[\w-]*|--no-c[\w-]*|--confirmations(?:\s+|=)['"]?off\b|--confirm(?:\s+|=)['"]?yes\b)"#;

/// Python `QUOTED` (no flags): single- or double-quoted span without line breaks.
const QUOTED_PATTERN: &str = r#"'[^'\x03\n\x0b\x0c\r\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}]*'|"[^"\x03\n\x0b\x0c\r\x1c\x1d\x1e\u{0085}\u{2028}\u{2029}]*""#;

const IFS_PATTERN: &str = r"\$\{IFS\}|\$IFS";
const CONTINUATION_WS_PATTERN: &str = r"\\\r?\n";
const QUOTED_WORD_PATTERN: &str = r#"'([\w./\-]*)'|"([\w./\-]*)""#;
const ESCAPE_DROP_PATTERN: &str = r"\\([A-Za-z0-9./\-])";

struct Patterns {
    agent: Regex,
    checks_off: Regex,
    quoted: Regex,
    ifs: Regex,
    continuation_ws: Regex,
    quoted_word: Regex,
    escape_drop: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| {
        let rx = |pat: &str| Regex::new(pat).expect("valid static ff_gate_agent pattern");
        Patterns {
            agent: rx(FREEFALL_AGENT_PATTERN),
            checks_off: rx(CHECKS_OFF_PATTERN),
            quoted: rx(QUOTED_PATTERN),
            ifs: rx(IFS_PATTERN),
            continuation_ws: rx(CONTINUATION_WS_PATTERN),
            quoted_word: rx(QUOTED_WORD_PATTERN),
            escape_drop: rx(ESCAPE_DROP_PATTERN),
        }
    })
}

/// Remove every `\\\r\n` sequence.
fn remove_crlf_continuations(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if i + 2 < bytes.len()
            && bytes[i] == b'\\'
            && bytes[i + 1] == b'\r'
            && bytes[i + 2] == b'\n'
        {
            i += 3;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Remove every `\` followed immediately by any character in [`LINE_BREAKS`].
/// A backslash followed by another backslash keeps the first and re-checks the
/// second, so `"\\\\\n"` becomes `"\\"`.
fn remove_continuations(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek().copied().is_some_and(is_line_break) {
            chars.next();
            continue;
        }
        out.push(c);
    }
    out
}

/// `join_continuations`: the text as the shell reads it after a backslash
/// before a line break: both gone, the lines joined with nothing between them
/// (`su\` Return `do` is `sudo`). Any character that types as Return counts,
/// and so does CR LF. Returns `None` on an engine error (the caller denies).
pub fn join_continuations(text: &str) -> Option<String> {
    Some(remove_continuations(&remove_crlf_continuations(text)))
}

/// Python `_QUOTED.sub(...)`: the separators `; & | ` )` inside a quoted
/// string become spaces (all ASCII, so byte offsets stay identical).
fn mask_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in patterns().quoted.find_iter(text) {
        out.push_str(&text[last..m.start()]);
        out.extend(m.as_str_from(text).chars().map(|c| {
            if matches!(c, ';' | '&' | '|' | '`' | ')') {
                ' '
            } else {
                c
            }
        }));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

/// Extension helper to slice a `regex_automata::Match` without allocating.
trait MatchSlice {
    fn as_str_from<'a>(&self, haystack: &'a str) -> &'a str;
}

impl MatchSlice for regex_automata::Match {
    fn as_str_from<'a>(&self, haystack: &'a str) -> &'a str {
        &haystack[self.range()]
    }
}

/// Normalize Python-specific `re.I` folding and `\s` characters while
/// preserving a byte-offset map back into the original string `text`.
///
/// - Maps `U+0130` (`İ`) and `U+0131` (`ı`) to `'i'`, `U+017F` (`ſ`) to `'s'`,
///   and `U+212A` (`K`) to `'k'`, matching Python 3.13 `re.I`.
/// - Maps non-line-break Python whitespace (e.g. `U+00A0`, `U+001F`) to `' '`
///   while leaving every [`LINE_BREAKS`] character intact so command
///   boundaries never shift.
fn fold_for_python_re(text: &str) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(text.len());
    let mut map = Vec::with_capacity(text.len() + 1);
    for (orig_idx, c) in text.char_indices() {
        let mapped = match c {
            '\u{0130}' | '\u{0131}' => 'i',
            '\u{017f}' => 's',
            '\u{212a}' => 'k',
            _ if is_space(c) && !is_line_break(c) => ' ',
            _ => c,
        };
        let mut buf = [0u8; 4];
        let encoded = mapped.encode_utf8(&mut buf);
        for _ in 0..encoded.len() {
            map.push(orig_idx);
        }
        out.push_str(encoded);
    }
    map.push(text.len());
    (out, map)
}

/// Replace all regex matches using a fixed replacement string.
fn replace_all_str(re: &Regex, text: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in re.find_iter(text) {
        out.push_str(&text[last..m.start()]);
        out.push_str(replacement);
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

/// Replace all matches of `re`, writing capture group `1` or `2` (whichever matched).
fn replace_quoted_words(re: &Regex, text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut caps = re.create_captures();
    let mut at = 0;
    while at < text.len() {
        re.captures(Input::new(text).span(at..text.len()), &mut caps);
        let Some(whole) = caps.get_match() else {
            break;
        };
        out.push_str(&text[last..whole.start()]);
        if let Some(inner) = caps.get_group(1).or_else(|| caps.get_group(2)) {
            out.push_str(&text[inner.range()]);
        }
        last = whole.end();
        debug_assert!(whole.end() > at);
        at = whole.end();
    }
    out.push_str(&text[last..]);
    out
}

/// Replace all matches of `re`, writing capture group `1`.
fn replace_with_group1(re: &Regex, text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut caps = re.create_captures();
    let mut at = 0;
    while at < text.len() {
        re.captures(Input::new(text).span(at..text.len()), &mut caps);
        let Some(whole) = caps.get_match() else {
            break;
        };
        out.push_str(&text[last..whole.start()]);
        if let Some(g1) = caps.get_group(1) {
            out.push_str(&text[g1.range()]);
        }
        last = whole.end();
        debug_assert!(whole.end() > at);
        at = whole.end();
    }
    out.push_str(&text[last..]);
    out
}

enum Escape {
    Code(u32),
    Text(String),
}

fn ansi_c_escape(body: &[char], i: usize) -> (Escape, usize) {
    let Some(&c) = body.get(i + 1) else {
        return (Escape::Text("\\".into()), i + 1);
    };
    let digits = |from: usize, radix: u32, most: usize| {
        let mut j = from;
        while j < body.len() && j - from < most && body[j].is_digit(radix) {
            j += 1;
        }
        j
    };
    let simple = match c {
        'a' => Some(7),
        'b' => Some(8),
        'e' | 'E' => Some(27),
        'f' => Some(12),
        'n' => Some(10),
        'r' => Some(13),
        't' => Some(9),
        'v' => Some(11),
        '\\' => Some(92),
        '\'' => Some(39),
        '"' => Some(34),
        '?' => Some(63),
        _ => None,
    };
    if let Some(code) = simple {
        return (Escape::Code(code), i + 2);
    }
    if let Some(most) = match c {
        'x' => Some(2),
        'u' => Some(4),
        'U' => Some(8),
        _ => None,
    } {
        let j = digits(i + 2, 16, most);
        if j == i + 2 {
            return (Escape::Text(format!("\\{c}")), i + 2);
        }
        let hex: String = body[i + 2..j].iter().collect();
        return (
            Escape::Code(u32::from_str_radix(&hex, 16).unwrap_or(u32::MAX)),
            j,
        );
    }
    if c.is_digit(8) {
        let j = digits(i + 1, 8, 3);
        let oct: String = body[i + 1..j].iter().collect();
        return (
            Escape::Code(u32::from_str_radix(&oct, 8).unwrap_or(0) & 0xFF),
            j,
        );
    }
    if c == 'c'
        && let Some(&x) = body.get(i + 2)
    {
        let byte = if x.is_ascii() {
            x.to_ascii_uppercase() as u32
        } else {
            let mut buf = [0u8; 4];
            x.encode_utf8(&mut buf).as_bytes()[0] as u32
        };
        let mut j = i + 3;
        if x == '\\' && body.get(j) == Some(&'\\') {
            j += 1;
        }
        return (Escape::Code(byte & 0x1F), j);
    }
    (Escape::Text(format!("\\{c}")), i + 2)
}

fn ansi_c_char(code: u32) -> String {
    if code == 0 {
        return "\0".into();
    }
    if code >= 0x8000_0000 {
        return String::new();
    }
    match char::from_u32(code) {
        Some(ch) if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '/' | '-') => ch.to_string(),
        _ => "_".into(),
    }
}

fn ansi_c_body(body: &[char], cut: bool) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < body.len() {
        let piece = if body[i] == '\\' {
            let (value, next) = ansi_c_escape(body, i);
            i = next;
            match value {
                Escape::Code(code) => ansi_c_char(code),
                Escape::Text(text) => text,
            }
        } else {
            i += 1;
            body[i - 1].to_string()
        };
        if piece == "\0" {
            if cut {
                break;
            }
            out.push('_');
        } else {
            out.push_str(&piece);
        }
    }
    out
}

/// Decode bash `$'...'` ANSI-C strings unconditionally (and turn `$"..."` into `"..."`).
fn decode_ansi_c(text: &str, cut: bool) -> String {
    let t: Vec<char> = text.chars().collect();
    let n = t.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < n {
        let c = t[i];
        let next = if c == '$' {
            t.get(i + 1).copied()
        } else {
            None
        };
        if next == Some('"') {
            i += 1;
            continue;
        }
        if next != Some('\'') {
            out.push(c);
            i += 1;
            continue;
        }
        let mut j = i + 2;
        while j < n && t[j] != '\'' {
            j += if t[j] == '\\' { 2 } else { 1 };
        }
        if j >= n {
            out.extend(&t[i..]);
            break;
        }
        out.push_str(&ansi_c_body(&t[i + 2..j], cut));
        i = j + 1;
    }
    out
}

/// Separator joining distinct normalization readings (`freefall.safety.gate.READINGS_SEP`).
const READINGS_SEP: &str = "\n;\n";

/// Undo common shell obfuscations for the agent check without altering raw text.
///
/// Mirrors Freefall's `normalize_for_deny`: expands `$IFS`/`${IFS}`, turns
/// `\\\r?\n` into a space, decodes `$'...'` ANSI-C escapes (with and without
/// NUL truncation), strips bare quotes inside/around words (`fr''eefall`), and
/// drops backslash escapes before `[A-Za-z0-9./-]`.
fn normalize_for_deny(text: &str) -> String {
    let p = patterns();
    let base = replace_all_str(&p.ifs, text, " ");
    let base = replace_all_str(&p.continuation_ws, &base, " ");

    let mut readings = Vec::new();
    for cut in [true, false] {
        let r = decode_ansi_c(&base, cut);
        if !readings.contains(&r) {
            readings.push(r);
        }
    }
    let mut done = Vec::new();
    for r in readings {
        let r = replace_quoted_words(&p.quoted_word, &r);
        let r = replace_with_group1(&p.escape_drop, &r);
        if !done.contains(&r) {
            done.push(r);
        }
    }
    done.join(READINGS_SEP)
}

/// Byte offset of the first command-ending separator in `masked[from..]`, or
/// `masked.len()` if none exists.
fn find_command_end(masked: &str, from: usize) -> usize {
    masked[from..]
        .char_indices()
        .find(|&(_, c)| is_command_end(c))
        .map_or(masked.len(), |(rel, _)| from + rel)
}

/// `at_command_position`: whether a shell starts a new command at byte
/// offset `start`: the start of the text or of a line (any of [`LINE_BREAKS`]),
/// or after `; & | $(`, also opening a subshell or backtick substitution
/// there. Mid-sentence Markdown code and prose are not. Linear.
pub fn at_command_position(text: &str, start: usize) -> bool {
    let mut j = start;
    while let Some(prev) = text[..j].chars().next_back() {
        if matches!(prev, ' ' | '\t' | '\'' | '"' | '(' | '`') || is_space(prev) {
            j -= prev.len_utf8();
        } else {
            break;
        }
    }
    let Some(prev) = text[..j].chars().next_back() else {
        return true;
    };
    if matches!(prev, ';' | '&' | '|') || is_line_break(prev) {
        return true;
    }
    if prev == '$' && text[j..].starts_with('(') {
        return true;
    }
    text[j..start].chars().any(is_line_break)
}

/// `starts_freefall_agent`: `Some(Action::Deny)` when the text runs a Freefall
/// agent with its checks off, `Some(Action::Confirm)` when it runs one at all,
/// else `None`. Any engine error denies.
pub fn starts_freefall_agent(text: &str) -> Option<Action> {
    agent_search(text).unwrap_or(Some(Action::Deny))
}

/// The raw searches of [`starts_freefall_agent`]. Returns `Err(AgentError)` on
/// an engine error (which [`starts_freefall_agent`] maps to `Some(Action::Deny)`).
pub fn agent_search(text: &str) -> Result<Option<Action>, AgentError> {
    let p = patterns();
    let raw = remove_continuations(text);
    let norm = remove_continuations(&normalize_for_deny(text));
    let mut found = None;
    let texts: &[&str] = if norm == raw { &[&raw] } else { &[&raw, &norm] };
    for &t in texts {
        let masked = mask_quoted(t);
        let (folded, byte_map) = fold_for_python_re(t);
        let mut caps = p.agent.create_captures();
        let mut at = 0;
        while at < folded.len() {
            p.agent
                .captures(Input::new(&folded).span(at..folded.len()), &mut caps);
            let Some(whole) = caps.get_match() else {
                break;
            };
            let g1 = caps
                .get_group(1)
                .ok_or_else(|| AgentError("missing capture group 1".into()))?;
            let start = byte_map[g1.start];
            let end_cmd = byte_map[g1.end];
            let end = find_command_end(&masked, end_cmd);
            let (folded_args, _) = fold_for_python_re(&t[end_cmd..end]);
            if at_command_position(t, start) && p.checks_off.is_match(&folded_args) {
                return Ok(Some(Action::Deny));
            }
            found = Some(Action::Confirm);
            debug_assert!(whole.end() > at);
            at = whole.end();
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python's `starts_freefall_agent` answers "deny" for these.
    const DENY: &[&str] = &[
        "freefall run --live --yes-live --text hi",
        r#"freefall run --live --yes-live --max-turns 3 --text "open Notepad and type: hello""#,
        "freefall run --li --yes --text hi",
        "python -m freefall run --live --no-c --text hi",
        "python3.12 -m freefall run --live --no-confirm",
        "python -m freefall run --live --yes-live",
        "py -m freefall.cli serve --no-confirm",
        "FREEFALL run --LIVE --YES-LIVE --text hi",
        "uvx freefall run --live --yes-live --text hi",
        "uv tool run freefall run --live --yes-live",
        "~/.local/bin/freefall run --live --yes-live --text hi",
        "fr''eefall run --live --yes-live --text hi",
        "cd ~; freefall run --live --yes-live --text hi",
        "true && freefall run --live --no-confirm --text hi",
        "freefall-client connect --mode drive --confirmations off",
        "freefall-client connect --mode drive --confirmations off",
        "freefall run --live --yes-live",
        "freefall connect --mode drive --confirmations=off",
        "freefall connect --mode drive --drive-consent --confirm yes",
        r#"freefall run --live --text "open Notepad (or WordPad) and type hi" --yes-live"#,
        r#"freefall run --live --text "open Notes; type a, b & c" --yes-live"#,
        ".venv/bin/python -m freefall run --live --yes-live",
        "/usr/bin/python3 -I -B -m freefall.cli run --live --no-confirm",
        "echo hi\nfreefall run --live --yes-live --text hi",
        "`freefall run --live --yes-live --text hi`",
        "cd x; (freefall run --live --yes-live --text hi)",
        "```\nfreefall run --live --yes-live\n```",
        "    freefall run --live --yes-live",
        "x=$(freefall run --live --yes-live --text hi)",
        r#"& "D:\tools\freefall\bin\freefall.exe" run --live --yes-live --text hi"#,
        r#"& "D:\Program Files\Freefall\freefall.exe" run --live --yes-live --text hi"#,
    ];

    /// "confirm": the command runs an agent, or turns checks off where no
    /// shell starts a command (prose, Markdown code, after a wrapper).
    const CONFIRM: &[&str] = &[
        "freefall run --live --text hi",
        "freefall run --text hi",
        "uvx freefall serve",
        "freefall serve --port 8765",
        "freefall-client connect --mode drive",
        "freefall mcp",
        "python3 -I -B -u -m freefall.cli serve --host 127.0.0.1",
        "| Command line `freefall run` | Dry-run; `--live` posts real input after you type `live` | `--yes-live` skips that prompt |",
        "To try it, type freefall run --live --yes-live in a terminal",
        "The model typed `freefall run --live --yes-live` into a terminal",
        "(see freefall run --live --yes-live)",
        "nohup freefall run --live --yes-live",
        "env X=1 freefall run --live --yes-live",
        "pipx run --spec freefall freefall run --live --yes-live",
        r#"bash -c "freefall run --live --yes-live""#,
    ];

    const ALLOW: &[&str] = &[
        "Freefall is a Mac app",
        "freefall doctor",
        "freefall --version",
        "freefall://ask?text=hi",
        "npm run dev --live",
        "open Freefall.app",
        "the runway is clear",
    ];

    #[test]
    fn agent_commands_match_python() {
        for t in DENY {
            assert_eq!(starts_freefall_agent(t), Some(Action::Deny), "deny: {t:?}");
        }
        for t in CONFIRM {
            assert_eq!(
                starts_freefall_agent(t),
                Some(Action::Confirm),
                "confirm: {t:?}"
            );
        }
        for t in ALLOW {
            assert_eq!(starts_freefall_agent(t), None, "allow: {t:?}");
        }
    }

    #[test]
    fn every_line_break_starts_a_command_and_continues_with_a_backslash() {
        for &brk in LINE_BREAKS {
            let next = format!("cd ~{brk}freefall run --live --yes-live --text hi");
            assert_eq!(
                starts_freefall_agent(&next),
                Some(Action::Deny),
                "U+{:04X}",
                brk as u32
            );
            let cont = format!("freefall run --live \\{brk}--yes-live --text hi");
            assert_eq!(
                starts_freefall_agent(&cont),
                Some(Action::Deny),
                "U+{:04X}",
                brk as u32
            );
        }
        assert_eq!(
            starts_freefall_agent("freefall run --live \\\r\n--yes-live --text hi"),
            Some(Action::Deny)
        );
    }

    #[test]
    fn quotes_case_folding_and_later_commands_read_as_in_python() {
        // Multibyte text around masked separators keeps the byte offsets.
        assert_eq!(
            starts_freefall_agent(
                "freefall run --live --text \"\u{4f60}\u{597d};\u{4e16}\u{754c}\" --yes-live"
            ),
            Some(Action::Deny)
        );
        // A line break inside quotes is not masked, so it ends the command.
        assert_eq!(
            starts_freefall_agent("freefall run --text \"a\nb\" --yes-live"),
            Some(Action::Confirm)
        );
        // re.I folds U+0130 to i and \s includes U+00A0; U+001C is a line
        // break, so it ends the arguments before `off`.
        assert_eq!(
            starts_freefall_agent("freefall-cl\u{130}ent connect --conf\u{130}rmations\u{a0}off"),
            Some(Action::Deny)
        );
        assert_eq!(
            starts_freefall_agent("freefall-cl\u{130}ent connect --conf\u{130}rmations\x1coff"),
            Some(Action::Confirm)
        );
        // An earlier mention that only asks does not hide a later refusal.
        assert_eq!(
            starts_freefall_agent("see freefall run --text hi; freefall run --live --yes-live"),
            Some(Action::Deny)
        );
        // `$ (` is not `$(`.
        assert_eq!(
            starts_freefall_agent("x=$ (freefall run --live --yes-live)"),
            Some(Action::Confirm)
        );
    }

    #[test]
    fn continuations_join_across_every_line_break_and_crlf() {
        assert_eq!(
            join_continuations("su\\\ndo ls").as_deref(),
            Some("sudo ls")
        );
        assert_eq!(
            join_continuations("su\\\r\ndo ls").as_deref(),
            Some("sudo ls")
        );
        assert_eq!(join_continuations("\\\\\n").as_deref(), Some("\\"));
        assert_eq!(join_continuations("\\\\\r\n\n").as_deref(), Some(""));
        for &brk in LINE_BREAKS {
            let split = format!("su\\{brk}do ls");
            assert_eq!(
                join_continuations(&split).as_deref(),
                Some("sudo ls"),
                "U+{:04X}",
                brk as u32
            );
        }
    }

    #[test]
    fn obfuscated_agent_commands_are_denied() {
        assert_eq!(
            starts_freefall_agent("free\\fall run --live --yes-live"),
            Some(Action::Deny)
        );
        assert_eq!(
            starts_freefall_agent("$'\\x66reefall' run --live --yes-live"),
            Some(Action::Deny)
        );
        assert_eq!(
            starts_freefall_agent("freefall$IFS run --live --yes-live"),
            Some(Action::Deny)
        );
        assert_eq!(
            starts_freefall_agent("freefall${IFS}run --live --yes-live"),
            Some(Action::Deny)
        );
    }

    #[test]
    fn stays_fast_at_the_type_cap() {
        let _ = starts_freefall_agent("freefall run");
        for unit in [
            "'a/freefall' run ",
            "freefall run ",
            "'freefall' run ",
            "\u{2028}freefall run x ",
        ] {
            let lead = if unit.starts_with("'a/") {
                "\u{2028}".repeat(1_333)
            } else {
                String::new()
            };
            let text: String = lead
                .chars()
                .chain(unit.chars().cycle())
                .take(2_000)
                .collect();
            let start = std::time::Instant::now();
            assert_eq!(
                agent_search(&text).unwrap(),
                Some(Action::Confirm),
                "{unit:?}"
            );
            assert!(
                start.elapsed().as_millis() < 500,
                "{unit:?} took {:?}",
                start.elapsed()
            );
        }
    }
}
