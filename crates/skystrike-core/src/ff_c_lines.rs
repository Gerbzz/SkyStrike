//! Streaming command-line protocol parser ported from Freefall (`clients/core/src/lines.rs`).
//!
//! Grammar for command lines sent in `computer.commands`:
//!
//! ```text
//! move X Y            click X Y [left|right|middle] [xN]    double X Y
//! drag X1 Y1 X2 Y2    scroll X Y DX DY                       type "text"
//! press KEY[+KEY]     hold KEY | release KEY                 wait MS
//! press #N            type #N "text"                         focus #N
//! open "App or folder"
//! inspect/say/done/note/task/point ...   (no input: acknowledged as noop)
//! ```
//!
//! Model-written variants accepted by the brain (such as `hotkey ctrl+t`,
//! `click 10, 20`, `type hello`, and key aliases like `press pgdn`) normalize
//! identically here so client execution matches brain validation.

/// Mouse button for pointer actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Button {
    Left,
    Right,
    Middle,
}

/// Parsed command line from the Freefall streaming line protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Line {
    Move {
        x: i64,
        y: i64,
    },
    Click {
        x: i64,
        y: i64,
        button: Button,
        count: u32,
    },
    Double {
        x: i64,
        y: i64,
    },
    Drag {
        x1: i64,
        y1: i64,
        x2: i64,
        y2: i64,
    },
    Scroll {
        x: i64,
        y: i64,
        dx: i64,
        dy: i64,
    },
    Type {
        text: String,
    },
    Press {
        keys: Vec<String>,
    },
    Hold {
        key: String,
    },
    Release {
        key: String,
    },
    Wait {
        ms: u64,
    },
    PressElement {
        n: u32,
    },
    TypeElement {
        n: u32,
        text: String,
    },
    FocusElement {
        n: u32,
    },
    /// Open or bring forward an app, or open a folder, by name. Posts no input
    /// events, but it acts.
    Open {
        target: String,
    },
    /// `say`, `done`, `note`, `task`, `inspect`, `point`: nothing is posted.
    NoInput {
        verb: String,
    },
}

pub const MAX_TYPE_CHARS: usize = 2_000;
pub const MAX_WAIT_MS: u64 = 10_000;
pub const MAX_OPEN_CHARS: usize = 200;

impl Line {
    /// Returns `true` for element-addressed commands (`#N`).
    pub fn is_element(&self) -> bool {
        matches!(
            self,
            Line::PressElement { .. } | Line::TypeElement { .. } | Line::FocusElement { .. }
        )
    }

    /// The frame-pixel point a pointer line acts on (first point for drag).
    pub fn point(&self) -> Option<(i64, i64)> {
        match *self {
            Line::Move { x, y }
            | Line::Click { x, y, .. }
            | Line::Double { x, y }
            | Line::Scroll { x, y, .. } => Some((x, y)),
            Line::Drag { x1, y1, .. } => Some((x1, y1)),
            _ => None,
        }
    }

    /// Returns `true` when executing this line performs an action gated by mode.
    pub fn posts_input(&self) -> bool {
        !matches!(self, Line::NoInput { .. } | Line::Wait { .. })
    }
}

/// Incremental streaming parser that buffers UTF-8 chunks and yields parsed
/// [`Line`]s on `\n` (or `\r\n`) boundaries while ignoring blank lines.
#[derive(Debug, Clone, Default)]
pub struct LineStream {
    buf: String,
}

impl LineStream {
    /// Creates an empty streaming line parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a chunk of streamed text and parses every newly completed
    /// non-empty line.
    pub fn push(&mut self, chunk: &str) -> Vec<Result<Line, String>> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.find('\n') {
            let raw = self.buf[..pos].trim_end_matches('\r');
            if !raw.trim().is_empty() {
                out.push(parse(raw));
            }
            self.buf.drain(..=pos);
        }
        out
    }

    /// Flushes any trailing unterminated non-empty line at end-of-stream.
    pub fn finish(&mut self) -> Option<Result<Line, String>> {
        let trailing = std::mem::take(&mut self.buf);
        let trimmed = trailing.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(parse(trimmed))
        }
    }

    /// Returns the buffered incomplete line fragment awaiting a newline.
    pub fn pending(&self) -> &str {
        &self.buf
    }
}

/// Arguments, separated by spaces or commas.
fn tokens(rest: &str) -> impl Iterator<Item = &str> {
    rest.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
}

/// A whole or decimal number in the `i32` range, rounded half to even like the
/// Python and Swift parsers. No exponents.
fn int(tok: Option<&str>) -> Result<i64, String> {
    let t = tok.ok_or("missing number")?;
    let unsigned = t.strip_prefix('-').unwrap_or(t);
    let (whole, part) = unsigned.split_once('.').unwrap_or((unsigned, "0"));
    if [whole, part]
        .iter()
        .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err("not a number".into());
    }
    let v = t.parse::<f64>().map_err(|_| "not a number")?;
    if !(i32::MIN as f64..=i32::MAX as f64).contains(&v) {
        return Err("number out of range".into());
    }
    Ok(v.round_ties_even() as i64)
}

/// `#N` and what follows it.
fn element_id(rest: &str) -> Result<(u32, &str), String> {
    let digits = rest.strip_prefix('#').ok_or("missing #N")?;
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    let (n, tail) = digits.split_at(end);
    match n.parse::<u32>() {
        Ok(n) if (1..=100_000).contains(&n) && !tail.starts_with(is_word) => Ok((n, tail.trim())),
        _ => Err("bad element id".into()),
    }
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_quoted(s: &str) -> bool {
    s.len() >= 2 && s.starts_with(['"', '\'']) && s.chars().next() == s.chars().last()
}

/// The text of a line: quoted (`"` or `'`, with `\\ \" \' \n \t` escapes) or as
/// written. An unknown escape stays as it is, so the client types exactly the
/// text the brain checked.
fn unquote(s: &str) -> Result<String, String> {
    let s = s.trim();
    let Some(quote) = s.chars().next().filter(|c| matches!(c, '"' | '\'')) else {
        return Ok(s.into());
    };
    let mut escaped = false;
    let closed = s[1..].chars().any(|c| {
        let end = !escaped && c == quote;
        escaped = !escaped && c == '\\';
        end
    });
    if !closed {
        return Err("unterminated string".into());
    }
    if !is_quoted(s) {
        return Ok(s.into());
    }
    let mut out = String::new();
    let mut chars = s[1..s.len() - 1].chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(c @ ('"' | '\'' | '\\')) => out.push(c),
            Some(c) => out.extend(['\\', c]),
            None => out.push('\\'),
        }
    }
    Ok(out)
}

fn typed(text: String) -> Result<String, String> {
    match text.chars().count() {
        0 => Err("type needs text".into()),
        n if n > MAX_TYPE_CHARS => Err("text too long".into()),
        _ => Ok(text),
    }
}

/// Other names the brain accepts for a key and sends on unchanged, each paired
/// with the canonical backend key name. `backspace` stays distinct from
/// `delete` (`bksp` -> `backspace`, `del` -> `forwarddelete`).
pub const KEY_ALIASES: &[(&str, &str)] = &[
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
    ("bksp", "backspace"),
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

/// Normalizes a key name as written by the model to the canonical backend name.
/// Lowercases with Unicode `to_lowercase()` (matching Python's `str.lower()`),
/// so the Kelvin sign (`U+212A`) becomes `k`.
pub fn key_name(key: &str) -> String {
    let key = key.to_lowercase();
    match KEY_ALIASES.iter().find(|(alias, _)| *alias == key) {
        Some((_, name)) => (*name).into(),
        None => key,
    }
}

/// `cmd+shift+t`, `ctrl + t`, `cmd++` (cmd and "+").
fn combo(rest: &str) -> Result<Vec<String>, String> {
    if !rest.contains('+') {
        return Ok(vec![key_name(tokens(rest).next().ok_or("missing key")?)]);
    }
    let text = rest.split_whitespace().collect::<String>();
    let mut keys: Vec<String> = text.split('+').map(key_name).collect();
    if text.ends_with("++") {
        keys.truncate(keys.len() - 2);
        keys.push("+".into());
    }
    if keys.iter().any(String::is_empty) {
        return Err("empty key in combo".into());
    }
    Ok(keys)
}

/// Other names the brain accepts for a verb and sends on unchanged.
fn canonical(verb: &str) -> &str {
    match verb {
        "doubleclick" | "double_click" | "dblclick" => "double",
        "rightclick" | "right_click" => "click",
        "mouse_move" | "hover" => "move",
        "key" | "hotkey" | "keypress" => "press",
        "sleep" => "wait",
        "finish" => "done",
        "write" => "type",
        v => v,
    }
}

/// Parses one command line in the Freefall protocol grammar.
pub fn parse(line: &str) -> Result<Line, String> {
    let line = line.trim();
    let end = line
        .find(|c: char| !(c.is_ascii_alphabetic() || c == '_'))
        .unwrap_or(line.len());
    let (word, rest) = line.split_at(end);
    if rest.starts_with(is_word) {
        return Err(format!(
            "unknown verb {}",
            line.split_whitespace().next().unwrap_or_default()
        ));
    }
    let word = word.to_ascii_lowercase();
    let right = matches!(word.as_str(), "rightclick" | "right_click");
    let verb = canonical(&word);
    let rest = rest.trim();
    if verb == "focus" || (matches!(verb, "press" | "click" | "type") && rest.starts_with('#')) {
        return element(verb, right, rest);
    }
    let quoted = rest.strip_prefix(':').unwrap_or(rest); // `type: "text"` is accepted too
    let mut toks = tokens(rest);
    Ok(match verb {
        "move" => Line::Move {
            x: int(toks.next())?,
            y: int(toks.next())?,
        },
        "click" => {
            let (x, y) = (int(toks.next())?, int(toks.next())?);
            let mut button = if right { Button::Right } else { Button::Left };
            let mut count = 1;
            for t in toks {
                match t.to_ascii_lowercase().as_str() {
                    "left" => button = Button::Left,
                    "right" => button = Button::Right,
                    "middle" => button = Button::Middle,
                    "x1" => count = 1,
                    "x2" => count = 2,
                    "x3" => count = 3,
                    _ => return Err(format!("unknown click option {t}")),
                }
            }
            Line::Click {
                x,
                y,
                button,
                count,
            }
        }
        "double" => Line::Double {
            x: int(toks.next())?,
            y: int(toks.next())?,
        },
        "drag" => Line::Drag {
            x1: int(toks.next())?,
            y1: int(toks.next())?,
            x2: int(toks.next())?,
            y2: int(toks.next())?,
        },
        "scroll" => Line::Scroll {
            x: int(toks.next())?,
            y: int(toks.next())?,
            dx: int(toks.next())?,
            dy: int(toks.next())?,
        },
        "type" => Line::Type {
            text: typed(unquote(quoted)?)?,
        },
        "press" => Line::Press { keys: combo(rest)? },
        "hold" | "release" => {
            let mut key = toks.next().ok_or("missing key")?.to_ascii_lowercase();
            if key == "mouse" {
                // hold mouse [left|right|middle] / release mouse [...]: a button, left by default.
                let button = toks
                    .next()
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_else(|| "left".into());
                if !matches!(button.as_str(), "left" | "right" | "middle") {
                    return Err(format!("unknown mouse button {button:?}"));
                }
                key = format!("mouse_{button}");
            } else {
                key = key_name(&key);
            }
            if verb == "hold" {
                Line::Hold { key }
            } else {
                Line::Release { key }
            }
        }
        "wait" => match int(toks.next())? {
            ms if (0..=MAX_WAIT_MS as i64).contains(&ms) => Line::Wait { ms: ms as u64 },
            _ => return Err("wait out of range".into()),
        },
        "open" => {
            let target = unquote(quoted)?;
            if target.trim().is_empty()
                || target.chars().count() > MAX_OPEN_CHARS
                || target.chars().any(char::is_control)
            {
                return Err("open needs an app or folder name".into());
            }
            Line::Open { target }
        }
        "inspect" | "say" | "done" | "note" | "task" | "point" => {
            Line::NoInput { verb: verb.into() }
        }
        "" => return Err("empty line".into()),
        other => return Err(format!("unknown verb {other}")),
    })
}

/// `press #N`, `click #N`, `type #N "text"`, `focus #N`.
fn element(verb: &str, right: bool, rest: &str) -> Result<Line, String> {
    let (n, tail) = element_id(rest)?;
    if verb == "type" {
        if !is_quoted(tail) {
            return Err("type #N needs quoted text".into());
        }
        return Ok(Line::TypeElement {
            n,
            text: typed(unquote(tail)?)?,
        });
    }
    if right || !tail.is_empty() {
        return Err(format!("{verb} #N takes no options"));
    }
    Ok(if verb == "focus" {
        Line::FocusElement { n }
    } else {
        Line::PressElement { n }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn parses_the_demo_script_and_elements() {
        assert_eq!(
            parse("move 640 360").unwrap(),
            Line::Move { x: 640, y: 360 }
        );
        assert_eq!(
            parse("click 640 360 right x2").unwrap(),
            Line::Click {
                x: 640,
                y: 360,
                button: Button::Right,
                count: 2,
            }
        );
        assert_eq!(
            parse(r#"type "hello \"you\"\n""#).unwrap(),
            Line::Type {
                text: "hello \"you\"\n".into(),
            }
        );
        assert_eq!(
            parse("press cmd+Space").unwrap(),
            Line::Press {
                keys: vec!["cmd".into(), "space".into()],
            }
        );
        assert_eq!(parse("press #3").unwrap(), Line::PressElement { n: 3 });
        assert_eq!(parse("click #3").unwrap(), Line::PressElement { n: 3 });
        assert_eq!(
            parse(r#"type #2 "Jev""#).unwrap(),
            Line::TypeElement {
                n: 2,
                text: "Jev".into(),
            }
        );
        assert_eq!(parse("focus #9").unwrap(), Line::FocusElement { n: 9 });
        assert_eq!(
            parse(r#"say "This is a dry run.""#).unwrap(),
            Line::NoInput { verb: "say".into() }
        );
        assert_eq!(parse("drag 1 2 3 4").unwrap().point(), Some((1, 2)));
        assert_eq!(
            parse("hold Control").unwrap(),
            Line::Hold {
                key: "control".into(),
            }
        );
        assert_eq!(
            parse("hold mouse").unwrap(),
            Line::Hold {
                key: "mouse_left".into(),
            }
        );
        assert_eq!(
            parse("hold mouse right").unwrap(),
            Line::Hold {
                key: "mouse_right".into(),
            }
        );
        assert_eq!(
            parse("release mouse").unwrap(),
            Line::Release {
                key: "mouse_left".into(),
            }
        );
        assert_eq!(
            parse("release all").unwrap(),
            Line::Release { key: "all".into() }
        );
        assert!(parse("hold mouse sideways").is_err());
    }

    /// Lines the Python parser accepts and sends on unchanged.
    #[test]
    fn reads_lines_as_models_write_them() {
        let click = |x, y, button| Line::Click {
            x,
            y,
            button,
            count: 1,
        };
        assert_eq!(parse("CLICK 10, 20").unwrap(), click(10, 20, Button::Left));
        assert_eq!(
            parse("click 10.6 20.5").unwrap(),
            click(11, 20, Button::Left)
        ); // half to even
        assert_eq!(
            parse("right_click 3 4").unwrap(),
            click(3, 4, Button::Right)
        );
        assert_eq!(
            parse("double_click 3 4").unwrap(),
            Line::Double { x: 3, y: 4 }
        );
        assert_eq!(parse("hover 3 4").unwrap(), Line::Move { x: 3, y: 4 });
        assert_eq!(parse("sleep 250 ms").unwrap(), Line::Wait { ms: 250 });
        for (line, keys) in [
            ("hotkey ctrl + t", ["control", "t"]),
            ("press cmd++", ["cmd", "+"]),
            ("press cmd+,", ["cmd", ","]),
        ] {
            assert_eq!(
                parse(line).unwrap(),
                Line::Press {
                    keys: keys.map(String::from).into(),
                },
                "{line}"
            );
        }
        for (line, text) in [
            ("type hello", "hello"),
            ("write 'hi'", "hi"),
            (r#"type: "a""#, "a"),
            (r#"type "it\'s""#, "it's"),
            (r#"type "C:\dir""#, r"C:\dir"),
            (r#"type "a" b"#, r#""a" b"#),
        ] {
            assert_eq!(
                parse(line).unwrap(),
                Line::Type { text: text.into() },
                "{line}"
            );
        }
    }

    #[test]
    fn parses_open() {
        let open = parse(r#"open "Notepad""#).unwrap();
        assert_eq!(
            open,
            Line::Open {
                target: "Notepad".into(),
            }
        );
        assert!(open.posts_input(), "open acts, so the mode gate applies");
        assert_eq!(
            parse("open: 'C:\\Users\\Demo'").unwrap(),
            Line::Open {
                target: r"C:\Users\Demo".into(),
            }
        );
    }

    #[test]
    fn rejects_malformed_lines() {
        for bad in [
            "",
            "   ",
            "click",
            "click 1",
            "click 1 2 sideways",
            "click 1 2 x9",
            "click 1e3 2",
            "click1 2",
            r#"type "cut off"#,
            r#"type """#,
            "press",
            "press a++b",
            "press +",
            "focus 3",
            "press #0",
            "press #100001",
            "press #1foo",
            "press #3 x2",
            "right_click #3",
            "type #2 hello",
            r#"type #2 """#,
            "hold",
            "release",
            "hold mouse sideways",
            "release mouse extra",
            "wait -1",
            "wait 99999",
            "scroll 0 0 0 2147483648",
            "scroll 0 0 0 -2147483649",
            r#"open """#,
            r#"open "   ""#,
            "open \"a\nb\"",
            "open \"a\tb\"",
            "rm -rf /",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let long_type = format!("type \"{}\"", "a".repeat(MAX_TYPE_CHARS + 1));
        assert!(parse(&long_type).is_err());
        let long_open = format!("open \"{}\"", "a".repeat(MAX_OPEN_CHARS + 1));
        assert!(parse(&long_open).is_err());
    }

    #[test]
    fn reads_key_names_as_the_brain_does() {
        for (line, keys) in [
            ("press pgdn", vec!["pagedown"]),
            ("press PgUp", vec!["pageup"]),
            ("press page_down", vec!["pagedown"]),
            ("press page_up", vec!["pageup"]),
            ("press del", vec!["forwarddelete"]),
            ("press bksp", vec!["backspace"]),
            ("press ret", vec!["return"]),
            ("press Enter", vec!["return"]),
            ("press esc", vec!["escape"]),
            ("press spacebar", vec!["space"]),
            ("press arrowleft", vec!["left"]),
            ("press arrowright", vec!["right"]),
            ("press arrowup", vec!["up"]),
            ("press arrowdown", vec!["down"]),
            ("press command+c", vec!["cmd", "c"]),
            ("press meta+l", vec!["cmd", "l"]),
            ("press super+r", vec!["cmd", "r"]),
            ("press win+r", vec!["cmd", "r"]),
            (
                "hotkey ctl + opt + del",
                vec!["control", "option", "forwarddelete"],
            ),
            ("press ctrl+alt+t", vec!["control", "option", "t"]),
            (
                "press rightctrl+rightalt+rightwin",
                vec!["rightcontrol", "rightoption", "rightcmd"],
            ),
            ("press ctrl+plus", vec!["control", "+"]),
            ("press ctrl+minus", vec!["control", "-"]),
            ("press ctrl+equal", vec!["control", "="]),
            ("press ctrl+equals", vec!["control", "="]),
            ("press ctrl+comma", vec!["control", ","]),
            ("press ctrl+period", vec!["control", "."]),
            ("press ctrl+slash", vec!["control", "/"]),
            ("press ctrl+backslash", vec!["control", "\\"]),
            ("press ctrl+semicolon", vec!["control", ";"]),
            ("press ctrl+quote", vec!["control", "'"]),
            ("press ctrl+backtick", vec!["control", "`"]),
            ("press ctrl+grave", vec!["control", "`"]),
            ("press plus", vec!["+"]),
            // The symbols on a Mac keyboard: the key, never the character typed.
            ("press ⌘+⇧+↩", vec!["cmd", "shift", "return"]),
            ("press ⌃+⌥+a", vec!["control", "option", "a"]),
            // Names that are a key already stay as they are.
            ("press backspace", vec!["backspace"]),
            ("press delete", vec!["delete"]),
            ("press shift+f5", vec!["shift", "f5"]),
        ] {
            let keys: Vec<String> = keys.into_iter().map(String::from).collect();
            assert_eq!(parse(line).unwrap(), Line::Press { keys }, "{line}");
        }
        for (line, key) in [
            ("hold ctl", "control"),
            ("hold opt", "option"),
            ("hold command", "cmd"),
        ] {
            assert_eq!(
                parse(line).unwrap(),
                Line::Hold { key: key.into() },
                "{line}"
            );
        }
        for (line, key) in [
            ("release ctrl", "control"),
            ("release alt", "option"),
            ("release win", "cmd"),
        ] {
            assert_eq!(
                parse(line).unwrap(),
                Line::Release { key: key.into() },
                "{line}"
            );
        }
    }

    #[test]
    fn key_aliases_invariants() {
        assert_eq!(KEY_ALIASES.len(), 42);
        let mut seen = HashSet::new();
        for &(alias, canonical) in KEY_ALIASES {
            assert!(!alias.is_empty(), "empty alias");
            assert!(!canonical.is_empty(), "empty canonical target for {alias}");
            assert_eq!(alias, alias.to_lowercase(), "alias not lowercase: {alias}");
            assert_ne!(alias, canonical, "self-alias: {alias}");
            assert_ne!(
                canonical, "delete",
                "no alias should map to ambiguous `delete`: {alias}"
            );
            assert!(seen.insert(alias), "duplicate alias: {alias}");
            assert_eq!(key_name(alias), canonical);
            assert_eq!(
                key_name(canonical),
                canonical,
                "canonical key must be idempotent: {canonical}"
            );
        }
    }

    #[test]
    fn unknown_key_names_are_not_mapped() {
        for name in ["nope", "fn", "pgdown", "ctrl-c", "commandx", "hyper", "✓"] {
            assert_eq!(key_name(name), name.to_lowercase(), "{name}");
        }
        assert_eq!(
            parse("press ctrl+nope").unwrap(),
            Line::Press {
                keys: vec!["control".into(), "nope".into()],
            }
        );
        // Unicode to_lowercase matches Python's str.lower(): the Kelvin sign is `k`.
        assert_eq!(
            parse("press cmd+\u{212a}").unwrap(),
            Line::Press {
                keys: vec!["cmd".into(), "k".into()],
            }
        );
        assert_eq!(
            parse("press \u{212a}").unwrap(),
            Line::Press {
                keys: vec!["k".into()],
            }
        );
    }

    #[test]
    fn parses_all_verbs_options_and_aliases() {
        assert_eq!(
            parse("mouse_move 12, 34").unwrap(),
            Line::Move { x: 12, y: 34 }
        );
        assert_eq!(
            parse("click 1 2 middle x3").unwrap(),
            Line::Click {
                x: 1,
                y: 2,
                button: Button::Middle,
                count: 3,
            }
        );
        assert_eq!(
            parse("rightclick 5 6 x1").unwrap(),
            Line::Click {
                x: 5,
                y: 6,
                button: Button::Right,
                count: 1,
            }
        );
        assert_eq!(
            parse("doubleclick 7 8").unwrap(),
            Line::Double { x: 7, y: 8 }
        );
        assert_eq!(
            parse("dblclick 9 10").unwrap(),
            Line::Double { x: 9, y: 10 }
        );
        assert_eq!(
            parse("drag 1, 2, 3, 4").unwrap(),
            Line::Drag {
                x1: 1,
                y1: 2,
                x2: 3,
                y2: 4,
            }
        );
        assert_eq!(
            parse("scroll 100 200 -15 30").unwrap(),
            Line::Scroll {
                x: 100,
                y: 200,
                dx: -15,
                dy: 30,
            }
        );
        assert_eq!(
            parse("key escape").unwrap(),
            Line::Press {
                keys: vec!["escape".into()],
            }
        );
        assert_eq!(
            parse("keypress shift+tab").unwrap(),
            Line::Press {
                keys: vec!["shift".into(), "tab".into()],
            }
        );
        assert_eq!(parse("wait 0").unwrap(), Line::Wait { ms: 0 });
        assert_eq!(parse("wait 10000").unwrap(), Line::Wait { ms: MAX_WAIT_MS });
        assert_eq!(
            parse("hold mouse middle").unwrap(),
            Line::Hold {
                key: "mouse_middle".into(),
            }
        );
        assert_eq!(
            parse("release mouse right").unwrap(),
            Line::Release {
                key: "mouse_right".into(),
            }
        );
        for (input, verb) in [
            ("inspect", "inspect"),
            ("say hello", "say"),
            ("done", "done"),
            ("finish all good", "done"),
            ("note something", "note"),
            ("task step 1", "task"),
            ("point 10 20", "point"),
        ] {
            assert_eq!(
                parse(input).unwrap(),
                Line::NoInput { verb: verb.into() },
                "{input}"
            );
        }
    }

    #[test]
    fn line_helper_methods_cover_all_variants() {
        type LineHelperCase = (Line, bool, Option<(i64, i64)>, bool);
        let cases: &[LineHelperCase] = &[
            (Line::Move { x: 1, y: 2 }, false, Some((1, 2)), true),
            (
                Line::Click {
                    x: 3,
                    y: 4,
                    button: Button::Left,
                    count: 1,
                },
                false,
                Some((3, 4)),
                true,
            ),
            (Line::Double { x: 5, y: 6 }, false, Some((5, 6)), true),
            (
                Line::Drag {
                    x1: 7,
                    y1: 8,
                    x2: 9,
                    y2: 10,
                },
                false,
                Some((7, 8)),
                true,
            ),
            (
                Line::Scroll {
                    x: 11,
                    y: 12,
                    dx: 1,
                    dy: -1,
                },
                false,
                Some((11, 12)),
                true,
            ),
            (Line::Type { text: "a".into() }, false, None, true),
            (
                Line::Press {
                    keys: vec!["a".into()],
                },
                false,
                None,
                true,
            ),
            (
                Line::Hold {
                    key: "shift".into(),
                },
                false,
                None,
                true,
            ),
            (
                Line::Release {
                    key: "shift".into(),
                },
                false,
                None,
                true,
            ),
            (Line::Wait { ms: 50 }, false, None, false),
            (Line::PressElement { n: 1 }, true, None, true),
            (
                Line::TypeElement {
                    n: 2,
                    text: "b".into(),
                },
                true,
                None,
                true,
            ),
            (Line::FocusElement { n: 3 }, true, None, true),
            (
                Line::Open {
                    target: "Calc".into(),
                },
                false,
                None,
                true,
            ),
            (
                Line::NoInput {
                    verb: "done".into(),
                },
                false,
                None,
                false,
            ),
        ];
        for (line, is_elem, pt, posts) in cases {
            assert_eq!(line.is_element(), *is_elem, "{line:?}");
            assert_eq!(line.point(), *pt, "{line:?}");
            assert_eq!(line.posts_input(), *posts, "{line:?}");
        }
    }

    #[test]
    fn rounding_and_boundary_values() {
        // Half-to-even rounding across positive and negative ties.
        assert_eq!(parse("move 0.5 1.5").unwrap(), Line::Move { x: 0, y: 2 });
        assert_eq!(parse("move 2.5 3.5").unwrap(), Line::Move { x: 2, y: 4 });
        assert_eq!(parse("move -0.5 -1.5").unwrap(), Line::Move { x: 0, y: -2 });
        assert_eq!(
            parse("move -2.5 -3.5").unwrap(),
            Line::Move { x: -2, y: -4 }
        );

        // i32 boundaries succeed; outside fails.
        assert_eq!(
            parse("scroll 0 0 -2147483648 2147483647").unwrap(),
            Line::Scroll {
                x: 0,
                y: 0,
                dx: i32::MIN as i64,
                dy: i32::MAX as i64,
            }
        );

        // Element id boundaries.
        assert_eq!(parse("press #1").unwrap(), Line::PressElement { n: 1 });
        assert_eq!(
            parse("focus #100000").unwrap(),
            Line::FocusElement { n: 100_000 }
        );

        // Exact max lengths for type and open succeed.
        let exact_type = format!("type \"{}\"", "x".repeat(MAX_TYPE_CHARS));
        assert_eq!(
            parse(&exact_type).unwrap(),
            Line::Type {
                text: "x".repeat(MAX_TYPE_CHARS),
            }
        );
        let exact_open = format!("open \"{}\"", "y".repeat(MAX_OPEN_CHARS));
        assert_eq!(
            parse(&exact_open).unwrap(),
            Line::Open {
                target: "y".repeat(MAX_OPEN_CHARS),
            }
        );

        // Escape decoding in quoted strings.
        assert_eq!(
            parse(r#"type "a\tb\nc\\d\"e\'f\z""#).unwrap(),
            Line::Type {
                text: "a\tb\nc\\d\"e'f\\z".into(),
            }
        );
        assert_eq!(
            parse(r#"type #4 'it\'s\tok'"#).unwrap(),
            Line::TypeElement {
                n: 4,
                text: "it's\tok".into(),
            }
        );
    }

    #[test]
    fn streaming_line_parser_handles_chunks_crlf_and_finish() {
        let mut stream = LineStream::new();
        assert!(stream.push("move 10").is_empty());
        assert_eq!(stream.pending(), "move 10");

        let batch = stream.push(" 20\r\n\n  \r\nclick 30 40 right\nwait 10");
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0], Ok(Line::Move { x: 10, y: 20 }));
        assert_eq!(
            batch[1],
            Ok(Line::Click {
                x: 30,
                y: 40,
                button: Button::Right,
                count: 1,
            })
        );
        assert_eq!(stream.pending(), "wait 10");

        let bad = stream.push("0\nbogus_cmd\nopen \"Note");
        assert_eq!(bad.len(), 2);
        assert_eq!(bad[0], Ok(Line::Wait { ms: 100 }));
        assert!(bad[1].is_err());

        let tail = stream.push("pad\"");
        assert!(tail.is_empty());
        assert_eq!(
            stream.finish(),
            Some(Ok(Line::Open {
                target: "Notepad".into(),
            }))
        );
        assert_eq!(stream.pending(), "");
        assert_eq!(stream.finish(), None);
    }
}
