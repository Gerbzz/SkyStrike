//! Typed text stays out of the run's printed log.
//!
//! Clean-room Rust port of Freefall's `clients/core/src/typed.rs`.
//!
//! The client prints its session log when a run ends (confirmations, brain
//! errors), and that output is often kept: a redirect, a terminal's
//! scrollback. A confirmation's summary is the line it asks about, so a
//! `type "..."` line would print the value the user said yes to. Here the
//! text of every type line becomes its length: `type [typed 7 chars]`.
//! The command itself still carries the text to the OS backend.

/// Quote pairs recognized around typed values (`"..."`, `'...'`, `“...”`,
/// `‘...’`, and `` `...` ``).
pub const QUOTES: [(char, char); 5] =
    [('"', '"'), ('\'', '\''), ('“', '”'), ('‘', '’'), ('`', '`')];

/// Returns `s` with the text of each `type "..."`, `type #N "..."`,
/// `write "..."`, and command-position unquoted `type <text>` / `write <text>`
/// replaced by its character length (`[typed N char(s)]`), up to the last
/// matching closing quote on that line or, without one, to the end of the line.
///
/// Line endings (`\n` and `\r\n`) and any trailing context after a closing
/// quote (such as `(password field)`) are preserved verbatim.
pub fn without_typed_text(s: &str) -> String {
    s.split_inclusive('\n').map(redact_typed_line).collect()
}

/// Redacts typed text on a single line (which may end with `\n` or `\r\n`).
///
/// See [`without_typed_text`] for the exact matching and redaction rules.
pub fn redact_typed_line(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some((verb_end, open)) = type_start(&chars, i) {
            let body_end = line_body_end(&chars);
            let quoted = is_quote(chars[open]);
            // Unquoted (`type hunter2`): the value is the rest of the line.
            let start = if quoted { open + 1 } else { open };
            let close = closing_quote(chars[open]);
            let end = quoted
                .then(|| (start..body_end).rev().find(|&j| chars[j] == close))
                .flatten();
            let (value_end, tail) = match end {
                Some(e) => (e, e + 1),
                None => (body_end, body_end),
            };
            let n = value_end - start;
            out.extend(&chars[i..verb_end]);
            out.push(' ');
            out.push_str(&format_typed_placeholder(n));
            out.extend(&chars[tail..]);
            return out;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Returns `true` if `s` contains any unredacted `type` or `write` payload that
/// [`without_typed_text`] would replace.
pub fn contains_typed_text(s: &str) -> bool {
    s.split_inclusive('\n').any(|segment| {
        let chars: Vec<char> = segment.chars().collect();
        (0..chars.len()).any(|i| type_start(&chars, i).is_some())
    })
}

/// Formats the canonical length-only placeholder for `char_count` typed
/// characters: `[typed 1 char]` or `[typed N chars]`.
pub fn format_typed_placeholder(char_count: usize) -> String {
    format!(
        "[typed {char_count} char{}]",
        if char_count == 1 { "" } else { "s" }
    )
}

fn is_quote(ch: char) -> bool {
    QUOTES.iter().any(|q| q.0 == ch || q.1 == ch)
}

fn closing_quote(open: char) -> char {
    QUOTES.iter().find(|q| q.0 == open).map_or(open, |q| q.1)
}

fn line_body_end(chars: &[char]) -> usize {
    if chars.ends_with(&['\r', '\n']) {
        chars.len() - 2
    } else if chars.last() == Some(&'\n') {
        chars.len() - 1
    } else {
        chars.len()
    }
}

fn is_inline_whitespace(ch: char) -> bool {
    ch.is_whitespace() && ch != '\n' && ch != '\r'
}

/// At `i`, a `type` or `write` word, an optional `#N`, a space or a colon,
/// then a quote (or an unquoted command value): returns `(verb_end, value_start)`
/// where `verb_end` is where the verb and its `#N` end and `value_start` is
/// where the quote or unquoted value begins.
fn type_start(c: &[char], i: usize) -> Option<(usize, usize)> {
    if i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_') {
        return None;
    }
    let word = ["type", "write"].into_iter().find(|w| {
        let n = w.len();
        i + n <= c.len()
            && c[i..i + n]
                .iter()
                .zip(w.chars())
                .all(|(a, b)| a.eq_ignore_ascii_case(&b))
    })?;
    let mut j = i + word.len();
    if j < c.len() && (c[j].is_alphanumeric() || c[j] == '_') {
        return None;
    }
    let mut verb_end = j;
    // An element id: type #3 "..."
    let mut k = j;
    while k < c.len() && is_inline_whitespace(c[k]) {
        k += 1;
    }
    if k < c.len() && c[k] == '#' {
        let mut d = k + 1;
        while d < c.len() && is_inline_whitespace(c[d]) {
            d += 1;
        }
        let start = d;
        while d < c.len() && c[d].is_ascii_digit() {
            d += 1;
        }
        if d > start {
            verb_end = d;
            j = d;
        }
    }
    // A space or a colon, so a JSON key ("type": "x") is left alone.
    let mut k = j;
    let mut sep = false;
    while k < c.len() && is_inline_whitespace(c[k]) {
        k += 1;
        sep = true;
    }
    if k < c.len() && c[k] == ':' {
        k += 1;
        sep = true;
        while k < c.len() && is_inline_whitespace(c[k]) {
            k += 1;
        }
    }
    if !sep || k >= c.len() || c[k] == '\n' || c[k] == '\r' {
        return None;
    }
    if is_quote(c[k]) {
        return Some((verb_end, k));
    }
    // Unquoted, as the parser also takes it (`type hunter2`, `type: hunter2`):
    // lowercase like a command, where a command line stands, never a value
    // already shown as its length.
    let lowercase = c[i..i + word.len()]
        .iter()
        .zip(word.chars())
        .all(|(a, b)| *a == b);
    (lowercase && c[k] != '[' && at_command(c, i)).then_some((verb_end, k))
}

/// The start of a line (after spaces and bullets) or right after `": "`.
fn at_command(c: &[char], i: usize) -> bool {
    let mut j = i;
    while j > 0 && matches!(c[j - 1], ' ' | '\t' | '-' | '*' | '>' | '`') {
        j -= 1;
    }
    j == 0 || c[j - 1] == '\n' || (i >= 2 && c[i - 2] == ':' && c[i - 1] == ' ')
}

#[cfg(test)]
mod tests {
    use super::{
        contains_typed_text, format_typed_placeholder, redact_typed_line, without_typed_text as w,
    };

    #[test]
    fn type_lines_keep_only_their_length() {
        assert_eq!(
            w("confirm true: type \"hunter2\" (password field)"),
            "confirm true: type [typed 7 chars] (password field)"
        );
        assert_eq!(
            w("type #4 \"4111 1111 1111 1111\""),
            "type #4 [typed 19 chars]"
        );
        assert_eq!(w("write: “ok”"), "write [typed 2 chars]");
        // Unquoted, as the parser takes it.
        assert_eq!(
            w("confirm true: type hunter2x"),
            "confirm true: type [typed 8 chars]"
        );
        assert_eq!(w("type: hunter2x"), "type [typed 8 chars]");
        assert_eq!(w("type #3 hunter2x\nnext"), "type #3 [typed 8 chars]\nnext");
        assert_eq!(w("- type hunter2x"), "- type [typed 8 chars]");
        assert_eq!(
            w("brain error x: type 'unterminated"),
            "brain error x: type [typed 12 chars]"
        );
        assert_eq!(
            w("type \"a\"\npress return\n"),
            "type [typed 1 char]\npress return\n"
        );
    }

    #[test]
    fn other_text_is_left_alone() {
        for s in [
            "press #2 (button \"Send\")",
            "{\"type\": \"object\"}",
            "prototype \"x\"",
            "typed \"x\"",
            "brain error x: the type of the field is unknown",
            "Type the query into the box",
            "type [typed 7 chars]",
            "",
        ] {
            assert_eq!(w(s), s);
            assert!(!contains_typed_text(s));
        }
    }

    #[test]
    fn supports_all_quote_styles_and_empty_quoted_values() {
        assert_eq!(w("type 'secret'"), "type [typed 6 chars]");
        assert_eq!(w("type ‘curly’"), "type [typed 5 chars]");
        assert_eq!(w("type `backtick`"), "type [typed 8 chars]");
        assert_eq!(w("type ”reversed”"), "type [typed 8 chars]");
        assert_eq!(w("type ’single’"), "type [typed 6 chars]");
        assert_eq!(w("type \"\""), "type [typed 0 chars]");
        assert_eq!(w("type \""), "type [typed 0 chars]");
        assert_eq!(w("TYPE \"CaseVerb\""), "TYPE [typed 8 chars]");
        assert_eq!(w("Write #12: \"hello\""), "Write #12 [typed 5 chars]");
    }

    #[test]
    fn element_id_whitespace_and_bullet_prefixes() {
        assert_eq!(w("type # 42 \"secret\""), "type # 42 [typed 6 chars]");
        assert_eq!(w("  * type hunter2"), "  * type [typed 7 chars]");
        assert_eq!(w("\t> write pass123"), "\t> write [typed 7 chars]");
        assert_eq!(w("`type hunter2`"), "`type [typed 8 chars]");
        assert_eq!(w("type #12: hunter2"), "type #12 [typed 7 chars]");
    }

    #[test]
    fn embedded_quotes_and_unicode_char_counts() {
        assert_eq!(
            w("type \"p\"ssword\" (field)"),
            "type [typed 8 chars] (field)"
        );
        // Counts Unicode scalar values, not UTF-8 bytes.
        assert_eq!(w("type \"héllo 🔑\""), "type [typed 7 chars]");
        assert_eq!(w("type \"🔑\""), "type [typed 1 char]");
    }

    #[test]
    fn multiline_lf_and_crlf_preservation() {
        let lf = "press #1\ntype #2 \"hunter2\"\nwrite: \"ok\"\npress return\n";
        assert_eq!(
            w(lf),
            "press #1\ntype #2 [typed 7 chars]\nwrite [typed 2 chars]\npress return\n"
        );

        let crlf = "type hunter2\r\ntype 'unterminated\r\ntype \"ok\"\r\n";
        assert_eq!(
            w(crlf),
            "type [typed 7 chars]\r\ntype [typed 12 chars]\r\ntype [typed 2 chars]\r\n"
        );
    }

    #[test]
    fn trailing_whitespace_or_empty_after_verb_is_not_redacted() {
        for s in [
            "type",
            "type ",
            "type:",
            "type: ",
            "type \r\n",
            "write #3\n",
        ] {
            assert_eq!(w(s), s);
            assert!(!contains_typed_text(s));
        }
    }

    #[test]
    fn word_boundaries_around_write_and_underscores() {
        for s in [
            "rewrite \"x\"",
            "write_all \"x\"",
            "my_type \"x\"",
            "type_id \"x\"",
            "writer \"x\"",
        ] {
            assert_eq!(w(s), s);
            assert!(!contains_typed_text(s));
        }
    }

    #[test]
    fn redaction_is_idempotent_and_detection_matches() {
        let samples = [
            "confirm true: type \"hunter2\" (password field)",
            "type #4 \"4111 1111 1111 1111\"",
            "write: “ok”",
            "confirm true: type hunter2x",
            "type: hunter2x",
            "- write secret",
            "brain error x: type 'unterminated",
        ];
        for s in samples {
            assert!(contains_typed_text(s), "expected typed text in {s:?}");
            let redacted = w(s);
            assert_ne!(redacted, s);
            assert!(
                !contains_typed_text(&redacted),
                "redacted line should not re-trigger: {redacted:?}"
            );
            assert_eq!(w(&redacted), redacted);
        }
    }

    #[test]
    fn helpers_match_placeholder_and_single_line_contract() {
        assert_eq!(format_typed_placeholder(0), "[typed 0 chars]");
        assert_eq!(format_typed_placeholder(1), "[typed 1 char]");
        assert_eq!(format_typed_placeholder(19), "[typed 19 chars]");
        assert_eq!(
            redact_typed_line("type #1 \"abc\" (box)"),
            "type #1 [typed 3 chars] (box)"
        );
    }
}
