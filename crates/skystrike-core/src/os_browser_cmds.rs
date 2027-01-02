//! Safe structured browser navigation command parser, approval proposal builder,
//! and fixed error message table.
//!
//! Pure-Rust port of OpenSky's `app/browser-commands.js` (with its supporting
//! helpers from `app/browser/index.js`, `app/commands.js`, `app/controls/map.js`,
//! and `app/controls/cost.js`).
//!
//! Security invariants:
//! - Even incomplete or malformed browser commands are reserved locally as
//!   [`BrowserCommand::Invalid`] so neither a typo nor a missing browser window
//!   can leak a page address or field contents to an external model.
//! - URLs must be `https://` without credentials, whitespace, backslashes, or
//!   Unicode control/format characters.
//! - Control labels, scopes, and select options are sanitized by [`clean_name`]
//!   to reject control/format characters, secret prefixes, emails, URLs, and
//!   long digit/token sequences.
//! - Error messages surfaced to the UI are fixed strings keyed by
//!   [`BrowserErrorCode`], never raw browser exceptions or page-controlled text.

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Optional explicit group for CDP named actions. Never infer a group from
/// the page or treat an unrecognized group as an unscoped request.
pub fn scoped_target(target: &str) -> Option<(&str, Option<&str>)> {
    let s = target.trim();
    if let Some((scope, name)) = s.strip_prefix("in ").and_then(|v| v.split_once(" > ")) {
        if name.contains(" > ") || clean_name(scope).is_none() || clean_name(name).is_none() {
            return None;
        }
        return Some((name.trim(), Some(scope.trim())));
    }
    clean_name(s).map(|_| (s, None))
}

/// Maximum UTF-16 code unit length allowed for typed field text.
pub const MAX_FIELD_TEXT_LEN: usize = 5_000;

/// Maximum UTF-16 code unit length allowed for a sanitized control name, scope,
/// or select option label.
pub const MAX_CONTROL_NAME_LEN: usize = 96;

/// Maximum UTF-16 code unit length allowed for a browser navigation URL.
pub const MAX_URL_LEN: usize = 4_096;

/// Maximum UTF-16 code unit length considered for built-in short commands
/// (`open browser` / `close browser`).
pub const MAX_LOCAL_CHECK_LEN: usize = 100;

/// Structured result of parsing a user's browser command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum BrowserCommand {
    /// Open a validated `https://` URL in the isolated browser.
    Open { url: String },
    /// Close the isolated browser window.
    Close,
    /// Click a named control, optionally restricted to a named scope.
    Click {
        name: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        scope: Option<String>,
    },
    /// Replace text inside a named input field, optionally scoped.
    Type {
        name: String,
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        scope: Option<String>,
    },
    /// Choose a named option inside a named select control, optionally scoped.
    Select {
        name: String,
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        scope: Option<String>,
    },
    /// Reserved locally as an invalid browser command so it never falls through
    /// to an external model or echoes private details.
    Invalid,
}

/// Fixed browser error codes that may cross into the command bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserErrorCode {
    Missing,
    Ambiguous,
    Changed,
    Unconfirmed,
    Refused,
    Load,
    Cancelled,
}

impl BrowserErrorCode {
    /// Parse a string error code, falling back to [`BrowserErrorCode::Refused`]
    /// for any unrecognized value.
    pub fn from_code(code: &str) -> Self {
        match code {
            "missing" => Self::Missing,
            "ambiguous" => Self::Ambiguous,
            "changed" => Self::Changed,
            "unconfirmed" => Self::Unconfirmed,
            "refused" => Self::Refused,
            "load" => Self::Load,
            "cancelled" => Self::Cancelled,
            _ => Self::Refused,
        }
    }

    /// Canonical wire string for this error code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Ambiguous => "ambiguous",
            Self::Changed => "changed",
            Self::Unconfirmed => "unconfirmed",
            Self::Refused => "refused",
            Self::Load => "load",
            Self::Cancelled => "cancelled",
        }
    }

    /// Fixed user-facing message for this error code.
    pub const fn message(self) -> &'static str {
        match self {
            Self::Missing => {
                "Open a site first. Type “open browser” followed by its https:// address."
            }
            Self::Ambiguous => "Keep one matching control in view and check its name.",
            Self::Changed => "The page changed. Check the control and try again.",
            Self::Unconfirmed => {
                "Opensky couldn’t confirm the change. Check the page before continuing."
            }
            Self::Refused => "Check the browser command. Use one site and one visible control.",
            Self::Load => "Couldn’t open this page. Check the site’s final https:// address.",
            Self::Cancelled => "Cancelled",
        }
    }
}

/// Look up the fixed browser error message for a raw error code string.
/// Unrecognized codes always map to the `refused` message.
pub fn browser_message(code: &str) -> &'static str {
    BrowserErrorCode::from_code(code).message()
}

/// Look up the fixed browser error message for a typed [`BrowserErrorCode`].
pub const fn browser_message_for(code: BrowserErrorCode) -> &'static str {
    code.message()
}

/// Action type supported by [`browser_proposal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserProposalAction {
    Click,
    Type,
    Select,
}

/// Cost classification for a browser approval step, mirroring OpenSky's
/// `controls/cost.js`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserCostKind {
    Pay,
    Delete,
    Run,
    Send,
    Record,
    Move,
    Agree,
    Unknown,
}

/// Concrete step payload embedded inside a [`BrowserProposal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum BrowserStep {
    Click {
        #[serde(skip_serializing_if = "Option::is_none")]
        x: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        y: Option<f64>,
    },
    Type {
        text: String,
    },
    Select {
        text: String,
    },
}

/// Target control descriptor embedded inside a [`BrowserProposal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserItem {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Site origin identity attached to a [`BrowserProposal`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserApp {
    pub name: String,
}

/// Input parameters for constructing a [`BrowserProposal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserProposalInput {
    pub action: BrowserProposalAction,
    pub name: String,
    pub origin: String,
    pub scope: Option<String>,
    pub role: Option<String>,
    pub signal: Option<String>,
    pub frame: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub w: Option<f64>,
    pub h: Option<f64>,
    pub text: Option<String>,
}

/// Approval proposal handed to the local review/consent UI for a browser step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserProposal {
    pub step: BrowserStep,
    pub item: BrowserItem,
    pub app: BrowserApp,
    pub kind: Option<BrowserCostKind>,
    pub hand: bool,
    pub browser: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signal: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
}

/// Build an approval proposal for a validated browser command step.
///
/// Mirrors OpenSky's `browserProposal(...)`:
/// - `hand` and `browser` are always `true` (browser steps require explicit
///   manual confirmation, never voice-only consent).
/// - `kind` is computed locally from the step and target item via
///   [`browser_step_cost`].
pub fn browser_proposal(input: BrowserProposalInput) -> BrowserProposal {
    let item = BrowserItem {
        name: input.name,
        role: input.role,
        w: input.w,
        h: input.h,
        scope: input.scope,
    };
    let step = match input.action {
        BrowserProposalAction::Click => BrowserStep::Click {
            x: input.x,
            y: input.y,
        },
        BrowserProposalAction::Type => BrowserStep::Type {
            text: input.text.unwrap_or_default(),
        },
        BrowserProposalAction::Select => BrowserStep::Select {
            text: input.text.unwrap_or_default(),
        },
    };
    let kind = browser_step_cost(&step, &item);
    BrowserProposal {
        step,
        item,
        app: BrowserApp { name: input.origin },
        kind,
        hand: true,
        browser: true,
        signal: input.signal,
        frame: input.frame,
    }
}

/// Parse a user utterance or typed line as a safe structured browser command.
///
/// Returns:
/// - `None` when the input is unrelated to browser commands or is the built-in
///   desktop app launcher (`"open browser"`, `"open browser app"`,
///   `"Browser öffnen"`, etc.).
/// - `Some(BrowserCommand::Invalid)` when the input begins like a browser
///   command but is incomplete, malformed, too long, or fails validation.
/// - `Some(BrowserCommand::Open | Close | Click | Type | Select)` for valid
///   structured browser commands.
pub fn browser_command(input: &str) -> Option<BrowserCommand> {
    let raw = without_command_prefix(input.trim_start());
    let value = raw.trim_end();

    if !starts_with_browser_command(value) {
        return None;
    }

    // A whole command can end like a sentence or say please, in any language.
    // Only what someone types into a field gets long.
    if utf16_len_le(value, MAX_LOCAL_CHECK_LEN) {
        if is_builtin_open_browser(value) {
            return None;
        }
        if spoken(value) == "close browser" {
            return Some(BrowserCommand::Close);
        }
    }

    if let Some(raw_url) = parse_open_browser_arg(value) {
        return match browser_url(raw_url) {
            Some(url) => Some(BrowserCommand::Open { url }),
            None => Some(BrowserCommand::Invalid),
        };
    }

    // Only an explicit prefix scopes the search. Names such as “Sign in”
    // and replacement text containing “>” keep their literal meaning.
    let (scope, command) = if let Some((raw_scope, rest)) = parse_scoped_command(raw) {
        match clean_name(raw_scope) {
            Some(cleaned) => (Some(cleaned), rest),
            None => return Some(BrowserCommand::Invalid),
        }
    } else {
        (None, strip_leading_browser_keyword(raw))
    };

    if let Some(raw_target) = parse_click_target(command.trim_end()) {
        return match clean_name(raw_target) {
            Some(name) => Some(BrowserCommand::Click { name, scope }),
            None => Some(BrowserCommand::Invalid),
        };
    }

    if let Some((is_select, raw_name, raw_text)) = parse_field_command(command)
        && let Some(name) = clean_name(raw_name)
    {
        if is_select {
            if let Some(text) = clean_name(raw_text)
                && !text.trim().is_empty()
                && utf16_len_le(&text, MAX_FIELD_TEXT_LEN)
                && !text.contains('\0')
                && !text.contains('\r')
            {
                return Some(BrowserCommand::Select { name, text, scope });
            }
        } else if !raw_text.trim().is_empty()
            && utf16_len_le(raw_text, MAX_FIELD_TEXT_LEN)
            && !raw_text.contains('\0')
            && !raw_text.contains('\r')
        {
            return Some(BrowserCommand::Type {
                name,
                text: raw_text.to_string(),
                scope,
            });
        }
    }

    Some(BrowserCommand::Invalid)
}

/// Strip wake-word and politeness prefixes (`"Hey OpenSky, "`, `"Could you "`,
/// `"Please, "`) while preserving case in the remainder.
pub fn without_command_prefix(input: &str) -> &str {
    let s = strip_opensky_prefix(input);
    let s = strip_can_could_you_prefix(s);
    strip_please_prefix(s)
}

/// Normalize a spoken command for exact matching: lowercase, strip trailing
/// sentence punctuation across scripts, collapse whitespace, strip command
/// prefixes, and remove a trailing `", please"` or `" please"`.
pub fn spoken(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    let stripped = without_trailing_punctuation(&lowered).trim();
    let collapsed = collapse_whitespace(stripped);
    let no_prefix = without_command_prefix(&collapsed);
    if let Some(rest) = no_prefix.strip_suffix(", please") {
        rest.to_string()
    } else if let Some(rest) = no_prefix.strip_suffix(" please") {
        rest.to_string()
    } else {
        no_prefix.to_string()
    }
}

/// Strip trailing sentence-ending punctuation across Latin, CJK, Arabic,
/// Devanagari, and Ethiopic scripts.
pub fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(|c: char| {
        matches!(
            c,
            '。' | '.' | '!' | '！' | '?' | '？' | '؟' | '۔' | '।' | '።'
        )
    })
}

/// Sanitize a UI control label, scope name, or select option.
///
/// Rejects strings longer than [`MAX_CONTROL_NAME_LEN`] UTF-16 code units,
/// strings containing Unicode control (`Cc`) or format (`Cf`) characters, and
/// strings resembling credentials, secrets, emails, URLs, or long digit/token
/// sequences. Returns `None` if rejected or empty after whitespace trimming.
pub fn clean_name(name: &str) -> Option<String> {
    if !utf16_len_le(name, MAX_CONTROL_NAME_LEN) {
        return None;
    }
    if name.chars().any(is_unicode_cc_or_cf) {
        return None;
    }
    if contains_secret_or_pii(name) {
        return None;
    }
    let cleaned = collapse_whitespace(name);
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

/// Validate and canonicalize an `https://` URL for the isolated browser.
///
/// Rejects:
/// - inputs longer than [`MAX_URL_LEN`] UTF-16 code units
/// - any whitespace, backslash, or Unicode control/format (`Cc`/`Cf`) character
/// - non-`https://` schemes
/// - embedded credentials (`user@host` or `user:pass@host`)
/// - empty or syntactically invalid hostnames or ports
///
/// Canonicalizes the scheme to lowercase `https://`, the hostname to lowercase,
/// omits the default HTTPS port `:443` (and empty `:`), and ensures a leading
/// `/` path when the URL has no path component.
pub fn browser_url(raw: &str) -> Option<String> {
    if !utf16_len_le(raw, MAX_URL_LEN) {
        return None;
    }
    if raw
        .chars()
        .any(|c| c.is_whitespace() || c == '\\' || is_unicode_cc_or_cf(c))
    {
        return None;
    }

    let rest = strip_ascii_prefix_ignore_case(raw, "https://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }

    let (host, port) = parse_authority(authority)?;
    let tail = &rest[authority_end..];

    let mut out = String::with_capacity(raw.len() + 1);
    out.push_str("https://");
    out.push_str(&host);
    if let Some(p) = port
        && p != 443
    {
        out.push(':');
        out.push_str(&p.to_string());
    }

    if tail.is_empty() || tail.starts_with('?') || tail.starts_with('#') {
        out.push('/');
        out.push_str(tail);
    } else {
        let (path, suffix) = match tail.find(['?', '#']) {
            Some(idx) => (&tail[..idx], &tail[idx..]),
            None => (tail, ""),
        };
        out.push_str(&normalize_url_path(path));
        out.push_str(suffix);
    }

    Some(out)
}

/// Classify a control's label into a high-risk [`BrowserCostKind`], or `None`
/// if the label is harmless/unclassified.
///
/// Mirrors `named(name)` in OpenSky's `app/controls/cost.js`.
pub fn classify_control_name(name: &str) -> Option<BrowserCostKind> {
    if name.is_empty() {
        return None;
    }
    let patterns = cost_patterns();
    if patterns.harmless.is_match(name) {
        return None;
    }
    for &(kind, ref latin_re, ref unspaced_re) in &patterns.kinds {
        if matches_with_unicode_boundaries(latin_re, name) || unspaced_re.is_match(name) {
            if kind == BrowserCostKind::Agree && patterns.cookies.is_match(name) {
                return None;
            }
            return Some(kind);
        }
    }
    None
}

/// Compute the local cost classification for a browser step + target control.
///
/// Mirrors `cost(step, { item })` in OpenSky's `app/controls/cost.js`.
pub fn browser_step_cost(step: &BrowserStep, item: &BrowserItem) -> Option<BrowserCostKind> {
    // A listitem's label is content, not a command.
    let command_item = if item.role.as_deref() == Some("listitem") {
        None
    } else {
        Some(item)
    };

    match step {
        BrowserStep::Click { .. } => {
            if let Some(target) = command_item {
                classify_control_name(&target.name)
            } else {
                Some(BrowserCostKind::Unknown)
            }
        }
        BrowserStep::Type { text } => {
            if text.contains('\r') || text.contains('\n') {
                Some(BrowserCostKind::Unknown)
            } else {
                None
            }
        }
        BrowserStep::Select { .. } => None,
    }
}

// ---------------------------------------------------------------------------
// Internal parsing & validation helpers
// ---------------------------------------------------------------------------

/// Fast O(min(len, max)) check for `s.encode_utf16().count() <= max`.
fn utf16_len_le(s: &str, max: usize) -> bool {
    // Every UTF-8 byte produces at most 1 UTF-16 code unit, so if byte len <= max
    // we can return true in O(1). And every UTF-16 code unit takes at most 3
    // UTF-8 bytes (or 2 bytes per unit for 4-byte supplementary chars), so if
    // byte len > max * 3 it definitely exceeds max in O(1).
    if s.len() <= max {
        return true;
    }
    if s.len() > max.saturating_mul(3) {
        return false;
    }
    let mut count = 0usize;
    for ch in s.chars() {
        count += ch.len_utf16();
        if count > max {
            return false;
        }
    }
    true
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, part) in s.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() < prefix.len() || !s.is_char_boundary(prefix.len()) {
        return None;
    }
    if s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn skip_ws(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    if trimmed.len() < s.len() {
        Some(trimmed)
    } else {
        None
    }
}

fn is_ascii_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Matches `/^(?:hey,?\s+)?open\s*sky[,.!]?\s+/i`.
fn strip_opensky_prefix(input: &str) -> &str {
    let mut cur = input;
    if let Some(after_hey) = strip_ascii_prefix_ignore_case(cur, "hey") {
        let after_comma = after_hey.strip_prefix(',').unwrap_or(after_hey);
        if let Some(after_ws) = skip_ws(after_comma)
            && let Some(stripped) = strip_opensky_core(after_ws)
        {
            return stripped;
        }
    }
    cur = strip_opensky_core(cur).unwrap_or(input);
    cur
}

fn strip_opensky_core(input: &str) -> Option<&str> {
    let after_open = strip_ascii_prefix_ignore_case(input, "open")?;
    let after_opt_ws = after_open.trim_start();
    let after_sky = strip_ascii_prefix_ignore_case(after_opt_ws, "sky")?;
    let after_punct = after_sky.strip_prefix([',', '.', '!']).unwrap_or(after_sky);
    skip_ws(after_punct)
}

/// Matches `/^(?:please,?\s+)?(?:can|could)\s+you\s+/i`.
fn strip_can_could_you_prefix(input: &str) -> &str {
    let candidate = if let Some(after_please) = strip_ascii_prefix_ignore_case(input, "please") {
        let after_comma = after_please.strip_prefix(',').unwrap_or(after_please);
        match skip_ws(after_comma) {
            Some(rest) => rest,
            None => input,
        }
    } else {
        input
    };

    let after_modal = strip_ascii_prefix_ignore_case(candidate, "could")
        .or_else(|| strip_ascii_prefix_ignore_case(candidate, "can"));
    if let Some(rest) = after_modal
        && let Some(after_ws1) = skip_ws(rest)
        && let Some(after_you) = strip_ascii_prefix_ignore_case(after_ws1, "you")
        && let Some(after_ws2) = skip_ws(after_you)
    {
        return after_ws2;
    }
    input
}

/// Matches `/^please,?\s+/i`.
fn strip_please_prefix(input: &str) -> &str {
    if let Some(after_please) = strip_ascii_prefix_ignore_case(input, "please") {
        let after_comma = after_please.strip_prefix(',').unwrap_or(after_please);
        if let Some(after_ws) = skip_ws(after_comma) {
            return after_ws;
        }
    }
    input
}

/// Matches `/^(?:(?:open|close)\s+)?browser\b/i`.
fn starts_with_browser_command(value: &str) -> bool {
    let rest = if let Some(after_open) = strip_ascii_prefix_ignore_case(value, "open") {
        match skip_ws(after_open) {
            Some(r) => r,
            None => return false,
        }
    } else if let Some(after_close) = strip_ascii_prefix_ignore_case(value, "close") {
        match skip_ws(after_close) {
            Some(r) => r,
            None => return false,
        }
    } else {
        value
    };

    let Some(after_browser) = strip_ascii_prefix_ignore_case(rest, "browser") else {
        return false;
    };

    // Word boundary `\b`: next byte (if any) must NOT be an ASCII word char.
    match after_browser.as_bytes().first() {
        None => true,
        Some(&b) => !is_ascii_word_char(b),
    }
}

/// Checks whether a short `value` (already known to match
/// `^(?:(?:open|close)\s+)?browser\b`) is the built-in desktop app launcher
/// command `{ action: "open", text: "browser" }` in English or localized
/// phrasebooks (e.g. German `"Browser öffnen"`).
fn is_builtin_open_browser(value: &str) -> bool {
    let s = spoken(value);
    if is_english_open_browser(&s) {
        return true;
    }
    let normalized = normalize_quick_command(value);
    normalized == "open browser" || normalized == "browser öffnen"
}

/// Matches `/^open (?:up )?(?:(?:my|the) )?([a-z ]+?)(?: (app|folder))?$/`
/// specifically when the resolved app name is `"browser"` and kind != `"folder"`.
fn is_english_open_browser(spoken_text: &str) -> bool {
    let Some(mut rest) = spoken_text.strip_prefix("open ") else {
        return false;
    };
    if let Some(r) = rest.strip_prefix("up ") {
        rest = r;
    }
    if let Some(r) = rest
        .strip_prefix("my ")
        .or_else(|| rest.strip_prefix("the "))
    {
        rest = r;
    }
    if rest.ends_with(" folder") {
        return false;
    }
    if let Some(r) = rest.strip_suffix(" app") {
        rest = r;
    }
    matches!(
        rest,
        "browser" | "safari" | "web browser" | "default browser"
    )
}

/// Mirrors `normalize(text)` from OpenSky's `app/languages.js`.
fn normalize_quick_command(text: &str) -> String {
    let lowered: String = text
        .to_lowercase()
        .chars()
        .filter(|&c| !matches!(c, '\u{064B}'..='\u{0652}' | '\u{0640}'))
        .map(|c| if c == '’' { '\'' } else { c })
        .collect();
    let collapsed = collapse_whitespace(&lowered);
    without_trailing_punctuation(collapsed.trim_end())
        .trim()
        .to_string()
}

/// Matches `/^open\s+browser\s+(.+)$/iu` (without `s` flag, so no newlines in arg).
fn parse_open_browser_arg(value: &str) -> Option<&str> {
    let after_open = strip_ascii_prefix_ignore_case(value, "open")?;
    let after_ws1 = skip_ws(after_open)?;
    let after_browser = strip_ascii_prefix_ignore_case(after_ws1, "browser")?;
    let arg = skip_ws(after_browser)?;
    if arg.is_empty() || arg.contains(['\n', '\r']) {
        return None;
    }
    Some(arg)
}

/// Matches `/^browser\s+in\s+([^>]+)>\s*(.+)$/isu`.
fn parse_scoped_command(raw: &str) -> Option<(&str, &str)> {
    let after_browser = strip_ascii_prefix_ignore_case(raw, "browser")?;
    let after_ws1 = skip_ws(after_browser)?;
    let after_in = strip_ascii_prefix_ignore_case(after_ws1, "in")?;
    let after_ws2 = skip_ws(after_in)?;
    let gt_idx = after_ws2.find('>')?;
    if gt_idx == 0 {
        return None;
    }
    let raw_scope = &after_ws2[..gt_idx];
    let after_gt = after_ws2[gt_idx + 1..].trim_start();
    if after_gt.is_empty() {
        return None;
    }
    Some((raw_scope, after_gt))
}

/// Mirrors `raw.replace(/^browser\s+/i, "")`.
fn strip_leading_browser_keyword(raw: &str) -> &str {
    if let Some(after_browser) = strip_ascii_prefix_ignore_case(raw, "browser")
        && let Some(rest) = skip_ws(after_browser)
    {
        return rest;
    }
    raw
}

/// Matches `/^click\s+(.+)$/iu` (single-line target).
fn parse_click_target(command: &str) -> Option<&str> {
    let after_click = strip_ascii_prefix_ignore_case(command, "click")?;
    let target = skip_ws(after_click)?;
    if target.is_empty() || target.contains(['\n', '\r']) {
        return None;
    }
    Some(target)
}

/// Matches `/^(type|select)\s+([^=]+)=(?: )?([\s\S]+)$/iu`.
/// Returns `(is_select, raw_name, raw_text)`.
fn parse_field_command(command: &str) -> Option<(bool, &str, &str)> {
    let (is_select, after_verb) =
        if let Some(rest) = strip_ascii_prefix_ignore_case(command, "type") {
            (false, rest)
        } else {
            let rest = strip_ascii_prefix_ignore_case(command, "select")?;
            (true, rest)
        };

    let after_ws = skip_ws(after_verb)?;
    let eq_idx = after_ws.find('=')?;
    if eq_idx == 0 {
        return None;
    }
    let raw_name = &after_ws[..eq_idx];
    let mut raw_text = &after_ws[eq_idx + 1..];
    // `(?: )?` consumes at most one ASCII space immediately after `=`.
    if let Some(stripped) = raw_text.strip_prefix(' ') {
        raw_text = stripped;
    }
    if raw_text.is_empty() {
        return None;
    }
    Some((is_select, raw_name, raw_text))
}

/// Returns `true` if `c` belongs to Unicode General Category `Cc` (Control) or
/// `Cf` (Format).
fn is_unicode_cc_or_cf(c: char) -> bool {
    if c.is_control() {
        return true;
    }
    matches!(
        c as u32,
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

fn contains_secret_or_pii(name: &str) -> bool {
    static SECRET_RE: OnceLock<Regex> = OnceLock::new();
    let re = SECRET_RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)",
            r"(?:\b(?:sk-|gh[pousr]_|xox[baprs]-|bearer\b|otp\b))",
            r"|(?:@|://|www\.)",
            r"|(?:\b(?:password|passcode|secret|token|api[ _-]?key|verification code)\b)",
            r"|(?:[A-Za-z0-9_-]{26})",
            r"|(?:(?:\d[ -]?){6})",
        ))
        .expect("static secret/PII regex must compile")
    });
    re.is_match(name)
}

fn parse_authority(authority: &str) -> Option<(String, Option<u16>)> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close_idx = after_open.find(']')?;
        let ipv6_inner = &after_open[..close_idx];
        if ipv6_inner.is_empty()
            || !ipv6_inner
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
            || !ipv6_inner.contains(':')
        {
            return None;
        }
        let host = format!("[{}]", ipv6_inner.to_ascii_lowercase());
        let after_close = &after_open[close_idx + 1..];
        let port = parse_optional_port(after_close)?;
        return Some((host, port));
    }

    let (raw_host, port) = match authority.find(':') {
        Some(colon_idx) => {
            let host_part = &authority[..colon_idx];
            let port_part = &authority[colon_idx..];
            (host_part, parse_optional_port(port_part)?)
        }
        None => (authority, None),
    };

    if raw_host.is_empty() {
        return None;
    }
    // Reject WHATWG forbidden host code points.
    if raw_host.bytes().any(|b| {
        b <= 0x20
            || b == 0x7F
            || matches!(
                b,
                b'#' | b'%'
                    | b'/'
                    | b':'
                    | b'<'
                    | b'>'
                    | b'?'
                    | b'@'
                    | b'['
                    | b'\\'
                    | b']'
                    | b'^'
                    | b'|'
            )
    }) {
        return None;
    }

    Some((raw_host.to_lowercase(), port))
}

fn parse_optional_port(suffix: &str) -> Option<Option<u16>> {
    if suffix.is_empty() {
        return Some(None);
    }
    let digits = suffix.strip_prefix(':')?;
    if digits.is_empty() {
        return Some(None);
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u16 = digits.parse().ok()?;
    Some(Some(port))
}

fn normalize_url_path(path: &str) -> String {
    if !path.contains("/.") {
        return path.to_string();
    }
    let mut segments: Vec<&str> = Vec::new();
    let trailing_slash = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&segments.join("/"));
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

struct CostPatterns {
    harmless: Regex,
    cookies: Regex,
    kinds: Vec<(BrowserCostKind, Regex, Regex)>,
}

fn cost_patterns() -> &'static CostPatterns {
    static PATTERNS: OnceLock<CostPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        let harmless = Regex::new(
            r"(?i)^(?:orders|order (?:by|history)|posts$|bookings$|payments?$|shared|move (?:up|down))",
        )
        .expect("static harmless regex must compile");

        let cookies = Regex::new(
            r"(?i)\ballow\b.*\bcookies\b|(?:允许|允許).*cookie|쿠키.*허용|(?:クッキー|cookie).*許可",
        )
        .expect("static cookies regex must compile");

        let specs: &[(BrowserCostKind, &str, &str)] = &[
            (
                BrowserCostKind::Pay,
                r"(?i)(?:pay(?:ment)?|buy|purchase|check ?out|subscribe|donate|transfer|withdraw|bid|book(?: (?:now|it|this|room|flight|ticket|table).*)?|reserve|order(?: now)?$|(?:place|complete|submit|confirm) (?:your |my |the )?(?:order|booking|payment|purchase)|pagar|comprar|payer|acheter|commander|bezahlen|kaufen|kostenpflichtig|paga|acquista|betalen|kopen|оплатить|купить|zapłać|kup)",
                r"支付|付款|购买|購買|下单|下單|订购|訂購|結帳|结账|結賬|購入|注文|支払|予約する|결제|구매|주문|지불|ادفع|شراء|دفع|भुगतान|खरीद",
            ),
            (
                BrowserCostKind::Delete,
                r"(?i)(?:delete|remove|erase|trash|discard|uninstall|wipe|destroy|don[’']?t save|clear (?:all|history|data)|empty (?:trash|bin|recycle bin)|(?:close|deactivate) account|reset (?:all|everything|settings|device|this pc)|format (?:disk|drive|card)|eliminar|borrar|supprimer|effacer|löschen|entfernen|excluir|apagar|elimina|verwijderen|удалить|usuń)",
                r"删除|刪除|移除|清空|卸载|解除安裝|削除|消去|ゴミ箱|삭제|제거|비우기|حذف|हटाएं|मिटाएं",
            ),
            (
                BrowserCostKind::Send,
                r"(?i)(?:send|post|publish|share|submit|tweet|invite|enviar|publicar|compartir|compartilhar|envoyer|publier|partager|senden|veröffentlichen|teilen|invia|pubblica|condividi|verzenden|delen|отправить|опубликовать|wyślij)",
                r"发送|發送|傳送|发布|發佈|發布|分享|提交|送信|投稿|共有|公開|보내기|전송|게시|공유|제출|إرسال|نشر|مشاركة|भेजें|साझा",
            ),
            (
                BrowserCostKind::Move,
                r"(?i)(?:move|rename|new folder with selection|replace)",
                r"移动|移動|重命名|重新命名|名前を変更|이동|이름 변경",
            ),
            (
                BrowserCostKind::Agree,
                r"(?i)(?:allow|authori[sz]e|approve|grant|install|sign(?: (?:now|here|document))?$|deploy|merge|i agree)",
                r"授权|授權|允许|允許|批准|安装|安裝|許可|承認|インストール|허용|승인|설치",
            ),
        ];

        let kinds = specs
            .iter()
            .map(|&(kind, latin, unspaced)| {
                (
                    kind,
                    Regex::new(latin).expect("static latin cost regex must compile"),
                    Regex::new(unspaced).expect("static unspaced cost regex must compile"),
                )
            })
            .collect();

        CostPatterns {
            harmless,
            cookies,
            kinds,
        }
    })
}

/// Evaluates `re` against `haystack` with Unicode letter/number lookaround
/// boundaries `(?<![\p{L}\p{N}])...(?![\p{L}\p{N}])`.
fn matches_with_unicode_boundaries(re: &Regex, haystack: &str) -> bool {
    let mut start = 0usize;
    while start <= haystack.len() {
        let Some(m) = re.find(regex_automata::Input::new(haystack).span(start..haystack.len()))
        else {
            return false;
        };
        let left_ok = haystack[..m.start()]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[m.end()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        // Advance past the start of this rejected match by one char so an
        // overlapping match starting later can still be discovered.
        match haystack[m.start()..].chars().next() {
            Some(ch) => start = m.start() + ch.len_utf8(),
            None => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_app_launcher_and_unrelated_requests_intact() {
        for phrase in [
            "open browser",
            "OpenSky, open browser!",
            "Open browser app",
            "open browser, please",
            "open my browser",
            "open browser！",
            "Browser öffnen",
            "Browser öffnen.",
            "OpenSky, Browser öffnen!",
            "find Browser in the menu",
            "type browser type Search = hi",
        ] {
            assert_eq!(
                browser_command(phrase),
                None,
                "expected None for {phrase:?}"
            );
        }

        assert_eq!(
            browser_command("OpenSky, please open browser https://EXAMPLE.org/News?q=City"),
            Some(BrowserCommand::Open {
                url: "https://example.org/News?q=City".to_string(),
            })
        );

        assert_eq!(
            browser_command("Browser click   Find  flights"),
            Some(BrowserCommand::Click {
                name: "Find flights".to_string(),
                scope: None,
            })
        );

        assert_eq!(
            browser_command("browser type Search = A = B  "),
            Some(BrowserCommand::Type {
                name: "Search".to_string(),
                text: "A = B  ".to_string(),
                scope: None,
            })
        );

        for phrase in [
            "close browser",
            "Close browser.",
            "close browser, please!",
            "close browser。",
            "close browser .",
            "Hey Opensky. Please close browser.",
        ] {
            assert_eq!(
                browser_command(phrase),
                Some(BrowserCommand::Close),
                "expected Close for {phrase:?}"
            );
        }
    }

    #[test]
    fn long_browser_command_is_refused_fast() {
        let start_time = std::time::Instant::now();
        let padding = ".".repeat(100_000);
        for prefix in ["close browser ", "browser type Search "] {
            let input = format!("{prefix}{padding}x");
            assert_eq!(browser_command(&input), Some(BrowserCommand::Invalid));
        }
        assert!(
            start_time.elapsed().as_millis() < 1000,
            "long input took too long: {:?}",
            start_time.elapsed()
        );
    }

    #[test]
    fn invalid_browser_requests_never_fall_through_or_echo_private_details() {
        let long_select = format!("browser select Sort = {}", "a ".repeat(52));
        let long_type = format!("browser type Search = {}", "abc".repeat(1700));
        let cases = [
            "open browser file:///test",
            "open browser http://example.org",
            "please open browser https://invalid@invalid.example",
            "browser click",
            "browser in Travel click Edit",
            "browser in Password > click Edit",
            "browser in  > click First",
            "browser in Travel > close browser",
            "browser in Travel > open browser https://example.org/",
            "browser in Travel > select Flight = ",
            "browser select Password = sample",
            "browser select Sort",
            "browser select Sort = a\nb",
            "browser select Sort = secret",
            long_select.as_str(),
            "browser type",
            "browser type Password = private",
            "close browser now",
            "close browser now.",
            "Browser öffnen private sample",
            "browser type Search =   ",
            "browser type PIN = a\u{0000}b",
            "browser type PIN = a\rb",
            long_type.as_str(),
        ];
        for input in cases {
            assert_eq!(
                browser_command(input),
                Some(BrowserCommand::Invalid),
                "expected Invalid for {input:?}"
            );
        }

        for code in ["toString", "private", "__proto__", ""] {
            assert_eq!(browser_message(code), browser_message("refused"));
        }
    }

    #[test]
    fn scope_is_explicit_and_preserves_literal_labels_and_text() {
        assert_eq!(
            browser_command("browser click Sign in now"),
            Some(BrowserCommand::Click {
                name: "Sign in now".to_string(),
                scope: None,
            })
        );

        assert_eq!(
            browser_command("Opensky, browser in May > click Edit"),
            Some(BrowserCommand::Click {
                name: "Edit".to_string(),
                scope: Some("May".to_string()),
            })
        );

        assert_eq!(
            browser_command("browser in Travel plans > type Notes = a > b = c  "),
            Some(BrowserCommand::Type {
                name: "Notes".to_string(),
                text: "a > b = c  ".to_string(),
                scope: Some("Travel plans".to_string()),
            })
        );

        assert_eq!(
            browser_command("Browser SELECT Sort = Most recent"),
            Some(BrowserCommand::Select {
                name: "Sort".to_string(),
                text: "Most recent".to_string(),
                scope: None,
            })
        );
    }

    #[test]
    fn preserves_hangul_filler_and_multiline_type() {
        assert_eq!(
            browser_command("browser in A\u{3164}B > select C\u{3164}D = E\u{3164}F"),
            Some(BrowserCommand::Select {
                name: "C\u{3164}D".to_string(),
                text: "E\u{3164}F".to_string(),
                scope: Some("A\u{3164}B".to_string()),
            })
        );

        assert_eq!(
            browser_command("browser type Search = 🍓\nhello"),
            Some(BrowserCommand::Type {
                name: "Search".to_string(),
                text: "🍓\nhello".to_string(),
                scope: None,
            })
        );
    }

    #[test]
    fn url_validation_and_canonicalization() {
        assert_eq!(
            browser_url("https://EXAMPLE.org"),
            Some("https://example.org/".to_string())
        );
        assert_eq!(
            browser_url("HTTPS://Shop.Example:8443/Cart?item=1#top"),
            Some("https://shop.example:8443/Cart?item=1#top".to_string())
        );
        assert_eq!(
            browser_url("https://example.org:443/path"),
            Some("https://example.org/path".to_string())
        );
        assert_eq!(
            browser_url("https://[::1]:8443/test"),
            Some("https://[::1]:8443/test".to_string())
        );
        assert_eq!(browser_url("http://example.org"), None);
        assert_eq!(browser_url("https://user:pass@example.org"), None);
        assert_eq!(browser_url("https://example.org/a\\b"), None);
        assert_eq!(browser_url("https://example.org/a b"), None);
        assert_eq!(browser_url("https://example.org/\u{200B}hidden"), None);
        assert_eq!(browser_url("https://"), None);
    }

    #[test]
    fn clean_name_rejects_secrets_pii_and_format_chars() {
        assert_eq!(clean_name("  Sign   in  "), Some("Sign in".to_string()));
        assert_eq!(clean_name("sk-1234567890"), None);
        assert_eq!(clean_name("ghp_abcdef"), None);
        assert_eq!(clean_name("xoxb-1234"), None);
        assert_eq!(clean_name("Bearer abc"), None);
        assert_eq!(clean_name("Enter OTP"), None);
        assert_eq!(clean_name("user@example.com"), None);
        assert_eq!(clean_name("https://example.org"), None);
        assert_eq!(clean_name("www.example.org"), None);
        assert_eq!(clean_name("API_KEY"), None);
        assert_eq!(clean_name("Verification code"), None);
        assert_eq!(clean_name("123 456"), None);
        assert_eq!(clean_name("abcdefghijklmnopqrstuvwxyz"), None);
        assert_eq!(clean_name("abc\u{202E}def"), None);
        assert_eq!(clean_name("a".repeat(97).as_str()), None);
    }

    #[test]
    fn proposal_sets_hand_browser_and_cost_kind() {
        let delete_prop = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Click,
            name: "Delete".to_string(),
            origin: "https://sample.invalid".to_string(),
            scope: Some("Flights".to_string()),
            role: Some("button".to_string()),
            signal: None,
            frame: None,
            x: Some(500.0),
            y: Some(500.0),
            w: Some(80.0),
            h: Some(32.0),
            text: None,
        });
        assert!(delete_prop.hand);
        assert!(delete_prop.browser);
        assert_eq!(delete_prop.app.name, "https://sample.invalid");
        assert_eq!(delete_prop.item.scope.as_deref(), Some("Flights"));
        assert_eq!(delete_prop.kind, Some(BrowserCostKind::Delete));

        let pay_prop = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Click,
            name: "Pay now".to_string(),
            origin: "https://shop.example:8443".to_string(),
            scope: None,
            role: Some("button".to_string()),
            signal: None,
            frame: None,
            x: Some(500.0),
            y: Some(500.0),
            w: None,
            h: None,
            text: None,
        });
        assert_eq!(pay_prop.kind, Some(BrowserCostKind::Pay));

        let safe_click = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Click,
            name: "Bookmarks".to_string(),
            origin: "https://shop.example:8443".to_string(),
            scope: None,
            role: Some("button".to_string()),
            signal: None,
            frame: None,
            x: Some(100.0),
            y: Some(100.0),
            w: None,
            h: None,
            text: None,
        });
        assert_eq!(safe_click.kind, None);

        let cookies_click = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Click,
            name: "Allow all cookies".to_string(),
            origin: "https://shop.example:8443".to_string(),
            scope: None,
            role: Some("button".to_string()),
            signal: None,
            frame: None,
            x: Some(100.0),
            y: Some(100.0),
            w: None,
            h: None,
            text: None,
        });
        assert_eq!(cookies_click.kind, None);

        let multiline_type = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Type,
            name: "Search".to_string(),
            origin: "https://shop.example:8443".to_string(),
            scope: None,
            role: None,
            signal: None,
            frame: None,
            x: None,
            y: None,
            w: None,
            h: None,
            text: Some("🍓\n\u{202E}test".to_string()),
        });
        assert_eq!(multiline_type.kind, Some(BrowserCostKind::Unknown));

        let listitem_click = browser_proposal(BrowserProposalInput {
            action: BrowserProposalAction::Click,
            name: "Delete".to_string(),
            origin: "https://shop.example:8443".to_string(),
            scope: None,
            role: Some("listitem".to_string()),
            signal: None,
            frame: None,
            x: Some(10.0),
            y: Some(10.0),
            w: None,
            h: None,
            text: None,
        });
        assert_eq!(listitem_click.kind, Some(BrowserCostKind::Unknown));
    }

    #[test]
    fn error_messages_match_opensky() {
        assert_eq!(
            browser_message("missing"),
            "Open a site first. Type “open browser” followed by its https:// address."
        );
        assert_eq!(
            browser_message("ambiguous"),
            "Keep one matching control in view and check its name."
        );
        assert_eq!(
            browser_message("changed"),
            "The page changed. Check the control and try again."
        );
        assert_eq!(
            browser_message("unconfirmed"),
            "Opensky couldn’t confirm the change. Check the page before continuing."
        );
        assert_eq!(
            browser_message("refused"),
            "Check the browser command. Use one site and one visible control."
        );
        assert_eq!(
            browser_message("load"),
            "Couldn’t open this page. Check the site’s final https:// address."
        );
        assert_eq!(browser_message("cancelled"), "Cancelled");
    }
}
