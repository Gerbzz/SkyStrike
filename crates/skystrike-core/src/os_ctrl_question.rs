//! Approval question wording for desktop and browser control actions.
//!
//! Clean-room Rust port of `opensky/app/controls/question.js`.
//!
//! Words for an approval come strictly from what this computer can observe:
//! the action, the control's own name, the frontmost app, and the exact text.
//! The AI's own account of its plan never appears here.

use std::fmt::Write as _;
use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Target operating system used for key naming and platform-specific wording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    Windows,
    MacOs,
    Linux,
    Other,
}

impl Platform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Other
        }
    }

    /// Maps a Node.js `process.platform` string (`"darwin"`, `"linux"`, `"win32"`, …)
    /// into a [`Platform`].
    #[must_use]
    pub fn from_node_platform(platform: &str) -> Self {
        match platform {
            "darwin" => Self::MacOs,
            "linux" => Self::Linux,
            "win32" => Self::Windows,
            _ => Self::Other,
        }
    }
}

impl Default for Platform {
    fn default() -> Self {
        Self::current()
    }
}

/// Control step action type.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepAction {
    Click,
    DoubleClick,
    RightClick,
    Type,
    Select,
    Press,
    Record,
    CopyRegion,
    Other(String),
}

impl StepAction {
    /// Returns the canonical wire string for this action.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Click => "click",
            Self::DoubleClick => "double_click",
            Self::RightClick => "right_click",
            Self::Type => "type",
            Self::Select => "select",
            Self::Press => "press",
            Self::Record => "record",
            Self::CopyRegion => "copy_region",
            Self::Other(other) => other.as_str(),
        }
    }

    /// Parses an action identifier string into a [`StepAction`].
    #[must_use]
    pub fn from_action_str(action: &str) -> Self {
        match action {
            "click" => Self::Click,
            "double_click" => Self::DoubleClick,
            "right_click" => Self::RightClick,
            "type" => Self::Type,
            "select" => Self::Select,
            "press" => Self::Press,
            "record" => Self::Record,
            "copy_region" => Self::CopyRegion,
            other => Self::Other(other.to_owned()),
        }
    }

    /// Returns `true` if this action is any click variant (`action.includes("click")`).
    #[must_use]
    pub fn is_click(&self) -> bool {
        match self {
            Self::Click | Self::DoubleClick | Self::RightClick => true,
            Self::Other(other) => other.contains("click"),
            _ => false,
        }
    }
}

/// High-impact semantic risk category attached to a proposed action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    Pay,
    Delete,
    Send,
    Run,
    Move,
    Agree,
}

impl ActionKind {
    /// Returns the wire identifier string for this action kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pay => "pay",
            Self::Delete => "delete",
            Self::Send => "send",
            Self::Run => "run",
            Self::Move => "move",
            Self::Agree => "agree",
        }
    }

    /// Parses an action kind string (`"pay"`, `"delete"`, `"send"`, `"run"`, `"move"`, `"agree"`).
    #[must_use]
    pub fn from_kind_str(kind: &str) -> Option<Self> {
        match kind {
            "pay" => Some(Self::Pay),
            "delete" => Some(Self::Delete),
            "send" => Some(Self::Send),
            "run" => Some(Self::Run),
            "move" => Some(Self::Move),
            "agree" => Some(Self::Agree),
            _ => None,
        }
    }
}

/// Concrete step payload describing what the action will execute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionStep {
    pub action: StepAction,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub seconds: Option<u32>,
}

impl QuestionStep {
    #[must_use]
    pub fn click() -> Self {
        Self {
            action: StepAction::Click,
            text: String::new(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn double_click() -> Self {
        Self {
            action: StepAction::DoubleClick,
            text: String::new(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn right_click() -> Self {
        Self {
            action: StepAction::RightClick,
            text: String::new(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn type_text(text: impl Into<String>) -> Self {
        Self {
            action: StepAction::Type,
            text: text.into(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn select(text: impl Into<String>) -> Self {
        Self {
            action: StepAction::Select,
            text: text.into(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn press(chord: impl Into<String>) -> Self {
        Self {
            action: StepAction::Press,
            text: chord.into(),
            seconds: None,
        }
    }

    #[must_use]
    pub fn record(seconds: u32) -> Self {
        Self {
            action: StepAction::Record,
            text: String::new(),
            seconds: Some(seconds),
        }
    }

    #[must_use]
    pub fn copy_region() -> Self {
        Self {
            action: StepAction::CopyRegion,
            text: String::new(),
            seconds: None,
        }
    }
}

/// Target UI control metadata observed on screen or in the browser.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuestionItem {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub number: Option<u32>,
    #[serde(default)]
    pub scope: Option<String>,
}

/// Frontmost application metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuestionApp {
    #[serde(default)]
    pub name: String,
}

/// Input proposal passed to [`question`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionProposal {
    pub step: QuestionStep,
    #[serde(default)]
    pub item: Option<QuestionItem>,
    #[serde(default)]
    pub kind: Option<ActionKind>,
    #[serde(default)]
    pub app: Option<QuestionApp>,
    #[serde(default)]
    pub words: String,
    #[serde(default)]
    pub hand: bool,
    #[serde(default)]
    pub browser: bool,
}

/// Display and interaction options for [`question`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuestionOptions {
    #[serde(default)]
    pub voice: bool,
    #[serde(default)]
    pub keys: String,
    #[serde(default)]
    pub platform: Platform,
}

/// Rendered approval question fields returned by [`question`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalQuestion {
    pub title: String,
    pub details: String,
    pub no: String,
    pub yes: String,
    pub how: String,
    pub spoken: bool,
    pub click: bool,
}

/// Localization hook for translating message templates and substituting `{key}` placeholders.
pub trait Translator {
    fn translate(&self, template: &str, vars: &[(&str, &str)]) -> String;
}

impl<F> Translator for F
where
    F: Fn(&str, &[(&str, &str)]) -> String,
{
    fn translate(&self, template: &str, vars: &[(&str, &str)]) -> String {
        self(template, vars)
    }
}

/// Default pass-through English translator that interpolates `{key}` placeholders.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnglishTranslator;

impl Translator for EnglishTranslator {
    fn translate(&self, template: &str, vars: &[(&str, &str)]) -> String {
        interpolate(template, vars)
    }
}

/// Single-pass `{key}` interpolation matching OpenSky's `i18n.translate` behavior.
///
/// Only lowercase ASCII placeholder names (`{a}`..`{z}`) present in `vars` are replaced;
/// unknown placeholders are left intact, and substituted values are never re-scanned.
#[must_use]
pub fn interpolate(template: &str, vars: &[(&str, &str)]) -> String {
    if vars.is_empty() || !template.contains('{') {
        return template.to_owned();
    }

    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_lowercase() {
                end += 1;
            }
            if end > start && end < bytes.len() && bytes[end] == b'}' {
                let key = &template[start..end];
                if let Some((_, val)) = vars.iter().find(|(k, _)| *k == key) {
                    out.push_str(val);
                } else {
                    out.push_str(&template[i..=end]);
                }
                i = end + 1;
                continue;
            }
        }
        let ch = template[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn hidden_char_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\p{Cc}\p{Cf}\p{Zl}\p{Zp}\u{115F}\u{1160}\u{3164}\u{FFA0}]")
            .expect("valid hidden-char regex")
    })
}

fn extended_pictographic_end_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\p{Extended_Pictographic}\u{FE0F}?\z")
            .expect("valid extended-pictographic regex")
    })
}

/// Reveals line breaks, tabs, and hidden/invisible Unicode characters so nothing in
/// approval text can be concealed.
///
/// - `\r\n`, `\r`, and `\n` become `"↵\n"`.
/// - `\t` becomes `"⇥"`.
/// - Characters in `\p{Cc}`, `\p{Cf}`, `\p{Zl}`, `\p{Zp}`, plus Hangul fillers
///   (`U+115F`, `U+1160`, `U+3164`, `U+FFA0`), are rendered as `[U+XXXX]`, except:
///   - `\n` (kept as-is), and
///   - `U+200D` (Zero Width Joiner) immediately following an `Extended_Pictographic`
///     character (with optional `U+FE0F` variation selector), so compound emoji render normally.
#[must_use]
pub fn visible(text: &str) -> String {
    // Pass 1 & 2: normalize line breaks (`\r\n?|\n` -> `↵\n`) and tabs (`\t` -> `⇥`).
    let mut normalized = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                normalized.push_str("↵\n");
            }
            '\n' => normalized.push_str("↵\n"),
            '\t' => normalized.push('⇥'),
            other => normalized.push(other),
        }
    }

    // Pass 3: reveal hidden Unicode characters.
    let hidden_re = hidden_char_regex();
    let ext_picto_re = extended_pictographic_end_regex();

    let mut out = String::with_capacity(normalized.len());
    let mut last = 0;

    for mat in hidden_re.find_iter(normalized.as_str()) {
        let start = mat.start();
        let end = mat.end();
        out.push_str(&normalized[last..start]);

        let matched = &normalized[start..end];
        let ch = matched.chars().next().expect("non-empty char match");

        if ch == '\n' {
            out.push('\n');
        } else if ch == '\u{200D}' && ext_picto_re.is_match(&normalized[..start]) {
            out.push('\u{200D}');
        } else {
            let _ = write!(out, "[U+{:04X}]", ch as u32);
        }

        last = end;
    }

    out.push_str(&normalized[last..]);
    out
}

fn mac_key_name(key: &str) -> Option<&'static str> {
    match key {
        "primary" | "meta" => Some("⌘"),
        "ctrl" => Some("⌃"),
        "alt" => Some("⌥"),
        "shift" => Some("⇧"),
        "enter" => Some("Return"),
        "backspace" => Some("Delete"),
        "delete" => Some("Forward Delete"),
        "pageup" => Some("Page Up"),
        "pagedown" => Some("Page Down"),
        _ => None,
    }
}

fn other_key_name(key: &str, linux: bool) -> Option<&'static str> {
    match key {
        "primary" => Some("Ctrl"),
        "meta" => Some(if linux { "Super" } else { "Win" }),
        "enter" => Some("Enter"),
        "pageup" => Some("Page Up"),
        "pagedown" => Some("Page Down"),
        _ => None,
    }
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = String::with_capacity(s.len());
            for upper in first.to_uppercase() {
                out.push(upper);
            }
            out.push_str(chars.as_str());
            out
        }
    }
}

/// Formats a `+`-delimited key chord (e.g. `"primary+shift+enter"`) into human-readable
/// platform key names.
#[must_use]
pub fn key_names(chord: &str, platform: Platform) -> String {
    let mac = platform == Platform::MacOs;
    let linux = platform == Platform::Linux;
    let sep = if mac { " " } else { " + " };

    chord
        .split('+')
        .map(|key| {
            let mapped = if mac {
                mac_key_name(key)
            } else {
                other_key_name(key, linux)
            };
            match mapped {
                Some(name) => name.to_owned(),
                None => capitalize_first(key),
            }
        })
        .collect::<Vec<_>>()
        .join(sep)
}

fn verb_template(action: &StepAction) -> Option<&'static str> {
    match action {
        StepAction::Click => Some("Click “{name}”?"),
        StepAction::DoubleClick => Some("Double-click “{name}”?"),
        StepAction::RightClick => Some("Right-click “{name}”?"),
        _ => None,
    }
}

/// Builds the user-facing approval prompt fields for a proposed action using the
/// provided [`Translator`].
#[must_use]
pub fn question<T: Translator + ?Sized>(
    proposal: &QuestionProposal,
    tr: &T,
    options: &QuestionOptions,
) -> ApprovalQuestion {
    let action = &proposal.step.action;
    let click = action.is_click();

    let name = match &proposal.item {
        Some(item) => {
            let mut buf = String::new();
            if let Some(num) = item.number
                && num != 0
            {
                let _ = write!(buf, "{num} · ");
            }
            if proposal.browser {
                buf.push_str(&visible(&item.name));
            } else {
                buf.push_str(&item.name);
            }
            buf
        }
        None => String::new(),
    };

    let where_app = proposal.app.as_ref().map(|a| a.name.as_str()).unwrap_or("");
    let has_where = !where_app.is_empty();
    let has_name = !name.is_empty();

    let pressing = || {
        let formatted_keys = key_names(&proposal.step.text, options.platform);
        let template = if has_where {
            "Opensky will press {keys} in {app}."
        } else {
            "Opensky will press {keys}."
        };
        tr.translate(template, &[("keys", &formatted_keys), ("app", where_app)])
    };

    let clicking = || {
        let template = if has_where {
            "Opensky will click “{name}” in {app}."
        } else {
            "Opensky will click “{name}”."
        };
        tr.translate(template, &[("name", &name), ("app", where_app)])
    };

    // What the click, key or text does, in the plainest terms we have.
    let effect = || -> String {
        if *action == StepAction::Type {
            return format!("“{}”", visible(&proposal.step.text));
        }
        if *action == StepAction::Press {
            return pressing();
        }
        if has_name {
            return clicking();
        }
        tr.translate(
            "Opensky can’t read what this button does. Check the picture first.",
            &[],
        )
    };

    let is_browser_type_or_select =
        proposal.browser && (*action == StepAction::Type || *action == StepAction::Select);

    let (title, mut details, no_key) = if is_browser_type_or_select {
        let t = if *action == StepAction::Select {
            tr.translate("Choose an option for “{name}”?", &[("name", &name)])
        } else {
            tr.translate("Replace text in “{name}”?", &[("name", &name)])
        };
        (
            t,
            tr.translate("In {app}.", &[("app", where_app)]),
            "Cancel",
        )
    } else if proposal.kind == Some(ActionKind::Pay) {
        (tr.translate("Pay for this?", &[]), effect(), "Don’t pay")
    } else if proposal.kind == Some(ActionKind::Delete) {
        (tr.translate("Delete this?", &[]), effect(), "Keep it")
    } else if proposal.kind == Some(ActionKind::Send) {
        let d = if !proposal.words.is_empty() && *action != StepAction::Type {
            format!("“{}”\n{}", visible(&proposal.words), effect())
        } else {
            effect()
        };
        (tr.translate("Send this?", &[]), d, "Don’t send")
    } else if proposal.kind == Some(ActionKind::Run) {
        let d = if *action == StepAction::Type {
            effect()
        } else if !proposal.words.is_empty() {
            visible(&proposal.words)
        } else {
            effect()
        };
        (tr.translate("Run this command?", &[]), d, "Don’t run")
    } else if proposal.kind == Some(ActionKind::Move) {
        (
            tr.translate("Move or rename this?", &[]),
            effect(),
            "Cancel",
        )
    } else if *action == StepAction::Record {
        let seconds_str = proposal
            .step
            .seconds
            .map(|s| s.to_string())
            .unwrap_or_default();
        let t = tr.translate(
            "Record your screen for {seconds} seconds?",
            &[("seconds", &seconds_str)],
        );
        let d = tr.translate(
            if options.platform == Platform::MacOs {
                "Video only, no sound. It saves to your Movies folder."
            } else {
                "Video only, no sound. It saves to your Videos folder."
            },
            &[],
        );
        (t, d, "Cancel")
    } else if *action == StepAction::CopyRegion {
        (
            tr.translate("Copy a picture of your screen?", &[]),
            tr.translate("It replaces what’s on your clipboard.", &[]),
            "Cancel",
        )
    } else if *action == StepAction::Type {
        (tr.translate("Type this?", &[]), effect(), "Cancel")
    } else if *action == StepAction::Press {
        let formatted_keys = key_names(&proposal.step.text, options.platform);
        let t = tr.translate("Press {keys}?", &[("keys", &formatted_keys)]);
        let d = if has_where {
            tr.translate("In {app}.", &[("app", where_app)])
        } else {
            String::new()
        };
        (t, d, "Cancel")
    } else if has_name {
        let t = match verb_template(action) {
            Some(verb) => tr.translate(verb, &[("name", &name)]),
            None => String::new(),
        };
        let d = if proposal.kind == Some(ActionKind::Agree) {
            tr.translate("This can give access or accept terms.", &[])
        } else if has_where {
            tr.translate("In {app}.", &[("app", where_app)])
        } else {
            String::new()
        };
        (t, d, "Cancel")
    } else {
        (tr.translate("Click here?", &[]), effect(), "Cancel")
    };

    if proposal.browser && proposal.kind == Some(ActionKind::Agree) {
        details.push('\n');
        details.push_str(&tr.translate("In {app}.", &[("app", where_app)]));
    }
    if proposal.browser
        && let Some(scope) = proposal
            .item
            .as_ref()
            .and_then(|item| item.scope.as_deref())
            .filter(|s| !s.is_empty())
    {
        let visible_scope = visible(scope);
        details.push('\n');
        details.push_str(&tr.translate("Inside “{scope}”.", &[("scope", &visible_scope)]));
    }
    if is_browser_type_or_select {
        let _ = write!(details, "\n“{}”", visible(&proposal.step.text));
    }

    let no = tr.translate(no_key, &[]);
    let spoken = options.voice && !proposal.hand;
    let how = if proposal.hand {
        if !options.keys.is_empty() {
            tr.translate(
                "Click Allow or press {keys}. Voice can’t approve this.",
                &[("keys", &options.keys)],
            )
        } else {
            tr.translate("Click Allow to continue. Voice can’t approve this.", &[])
        }
    } else if spoken {
        tr.translate("Say “Allow” or “{no}”", &[("no", &no)])
    } else if !options.keys.is_empty() {
        tr.translate("{keys} allows. Esc cancels.", &[("keys", &options.keys)])
    } else {
        String::new()
    };

    ApprovalQuestion {
        title,
        details,
        no,
        yes: tr.translate("Allow", &[]),
        how,
        spoken,
        click,
    }
}

/// Convenience wrapper around [`question`] using [`EnglishTranslator`].
#[must_use]
pub fn question_en(proposal: &QuestionProposal, options: &QuestionOptions) -> ApprovalQuestion {
    question(proposal, &EnglishTranslator, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts_win() -> QuestionOptions {
        QuestionOptions {
            voice: false,
            keys: String::new(),
            platform: Platform::Windows,
        }
    }

    fn opts_mac() -> QuestionOptions {
        QuestionOptions {
            voice: false,
            keys: String::new(),
            platform: Platform::MacOs,
        }
    }

    fn base_proposal(step: QuestionStep) -> QuestionProposal {
        QuestionProposal {
            step,
            item: None,
            kind: None,
            app: None,
            words: String::new(),
            hand: false,
            browser: false,
        }
    }

    #[test]
    fn visible_reveals_line_breaks_tabs_and_hidden_chars() {
        assert_eq!(visible("a\nb"), "a↵\nb");
        assert_eq!(visible("a\r\nb"), "a↵\nb");
        assert_eq!(visible("a\rb"), "a↵\nb");
        assert_eq!(visible("a\tb"), "a⇥b");
        assert_eq!(visible("hi\u{0000}there"), "hi[U+0000]there");
        assert_eq!(visible("hi\u{200B}there"), "hi[U+200B]there");
        assert_eq!(visible("rtl\u{202E}txt"), "rtl[U+202E]txt");
        assert_eq!(visible("sep\u{2028}\u{2029}end"), "sep[U+2028][U+2029]end");
        assert_eq!(
            visible("\u{115F}\u{1160}\u{3164}\u{FFA0}"),
            "[U+115F][U+1160][U+3164][U+FFA0]"
        );
    }

    #[test]
    fn visible_preserves_emoji_zwj_but_escapes_non_emoji_zwj() {
        // Woman technologist: U+1F469 + U+200D + U+1F4BB
        let technologist = "\u{1F469}\u{200D}\u{1F4BB}";
        assert_eq!(visible(technologist), technologist);

        // Heart on fire: U+2764 + U+FE0F + U+200D + U+1F525
        let heart_on_fire = "\u{2764}\u{FE0F}\u{200D}\u{1F525}";
        assert_eq!(visible(heart_on_fire), heart_on_fire);

        // ZWJ after ASCII letter must be revealed.
        assert_eq!(visible("a\u{200D}b"), "a[U+200D]b");
        // Leading ZWJ must be revealed.
        assert_eq!(visible("\u{200D}a"), "[U+200D]a");
    }

    #[test]
    fn key_names_formats_per_platform() {
        assert_eq!(
            key_names("primary+shift+enter", Platform::MacOs),
            "⌘ ⇧ Return"
        );
        assert_eq!(
            key_names("primary+shift+enter", Platform::Windows),
            "Ctrl + Shift + Enter"
        );
        assert_eq!(key_names("meta+l", Platform::Windows), "Win + L");
        assert_eq!(key_names("meta+l", Platform::Linux), "Super + L");
        assert_eq!(key_names("meta+l", Platform::MacOs), "⌘ L");
        assert_eq!(
            key_names("ctrl+alt+backspace+delete+pageup+pagedown", Platform::MacOs),
            "⌃ ⌥ Delete Forward Delete Page Up Page Down"
        );
        assert_eq!(
            key_names("backspace+delete+pageup+pagedown", Platform::Windows),
            "Backspace + Delete + Page Up + Page Down"
        );
    }

    #[test]
    fn interpolate_single_pass_prevents_double_expansion() {
        let out = interpolate(
            "In {app} for {name}.",
            &[("app", "{name}"), ("name", "Pay")],
        );
        assert_eq!(out, "In {name} for Pay.");
        assert_eq!(
            interpolate("Keep {unknown} intact.", &[("app", "X")]),
            "Keep {unknown} intact."
        );
    }

    #[test]
    fn question_click_variants_and_numbered_item() {
        let mut p = base_proposal(QuestionStep::click());
        p.item = Some(QuestionItem {
            name: "Save".into(),
            number: Some(3),
            scope: None,
        });
        p.app = Some(QuestionApp {
            name: "Notepad".into(),
        });

        let q = question_en(&p, &opts_win());
        assert_eq!(q.title, "Click “3 · Save”?");
        assert_eq!(q.details, "In Notepad.");
        assert_eq!(q.no, "Cancel");
        assert_eq!(q.yes, "Allow");
        assert_eq!(q.how, "");
        assert!(!q.spoken);
        assert!(q.click);

        p.step = QuestionStep::double_click();
        assert_eq!(
            question_en(&p, &opts_win()).title,
            "Double-click “3 · Save”?"
        );

        p.step = QuestionStep::right_click();
        assert_eq!(
            question_en(&p, &opts_win()).title,
            "Right-click “3 · Save”?"
        );
    }

    #[test]
    fn question_unnamed_click_falls_back_to_picture_warning() {
        let p = base_proposal(QuestionStep::click());
        let q = question_en(&p, &opts_win());
        assert_eq!(q.title, "Click here?");
        assert_eq!(
            q.details,
            "Opensky can’t read what this button does. Check the picture first."
        );
        assert!(q.click);
    }

    #[test]
    fn question_pay_delete_send_run_move_and_agree() {
        let mut pay = base_proposal(QuestionStep::click());
        pay.kind = Some(ActionKind::Pay);
        pay.item = Some(QuestionItem {
            name: "Place order".into(),
            ..Default::default()
        });
        pay.app = Some(QuestionApp {
            name: "Shop".into(),
        });
        let q = question_en(&pay, &opts_win());
        assert_eq!(q.title, "Pay for this?");
        assert_eq!(q.details, "Opensky will click “Place order” in Shop.");
        assert_eq!(q.no, "Don’t pay");

        let mut del = base_proposal(QuestionStep::press("backspace"));
        del.kind = Some(ActionKind::Delete);
        let q = question_en(&del, &opts_mac());
        assert_eq!(q.title, "Delete this?");
        assert_eq!(q.details, "Opensky will press Delete.");
        assert_eq!(q.no, "Keep it");

        let mut send = base_proposal(QuestionStep::click());
        send.kind = Some(ActionKind::Send);
        send.words = "Hello\nworld".into();
        send.item = Some(QuestionItem {
            name: "Send".into(),
            ..Default::default()
        });
        let q = question_en(&send, &opts_win());
        assert_eq!(q.title, "Send this?");
        assert_eq!(q.details, "“Hello↵\nworld”\nOpensky will click “Send”.");
        assert_eq!(q.no, "Don’t send");

        let mut run = base_proposal(QuestionStep::press("enter"));
        run.kind = Some(ActionKind::Run);
        run.words = "rm -rf /tmp/test".into();
        let q = question_en(&run, &opts_win());
        assert_eq!(q.title, "Run this command?");
        assert_eq!(q.details, "rm -rf /tmp/test");
        assert_eq!(q.no, "Don’t run");

        let mut mv = base_proposal(QuestionStep::type_text("new.txt"));
        mv.kind = Some(ActionKind::Move);
        let q = question_en(&mv, &opts_win());
        assert_eq!(q.title, "Move or rename this?");
        assert_eq!(q.details, "“new.txt”");
        assert_eq!(q.no, "Cancel");

        let mut agree = base_proposal(QuestionStep::click());
        agree.kind = Some(ActionKind::Agree);
        agree.item = Some(QuestionItem {
            name: "Accept".into(),
            ..Default::default()
        });
        let q = question_en(&agree, &opts_win());
        assert_eq!(q.title, "Click “Accept”?");
        assert_eq!(q.details, "This can give access or accept terms.");
    }

    #[test]
    fn question_record_copy_type_and_press() {
        let rec = base_proposal(QuestionStep::record(15));
        let q_mac = question_en(&rec, &opts_mac());
        assert_eq!(q_mac.title, "Record your screen for 15 seconds?");
        assert_eq!(
            q_mac.details,
            "Video only, no sound. It saves to your Movies folder."
        );
        let q_win = question_en(&rec, &opts_win());
        assert_eq!(
            q_win.details,
            "Video only, no sound. It saves to your Videos folder."
        );

        let copy = base_proposal(QuestionStep::copy_region());
        let q = question_en(&copy, &opts_win());
        assert_eq!(q.title, "Copy a picture of your screen?");
        assert_eq!(q.details, "It replaces what’s on your clipboard.");

        let typed = base_proposal(QuestionStep::type_text("hi\tthere"));
        let q = question_en(&typed, &opts_win());
        assert_eq!(q.title, "Type this?");
        assert_eq!(q.details, "“hi⇥there”");

        let mut press = base_proposal(QuestionStep::press("primary+c"));
        press.app = Some(QuestionApp {
            name: "Terminal".into(),
        });
        let q = question_en(&press, &opts_mac());
        assert_eq!(q.title, "Press ⌘ C?");
        assert_eq!(q.details, "In Terminal.");
    }

    #[test]
    fn question_browser_type_select_agree_and_scope() {
        let mut p = base_proposal(QuestionStep::type_text("alice@example.com"));
        p.browser = true;
        p.item = Some(QuestionItem {
            name: "Email\u{200B}".into(),
            number: Some(2),
            scope: Some("Checkout\tForm".into()),
        });
        p.app = Some(QuestionApp {
            name: "example.com".into(),
        });

        let q = question_en(&p, &opts_win());
        assert_eq!(q.title, "Replace text in “2 · Email[U+200B]”?");
        assert_eq!(
            q.details,
            "In example.com.\nInside “Checkout⇥Form”.\n“alice@example.com”"
        );

        p.step = QuestionStep::select("Express");
        let q = question_en(&p, &opts_win());
        assert_eq!(q.title, "Choose an option for “2 · Email[U+200B]”?");
        assert_eq!(
            q.details,
            "In example.com.\nInside “Checkout⇥Form”.\n“Express”"
        );

        let mut agree = base_proposal(QuestionStep::click());
        agree.browser = true;
        agree.kind = Some(ActionKind::Agree);
        agree.item = Some(QuestionItem {
            name: "Allow".into(),
            number: None,
            scope: Some("OAuth".into()),
        });
        agree.app = Some(QuestionApp {
            name: "auth.example.com".into(),
        });
        let q = question_en(&agree, &opts_win());
        assert_eq!(
            q.details,
            "This can give access or accept terms.\nIn auth.example.com.\nInside “OAuth”."
        );
    }

    #[test]
    fn question_how_and_spoken_combinations() {
        let mut p = base_proposal(QuestionStep::click());
        p.kind = Some(ActionKind::Pay);
        p.hand = true;

        let q = question_en(
            &p,
            &QuestionOptions {
                voice: true,
                keys: "Ctrl + Shift + Enter".into(),
                platform: Platform::Windows,
            },
        );
        assert!(!q.spoken);
        assert_eq!(
            q.how,
            "Click Allow or press Ctrl + Shift + Enter. Voice can’t approve this."
        );

        let q_no_keys = question_en(
            &p,
            &QuestionOptions {
                voice: true,
                keys: String::new(),
                platform: Platform::Windows,
            },
        );
        assert_eq!(
            q_no_keys.how,
            "Click Allow to continue. Voice can’t approve this."
        );

        p.hand = false;
        let q_spoken = question_en(
            &p,
            &QuestionOptions {
                voice: true,
                keys: "Ctrl + Shift + Enter".into(),
                platform: Platform::Windows,
            },
        );
        assert!(q_spoken.spoken);
        assert_eq!(q_spoken.how, "Say “Allow” or “Don’t pay”");

        let q_keys = question_en(
            &p,
            &QuestionOptions {
                voice: false,
                keys: "⌘ ⇧ Return".into(),
                platform: Platform::MacOs,
            },
        );
        assert!(!q_keys.spoken);
        assert_eq!(q_keys.how, "⌘ ⇧ Return allows. Esc cancels.");
    }

    #[test]
    fn question_custom_translator_hook() {
        let tr = |template: &str, vars: &[(&str, &str)]| -> String {
            let localized = match template {
                "Allow" => "허용",
                "Cancel" => "취소",
                "Type this?" => "이 내용을 입력할까요?",
                _ => template,
            };
            interpolate(localized, vars)
        };
        let p = base_proposal(QuestionStep::type_text("hello"));
        let q = question(&p, &tr, &opts_win());
        assert_eq!(q.title, "이 내용을 입력할까요?");
        assert_eq!(q.yes, "허용");
        assert_eq!(q.no, "취소");
    }
}
