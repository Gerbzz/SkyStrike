//! Short-pause command-completion predicate for local voice commands.
//!
//! Pure-Rust port of OpenSky's `app/complete.js` (along with the supporting
//! helper semantics from `app/commands.js`, `app/languages.js`, and
//! `app/controls/numbers.js`).
//!
//! Decides whether a partial or final transcript already forms a complete
//! built-in command that cannot naturally continue with more words, allowing
//! voice dispatch after a shorter pause. This predicate only governs wait
//! timing and never executes actions or consumes matcher follow-up state.

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Default language selector matching OpenSky's `"auto"` behavior.
pub const DEFAULT_LANGUAGE: &str = "auto";

/// Minimal action step inspected by [`complete`] to decide whether a spoken or
/// typed command is already finished.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandStep {
    /// Action name (for example `"scroll"`, `"open"`, `"copy_region"`, or `"press"`).
    pub action: String,
    /// Optional action argument (for example the normalized key chord for `"press"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl CommandStep {
    /// Constructs a step with the given action name and no text argument.
    #[must_use]
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            text: None,
        }
    }

    /// Constructs a step with the given action name and text argument.
    #[must_use]
    pub fn with_text(action: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            text: Some(text.into()),
        }
    }

    /// Constructs a `"scroll"` step.
    #[must_use]
    pub fn scroll() -> Self {
        Self::new("scroll")
    }

    /// Constructs an `"open"` step targeting `name`.
    #[must_use]
    pub fn open(name: impl Into<String>) -> Self {
        Self::with_text("open", name)
    }

    /// Constructs a `"copy_region"` step.
    #[must_use]
    pub fn copy_region() -> Self {
        Self::new("copy_region")
    }

    /// Constructs a `"press"` step for the normalized key chord `chord`.
    #[must_use]
    pub fn press(chord: impl Into<String>) -> Self {
        Self::with_text("press", chord)
    }
}

/// Read-only command matcher used by [`complete`].
///
/// Mirrors OpenSky's `LocalCommands.peek(text, language)`: inspecting a
/// transcript must never consume follow-up state such as a recent scroll
/// direction.
pub trait ShortcutPeeker {
    /// Resolves `input` for `language` without mutating or consuming state.
    fn peek(&self, input: &str, language: &str) -> Option<CommandStep>;
}

impl<F> ShortcutPeeker for F
where
    F: Fn(&str, &str) -> Option<CommandStep>,
{
    fn peek(&self, input: &str, language: &str) -> Option<CommandStep> {
        self(input, language)
    }
}

struct PrefixPatterns {
    wake: Regex,
    polite_question: Regex,
    please: Regex,
}

fn prefix_patterns() -> &'static PrefixPatterns {
    static PATS: OnceLock<PrefixPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx =
            |pat: &str| Regex::new(pat).expect("valid static os_complete regex-automata pattern");
        PrefixPatterns {
            wake: rx(r"(?i)^(?:hey,?\s+)?open\s*sky[,.!]?\s+"),
            polite_question: rx(r"(?i)^(?:please,?\s+)?(?:can|could)\s+you\s+"),
            please: rx(r"(?i)^please,?\s+"),
        }
    })
}

/// Returns `true` when Chinese local command phrases are enabled for `language`.
///
/// Matches OpenSky's `chineseCommands(language)` in `app/commands.js`.
#[must_use]
pub fn chinese_commands(language: &str) -> bool {
    matches!(language, "auto" | "zh" | "zh-Hans" | "zh-Hant")
}

/// Trims trailing sentence-ending punctuation used across OpenSky's phrasebook.
///
/// Matches OpenSky's `withoutTrailingPunctuation(text)` in `app/languages.js`.
#[must_use]
pub fn without_trailing_punctuation(text: &str) -> &str {
    text.trim_end_matches(['。', '.', '!', '！', '?', '？', '؟', '۔', '।', '።'])
}

/// Strips wake-word and polite request prefixes from the start of `input`.
///
/// Matches OpenSky's `withoutCommandPrefix(input)` in `app/commands.js`.
#[must_use]
pub fn without_command_prefix(input: &str) -> &str {
    let pats = prefix_patterns();
    let mut rest = input;
    for pat in [&pats.wake, &pats.polite_question, &pats.please] {
        if let Some(matched) = pat.find(rest) {
            rest = &rest[matched.end()..];
        }
    }
    rest
}

/// Normalizes a spoken or typed utterance before local command matching.
///
/// Matches OpenSky's `spoken(input)` in `app/commands.js`:
/// trims outer whitespace, lowercases, strips trailing sentence punctuation,
/// collapses internal whitespace runs to single ASCII spaces, removes wake and
/// polite prefixes, and removes a single trailing `please` (optionally preceded
/// by a comma).
#[must_use]
pub fn spoken(input: &str) -> String {
    let lowered = input.trim().to_lowercase();
    let stripped_punct = without_trailing_punctuation(&lowered).trim();

    let mut collapsed = String::with_capacity(stripped_punct.len());
    let mut in_whitespace = false;
    for ch in stripped_punct.chars() {
        if ch.is_whitespace() {
            if !in_whitespace {
                collapsed.push(' ');
                in_whitespace = true;
            }
        } else {
            in_whitespace = false;
            collapsed.push(ch);
        }
    }

    let without_prefix = without_command_prefix(&collapsed);
    if let Some(base) = without_prefix.strip_suffix(", please") {
        base.to_owned()
    } else if let Some(base) = without_prefix.strip_suffix(" please") {
        base.to_owned()
    } else {
        without_prefix.to_owned()
    }
}

/// Returns `true` if `input` is a complete `"show numbers"` or `"hide numbers"`
/// command (including Simplified/Traditional Chinese forms when enabled).
///
/// Matches the `["show", "hide"].includes(numberCommand(input, false, language))`
/// check in `opensky/app/complete.js`.
#[must_use]
pub fn is_complete_number_command(input: &str, language: &str) -> bool {
    if chinese_commands(language) {
        let phrase = strip_one_cjk_terminal(input.trim());
        if matches!(phrase, "显示编号" | "顯示編號" | "隐藏编号" | "隱藏編號") {
            return true;
        }
    }
    let normalized = spoken(input);
    matches!(
        normalized.as_str(),
        "show numbers" | "show the numbers" | "hide numbers" | "hide the numbers"
    )
}

/// Returns `true` if `step` is an exact local navigation command.
///
/// Matches OpenSky's `navigation(step)` in `app/commands.js`:
/// `"scroll"`, `"open"`, or `"press"` with a navigation chord matching
/// `^(?:primary\+[0-9tfl=-]|ctrl\+(?:shift\+)?tab|pageup|pagedown|left|right|up|down)$`.
#[must_use]
pub fn is_navigation_step(step: &CommandStep) -> bool {
    match step.action.as_str() {
        "scroll" | "open" => true,
        "press" => step.text.as_deref().is_some_and(is_navigation_chord),
        _ => false,
    }
}

/// Returns `true` if `text` is already a complete built-in command that can
/// safely run after a short pause without waiting for more speech.
///
/// Mirrors OpenSky's `complete(text, shortcuts, language)` in `app/complete.js`:
/// - Returns `true` immediately for `"show numbers"` / `"hide numbers"` without
///   calling `shortcuts.peek`.
/// - Returns `true` for `"scroll"`, `"open"`, and `"copy_region"` steps.
/// - Returns `true` for `"press"` steps when the step is a navigation shortcut
///   or when the spoken text does not begin with the word `"press"`.
/// - Returns `false` for everything else (clicks, typed text, labels, explicit
///   non-navigation `"press …"` commands, recordings, and unrecognized input).
#[must_use]
pub fn complete<P: ShortcutPeeker + ?Sized>(text: &str, shortcuts: &P, language: &str) -> bool {
    if is_complete_number_command(text, language) {
        return true;
    }
    let Some(step) = shortcuts.peek(text, language) else {
        return false;
    };
    if matches!(step.action.as_str(), "scroll" | "open" | "copy_region") {
        return true;
    }
    step.action == "press" && (is_navigation_step(&step) || !starts_with_press_word(&spoken(text)))
}

fn strip_one_cjk_terminal(text: &str) -> &str {
    match text.chars().next_back() {
        Some(ch @ ('。' | '！' | '.' | '!')) => &text[..text.len() - ch.len_utf8()],
        _ => text,
    }
}

fn is_navigation_chord(chord: &str) -> bool {
    if let Some(rest) = chord.strip_prefix("primary+") {
        return matches!(
            rest.as_bytes(),
            [b'0'..=b'9' | b't' | b'f' | b'l' | b'=' | b'-']
        );
    }
    matches!(
        chord,
        "ctrl+tab" | "ctrl+shift+tab" | "pageup" | "pagedown" | "left" | "right" | "up" | "down"
    )
}

fn starts_with_press_word(spoken_text: &str) -> bool {
    match spoken_text.strip_prefix("press") {
        None => false,
        Some(rest) => match rest.as_bytes().first() {
            None => true,
            Some(&b) => !(b.is_ascii_alphanumeric() || b == b'_'),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// Lightweight fixture mirroring the exact commands exercised by
    /// `opensky/test/early-transcription.test.js`.
    struct TestShortcuts {
        has_recent_scroll: bool,
        peeks: Cell<usize>,
    }

    impl TestShortcuts {
        fn new(has_recent_scroll: bool) -> Self {
            Self {
                has_recent_scroll,
                peeks: Cell::new(0),
            }
        }
    }

    impl ShortcutPeeker for TestShortcuts {
        fn peek(&self, input: &str, language: &str) -> Option<CommandStep> {
            self.peeks.set(self.peeks.get() + 1);
            let trimmed = input.trim();
            if chinese_commands(language) {
                let phrase = without_trailing_punctuation(trimmed);
                if phrase == "向下滚动" {
                    return Some(CommandStep::scroll());
                }
                if phrase == "打开 Chrome" {
                    return Some(CommandStep::open("chrome"));
                }
            }

            let text = spoken(input);
            if self.has_recent_scroll
                && matches!(
                    text.as_str(),
                    "a little more" | "a bit more" | "scroll a little more"
                )
            {
                return Some(CommandStep::scroll());
            }

            match text.as_str() {
                "scroll down" | "scroll up" => Some(CommandStep::scroll()),
                "open chrome" => Some(CommandStep::open("chrome")),
                "new tab" => Some(CommandStep::press("primary+t")),
                "go back" => Some(CommandStep::press("primary+[")),
                "select all" => Some(CommandStep::press("primary+a")),
                "take a screenshot" => Some(CommandStep::copy_region()),
                "press the left arrow key" => Some(CommandStep::press("left")),
                "press primary+l" => Some(CommandStep::press("primary+l")),
                "press ctrl+shift+tab" => Some(CommandStep::press("ctrl+shift+tab")),
                "press a" => Some(CommandStep::press("a")),
                "press enter" => Some(CommandStep::press("enter")),
                "press delete" => Some(CommandStep::press("delete")),
                "click" => Some(CommandStep::new("click")),
                "double click" => Some(CommandStep::new("double_click")),
                "type hello" => Some(CommandStep::with_text("type", "hello")),
                "label the" => Some(CommandStep::with_text("label", "the")),
                "record 10" => Some(CommandStep::new("record")),
                _ => None,
            }
        }
    }

    #[test]
    fn complete_commands_skip_the_longer_wait() {
        let shortcuts = TestShortcuts::new(true);
        for text in [
            "Scroll down",
            "a little more",
            "Open Chrome",
            "New tab",
            "go back",
            "Take a screenshot",
            "Press the left arrow key",
            "Press primary+l",
            "Press ctrl+shift+tab",
            "Select all",
            "Show numbers",
            "Hide the numbers.",
            "向下滚动",
            "打开 Chrome",
        ] {
            assert!(
                complete(text, &shortcuts, DEFAULT_LANGUAGE),
                "expected complete for {text:?}"
            );
        }
        // Inspecting commands does not clear follow-up state.
        assert_eq!(
            shortcuts.peek("a little more", DEFAULT_LANGUAGE),
            Some(CommandStep::scroll())
        );
    }

    #[test]
    fn incomplete_or_non_local_commands_keep_waiting() {
        let shortcuts = TestShortcuts::new(true);
        for text in [
            "Click",
            "Double click",
            "Click 3",
            "Type hello",
            "Label the",
            "Press a",
            "Press enter",
            "Press delete",
            "Record 10",
            "Open the sample document",
            "Scroll down to the map",
            "What does this",
            "",
        ] {
            assert!(
                !complete(text, &shortcuts, DEFAULT_LANGUAGE),
                "expected incomplete for {text:?}"
            );
        }
    }

    #[test]
    fn show_and_hide_numbers_short_circuit_before_peek() {
        let shortcuts = TestShortcuts::new(false);
        for (input, lang) in [
            ("Show numbers", "en"),
            ("Please, show the numbers, please!", "en"),
            ("Hey Opensky. Hide numbers.", "auto"),
            ("显示编号。", "zh-Hans"),
            ("顯示編號！", "zh-Hant"),
            ("隐藏编号.", "zh"),
            ("隱藏編號!", "auto"),
        ] {
            assert!(complete(input, &shortcuts, lang), "input={input:?}");
        }
        assert_eq!(shortcuts.peeks.get(), 0);
    }

    #[test]
    fn chinese_number_commands_respect_language_and_single_terminal() {
        assert!(is_complete_number_command("显示编号", "auto"));
        assert!(is_complete_number_command("显示编号。", "zh-Hans"));
        assert!(!is_complete_number_command("显示编号", "en"));
        assert!(!is_complete_number_command("显示编号", "fr"));
        // OpenSky's regex strips at most one trailing punctuation character.
        assert!(!is_complete_number_command("显示编号。。", "zh"));
        // English number commands still work when Chinese is selected.
        assert!(is_complete_number_command("show numbers", "zh-Hant"));
    }

    #[test]
    fn spoken_normalizes_prefixes_punctuation_whitespace_and_please() {
        assert_eq!(
            spoken("  Hey, Open Sky!  Could you   please  show the numbers, please?! "),
            "show the numbers"
        );
        assert_eq!(spoken("Hey Opensky. Scroll down."), "scroll down");
        assert_eq!(spoken("Can you go back please?"), "go back");
        assert_eq!(spoken("please"), "please");
        assert_eq!(spoken("Please, please"), "please");
        assert_eq!(
            spoken("Show numbers, please please"),
            "show numbers, please"
        );
        assert_eq!(spoken("Scroll down .。！"), "scroll down");
        assert_eq!(spoken("Scroll down . 。！"), "scroll down .");
        assert_eq!(spoken("scroll\t\ndown"), "scroll down");
    }

    #[test]
    fn navigation_step_matches_exact_chords_only() {
        assert!(is_navigation_step(&CommandStep::scroll()));
        assert!(is_navigation_step(&CommandStep::open("chrome")));
        assert!(!is_navigation_step(&CommandStep::copy_region()));
        assert!(!is_navigation_step(&CommandStep::new("click")));

        for chord in [
            "primary+0",
            "primary+9",
            "primary+t",
            "primary+f",
            "primary+l",
            "primary+=",
            "primary+-",
            "ctrl+tab",
            "ctrl+shift+tab",
            "pageup",
            "pagedown",
            "left",
            "right",
            "up",
            "down",
        ] {
            assert!(
                is_navigation_step(&CommandStep::press(chord)),
                "expected navigation chord {chord:?}"
            );
        }

        for chord in [
            "primary+a",
            "primary+c",
            "primary+[",
            "primary+10",
            "primary+T",
            "alt+left",
            "ctrl+home",
            "enter",
            "delete",
            "a",
            "",
        ] {
            assert!(
                !is_navigation_step(&CommandStep::press(chord)),
                "expected non-navigation chord {chord:?}"
            );
        }
    }

    #[test]
    fn press_word_boundary_matches_js_semantics() {
        // Explicit "press ..." non-navigation chords wait for more speech.
        let matcher = |_: &str, _: &str| Some(CommandStep::press("primary+a"));
        assert!(!complete("press select all", &matcher, "en"));
        assert!(!complete("press, select all", &matcher, "en"));
        assert!(!complete("Hey Opensky, press enter", &matcher, "en"));
        // Non-press phrasing and words starting with "press" (like "pressing") pass.
        assert!(complete("select all", &matcher, "en"));
        assert!(complete("pressing select all", &matcher, "en"));
        assert!(complete("press_all", &matcher, "en"));
    }
}
