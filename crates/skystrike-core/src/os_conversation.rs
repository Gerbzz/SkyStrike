//! OpenSky bounded turn history, explicit text-only follow-up routing,
//! and screen-context eviction policy.
//!
//! Ported from `opensky/app/conversation.js` along with the bounded history
//! and screen-context eviction rules in `opensky/app/chat-completions.js`
//! and `opensky/app/local-vision.js`.
//!
//! A new desktop frame can drown out a correction to the previous answer.
//! Only explicit conversation cues without visual or action intent take the
//! text-only conversation path; ambiguous follow-ups, visual questions, and
//! action requests stay on the normal desktop/screen path.

use std::sync::OnceLock;

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};

/// Default maximum number of messages retained in bounded turn history
/// (`8` messages = `4` user/assistant turn pairs, matching OpenSky's `.slice(-8)`).
pub const DEFAULT_MAX_HISTORY_MESSAGES: usize = 8;

/// System prompt injected when routing an explicit follow-up through the
/// text-only conversation path (no screen image or desktop tools attached).
pub const CONVERSATION_SYSTEM_PROMPT: &str = "Answer briefly from the conversation. Use the user's latest correction to resolve references, even if it contradicts an earlier answer. If the conversation does not say, ask for clarification. No current screen or desktop actions are available for this reply.";

/// Fallback user text recorded in history when an audio-only spoken turn had
/// no transcript text (matching OpenSky's `"Previous spoken request"`).
pub const PREVIOUS_SPOKEN_REQUEST: &str = "Previous spoken request";

/// Assistant placeholder recorded when the user interrupts an unfinished turn.
///
/// While this message is the latest entry in history, subsequent turns stay on
/// the desktop/vision path so a correction like `"No, make it green"` continues
/// the interrupted work instead of being answered as text-only dialogue.
pub const INTERRUPTED_ASSISTANT_NOTE: &str = "The user interrupted this before it was finished. Some of it may be done. Continue it only if the next request is about it.";

/// Role of a message in bounded conversation history or an outbound prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConversationRole {
    System,
    User,
    Assistant,
}

/// A single text-only conversation message (never carries screenshots or audio).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationMessage {
    pub role: ConversationRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ConversationMessage {
    /// Creates a `system` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ConversationRole::System,
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// Creates a `user` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ConversationRole::User,
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// Creates an `assistant` message without reasoning metadata.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ConversationRole::Assistant,
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// Creates an `assistant` message with explicit `reasoning_content`
    /// (required by thinking models such as DeepSeek when tools are enabled).
    #[must_use]
    pub fn assistant_with_reasoning(
        content: impl Into<String>,
        reasoning_content: impl Into<String>,
    ) -> Self {
        Self {
            role: ConversationRole::Assistant,
            content: content.into(),
            reasoning_content: Some(reasoning_content.into()),
        }
    }
}

/// Routing decision for a user utterance given the current turn history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TurnRoute {
    /// Route as text-only conversation (no screenshot capture, no desktop tools).
    TextOnlyConversation,
    /// Route through the normal desktop/vision path with a fresh screen capture.
    DesktopWithScreen,
}

/// Multimodal content part of an in-flight desktop turn before screen-context eviction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ScreenContextPart {
    /// Primary user prompt or follow-up text.
    Text { text: String },
    /// UIA / accessibility hint text attached alongside a frame.
    Hint { text: String },
    /// Captured desktop screenshot (e.g. `data:image/jpeg;base64,...`).
    ImageUrl { url: String },
    /// Raw spoken audio payload attached to the initial turn.
    InputAudio { format: String, data: String },
}

impl ScreenContextPart {
    /// Returns `true` if this part carries ephemeral screen/observation/audio context
    /// that must be evicted once an action round completes.
    #[must_use]
    pub fn is_ephemeral_screen_context(&self) -> bool {
        !matches!(self, Self::Text { .. })
    }
}

struct ConversationPatterns {
    follow_ups: [Regex; 6],
    visual: Regex,
    action: Regex,
}

fn patterns() -> &'static ConversationPatterns {
    static PATS: OnceLock<ConversationPatterns> = OnceLock::new();
    PATS.get_or_init(|| {
        let rx = |pat: &str| {
            Regex::new(pat).expect("valid static os_conversation regex-automata pattern")
        };
        ConversationPatterns {
            follow_ups: [
                rx(
                    r"^(?:what|which (?:one|option|name)) did (?:i|you|we) (?:just |originally )?(?:say|ask|mean|mention|choose|pick|recommend|call|decide|discuss)\b",
                ),
                rx(
                    r"^what (?:was|were) (?:my|your|our) (?:last|previous|original|first) (?:answer|question|message|choice)\b",
                ),
                rx(
                    r"^(?:what were we (?:talking about|discussing)|do you remember what (?:i|we) (?:said|asked|discussed))\b",
                ),
                rx(
                    r"^(?:can you )?(?:repeat|rephrase|explain|summarize) (?:that answer|your (?:last |previous )?(?:answer|reply)|our conversation)\b",
                ),
                rx(
                    r"^(?:(?:no|actually|sorry)[, ]+)?(?:i (?:meant|was (?:asking|talking) about|had that backwards)|that(?:'s| is) not what i (?:meant|asked)|you misunderstood (?:me|my question))\b",
                ),
                rx(
                    r"^why (?:did you |do you (?:keep )?)(?:misunderstand|misread) (?:me|my question)\b",
                ),
            ],
            visual: rx(
                r"\b(?:screen|screenshot|display|visible|selected|highlighted|window|tab|page|link|button|dialog|menu|field|panel|cursor|icon|sidebar|error|heading|document|image|on the (?:left|right))\b",
            ),
            action: rx(
                r"\b(?:click|press|select|open|close|launch|switch|scroll|type|copy|paste|move|drag|search|show|point|read|send|save|delete|run|play|do it|do that|try again|go to|bring up|navigate|take me|fill in)\b",
            ),
        }
    })
}

/// Normalizes a user question identically to `opensky/app/conversation.js`:
/// trims outer whitespace, lowercases, replaces right single quote (`’`) with `'`,
/// and collapses consecutive whitespace into a single ASCII space.
#[must_use]
pub fn normalize_question(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_whitespace = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !in_whitespace {
                out.push(' ');
                in_whitespace = true;
            }
        } else {
            in_whitespace = false;
            if ch == '\u{2019}' {
                out.push('\'');
            } else {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Returns `true` if `text` mentions a visual / on-screen element cue.
#[must_use]
pub fn has_visual_cue(text: &str) -> bool {
    let normalized = normalize_question(text);
    patterns().visual.is_match(&normalized)
}

/// Returns `true` if `text` contains a desktop action verb/phrase cue.
#[must_use]
pub fn has_action_cue(text: &str) -> bool {
    let normalized = normalize_question(text);
    patterns().action.is_match(&normalized)
}

/// Returns `true` if `text` matches one of the explicit conversation follow-up
/// patterns (ignoring visual/action exclusions).
#[must_use]
pub fn is_explicit_follow_up(text: &str) -> bool {
    let normalized = normalize_question(text);
    patterns()
        .follow_ups
        .iter()
        .any(|pat| pat.is_match(&normalized))
}

/// Returns `true` if `text` qualifies for the text-only conversation path:
/// matches an explicit follow-up cue and contains neither visual nor action cues.
#[must_use]
pub fn is_conversation_follow_up(text: &str) -> bool {
    let normalized = normalize_question(text);
    let pats = patterns();
    !pats.visual.is_match(&normalized)
        && !pats.action.is_match(&normalized)
        && pats.follow_ups.iter().any(|pat| pat.is_match(&normalized))
}

/// Classifies whether `text` should take the text-only conversation path or
/// the normal desktop/vision path given `history`.
#[must_use]
pub fn classify_turn(text: &str, history: &[ConversationMessage]) -> TurnRoute {
    if history.is_empty() || !is_conversation_follow_up(text) {
        TurnRoute::DesktopWithScreen
    } else {
        TurnRoute::TextOnlyConversation
    }
}

/// Builds the text-only conversation prompt `[system, ...history, user(text)]`
/// when `history` is non-empty and `text` is an explicit non-visual, non-action
/// follow-up. Returns `None` when the request must use the normal desktop path.
///
/// Direct Rust equivalent of `conversation(text, history, preferences)` in
/// `opensky/app/conversation.js`.
#[must_use]
pub fn build_conversation_messages(
    text: &str,
    history: &[ConversationMessage],
    preferences: &str,
) -> Option<Vec<ConversationMessage>> {
    if history.is_empty() || !is_conversation_follow_up(text) {
        return None;
    }

    let system_content = if preferences.is_empty() {
        CONVERSATION_SYSTEM_PROMPT.to_owned()
    } else {
        format!("{CONVERSATION_SYSTEM_PROMPT}\n{preferences}")
    };

    let mut messages = Vec::with_capacity(history.len() + 2);
    messages.push(ConversationMessage::system(system_content));
    messages.extend(history.iter().cloned());
    messages.push(ConversationMessage::user(text));
    Some(messages)
}

/// Evicts screen-context attachments from an in-flight user message after an
/// action round executes, keeping only the leading element (index `0`).
///
/// Mirrors `messages.at(-1).content.splice(1)` in `opensky/app/chat-completions.js`
/// so stale screenshots and UI hints are not resent on subsequent tool rounds.
/// Returns the number of evicted parts.
pub fn evict_screen_context(parts: &mut Vec<ScreenContextPart>) -> usize {
    if parts.len() <= 1 {
        return 0;
    }
    let evicted = parts.len() - 1;
    parts.truncate(1);
    evicted
}

/// Removes all ephemeral screen/audio parts (`Hint`, `ImageUrl`, `InputAudio`)
/// from `parts`, retaining only `ScreenContextPart::Text` entries.
/// Returns the number of evicted parts.
pub fn strip_all_screen_parts(parts: &mut Vec<ScreenContextPart>) -> usize {
    let before = parts.len();
    parts.retain(|part| !part.is_ephemeral_screen_context());
    before - parts.len()
}

/// Bounded text-only turn history with interruption tracking and thinking-model
/// reasoning preservation.
///
/// Mirrors the `history`, `thinks`, `unfinished`, `remember()`, `interrupt()`,
/// and `close()` lifecycle in `opensky/app/chat-completions.js` and
/// `opensky/app/local-vision.js`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationHistory {
    messages: Vec<ConversationMessage>,
    max_messages: usize,
    tracks_reasoning: bool,
    unfinished: Option<String>,
}

impl Default for ConversationHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl ConversationHistory {
    /// Creates an empty bounded history retaining at most
    /// [`DEFAULT_MAX_HISTORY_MESSAGES`] (`8`) messages.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_messages(DEFAULT_MAX_HISTORY_MESSAGES)
    }

    /// Creates an empty bounded history retaining at most `max_messages` messages.
    #[must_use]
    pub fn with_max_messages(max_messages: usize) -> Self {
        Self {
            messages: Vec::with_capacity(max_messages.min(16)),
            max_messages,
            tracks_reasoning: false,
            unfinished: None,
        }
    }

    /// Returns the number of messages currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Returns `true` if no messages are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// Returns the configured maximum number of messages.
    #[must_use]
    pub fn max_messages(&self) -> usize {
        self.max_messages
    }

    /// Returns the retained history messages in chronological order.
    #[must_use]
    pub fn messages(&self) -> &[ConversationMessage] {
        &self.messages
    }

    /// Consumes the history and returns the underlying message vector.
    #[must_use]
    pub fn into_messages(self) -> Vec<ConversationMessage> {
        self.messages
    }

    /// Returns whether assistant messages carry `reasoning_content`
    /// (enabled automatically once a thinking model produces reasoning).
    #[must_use]
    pub fn tracks_reasoning(&self) -> bool {
        self.tracks_reasoning
    }

    /// Explicitly enables or disables `reasoning_content` tracking.
    pub fn set_tracks_reasoning(&mut self, enabled: bool) {
        self.tracks_reasoning = enabled;
    }

    /// Marks a request as in-flight so [`Self::record_interruption`] can
    /// preserve it in history if the user interrupts before completion.
    pub fn begin_turn(&mut self, text: Option<&str>) {
        self.unfinished = Some(
            text.filter(|t| !t.is_empty())
                .unwrap_or(PREVIOUS_SPOKEN_REQUEST)
                .to_owned(),
        );
    }

    /// Returns the currently unfinished request text, if any.
    #[must_use]
    pub fn unfinished_text(&self) -> Option<&str> {
        self.unfinished.as_deref()
    }

    /// Clears the unfinished marker without recording an interruption.
    pub fn clear_unfinished(&mut self) {
        self.unfinished = None;
    }

    /// Appends a completed `(user, assistant)` exchange to bounded history,
    /// evicting the oldest messages whenever `len() > max_messages`.
    ///
    /// - Empty or `None` `user_text` falls back to [`PREVIOUS_SPOKEN_REQUEST`].
    /// - Non-empty `reasoning` enables `tracks_reasoning` for this and future turns.
    /// - Clears any pending `unfinished` marker.
    /// - Returns the number of oldest messages evicted.
    pub fn remember(
        &mut self,
        user_text: Option<&str>,
        assistant_answer: impl Into<String>,
        reasoning: Option<&str>,
    ) -> usize {
        self.unfinished = None;

        if reasoning.is_some_and(|r| !r.is_empty()) {
            self.tracks_reasoning = true;
        }

        let user_content = user_text
            .filter(|t| !t.is_empty())
            .unwrap_or(PREVIOUS_SPOKEN_REQUEST);

        let assistant_msg = if self.tracks_reasoning {
            ConversationMessage::assistant_with_reasoning(
                assistant_answer,
                reasoning.unwrap_or_default(),
            )
        } else {
            ConversationMessage::assistant(assistant_answer)
        };

        self.messages.push(ConversationMessage::user(user_content));
        self.messages.push(assistant_msg);
        self.enforce_bound()
    }

    /// Records an interruption for the current unfinished turn, if one exists.
    ///
    /// Returns `true` if an unfinished turn was recorded in history.
    pub fn record_interruption(&mut self) -> bool {
        let Some(pending) = self.unfinished.take() else {
            return false;
        };
        self.remember(Some(&pending), INTERRUPTED_ASSISTANT_NOTE, None);
        true
    }

    /// Returns `true` if the most recent history entry is an interruption note.
    #[must_use]
    pub fn last_was_interrupted(&self) -> bool {
        self.messages.last().is_some_and(|msg| {
            msg.role == ConversationRole::Assistant && msg.content == INTERRUPTED_ASSISTANT_NOTE
        })
    }

    /// Attempts to build a text-only conversation message list for `text`.
    ///
    /// Returns `None` if:
    /// - `has_audio` is `true` (untranscribed audio must go through the normal path),
    /// - the last turn was interrupted (a correction applies to the unfinished work),
    /// - history is empty, or
    /// - `text` is not an explicit non-visual, non-action follow-up.
    #[must_use]
    pub fn try_conversation_messages(
        &self,
        text: &str,
        has_audio: bool,
        preferences: &str,
    ) -> Option<Vec<ConversationMessage>> {
        if has_audio || self.last_was_interrupted() {
            return None;
        }
        build_conversation_messages(text, &self.messages, preferences)
    }

    /// Clears all stored history messages and any pending unfinished turn
    /// (matching `close()` in OpenSky).
    pub fn clear(&mut self) {
        self.messages.clear();
        self.unfinished = None;
    }

    fn enforce_bound(&mut self) -> usize {
        if self.messages.len() <= self.max_messages {
            return 0;
        }
        let excess = self.messages.len() - self.max_messages;
        self.messages.drain(..excess);
        excess
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prior() -> Vec<ConversationMessage> {
        vec![
            ConversationMessage::user("Compare a ferry and a train."),
            ConversationMessage::assistant("The train is faster."),
        ]
    }

    #[test]
    fn normalize_question_trims_lowercases_apostrophes_and_collapses_whitespace() {
        assert_eq!(
            normalize_question("  That\u{2019}s\t\n  NOT   what I meant.  "),
            "that's not what i meant."
        );
        assert_eq!(normalize_question("   \t\r\n "), "");
    }

    #[test]
    fn explicit_follow_ups_with_history_take_conversation_path() {
        let prior = sample_prior();
        let positive_cases = [
            "What did I just ask?",
            "Which one did you recommend?",
            "Do you remember what we discussed?",
            "Why did you misunderstand me?",
            "That\u{2019}s not what I meant.",
            "No, I meant the ferry. Why is it slower?",
            "What was your last answer?",
            "What was our original choice?",
            "What were we talking about?",
            "Can you repeat your previous reply?",
            "Summarize our conversation.",
            "Actually, I had that backwards.",
            "Sorry, you misunderstood my question.",
            "Why did you misread my question?",
            "Why do you misunderstand me?",
        ];

        for text in positive_cases {
            assert!(
                build_conversation_messages(text, &[], "").is_none(),
                "empty history must not route `{text}`"
            );
            let msgs = build_conversation_messages(text, &prior, "")
                .unwrap_or_else(|| panic!("expected conversation route for `{text}`"));
            assert_eq!(msgs[0].role, ConversationRole::System);
            assert_eq!(msgs[0].content, CONVERSATION_SYSTEM_PROMPT);
            assert_eq!(
                msgs[1..],
                [
                    prior[0].clone(),
                    prior[1].clone(),
                    ConversationMessage::user(text)
                ]
            );
            assert_eq!(classify_turn(text, &prior), TurnRoute::TextOnlyConversation);
        }
    }

    #[test]
    fn ambiguous_visual_and_action_follow_ups_stay_on_desktop_path() {
        let prior = sample_prior();
        let negative_cases = [
            "Which one?",
            "Where is the ferry?",
            "What did I say about this screen?",
            "No, I meant the second button.",
            "No, I meant the ferry. Click it.",
            "What did I ask? Open the calendar.",
            "Explain this diagram.",
            "No, I meant the error on the left.",
            "Repeat your answer and scroll down.",
            "Actually, I meant the highlighted tab.",
            "Sorry, I meant the panel on the right.",
            "What did I say? Try again.",
        ];

        for text in negative_cases {
            assert!(
                build_conversation_messages(text, &prior, "").is_none(),
                "expected desktop route for `{text}`"
            );
            assert_eq!(classify_turn(text, &prior), TurnRoute::DesktopWithScreen);
        }
    }

    #[test]
    fn preferences_appended_to_system_prompt_only_when_non_empty() {
        let prior = sample_prior();
        let with_prefs = build_conversation_messages(
            "No, I meant the ferry. Why is it slower?",
            &prior,
            "Answer in French.",
        )
        .expect("should match conversation route");

        assert_eq!(
            with_prefs[0].content,
            format!("{CONVERSATION_SYSTEM_PROMPT}\nAnswer in French.")
        );

        let without_prefs =
            build_conversation_messages("No, I meant the ferry. Why is it slower?", &prior, "")
                .expect("should match conversation route");
        assert_eq!(without_prefs[0].content, CONVERSATION_SYSTEM_PROMPT);
    }

    #[test]
    fn visual_and_action_cue_helpers_match_expected_tokens() {
        assert!(has_visual_cue("Look at the sidebar on the left."));
        assert!(!has_visual_cue("Compare a ferry and a train."));
        assert!(has_action_cue("Please fill in the form."));
        assert!(has_action_cue("Can you go to settings?"));
        assert!(!has_action_cue("What did I just ask?"));
        assert!(is_explicit_follow_up("What did I say about this screen?"));
        assert!(!is_conversation_follow_up(
            "What did I say about this screen?"
        ));
    }

    #[test]
    fn bounded_history_evicts_oldest_turns_past_default_limit() {
        let mut history = ConversationHistory::new();
        assert_eq!(history.max_messages(), DEFAULT_MAX_HISTORY_MESSAGES);
        assert!(history.is_empty());

        for i in 1..=6 {
            let evicted = history.remember(Some(&format!("Q{i}")), format!("A{i}"), None);
            if i <= 4 {
                assert_eq!(evicted, 0);
            } else {
                assert_eq!(evicted, 2);
            }
        }

        assert_eq!(history.len(), 8);
        let contents: Vec<&str> = history
            .messages()
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["Q3", "A3", "Q4", "A4", "Q5", "A5", "Q6", "A6"]
        );
    }

    #[test]
    fn history_falls_back_to_previous_spoken_request_when_text_missing() {
        let mut history = ConversationHistory::new();
        history.remember(None, "Done.", None);
        history.remember(Some(""), "Done again.", None);

        assert_eq!(history.messages()[0].content, PREVIOUS_SPOKEN_REQUEST);
        assert_eq!(history.messages()[2].content, PREVIOUS_SPOKEN_REQUEST);
    }

    #[test]
    fn interrupted_turn_blocks_conversation_route_until_next_completed_turn() {
        let mut history = ConversationHistory::new();
        history.begin_turn(Some("Make the box blue."));
        assert_eq!(history.unfinished_text(), Some("Make the box blue."));
        assert!(history.record_interruption());
        assert!(!history.record_interruption());
        assert!(history.last_was_interrupted());

        // Correction to unfinished work must NOT take the text-only conversation path.
        assert!(
            history
                .try_conversation_messages("No, I meant green.", false, "")
                .is_none()
        );

        // Once the next turn finishes normally, explicit follow-ups work again.
        history.remember(Some("No, I meant green."), "Changed it to green.", None);
        assert!(!history.last_was_interrupted());
        let msgs = history
            .try_conversation_messages("What did I just ask?", false, "")
            .expect("follow-up should route after normal completion");
        assert_eq!(msgs.last().unwrap().content, "What did I just ask?");
    }

    #[test]
    fn audio_guard_blocks_conversation_route() {
        let mut history = ConversationHistory::new();
        history.remember(
            Some("Compare a ferry and a train."),
            "The train is faster.",
            None,
        );
        assert!(
            history
                .try_conversation_messages("What did I just ask?", true, "")
                .is_none()
        );
        assert!(
            history
                .try_conversation_messages("What did I just ask?", false, "")
                .is_some()
        );
    }

    #[test]
    fn reasoning_tracking_persists_empty_reasoning_for_subsequent_turns() {
        let mut history = ConversationHistory::new();
        history.remember(Some("First"), "Reply 1", None);
        assert!(!history.tracks_reasoning());
        assert_eq!(history.messages()[1].reasoning_content, None);

        history.remember(Some("Second"), "Reply 2", Some("thought trace"));
        assert!(history.tracks_reasoning());
        assert_eq!(
            history.messages()[3].reasoning_content.as_deref(),
            Some("thought trace")
        );

        // Subsequent turn without reasoning still emits `Some("")` for DeepSeek compatibility.
        history.remember(Some("Third"), "Reply 3", None);
        assert_eq!(history.messages()[5].reasoning_content.as_deref(), Some(""));
    }

    #[test]
    fn screen_context_eviction_keeps_only_leading_prompt() {
        let mut parts = vec![
            ScreenContextPart::Text {
                text: "Read the page heading.".to_owned(),
            },
            ScreenContextPart::Hint {
                text: "Unrelated banner".to_owned(),
            },
            ScreenContextPart::ImageUrl {
                url: "data:image/jpeg;base64,AA==".to_owned(),
            },
        ];

        assert_eq!(evict_screen_context(&mut parts), 2);
        assert_eq!(
            parts,
            vec![ScreenContextPart::Text {
                text: "Read the page heading.".to_owned(),
            }]
        );
        assert_eq!(evict_screen_context(&mut parts), 0);
    }

    #[test]
    fn strip_all_screen_parts_removes_images_hints_and_audio() {
        let mut parts = vec![
            ScreenContextPart::ImageUrl {
                url: "data:image/jpeg;base64,AA==".to_owned(),
            },
            ScreenContextPart::Text {
                text: "First prompt".to_owned(),
            },
            ScreenContextPart::InputAudio {
                format: "wav".to_owned(),
                data: "YXVkaW8=".to_owned(),
            },
            ScreenContextPart::Hint {
                text: "Window title".to_owned(),
            },
            ScreenContextPart::Text {
                text: "Follow-up note".to_owned(),
            },
        ];

        assert_eq!(strip_all_screen_parts(&mut parts), 3);
        assert_eq!(
            parts,
            vec![
                ScreenContextPart::Text {
                    text: "First prompt".to_owned(),
                },
                ScreenContextPart::Text {
                    text: "Follow-up note".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn clear_resets_messages_and_unfinished_state() {
        let mut history = ConversationHistory::new();
        history.remember(Some("Hello"), "Hi", None);
        history.begin_turn(Some("Pending work"));
        history.clear();
        assert!(history.is_empty());
        assert_eq!(history.unfinished_text(), None);
    }

    #[test]
    fn zero_capacity_history_evicts_everything() {
        let mut history = ConversationHistory::with_max_messages(0);
        assert_eq!(history.remember(Some("Q"), "A", None), 2);
        assert!(history.is_empty());
    }
}
