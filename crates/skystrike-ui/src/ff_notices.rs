//! Non-intrusive toast & companion status notice queue in pure Rust `egui`.
//!
//! Clean-room Rust rewrite of Freefall's `CompanionNotice.swift` and `ReconnectPolicy`,
//! paired with an `egui` PWDS 2026 Dark-Studio / Light floating toast stack, inline
//! companion status pill, and popover notice banners:
//! - Dual-size [`CompanionNotice`] messages: a plain-English `short` line guaranteed to fit
//!   the 40-character companion overlay pill without cutting mid-word, plus a `full` reason
//!   (with actionable next-step guidance for model failures) for the expanded toast or card.
//! - Deterministic [`ReconnectPolicy`] and [`ReconnectTracker`] backoff schedule.
//! - Deduplicating, hover-pausing [`NoticeQueue`] with bounded active stack & ring history.
//! - Non-intrusive [`show_toasts`], [`show_status_pill`], and [`show_inline_banner`] `egui`
//!   renderers styled with [`crate::theme::Palette`] (WCAG AA Dark & Light).

use std::{collections::VecDeque, time::Duration};

use egui::{
    Align, Align2, Color32, CornerRadius, Id, Layout, Margin, Order, Rect, RichText, Sense, Stroke,
    Ui, Vec2,
};
use serde::{Deserialize, Serialize};

use crate::theme::Palette;
use crate::theme::{font_body, font_mono, font_semibold, palette};

/// Maximum character count for the single-line companion overlay status pill.
pub const COMPANION_NOTICE_LIMIT: usize = 40;

/// Default auto-dismiss duration (seconds) for informational toasts.
pub const DEFAULT_INFO_TTL_SECS: f64 = 4.5;

/// Default auto-dismiss duration (seconds) for success toasts.
pub const DEFAULT_SUCCESS_TTL_SECS: f64 = 4.0;

/// Default auto-dismiss duration (seconds) for warning toasts.
pub const DEFAULT_WARNING_TTL_SECS: f64 = 6.5;

/// Default auto-dismiss duration (seconds) for error toasts.
pub const DEFAULT_ERROR_TTL_SECS: f64 = 8.0;

/// Default maximum number of toasts rendered simultaneously in the floating stack.
pub const DEFAULT_MAX_VISIBLE_TOASTS: usize = 4;

/// Default bounded history size retained after dismissal or expiry.
pub const DEFAULT_MAX_HISTORY: usize = 32;

/// Fade-in transition duration (seconds) for newly queued toasts.
pub const TOAST_FADE_IN_SECS: f64 = 0.18;

/// Fade-out transition duration (seconds) prior to toast expiry.
pub const TOAST_FADE_OUT_SECS: f64 = 0.30;

/// Next-step guidance when an API key or auth credential is rejected by the model provider.
pub const KEY_STEP: &str = "Re-enter the key in Settings > Models.";

/// Next-step guidance when a model provider returns HTTP 429 / rate limit / quota exhaustion.
pub const QUOTA_STEP: &str = "Wait a minute or pick another model.";

/// Next-step guidance when a model turn exceeds its timeout.
pub const SLOW_STEP: &str = "Try again, or pick a faster model.";

/// Next-step guidance when the model endpoint cannot be reached over the network.
pub const NETWORK_STEP: &str = "Check your connection or proxy, then try again.";

/// Default notice shown when falling back to on-device speech recognition.
pub const ON_DEVICE_SPEECH_FALLBACK_NOTICE: &str =
    "Using on-device speech until your speech setting works (Settings > Voice).";

/// Dedupe key shared by brain connection lifecycle notices (`reconnecting`, `reconnected`, `gave_up`).
pub const BRAIN_CONNECTION_KEY: &str = "brain.connection";

/// Dedupe key for Live-mode refusal notices caused by local-only voice settings.
pub const LIVE_REFUSED_KEY: &str = "voice.live_refused";

/// Dedupe key for talk-shortcut conflict / move notices.
pub const SHORTCUT_NOTICE_KEY: &str = "companion.shortcut";

/// Dedupe key for opt-in application update notices.
pub const UPDATE_NOTICE_KEY: &str = "companion.update";

/// Named non-model error codes whose full text must not have a model next-step appended.
const NAMED_ERROR_CODES: &[&str] = &[
    "timeout",
    "stuck",
    "max_turns",
    "unverified",
    "instant",
    "insert",
    "agent_acting",
    "acting_lock",
    "audio",
    "audio_busy",
    "audio_empty",
    "capture_start",
];

/// Phrases indicating the brain already included an actionable next step in its error text.
const KNOWN_NEXT_STEPS: &[&str] = &[
    KEY_STEP,
    QUOTA_STEP,
    SLOW_STEP,
    NETWORK_STEP,
    "Re-enter the key",
    "Wait a minute",
    "Try again in a minute",
    "Check your connection",
];

/// Local on-device speech recognition model descriptor (mirroring Freefall's `LocalSpeechModel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalSpeechModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
}

impl LocalSpeechModelSpec {
    /// Built-in local speech recognition models supported by SkyStrike / Freefall.
    pub const ALL: &'static [Self] = &[
        Self {
            id: "parakeet:v3",
            name: "Parakeet v3",
            size: "670 MB",
            note: "Recommended. Accurate and quick, 25 European languages.",
        },
        Self {
            id: "canary:180m-flash",
            name: "Canary 180M Flash",
            size: "580 MB",
            note: "Fastest, but misses more words. English, French, German or Spanish.",
        },
        Self {
            id: "whisper:small",
            name: "Whisper Small",
            size: "250 MB",
            note: "Smallest, 99 languages. Light memory footprint.",
        },
        Self {
            id: "whisper:turbo",
            name: "Whisper Turbo",
            size: "1.1 GB",
            note: "Accurate, 99 languages. Higher GPU/RAM usage.",
        },
    ];

    /// Looks up a local speech model spec by its `--stt` identifier.
    pub fn named(id: Option<&str>) -> Option<&'static Self> {
        let id = id?;
        Self::ALL.iter().find(|m| m.id == id)
    }
}

/// What the companion says when something happens, in two sizes:
/// a plain line that fits the 40-character overlay pill, and the full reason
/// for the expanded toast or answer card.
///
/// Pure value type so every notice can be unit-tested without creating a window.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompanionNotice {
    /// At most [`Self::LIMIT`] (40) characters, plain words, never cut mid-word.
    pub short: String,
    /// Full diagnostic or actionable explanation for the answer card / toast body.
    pub full: String,
}

impl CompanionNotice {
    /// Maximum character count for [`Self::short`].
    pub const LIMIT: usize = COMPANION_NOTICE_LIMIT;

    /// Creates a notice, fitting `short` cleanly within [`Self::LIMIT`] characters.
    pub fn new(short: impl AsRef<str>, full: impl Into<String>) -> Self {
        Self {
            short: Self::fit(short.as_ref()),
            full: full.into(),
        }
    }

    /// Collapses `text` onto one line within [`Self::LIMIT`] characters: whole words, then `…`.
    pub fn fit(text: &str) -> String {
        Self::fit_limit(text, Self::LIMIT)
    }

    /// Collapses `text` onto one line within `limit` Unicode characters: whole words, then `…`.
    ///
    /// Matches Freefall `CompanionNotice.fit(_:limit:)` semantics:
    /// - Replaces all newline characters with spaces and collapses repeated spaces.
    /// - Keeps strings whose character count is already `<= limit` unchanged.
    /// - Appends whole words while the running length stays `<= limit - 1`.
    /// - Falls back to prefixing `limit - 1` characters when the first word alone exceeds `limit`.
    /// - Strips trailing dangling punctuation in `,;:-` before appending `'…'`.
    pub fn fit_limit(text: &str, limit: usize) -> String {
        if limit == 0 {
            return String::new();
        }
        let one = normalize_single_line(text);
        if one.chars().count() <= limit {
            return one;
        }
        if limit == 1 {
            return "…".to_string();
        }

        let max_body = limit - 1;
        let mut out = String::with_capacity(max_body + '…'.len_utf8());
        let mut out_chars = 0usize;
        for word in one.split(' ') {
            if word.is_empty() {
                continue;
            }
            let word_chars = word.chars().count();
            let next_chars = if out_chars == 0 {
                word_chars
            } else {
                out_chars + 1 + word_chars
            };
            if next_chars > max_body {
                break;
            }
            if out_chars > 0 {
                out.push(' ');
                out_chars += 1;
            }
            out.push_str(word);
            out_chars += word_chars;
        }

        if out.is_empty() {
            out = one.chars().take(max_body).collect();
        }

        while let Some(last) = out.chars().last() {
            if matches!(last, ',' | ';' | ':' | '-') {
                out.pop();
            } else {
                break;
            }
        }
        out.push('…');
        out
    }

    /// Builds a plain-English notice for a brain `error` event.
    ///
    /// Short non-empty messages pass through verbatim for `short`; longer messages
    /// get a concise summary by `code` (or inferred model failure), while `full`
    /// preserves the original message plus an actionable next step when helpful.
    pub fn error(code: &str, message: &str) -> Self {
        let msg = message.trim();
        if !msg.is_empty() && msg.chars().count() <= Self::LIMIT {
            return Self::new(msg, Self::with_next_step(msg, code));
        }

        let mut lower_buf: Option<String> = None;
        let short = match code {
            "timeout" => "Took too long, so I stopped",
            "stuck" => {
                let lower = lower_buf.insert(msg.to_lowercase());
                if lower.contains("same text was typed") {
                    "Typed the same text again, so I stopped"
                } else {
                    "Stuck on the same step, so I stopped"
                }
            }
            "max_turns" => "Ran out of steps before finishing",
            "unverified" => "Done, but I could not confirm it",
            "instant" => "That command did not run",
            "insert" => "Insert did not run",
            "agent_acting" => "Another agent is acting",
            "acting_lock" => "Cannot create the acting lock",
            "audio" | "audio_busy" | "audio_empty" => "I could not hear that",
            "capture_start" => "Screen capture stopped",
            _ => {
                let lower = lower_buf.insert(msg.to_lowercase());
                Self::model_problem(lower)
                    .map(|(s, _)| s)
                    .unwrap_or("That did not work")
            }
        };

        let base = if msg.is_empty() { short } else { msg };
        let full = if !msg.is_empty()
            && let Some(lower) = lower_buf.as_deref()
        {
            Self::with_next_step_with_lower(base, lower, code)
        } else {
            Self::with_next_step(base, code)
        };
        Self::new(short, full)
    }

    /// Classifies a lowercase provider error message into a plain summary and next-step hint.
    pub fn model_problem(lower: &str) -> Option<(&'static str, &'static str)> {
        if lower.contains("401")
            || lower.contains("403")
            || lower.contains("api key")
            || lower.contains("unauthorized")
        {
            Some(("The model refused the key", KEY_STEP))
        } else if lower.contains("429") || lower.contains("quota") || lower.contains("rate limit") {
            Some(("The model is busy or out of quota", QUOTA_STEP))
        } else if lower.contains("timed out")
            || lower.contains("took longer")
            || lower.contains("timeout")
        {
            Some(("The model took too long", SLOW_STEP))
        } else if lower.contains("connect")
            || lower.contains("network")
            || lower.contains("offline")
        {
            Some(("Could not reach the model", NETWORK_STEP))
        } else {
            None
        }
    }

    /// Appends an actionable next step to `full` for model failures unless `code` is a
    /// named non-model error or `full` already contains a known next step.
    pub fn with_next_step(full: &str, code: &str) -> String {
        if NAMED_ERROR_CODES.contains(&code) {
            return full.to_string();
        }
        Self::with_next_step_with_lower(full, &full.to_lowercase(), code)
    }

    fn with_next_step_with_lower(full: &str, lower: &str, code: &str) -> String {
        if NAMED_ERROR_CODES.contains(&code) {
            return full.to_string();
        }
        let Some((_, step)) = Self::model_problem(lower) else {
            return full.to_string();
        };
        if KNOWN_NEXT_STEPS.iter().any(|known| full.contains(known)) {
            return full.to_string();
        }
        let sep = if full.ends_with('.') { " " } else { ". " };
        let mut out = String::with_capacity(full.len() + sep.len() + step.len());
        out.push_str(full);
        out.push_str(sep);
        out.push_str(step);
        out
    }

    /// Lost the connection to the brain; SkyStrike is reconnecting automatically.
    pub fn reconnecting(reason: &str, attempt: usize, total: usize) -> Self {
        let why = reason.trim();
        let why_clause = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Lost the brain. Reconnecting",
            format!(
                "SkyStrike lost its connection to the brain{why_clause}. \
                 It is reconnecting by itself (try {attempt} of {total}). \
                 Nothing runs until it is back."
            ),
        )
    }

    /// Back online after a dropped brain connection.
    pub fn reconnected() -> Self {
        Self::new(
            "Back online",
            "SkyStrike is connected to the brain again. A task that was running when the \
             connection dropped was stopped; ask again to run it.",
        )
    }

    /// Every reconnect attempt failed; the user chooses what to do next.
    pub fn gave_up(reason: &str, tries: usize) -> Self {
        let why = reason.trim();
        let why_clause = if why.is_empty() {
            String::new()
        } else {
            format!(" ({why})")
        };
        Self::new(
            "Can't reach the brain",
            format!(
                "SkyStrike could not reach the brain after {tries} tries{why_clause}. \
                 Check Settings > Brain, or ask again to try once more."
            ),
        )
    }

    /// Live mode was refused because speech stays local on this device.
    ///
    /// Names the local speech model (`model_name`), the local-voice switch (`whisper_server`),
    /// or the connected brain's own local STT configuration. Puts what to do first so the
    /// toast and answer card lead with the fix.
    pub fn live_refused(model_name: Option<&str>, whisper_server: bool) -> Self {
        const WHY: &str = " Live streams your voice to its model.";
        if let Some(name) = model_name.map(str::trim).filter(|s| !s.is_empty()) {
            let short = format!("{name} is picked: Live is off");
            let full = if whisper_server {
                format!(
                    "To use Live, in Settings > Voice choose Cloud for Speech recognition and \
                     turn off Voice stays on this device.{WHY}"
                )
            } else {
                format!(
                    "To use Live, choose Cloud instead of {name} in Settings > Voice > \
                     Speech recognition.{WHY}"
                )
            };
            return Self::new(short, full);
        }
        if whisper_server {
            return Self::new(
                "Voice stays on this device: Live is off",
                format!(
                    "To use Live, turn off Voice stays on this device in Settings > Voice.{WHY}"
                ),
            );
        }
        Self::new(
            "The brain keeps voice local: Live is off",
            "To use Live, start the brain with a cloud --stt, or set stt in \
             ~/.config/skystrike/config.toml. If you just changed Settings > Voice, \
             try again in a moment.",
        )
    }

    /// Convenience wrapper around [`Self::live_refused`] accepting a [`LocalSpeechModelSpec`].
    pub fn live_refused_for_spec(
        model: Option<&LocalSpeechModelSpec>,
        whisper_server: bool,
    ) -> Self {
        Self::live_refused(model.map(|m| m.name), whisper_server)
    }

    /// Notice shown when a global talk shortcut was moved or conflicts with another app.
    pub fn shortcut_notice(note: impl Into<String>) -> Self {
        let full = note.into();
        let short = if full.trim().is_empty() {
            "Talk shortcut changed".to_string()
        } else {
            Self::fit(&full)
        };
        Self { short, full }
    }

    /// Non-intrusive opt-in release update notice.
    pub fn update_available(note: impl Into<String>) -> Self {
        let full = note.into();
        let short = if full.trim().is_empty() {
            "Update available".to_string()
        } else {
            Self::fit(&full)
        };
        Self { short, full }
    }

    /// Non-intrusive speech fallback notice when cloud STT falls back to local recognition.
    pub fn speech_fallback(note: Option<&str>) -> Self {
        let full = note
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(ON_DEVICE_SPEECH_FALLBACK_NOTICE);
        Self::new("Using on-device speech", full)
    }

    /// Returns `true` when `full` carries extra detail beyond `short`.
    pub fn has_details(&self) -> bool {
        let mut short_chars = self.short.chars();
        let mut saw_any = false;
        let mut pending_space = false;
        let mut differs = false;

        for ch in self.full.chars() {
            if is_newline(ch) || ch == ' ' {
                if saw_any {
                    pending_space = true;
                }
            } else {
                if pending_space {
                    if short_chars.next() != Some(' ') {
                        differs = true;
                        break;
                    }
                    pending_space = false;
                }
                saw_any = true;
                if short_chars.next() != Some(ch) {
                    differs = true;
                    break;
                }
            }
        }

        if !saw_any {
            return false;
        }
        differs || short_chars.next().is_some()
    }
}

/// Pure reconnect backoff schedule: a few quick retries that back off, then stop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconnectPolicy {
    pub delays: Vec<f64>,
}

impl Default for ReconnectPolicy {
    fn default() -> Self {
        Self {
            delays: vec![0.5, 1.0, 2.0, 4.0, 8.0],
        }
    }
}

impl ReconnectPolicy {
    /// Creates a policy with explicit per-attempt delays in seconds.
    pub fn new(delays: Vec<f64>) -> Self {
        Self { delays }
    }

    /// Total number of scheduled retry attempts before giving up.
    pub fn tries(&self) -> usize {
        self.delays.len()
    }

    /// Seconds to wait before `attempt` (1-based), or `None` once every retry is exhausted.
    pub fn delay_before(&self, attempt: usize) -> Option<f64> {
        if attempt >= 1 && attempt <= self.delays.len() {
            Some(self.delays[attempt - 1])
        } else {
            None
        }
    }

    /// Cumulative backoff time in seconds across all attempts.
    pub fn total_backoff_secs(&self) -> f64 {
        self.delays.iter().copied().sum()
    }
}

/// Outcome of a single connection-loss step evaluated by [`ReconnectTracker`].
#[derive(Debug, Clone, PartialEq)]
pub enum ReconnectStep {
    /// Schedule a retry after `delay_secs` and display `notice`.
    Retry {
        attempt: usize,
        total: usize,
        delay_secs: f64,
        notice: CompanionNotice,
    },
    /// Every retry was exhausted; stop trying and present `notice`.
    GaveUp {
        tries: usize,
        notice: CompanionNotice,
    },
}

/// Pure state machine driving [`ReconnectPolicy`] and emitting [`CompanionNotice`] updates.
#[derive(Debug, Clone, Default)]
pub struct ReconnectTracker {
    policy: ReconnectPolicy,
    attempt: usize,
}

impl ReconnectTracker {
    /// Creates a tracker with a custom [`ReconnectPolicy`].
    pub fn new(policy: ReconnectPolicy) -> Self {
        Self { policy, attempt: 0 }
    }

    /// Current 1-based retry attempt count (`0` when connected or idle).
    pub fn attempt(&self) -> usize {
        self.attempt
    }

    /// Underlying [`ReconnectPolicy`].
    pub fn policy(&self) -> &ReconnectPolicy {
        &self.policy
    }

    /// Records a connection loss and returns either the next retry step or a gave-up notice.
    pub fn on_disconnect(&mut self, reason: &str) -> ReconnectStep {
        let next_attempt = self.attempt + 1;
        if let Some(delay_secs) = self.policy.delay_before(next_attempt) {
            self.attempt = next_attempt;
            let total = self.policy.tries();
            ReconnectStep::Retry {
                attempt: next_attempt,
                total,
                delay_secs,
                notice: CompanionNotice::reconnecting(reason, next_attempt, total),
            }
        } else {
            self.attempt = 0;
            let tries = self.policy.tries();
            ReconnectStep::GaveUp {
                tries,
                notice: CompanionNotice::gave_up(reason, tries),
            }
        }
    }

    /// Records a successful reconnection; returns [`CompanionNotice::reconnected`] if the
    /// tracker was actively recovering from a drop.
    pub fn on_reconnected(&mut self) -> Option<CompanionNotice> {
        if self.attempt > 0 {
            self.attempt = 0;
            Some(CompanionNotice::reconnected())
        } else {
            None
        }
    }

    /// Resets retry progress without emitting a notice.
    pub fn reset(&mut self) {
        self.attempt = 0;
    }
}

/// Visual severity level for queued notices and companion status pills.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeSeverity {
    Info,
    Success,
    Warning,
    Error,
}

impl NoticeSeverity {
    /// Short human-readable label for accessibility and diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Info => "Status",
            Self::Success => "Ready",
            Self::Warning => "Notice",
            Self::Error => "Problem",
        }
    }

    /// Semantic accent color resolved against the active PWDS [`Palette`].
    pub const fn accent_color(self, p: &Palette) -> Color32 {
        match self {
            Self::Info => p.sky_accent,
            Self::Success => p.ok_dot,
            Self::Warning => p.warn_text,
            Self::Error => p.error_text,
        }
    }

    /// Subtle translucent tint used for severity pills and borders.
    pub fn soft_tint(self, p: &Palette) -> Color32 {
        let c = self.accent_color(p);
        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 34)
    }

    /// Default auto-dismiss TTL in seconds.
    pub const fn default_ttl_secs(self) -> f64 {
        match self {
            Self::Info => DEFAULT_INFO_TTL_SECS,
            Self::Success => DEFAULT_SUCCESS_TTL_SECS,
            Self::Warning => DEFAULT_WARNING_TTL_SECS,
            Self::Error => DEFAULT_ERROR_TTL_SECS,
        }
    }
}

/// Interactive action emitted when a user clicks a button inside a toast or banner.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeActionKind {
    /// Dismiss the notice immediately.
    Dismiss,
    /// Open a specific Settings section (e.g. `"Models"`, `"Voice"`, `"Brain"`, `"Shortcuts"`).
    OpenSettings(String),
    /// Retry the failed operation or connection.
    Retry,
    /// Open an external URL (e.g. a release download page).
    OpenUrl(String),
    /// Application-defined custom action identifier.
    Custom(String),
}

/// Action button attached to a [`NoticeEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NoticeAction {
    pub label: String,
    pub kind: NoticeActionKind,
}

impl NoticeAction {
    pub fn new(label: impl Into<String>, kind: NoticeActionKind) -> Self {
        Self {
            label: label.into(),
            kind,
        }
    }

    pub fn open_settings(label: impl Into<String>, section: impl Into<String>) -> Self {
        Self::new(label, NoticeActionKind::OpenSettings(section.into()))
    }

    pub fn retry(label: impl Into<String>) -> Self {
        Self::new(label, NoticeActionKind::Retry)
    }

    pub fn dismiss(label: impl Into<String>) -> Self {
        Self::new(label, NoticeActionKind::Dismiss)
    }
}

/// Fluent builder for enqueuing a notice into [`NoticeQueue`].
#[derive(Debug, Clone)]
pub struct NoticeDraft {
    pub notice: CompanionNotice,
    pub severity: NoticeSeverity,
    pub dedupe_key: Option<String>,
    pub ttl_secs: Option<f64>,
    pub sticky: bool,
    pub dismissible: bool,
    pub expanded: bool,
    pub pin_status: bool,
    pub actions: Vec<NoticeAction>,
}

impl NoticeDraft {
    /// Starts a new notice draft with defaults derived from `severity`.
    pub fn new(notice: CompanionNotice, severity: NoticeSeverity) -> Self {
        Self {
            notice,
            severity,
            dedupe_key: None,
            ttl_secs: None,
            sticky: false,
            dismissible: true,
            expanded: false,
            pin_status: true,
            actions: Vec::new(),
        }
    }

    /// Sets a deduplication key so subsequent notices with the same key replace/coalesce in place.
    pub fn dedupe_key(mut self, key: impl Into<String>) -> Self {
        self.dedupe_key = Some(key.into());
        self
    }

    /// Overrides the auto-dismiss TTL (seconds). Negative/zero values clamp to a short minimum.
    pub fn ttl_secs(mut self, secs: f64) -> Self {
        self.ttl_secs = Some(secs.max(0.25));
        self.sticky = false;
        self
    }

    /// Keeps the notice visible until explicitly dismissed or replaced by a matching `dedupe_key`.
    pub fn sticky(mut self) -> Self {
        self.sticky = true;
        self.ttl_secs = None;
        self
    }

    /// Controls whether the user can dismiss this notice with the close button.
    pub fn dismissible(mut self, dismissible: bool) -> Self {
        self.dismissible = dismissible;
        self
    }

    /// Starts the notice with its `full` detail body expanded.
    pub fn expanded(mut self, expanded: bool) -> Self {
        self.expanded = expanded;
        self
    }

    /// Controls whether this notice also updates the companion's pinned 40-char status pill.
    pub fn pin_status(mut self, pin: bool) -> Self {
        self.pin_status = pin;
        self
    }

    /// Appends an interactive action button to the notice.
    pub fn action(mut self, action: NoticeAction) -> Self {
        self.actions.push(action);
        self
    }
}

/// Live entry stored in [`NoticeQueue`].
#[derive(Debug, Clone, PartialEq)]
pub struct NoticeEntry {
    pub id: u64,
    pub notice: CompanionNotice,
    pub severity: NoticeSeverity,
    pub dedupe_key: Option<String>,
    pub repeat_count: u32,
    pub created_at: f64,
    pub updated_at: f64,
    pub ttl_secs: Option<f64>,
    pub expires_at: Option<f64>,
    pub dismissible: bool,
    pub expanded: bool,
    pub hovered: bool,
    pub paused_remaining: Option<f64>,
    pub actions: Vec<NoticeAction>,
}

impl NoticeEntry {
    /// Returns `true` when this notice has an active TTL that has elapsed at `now`.
    pub fn is_expired(&self, now: f64) -> bool {
        if self.hovered || self.paused_remaining.is_some() {
            return false;
        }
        self.expires_at.is_some_and(|exp| now >= exp)
    }

    /// Remaining seconds before auto-dismiss, or `None` for sticky notices.
    pub fn remaining_secs(&self, now: f64) -> Option<f64> {
        if let Some(rem) = self.paused_remaining {
            return Some(rem.max(0.0));
        }
        self.expires_at.map(|exp| (exp - now).max(0.0))
    }

    /// Remaining TTL fraction in `[0.0, 1.0]`, or `None` for sticky notices.
    pub fn remaining_fraction(&self, now: f64) -> Option<f32> {
        let total = self.ttl_secs?;
        if total <= 0.0 {
            return Some(0.0);
        }
        let rem = self.remaining_secs(now)?;
        Some((rem / total).clamp(0.0, 1.0) as f32)
    }

    /// Smooth opacity multiplier in `[0.0, 1.0]` covering both fade-in and fade-out ramps.
    pub fn fade_alpha(&self, now: f64) -> f32 {
        let age = (now - self.created_at).max(0.0);
        let fade_in = if TOAST_FADE_IN_SECS > 0.0 {
            (age / TOAST_FADE_IN_SECS).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let fade_out = match self.remaining_secs(now) {
            Some(rem) if !self.hovered && TOAST_FADE_OUT_SECS > 0.0 => {
                (rem / TOAST_FADE_OUT_SECS).clamp(0.0, 1.0)
            }
            _ => 1.0,
        };

        (fade_in.min(fade_out)) as f32
    }

    /// Returns `true` if the toast is currently animating a fade ramp at `now`.
    pub fn is_fading(&self, now: f64) -> bool {
        let age = (now - self.created_at).max(0.0);
        if age < TOAST_FADE_IN_SECS {
            return true;
        }
        if !self.hovered
            && let Some(rem) = self.remaining_secs(now)
            && rem <= TOAST_FADE_OUT_SECS
        {
            return true;
        }
        false
    }

    /// Updates hover state, freezing the countdown while hovered and resuming cleanly on exit.
    pub fn set_hovered(&mut self, hovered: bool, now: f64) {
        if self.hovered == hovered {
            return;
        }
        self.hovered = hovered;
        if hovered {
            if let Some(exp) = self.expires_at {
                self.paused_remaining = Some((exp - now).max(TOAST_FADE_OUT_SECS));
            }
        } else if let Some(rem) = self.paused_remaining.take() {
            self.expires_at = Some(now + rem);
        }
    }
}

/// Screen anchor corner/edge for the floating non-intrusive toast stack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoticeAnchor {
    #[default]
    TopRight,
    BottomRight,
    TopCenter,
    BottomCenter,
}

impl NoticeAnchor {
    fn to_align2_and_offset(self, margin: Vec2) -> (Align2, Vec2) {
        match self {
            Self::TopRight => (Align2::RIGHT_TOP, Vec2::new(-margin.x, margin.y)),
            Self::BottomRight => (Align2::RIGHT_BOTTOM, Vec2::new(-margin.x, -margin.y)),
            Self::TopCenter => (Align2::CENTER_TOP, Vec2::new(0.0, margin.y)),
            Self::BottomCenter => (Align2::CENTER_BOTTOM, Vec2::new(0.0, -margin.y)),
        }
    }

    fn stack_newest_on_top(self) -> bool {
        matches!(self, Self::TopRight | Self::TopCenter)
    }
}

/// Layout and lifetime configuration for [`NoticeQueue`].
#[derive(Debug, Clone, PartialEq)]
pub struct NoticeQueueConfig {
    pub max_visible: usize,
    pub max_history: usize,
    pub info_ttl_secs: f64,
    pub success_ttl_secs: f64,
    pub warning_ttl_secs: f64,
    pub error_ttl_secs: f64,
    pub anchor: NoticeAnchor,
    pub margin: Vec2,
    pub card_width: f32,
}

impl Default for NoticeQueueConfig {
    fn default() -> Self {
        Self {
            max_visible: DEFAULT_MAX_VISIBLE_TOASTS,
            max_history: DEFAULT_MAX_HISTORY,
            info_ttl_secs: DEFAULT_INFO_TTL_SECS,
            success_ttl_secs: DEFAULT_SUCCESS_TTL_SECS,
            warning_ttl_secs: DEFAULT_WARNING_TTL_SECS,
            error_ttl_secs: DEFAULT_ERROR_TTL_SECS,
            anchor: NoticeAnchor::TopRight,
            margin: Vec2::new(16.0, 16.0),
            card_width: 348.0,
        }
    }
}

impl NoticeQueueConfig {
    fn ttl_for(&self, severity: NoticeSeverity) -> f64 {
        match severity {
            NoticeSeverity::Info => self.info_ttl_secs,
            NoticeSeverity::Success => self.success_ttl_secs,
            NoticeSeverity::Warning => self.warning_ttl_secs,
            NoticeSeverity::Error => self.error_ttl_secs,
        }
    }
}

/// Non-intrusive toast & companion status notice queue.
///
/// Tracks:
/// - Active floating toasts (deduplicated, hover-pausing, bounded visibility).
/// - Bounded history of dismissed/expired notices for diagnostics & "What happened".
/// - The companion's latest pinned status pill (`short` <= 40 chars) and latest problem (`full`).
#[derive(Debug, Clone)]
pub struct NoticeQueue {
    config: NoticeQueueConfig,
    active: VecDeque<NoticeEntry>,
    history: VecDeque<NoticeEntry>,
    pinned_status: Option<(CompanionNotice, NoticeSeverity)>,
    latest_problem: Option<CompanionNotice>,
    next_id: u64,
}

impl Default for NoticeQueue {
    fn default() -> Self {
        Self::new(NoticeQueueConfig::default())
    }
}

impl NoticeQueue {
    /// Creates an empty notice queue with the given configuration.
    pub fn new(config: NoticeQueueConfig) -> Self {
        Self {
            config,
            active: VecDeque::new(),
            history: VecDeque::new(),
            pinned_status: None,
            latest_problem: None,
            next_id: 1,
        }
    }

    /// Returns a reference to the active queue configuration.
    pub fn config(&self) -> &NoticeQueueConfig {
        &self.config
    }

    /// Returns a mutable reference to the active queue configuration.
    pub fn config_mut(&mut self) -> &mut NoticeQueueConfig {
        &mut self.config
    }

    /// Enqueues a [`CompanionNotice`] with default severity TTL.
    pub fn push(&mut self, notice: CompanionNotice, severity: NoticeSeverity, now: f64) -> u64 {
        self.push_draft(NoticeDraft::new(notice, severity), now)
    }

    /// Enqueues a configured [`NoticeDraft`], deduplicating by `dedupe_key` or matching content.
    pub fn push_draft(&mut self, draft: NoticeDraft, now: f64) -> u64 {
        let ttl_secs = if draft.sticky {
            None
        } else {
            Some(
                draft
                    .ttl_secs
                    .unwrap_or_else(|| self.config.ttl_for(draft.severity)),
            )
        };
        let expires_at = ttl_secs.map(|ttl| now + ttl);

        if draft.pin_status {
            self.pinned_status = Some((draft.notice.clone(), draft.severity));
        }
        if matches!(
            draft.severity,
            NoticeSeverity::Error | NoticeSeverity::Warning
        ) {
            self.latest_problem = Some(draft.notice.clone());
        }

        // Deduplicate by explicit key first, or by identical active (severity, short, full).
        let existing_idx = if let Some(ref key) = draft.dedupe_key {
            self.active
                .iter()
                .position(|entry| entry.dedupe_key.as_deref() == Some(key.as_str()))
        } else {
            self.active.iter().position(|entry| {
                entry.dedupe_key.is_none()
                    && entry.severity == draft.severity
                    && entry.notice == draft.notice
            })
        };

        if let Some(mut entry) = existing_idx.and_then(|idx| self.active.remove(idx)) {
            let same_payload = entry.notice == draft.notice && entry.severity == draft.severity;
            entry.notice = draft.notice;
            entry.severity = draft.severity;
            entry.repeat_count = if same_payload {
                entry.repeat_count.saturating_add(1)
            } else {
                1
            };
            entry.updated_at = now;
            entry.ttl_secs = ttl_secs;
            entry.expires_at = expires_at;
            entry.paused_remaining = None;
            entry.dismissible = draft.dismissible;
            if draft.expanded {
                entry.expanded = true;
            }
            entry.actions = draft.actions;
            let id = entry.id;
            self.active.push_back(entry);
            return id;
        }

        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.active.push_back(NoticeEntry {
            id,
            notice: draft.notice,
            severity: draft.severity,
            dedupe_key: draft.dedupe_key,
            repeat_count: 1,
            created_at: now,
            updated_at: now,
            ttl_secs,
            expires_at,
            dismissible: draft.dismissible,
            expanded: draft.expanded,
            hovered: false,
            paused_remaining: None,
            actions: draft.actions,
        });
        id
    }

    /// Formats a brain `error` event via [`CompanionNotice::error`] and enqueues it.
    ///
    /// Automatically attaches a `Settings > Models` action when the message indicates an
    /// API key, quota, or model problem.
    pub fn push_error(&mut self, code: &str, message: &str, now: f64) -> u64 {
        let notice = CompanionNotice::error(code, message);
        let is_model_problem = !NAMED_ERROR_CODES.contains(&code)
            && CompanionNotice::model_problem(&notice.full.to_lowercase()).is_some();
        let mut draft = NoticeDraft::new(notice, NoticeSeverity::Error);
        if is_model_problem {
            draft = draft.action(NoticeAction::open_settings("Settings > Models", "Models"));
        }
        self.push_draft(draft, now)
    }

    /// Enqueues a reconnecting notice, coalescing under [`BRAIN_CONNECTION_KEY`].
    pub fn push_reconnecting(
        &mut self,
        reason: &str,
        attempt: usize,
        total: usize,
        now: f64,
    ) -> u64 {
        let notice = CompanionNotice::reconnecting(reason, attempt, total);
        self.push_draft(
            NoticeDraft::new(notice, NoticeSeverity::Warning)
                .dedupe_key(BRAIN_CONNECTION_KEY)
                .sticky(),
            now,
        )
    }

    /// Replaces any active brain-connection error with [`CompanionNotice::reconnected`].
    pub fn push_reconnected(&mut self, now: f64) -> u64 {
        let notice = CompanionNotice::reconnected();
        self.push_draft(
            NoticeDraft::new(notice, NoticeSeverity::Success).dedupe_key(BRAIN_CONNECTION_KEY),
            now,
        )
    }

    /// Replaces reconnecting state with a sticky [`CompanionNotice::gave_up`] toast offering
    /// `Retry` and `Settings > Brain` actions.
    pub fn push_gave_up(&mut self, reason: &str, tries: usize, now: f64) -> u64 {
        let notice = CompanionNotice::gave_up(reason, tries);
        self.push_draft(
            NoticeDraft::new(notice, NoticeSeverity::Error)
                .dedupe_key(BRAIN_CONNECTION_KEY)
                .sticky()
                .expanded(true)
                .action(NoticeAction::retry("Try again"))
                .action(NoticeAction::open_settings("Settings > Brain", "Brain")),
            now,
        )
    }

    /// Enqueues a [`CompanionNotice::live_refused`] notice with a `Settings > Voice` action.
    pub fn push_live_refused(
        &mut self,
        model_name: Option<&str>,
        whisper_server: bool,
        now: f64,
    ) -> u64 {
        let notice = CompanionNotice::live_refused(model_name, whisper_server);
        self.push_draft(
            NoticeDraft::new(notice, NoticeSeverity::Warning)
                .dedupe_key(LIVE_REFUSED_KEY)
                .expanded(true)
                .action(NoticeAction::open_settings("Settings > Voice", "Voice")),
            now,
        )
    }

    /// Enqueues a Freefall-style talk-shortcut notice (`OK` when dismissible, `Change` otherwise).
    pub fn push_shortcut_notice(
        &mut self,
        note: impl Into<String>,
        dismissible: bool,
        now: f64,
    ) -> u64 {
        let notice = CompanionNotice::shortcut_notice(note);
        let mut draft = NoticeDraft::new(notice, NoticeSeverity::Warning)
            .dedupe_key(SHORTCUT_NOTICE_KEY)
            .sticky()
            .dismissible(dismissible)
            .pin_status(false);
        if dismissible {
            draft = draft.action(NoticeAction::dismiss("OK"));
        } else {
            draft = draft.action(NoticeAction::open_settings("Change", "Shortcuts"));
        }
        self.push_draft(draft, now)
    }

    /// Enqueues a Freefall-style opt-in update notice (`Download…` + `Later`).
    pub fn push_update_notice(
        &mut self,
        note: impl Into<String>,
        download_url: impl Into<String>,
        now: f64,
    ) -> u64 {
        let notice = CompanionNotice::update_available(note);
        self.push_draft(
            NoticeDraft::new(notice, NoticeSeverity::Info)
                .dedupe_key(UPDATE_NOTICE_KEY)
                .sticky()
                .pin_status(false)
                .action(NoticeAction::new(
                    "Download…",
                    NoticeActionKind::OpenUrl(download_url.into()),
                ))
                .action(NoticeAction::dismiss("Later")),
            now,
        )
    }

    /// Applies a [`ReconnectStep`] directly to the queue.
    pub fn apply_reconnect_step(&mut self, step: &ReconnectStep, now: f64) -> u64 {
        match step {
            ReconnectStep::Retry { notice, .. } => self.push_draft(
                NoticeDraft::new(notice.clone(), NoticeSeverity::Warning)
                    .dedupe_key(BRAIN_CONNECTION_KEY)
                    .sticky(),
                now,
            ),
            ReconnectStep::GaveUp { notice, .. } => self.push_draft(
                NoticeDraft::new(notice.clone(), NoticeSeverity::Error)
                    .dedupe_key(BRAIN_CONNECTION_KEY)
                    .sticky()
                    .expanded(true)
                    .action(NoticeAction::retry("Try again"))
                    .action(NoticeAction::open_settings("Settings > Brain", "Brain")),
                now,
            ),
        }
    }

    /// Advances notice lifetimes at monotonic timestamp `now` (seconds), archiving expired entries.
    ///
    /// Returns the number of notices that expired during this tick.
    pub fn tick(&mut self, now: f64) -> usize {
        if !self.active.iter().any(|entry| entry.is_expired(now)) {
            return 0;
        }
        let mut expired = 0usize;
        let mut kept = VecDeque::with_capacity(self.active.len());
        while let Some(entry) = self.active.pop_front() {
            if entry.is_expired(now) {
                self.archive(entry);
                expired += 1;
            } else {
                kept.push_back(entry);
            }
        }
        self.active = kept;
        expired
    }

    /// Dismisses the active notice with `id`, moving it to history.
    pub fn dismiss(&mut self, id: u64) -> bool {
        let entry = self
            .active
            .iter()
            .position(|e| e.id == id)
            .and_then(|idx| self.active.remove(idx));
        if let Some(entry) = entry {
            self.archive(entry);
            return true;
        }
        false
    }

    /// Dismisses any active notice matching `dedupe_key`.
    pub fn dismiss_by_key(&mut self, dedupe_key: &str) -> bool {
        let entry = self
            .active
            .iter()
            .position(|e| e.dedupe_key.as_deref() == Some(dedupe_key))
            .and_then(|idx| self.active.remove(idx));
        if let Some(entry) = entry {
            self.archive(entry);
            return true;
        }
        false
    }

    /// Archives and clears every active toast (leaves `history` intact).
    pub fn clear_active(&mut self) {
        while let Some(entry) = self.active.pop_front() {
            self.archive(entry);
        }
    }

    /// Clears the pinned companion status pill.
    pub fn clear_pinned_status(&mut self) {
        self.pinned_status = None;
    }

    /// Toggles the expanded detail view of an active notice.
    pub fn toggle_expanded(&mut self, id: u64) -> bool {
        if let Some(entry) = self.active.iter_mut().find(|e| e.id == id) {
            entry.expanded = !entry.expanded;
            return true;
        }
        false
    }

    /// Updates hover state on an active notice to pause/resume its auto-dismiss timer.
    pub fn set_hovered(&mut self, id: u64, hovered: bool, now: f64) {
        if let Some(entry) = self.active.iter_mut().find(|e| e.id == id) {
            entry.set_hovered(hovered, now);
        }
    }

    /// Number of currently active notices.
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// Returns `true` when no active notices are queued.
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Iterates over all active notices from oldest to newest.
    pub fn active(&self) -> impl Iterator<Item = &NoticeEntry> {
        self.active.iter()
    }

    /// Looks up an active notice by `id`.
    pub fn get(&self, id: u64) -> Option<&NoticeEntry> {
        self.active.iter().find(|e| e.id == id)
    }

    /// Returns the slice of up to `config.max_visible` notices to display in visual order.
    pub fn visible(&self) -> Vec<&NoticeEntry> {
        let cap = self.config.max_visible.max(1);
        let skip = self.active.len().saturating_sub(cap);
        let mut items: Vec<&NoticeEntry> = self.active.iter().skip(skip).collect();
        if self.config.anchor.stack_newest_on_top() {
            items.reverse();
        }
        items
    }

    /// Number of queued active notices currently hidden due to `max_visible`.
    pub fn overflow_count(&self) -> usize {
        self.active
            .len()
            .saturating_sub(self.config.max_visible.max(1))
    }

    /// Bounded history of recently expired or dismissed notices (newest at back).
    pub fn history(&self) -> &VecDeque<NoticeEntry> {
        &self.history
    }

    /// Latest warning or error notice recorded for the "What happened" card.
    pub fn latest_problem(&self) -> Option<&CompanionNotice> {
        self.latest_problem.as_ref()
    }

    /// Current companion overlay status pill (`short` guaranteed `<= 40` chars) and severity.
    pub fn active_pill(&self) -> Option<(&CompanionNotice, NoticeSeverity)> {
        if let Some(latest) = self.active.back() {
            return Some((&latest.notice, latest.severity));
        }
        self.pinned_status.as_ref().map(|(n, s)| (n, *s))
    }

    /// Recommended repaint interval for smooth fade ramps and TTL bars, or `None` when idle.
    pub fn next_repaint_delay(&self, now: f64) -> Option<Duration> {
        if self.active.is_empty() {
            return None;
        }
        let cap = self.config.max_visible.max(1);
        let skip = self.active.len().saturating_sub(cap);
        let mut any_fading = false;
        let mut any_running_timer = false;
        for entry in self.active.iter().skip(skip) {
            if entry.is_fading(now) {
                any_fading = true;
                break;
            }
            if !entry.hovered && entry.expires_at.is_some() {
                any_running_timer = true;
            }
        }
        if any_fading {
            Some(Duration::from_millis(33))
        } else if any_running_timer {
            Some(Duration::from_millis(100))
        } else {
            None
        }
    }

    fn archive(&mut self, entry: NoticeEntry) {
        if self.config.max_history == 0 {
            return;
        }
        while self.history.len() >= self.config.max_history {
            self.history.pop_front();
        }
        self.history.push_back(entry);
    }
}

/// Action event produced by user interaction with a rendered notice widget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoticeUiEvent {
    pub notice_id: u64,
    pub action: NoticeActionKind,
}

/// Result of rendering the floating non-intrusive toast stack for a single frame.
#[derive(Debug, Clone, Default)]
pub struct NoticeRenderOutput {
    /// Action button clicks triggered this frame (dismissals are already applied to `queue`).
    pub events: Vec<NoticeUiEvent>,
    /// Number of toast cards rendered this frame.
    pub rendered_count: usize,
    /// `true` when the renderer scheduled a follow-up repaint for fades or TTL countdowns.
    pub needs_repaint: bool,
}

/// Renders the floating non-intrusive toast stack using the active `egui` theme palette.
///
/// Automatically ticks expirations at `now`, pauses countdowns on hover, renders smooth
/// fade-in/fade-out cards in [`Order::Foreground`], and schedules repaints only while
/// animations or TTL countdowns are active.
pub fn show_toasts(ctx: &egui::Context, queue: &mut NoticeQueue, now: f64) -> NoticeRenderOutput {
    let p = palette::for_dark(ctx.global_style().visuals.dark_mode);
    show_toasts_with_palette(ctx, queue, now, p)
}

/// Renders the floating non-intrusive toast stack with an explicit [`Palette`].
pub fn show_toasts_with_palette(
    ctx: &egui::Context,
    queue: &mut NoticeQueue,
    now: f64,
    p: &Palette,
) -> NoticeRenderOutput {
    queue.tick(now);
    let mut output = NoticeRenderOutput::default();
    if queue.is_empty() {
        return output;
    }

    let anchor = queue.config.anchor;
    let margin = queue.config.margin;
    let card_width = queue
        .config
        .card_width
        .min((ctx.content_rect().width() - margin.x * 2.0).max(220.0));
    let (align, offset) = anchor.to_align2_and_offset(margin);
    let overflow = queue.overflow_count();

    let mut dismiss_ids: Vec<u64> = Vec::new();
    let mut toggle_expand_ids: Vec<u64> = Vec::new();
    let mut hover_updates: Vec<(u64, bool)> = Vec::new();
    let mut clear_all_clicked = false;

    {
        let visible = queue.visible();
        egui::Area::new(Id::new("skystrike-ff-notices-stack"))
            .anchor(align, offset)
            .order(Order::Foreground)
            .movable(false)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_width(card_width);
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);

                for &entry in &visible {
                    let id = entry.id;
                    let card = render_toast_card(ui, entry, now, p, card_width);
                    output.rendered_count += 1;
                    if card.hovered != entry.hovered {
                        hover_updates.push((id, card.hovered));
                    }
                    if card.dismiss_clicked {
                        dismiss_ids.push(id);
                    }
                    if card.toggle_expand_clicked {
                        toggle_expand_ids.push(id);
                    }
                    for kind in card.triggered_actions {
                        if kind == NoticeActionKind::Dismiss {
                            dismiss_ids.push(id);
                        }
                        output.events.push(NoticeUiEvent {
                            notice_id: id,
                            action: kind,
                        });
                    }
                }

                if overflow > 0 {
                    egui::Frame::new()
                        .fill(p.panel)
                        .stroke(Stroke::new(1.0, p.border))
                        .inner_margin(Margin::symmetric(10, 6))
                        .corner_radius(CornerRadius::same(8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "+{overflow} more notice{}",
                                        if overflow == 1 { "" } else { "s" }
                                    ))
                                    .font(font_body(12.0))
                                    .color(p.weak_text),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Clear all")
                                                    .font(font_semibold(11.5))
                                                    .color(p.text_secondary),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        clear_all_clicked = true;
                                    }
                                });
                            });
                        });
                }
            });
    }

    for (id, hovered) in hover_updates {
        queue.set_hovered(id, hovered, now);
    }
    for id in toggle_expand_ids {
        queue.toggle_expanded(id);
    }
    for id in dismiss_ids {
        queue.dismiss(id);
    }
    if clear_all_clicked {
        queue.clear_active();
    }

    if let Some(delay) = queue.next_repaint_delay(now) {
        ctx.request_repaint_after(delay);
        output.needs_repaint = true;
    }

    output
}

struct ToastCardInteraction {
    hovered: bool,
    dismiss_clicked: bool,
    toggle_expand_clicked: bool,
    triggered_actions: Vec<NoticeActionKind>,
}

fn render_toast_card(
    ui: &mut Ui,
    entry: &NoticeEntry,
    now: f64,
    p: &Palette,
    card_width: f32,
) -> ToastCardInteraction {
    let alpha = entry.fade_alpha(now);
    let accent = scale_alpha(entry.severity.accent_color(p), alpha);
    let bg = scale_alpha(p.surface, alpha);
    let border = scale_alpha(
        if entry.severity == NoticeSeverity::Error {
            entry.severity.accent_color(p)
        } else {
            p.border
        },
        alpha
            * if entry.severity == NoticeSeverity::Error {
                0.7
            } else {
                1.0
            },
    );
    let text_primary = scale_alpha(p.text, alpha);
    let text_secondary = scale_alpha(p.text_secondary, alpha);
    let text_weak = scale_alpha(p.weak_text, alpha);

    let mut dismiss_clicked = false;
    let mut toggle_expand_clicked = false;
    let mut triggered_actions = Vec::new();
    let has_details = entry.notice.has_details();

    let frame_resp = egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .inner_margin(Margin {
            left: 14,
            right: 12,
            top: 10,
            bottom: 10,
        })
        .corner_radius(CornerRadius::same(10))
        .show(ui, |ui| {
            ui.set_width((card_width - 26.0).max(180.0));
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);

            // Top row: severity dot + 40-char short line + optional repeat count + controls.
            ui.horizontal(|ui| {
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.5, accent);

                ui.label(
                    RichText::new(&entry.notice.short)
                        .font(font_semibold(13.0))
                        .color(text_primary),
                );

                if entry.repeat_count > 1 {
                    egui::Frame::new()
                        .fill(scale_alpha(entry.severity.soft_tint(p), alpha))
                        .inner_margin(Margin::symmetric(5, 1))
                        .corner_radius(CornerRadius::same(6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("x{}", entry.repeat_count))
                                    .font(font_mono(10.5))
                                    .color(accent),
                            );
                        });
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if entry.dismissible
                        && ui
                            .add(
                                egui::Button::new(
                                    RichText::new("×")
                                        .font(font_semibold(14.0))
                                        .color(text_weak),
                                )
                                .frame(false),
                            )
                            .on_hover_text("Dismiss notice")
                            .clicked()
                    {
                        dismiss_clicked = true;
                    }

                    if has_details {
                        let toggle_label = if entry.expanded { "Less" } else { "Details" };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(toggle_label)
                                        .font(font_body(11.5))
                                        .color(text_weak),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            toggle_expand_clicked = true;
                        }
                    }
                });
            });

            // Body: full diagnostic / actionable text when expanded (or for error notices).
            if has_details && (entry.expanded || entry.severity == NoticeSeverity::Error) {
                ui.label(
                    RichText::new(&entry.notice.full)
                        .font(font_body(12.0))
                        .color(text_secondary),
                );
            }

            // Action row.
            if !entry.actions.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                    for (idx, action) in entry.actions.iter().enumerate() {
                        let primary = idx == 0 && action.kind != NoticeActionKind::Dismiss;
                        let btn_fill = if primary {
                            scale_alpha(entry.severity.soft_tint(p), alpha)
                        } else {
                            scale_alpha(p.control, alpha)
                        };
                        let btn_color = if primary { accent } else { text_primary };
                        let btn = egui::Button::new(
                            RichText::new(&action.label)
                                .font(font_semibold(11.5))
                                .color(btn_color),
                        )
                        .fill(btn_fill)
                        .stroke(Stroke::new(1.0, scale_alpha(p.border, alpha)))
                        .corner_radius(CornerRadius::same(6));
                        if ui.add(btn).clicked() {
                            triggered_actions.push(action.kind.clone());
                        }
                    }
                });
            }

            // Subtle auto-dismiss TTL bar at the bottom edge of non-sticky toasts.
            if let Some(frac) = entry.remaining_fraction(now) {
                let (bar_rect, _) = ui.allocate_exact_size(
                    Vec2::new(ui.available_width().max(24.0), 2.5),
                    Sense::hover(),
                );
                let track = scale_alpha(p.control, alpha * 0.75);
                ui.painter()
                    .rect_filled(bar_rect, CornerRadius::same(2), track);
                let fill_w = (bar_rect.width() * frac).max(0.0);
                if fill_w > 0.5 {
                    let fill_rect =
                        Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
                    ui.painter()
                        .rect_filled(fill_rect, CornerRadius::same(2), accent);
                }
            }
        });

    // Left vertical severity accent bar painted inside the card border.
    let card_rect = frame_resp.response.rect;
    let strip = Rect::from_min_max(
        egui::pos2(card_rect.left() + 3.0, card_rect.top() + 7.0),
        egui::pos2(card_rect.left() + 6.0, card_rect.bottom() - 7.0),
    );
    if strip.height() > 2.0 {
        ui.painter()
            .rect_filled(strip, CornerRadius::same(2), accent);
    }

    let hovered = frame_resp.response.hovered() || ui.rect_contains_pointer(card_rect);

    ToastCardInteraction {
        hovered,
        dismiss_clicked,
        toggle_expand_clicked,
        triggered_actions,
    }
}

/// Renders the compact 40-character companion status pill inline inside a HUD header or bar.
///
/// Hovering the pill reveals [`CompanionNotice::full`] in a non-intrusive tooltip.
pub fn show_status_pill(
    ui: &mut Ui,
    notice: &CompanionNotice,
    severity: NoticeSeverity,
    p: &Palette,
) -> egui::Response {
    let accent = severity.accent_color(p);
    let inner = egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .inner_margin(Margin::symmetric(10, 5))
        .corner_radius(CornerRadius::same(14))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.5, accent);
                ui.label(
                    RichText::new(&notice.short)
                        .font(font_semibold(12.5))
                        .color(p.text),
                );
            });
        });

    let resp = inner.response.interact(Sense::click());
    if !notice.full.is_empty() {
        resp.on_hover_text(&notice.full)
    } else {
        resp
    }
}

/// Renders a single non-intrusive inline status banner (mirroring Freefall's popover
/// `shortcutNotice` and `updateNotice` rows).
pub fn show_inline_banner(ui: &mut Ui, entry: &NoticeEntry, p: &Palette) -> Vec<NoticeUiEvent> {
    let mut events = Vec::new();
    let accent = entry.severity.accent_color(p);

    egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .inner_margin(Margin::symmetric(10, 7))
        .corner_radius(CornerRadius::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.5, accent);

                let text = if entry.notice.full.is_empty() {
                    &entry.notice.short
                } else {
                    &entry.notice.full
                };
                ui.label(
                    RichText::new(text)
                        .font(font_body(12.0))
                        .color(p.text_secondary),
                );

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    for action in entry.actions.iter().rev() {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(&action.label)
                                        .font(font_semibold(11.5))
                                        .color(accent),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            events.push(NoticeUiEvent {
                                notice_id: entry.id,
                                action: action.kind.clone(),
                            });
                        }
                    }
                });
            });
        });

    events
}

fn normalize_single_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if is_newline(ch) || ch == ' ' {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

fn is_newline(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
    )
}

fn scale_alpha(color: Color32, alpha: f32) -> Color32 {
    let a = ((f32::from(color.a())) * alpha.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use egui::{Pos2, RawInput};

    #[test]
    fn short_lines_fit_the_overlay_and_never_cut_a_word() {
        let long = "Task failed: ProviderError: HTTP 429 from generativelanguage.googleapis.com: RESOURCE_EXHAUSTED";
        let fit = CompanionNotice::fit(long);
        assert!(fit.chars().count() <= 40);
        assert_eq!(fit, "Task failed: ProviderError: HTTP 429…");

        assert_eq!(
            CompanionNotice::fit("Blocked for safety"),
            "Blocked for safety"
        );
        assert_eq!(
            CompanionNotice::fit("two\nlines   and  spaces"),
            "two lines and spaces"
        );
        assert_eq!(CompanionNotice::fit(&"x".repeat(60)).chars().count(), 40);
        assert_eq!(
            CompanionNotice::fit("Stopped because the window closed, and then something else"),
            "Stopped because the window closed, and…"
        );
        assert_eq!(
            CompanionNotice::fit("Stopped because the window had closed, then more"),
            "Stopped because the window had closed…"
        );
        assert_eq!(CompanionNotice::fit_limit("hello world", 0), "");
        assert_eq!(CompanionNotice::fit_limit("hello world", 1), "…");
        assert_eq!(
            CompanionNotice::fit("cafe\u{0301}—".repeat(12).as_str())
                .chars()
                .count(),
            40
        );
    }

    #[test]
    fn every_error_says_what_happened_in_forty_characters() {
        let long = "detail ".repeat(30);
        let codes = [
            "timeout",
            "stuck",
            "max_turns",
            "unverified",
            "instant",
            "insert",
            "agent_acting",
            "acting_lock",
            "audio",
            "audio_busy",
            "audio_empty",
            "capture_start",
            "task",
            "error",
            "something_new",
        ];
        for code in codes {
            let n = CompanionNotice::error(code, &long);
            assert!(
                n.short.chars().count() <= CompanionNotice::LIMIT,
                "{code}: {}",
                n.short
            );
            assert!(!n.short.is_empty());
            assert_eq!(n.full, long.trim());
        }
    }

    #[test]
    fn long_model_error_gets_plain_line_and_card_keeps_reason() {
        let quota = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached for requests";
        assert_eq!(
            CompanionNotice::error("task", quota).short,
            "The model is busy or out of quota"
        );

        let key = "Task failed: ProviderError: HTTP 401 from api.example.com: invalid api key provided [redacted]";
        let n = CompanionNotice::error("task", key);
        assert_eq!(n.short, "The model refused the key");
        assert_eq!(n.full, format!("{key}. {KEY_STEP}"));

        let slow = "Task failed: ProviderError: the Codex turn took longer than 120 s, so it was stopped by SkyStrike";
        assert_eq!(
            CompanionNotice::error("task", slow).short,
            "The model took too long"
        );
    }

    #[test]
    fn retype_stop_says_so_and_card_keeps_reason() {
        let retype = "Stopped: the same text was typed in 2 turns in a row without finishing the task, so it was not typed a third time (the field may now hold it twice). Check the field.";
        let n = CompanionNotice::error("stuck", retype);
        assert_eq!(n.short, "Typed the same text again, so I stopped");
        assert!(n.short.chars().count() <= CompanionNotice::LIMIT);
        assert_eq!(n.full, retype);

        let other = "Stopped: the same actions kept repeating without progress";
        assert_eq!(
            CompanionNotice::error("stuck", other).short,
            "Stuck on the same step, so I stopped"
        );
    }

    #[test]
    fn model_failure_says_what_to_do_next_without_duplicating() {
        let quota = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached";
        assert_eq!(
            CompanionNotice::error("task", quota).full,
            format!("{quota}. {QUOTA_STEP}")
        );

        let net = "Task failed: ConnectError: could not connect to api.example.com";
        let net_notice = CompanionNotice::error("task", net);
        assert!(net_notice.full.ends_with(NETWORK_STEP));

        let brain = "Model call failed (gemini): Wait a minute or pick another model. (the model call failed after one retry: HTTP 429)";
        assert_eq!(CompanionNotice::error("task", brain).full, brain);

        assert_eq!(
            CompanionNotice::error("task", "HTTP 401").full,
            format!("HTTP 401. {KEY_STEP}")
        );

        let stopped = "Task exceeded its time limit";
        assert_eq!(CompanionNotice::error("timeout", stopped).full, stopped);
        assert_eq!(
            CompanionNotice::error("task", "Blocked for safety").full,
            "Blocked for safety"
        );
    }

    #[test]
    fn short_error_is_shown_as_it_is() {
        let n = CompanionNotice::error("audio_empty", "No audio: hold the talk keys");
        assert_eq!(n.short, "No audio: hold the talk keys");
        assert_eq!(n.full, n.short);
    }

    #[test]
    fn connection_notices_fit_and_explain() {
        let r = CompanionNotice::reconnecting("The network connection was lost.", 2, 5);
        assert_eq!(r.short, "Lost the brain. Reconnecting");
        assert!(r.short.chars().count() <= 40);
        assert!(r.full.contains("The network connection was lost."));
        assert!(r.full.contains("try 2 of 5"));

        let g = CompanionNotice::gave_up("Could not connect to the server.", 5);
        assert_eq!(g.short, "Can't reach the brain");
        assert!(g.full.contains("after 5 tries"));
        assert!(g.full.contains("Settings > Brain"));

        assert_eq!(CompanionNotice::reconnected().short, "Back online");
    }

    #[test]
    fn live_refused_fits_the_label_for_every_cause() {
        let mut models: Vec<Option<&LocalSpeechModelSpec>> =
            LocalSpeechModelSpec::ALL.iter().map(Some).collect();
        models.push(None);

        for model in models {
            for whisper_server in [true, false] {
                let n = CompanionNotice::live_refused_for_spec(model, whisper_server);
                assert!(n.short.ends_with(": Live is off"), "{}", n.short);
                assert!(
                    n.short.chars().count() <= CompanionNotice::LIMIT,
                    "{} ({})",
                    n.short,
                    n.short.chars().count()
                );
                assert!(n.full.starts_with("To use Live, "), "{}", n.full);
                assert!(
                    n.full.chars().count() <= 200,
                    "{}: {}",
                    n.full.chars().count(),
                    n.full
                );
                if let Some(m) = model {
                    assert!(n.short.starts_with(m.name));
                    assert!(n.full.contains("choose Cloud"));
                }
            }
        }
    }

    #[test]
    fn reconnect_policy_backs_off_then_stops() {
        let p = ReconnectPolicy::default();
        let delays: Vec<f64> = (1..=5).filter_map(|a| p.delay_before(a)).collect();
        assert_eq!(delays, vec![0.5, 1.0, 2.0, 4.0, 8.0]);
        assert_eq!(p.delay_before(0), None);
        assert_eq!(p.delay_before(6), None);
        assert_eq!(p.tries(), 5);
        assert!((p.total_backoff_secs() - 15.5).abs() < 1e-9);
    }

    #[test]
    fn reconnect_tracker_handles_retries_give_up_and_recovery() {
        let mut tracker = ReconnectTracker::new(ReconnectPolicy::new(vec![0.5, 1.0]));
        assert_eq!(tracker.on_reconnected(), None);

        let step1 = tracker.on_disconnect("socket closed");
        assert!(matches!(
            step1,
            ReconnectStep::Retry {
                attempt: 1,
                total: 2,
                delay_secs,
                ..
            } if (delay_secs - 0.5).abs() < 1e-9
        ));
        assert_eq!(tracker.attempt(), 1);

        let step2 = tracker.on_disconnect("socket closed");
        assert!(matches!(
            step2,
            ReconnectStep::Retry {
                attempt: 2,
                total: 2,
                delay_secs,
                ..
            } if (delay_secs - 1.0).abs() < 1e-9
        ));

        let step3 = tracker.on_disconnect("socket closed");
        assert!(matches!(step3, ReconnectStep::GaveUp { tries: 2, .. }));
        assert_eq!(tracker.attempt(), 0);

        // Recovery after a single drop emits Back online.
        let _ = tracker.on_disconnect("timeout");
        let back = tracker
            .on_reconnected()
            .expect("expected reconnected notice");
        assert_eq!(back, CompanionNotice::reconnected());
        assert_eq!(tracker.attempt(), 0);
        assert_eq!(tracker.on_reconnected(), None);
    }

    #[test]
    fn queue_deduplicates_coalesces_and_replaces_connection_notices() {
        let mut q = NoticeQueue::default();

        let id1 = q.push_error("audio_empty", "No audio: hold the talk keys", 1.0);
        let id2 = q.push_error("audio_empty", "No audio: hold the talk keys", 2.0);
        assert_eq!(id1, id2);
        assert_eq!(q.active_len(), 1);
        assert_eq!(q.get(id1).unwrap().repeat_count, 2);

        let c1 = q.push_reconnecting("network down", 1, 5, 3.0);
        let c2 = q.push_reconnecting("network down", 2, 5, 4.0);
        assert_eq!(c1, c2);
        assert_eq!(q.active_len(), 2);
        assert!(q.get(c1).unwrap().notice.full.contains("try 2 of 5"));

        let c3 = q.push_reconnected(5.0);
        assert_eq!(c1, c3);
        assert_eq!(q.get(c3).unwrap().severity, NoticeSeverity::Success);
        assert_eq!(q.get(c3).unwrap().notice.short, "Back online");
    }

    #[test]
    fn queue_hover_pauses_expiry_and_archives_to_bounded_history() {
        let mut q = NoticeQueue::new(NoticeQueueConfig {
            max_history: 2,
            info_ttl_secs: 2.0,
            ..Default::default()
        });

        let id = q.push(
            CompanionNotice::new("Saved", "Saved settings"),
            NoticeSeverity::Info,
            10.0,
        );
        assert_eq!(q.tick(11.0), 0);

        // Hover pauses timer with ~1.0s left.
        q.set_hovered(id, true, 11.0);
        assert_eq!(q.tick(20.0), 0);
        assert_eq!(q.active_len(), 1);

        // Unhover resumes with remaining 1.0s -> expires at 21.0s.
        q.set_hovered(id, false, 20.0);
        assert_eq!(q.tick(20.5), 0);
        assert_eq!(q.tick(21.1), 1);
        assert!(q.is_empty());
        assert_eq!(q.history().len(), 1);

        // Fill history past max_history=2.
        let a = q.push(CompanionNotice::new("A", "A"), NoticeSeverity::Info, 30.0);
        let b = q.push(CompanionNotice::new("B", "B"), NoticeSeverity::Info, 30.0);
        assert!(q.dismiss(a));
        assert!(q.dismiss(b));
        assert_eq!(q.history().len(), 2);
        assert_eq!(q.history()[0].notice.short, "A");
        assert_eq!(q.history()[1].notice.short, "B");
    }

    #[test]
    fn queue_respects_max_visible_and_sticky_notices() {
        let mut q = NoticeQueue::new(NoticeQueueConfig {
            max_visible: 2,
            ..Default::default()
        });

        let sticky = q.push_gave_up("connection refused", 5, 0.0);
        let _n1 = q.push(
            CompanionNotice::new("One", "One"),
            NoticeSeverity::Info,
            1.0,
        );
        let _n2 = q.push(
            CompanionNotice::new("Two", "Two"),
            NoticeSeverity::Info,
            2.0,
        );
        assert_eq!(q.visible().len(), 2);
        assert_eq!(q.overflow_count(), 1);

        // Non-sticky notices expire at t=20; sticky remains.
        assert_eq!(q.tick(20.0), 2);
        assert_eq!(q.active_len(), 1);
        assert!(q.get(sticky).is_some());
        assert_eq!(
            q.active_pill().map(|(n, s)| (n.short.as_str(), s)),
            Some(("Can't reach the brain", NoticeSeverity::Error))
        );
    }

    #[test]
    fn fade_alpha_ramps_in_and_out_smoothly() {
        let mut q = NoticeQueue::new(NoticeQueueConfig {
            info_ttl_secs: 4.0,
            ..Default::default()
        });
        let id = q.push(
            CompanionNotice::new("Hi", "Hello"),
            NoticeSeverity::Info,
            10.0,
        );
        let entry = q.get(id).unwrap();

        assert!(entry.fade_alpha(10.0) < 0.05);
        assert!(entry.fade_alpha(10.09) > 0.3 && entry.fade_alpha(10.09) < 0.7);
        assert!((entry.fade_alpha(12.0) - 1.0).abs() < 1e-4);
        assert!(entry.fade_alpha(13.85) < 0.6);
        assert!(entry.fade_alpha(14.0) <= 0.01);
    }

    #[test]
    fn egui_renders_toasts_status_pill_and_banners_in_both_themes() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut q = NoticeQueue::default();
        let _ = q.push_error(
            "task",
            "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached",
            1.0,
        );
        let _ = q.push_live_refused(Some("Parakeet v3"), false, 1.2);
        let banner_id = q.push_shortcut_notice("Talk shortcut moved to Right Option.", true, 1.4);
        let _ = q.push_update_notice(
            "SkyStrike 0.4.1 is available.",
            "https://example.com/download",
            1.5,
        );
        let _ = q.push(
            CompanionNotice::new("Extra notice", "Triggers overflow counter"),
            NoticeSeverity::Info,
            1.6,
        );

        let anchors = [
            NoticeAnchor::TopRight,
            NoticeAnchor::BottomRight,
            NoticeAnchor::TopCenter,
            NoticeAnchor::BottomCenter,
        ];

        for dark in [true, false] {
            let p = palette::for_dark(dark);
            for anchor in anchors {
                q.config_mut().anchor = anchor;
                let mut render_out = NoticeRenderOutput::default();
                let mut out = ctx.run_ui(
                    RawInput {
                        screen_rect: Some(Rect::from_min_size(
                            Pos2::ZERO,
                            Vec2::new(1024.0, 720.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        render_out = show_toasts_with_palette(ui.ctx(), &mut q, 2.0, p);
                        if let Some((pill, sev)) = q.active_pill() {
                            let _ = show_status_pill(ui, pill, sev, p);
                        }
                        if let Some(entry) = q.get(banner_id) {
                            let _ = show_inline_banner(ui, entry, p);
                        }
                    },
                );
                out.textures_delta.clear();
                assert_eq!(render_out.rendered_count, DEFAULT_MAX_VISIBLE_TOASTS);
                assert!(render_out.needs_repaint);
                assert!(!out.shapes.is_empty());
            }
        }

        // Empty queue renders zero toasts and schedules zero repaints.
        q.clear_active();
        let mut empty_out = NoticeRenderOutput::default();
        let mut out = ctx.run_ui(RawInput::default(), |ui| {
            empty_out = show_toasts(ui.ctx(), &mut q, 3.0);
        });
        out.textures_delta.clear();
        assert_eq!(empty_out.rendered_count, 0);
        assert!(!empty_out.needs_repaint);
    }
}
