//! Application-wide state, first-model auto-selection, task history bookkeeping,
//! session/brain lifecycle, microphone arrival watchdog, disclosure gating, and
//! zero-leak diagnostic reporting in pure Rust.
//!
//! Clean-room Rust 2024 port of Freefall's:
//! - `AppState.swift` (`Step`, `TaskRecord`, `PendingText`, `TaskBook`,
//!   `ConnectionStatus`, `MenuBarActivity`, `AppState`, `HistoryStore`,
//!   `PermissionsModel`, plus supporting `BrainLaunch`, `BrainLogs`,
//!   `ModelChoice`, `LiveProviders`, `SpeechSettings`, `MicrophoneAudioWatch`,
//!   and `ProcessIdentity` glue)
//! - `AppState+FirstModel.swift` (`pick_first_model_*`, `existing_install`,
//!   `apply_first_model`, `pulled_ollama_models`, `ollama_model_names`, and
//!   `ModelPicksNote` `egui` widget)
//! - `AppState+Report.swift` (`brain_logs_for_report`, `report_facts`,
//!   `diagnostic_report`, `copy_report`, `machine_model`)
//!
//! Every OS/network/UI side effect is expressed through typed [`AppEffect`] values
//! and injectable hooks/stores so the entire application state machine is
//! deterministic, lock-minimal, zero-`unsafe`, and headlessly testable.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use egui::{Color32, FontId, RichText, Ui};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skystrike_core::ff_c_session::Mode as InputMode;
use skystrike_core::ff_companion::{
    AnswerText, AudioInputDevice, CompanionSettings, CompanionState, FlightSpeed, MicrophoneChoice,
    Shortcut, SymbolicHotKeyEntry, SystemShortcuts,
};
use skystrike_core::ff_disclosure::{
    CaptureMode, Consent, RecipientConfig, UNKNOWN_SPEECH_SPEC, base_url as disclosure_base_url,
    decider_spec as disclosure_decider_spec, first_run as disclosure_first_run,
    indicator as disclosure_indicator, is_loopback, menu_bar_title as disclosure_menu_bar_title,
    new_recipients_line as disclosure_new_recipients_line,
    notes_recipient as disclosure_notes_recipient,
    only_voice_leaves as disclosure_only_voice_leaves,
    recipients_with_base_url as disclosure_recipients_with_base_url,
};
use skystrike_core::ff_draw_model::DrawShape;
use skystrike_core::ff_lines_commands::{Parsed, parse_line, unquote};
use skystrike_core::ff_memory_notes::{MemoryPolicy, MemoryStore};
use skystrike_core::ff_model_picks::{ModelPicks, VISION_HINTS};
use skystrike_core::ff_safety_policy::PointerTolerance;
use skystrike_core::ff_seen_cmds::{
    DRIVE_NEEDS_INPUT_MONITORING, InputReadiness, MicrophoneState, Permissions, ReadinessInput,
    ReadinessProblem, ReadinessStatus,
};
use skystrike_providers::ff_accounts::{AccountStatus, AgentCli};
use skystrike_providers::ff_chatgpt_plan::{
    PROVIDER_NAME as CHATGPT_PROVIDER_NAME, SignInProgress, SignInStatus,
};

use crate::ff_notices::{CompanionNotice, LocalSpeechModelSpec, ReconnectPolicy};
use crate::ff_selftest_ui::{
    DEFAULT_LOG_TAIL_BYTES, DiagnosticFacts, DiagnosticLogInput, DiagnosticReport, LastTaskSummary,
    MicrophonePermission, PermissionSnapshot,
};

// ============================================================================
// Constants
// ============================================================================

/// Default WebSocket URL for the local Freefall/SkyStrike brain.
pub const DEFAULT_BRAIN_URL: &str = "ws://127.0.0.1:8765/v1/session";

/// Application version embedded into diagnostic reports.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Spoken voice replies & Live voice output switch (off by default in v0.4.0;
/// answers are written on screen only while `false`).
pub const FREEFALL_VOICE_OUTPUT: bool = false;

/// Fixed test reply line for Settings > Voice and onboarding.
pub const TEST_REPLY_TEXT: &str = "Hi, I'm Freefall. Hold the talk keys and tell me what to do.";

/// Instant dry-run demo command that works before any model key or network call.
pub const INSTANT_DEMO_TEXT: &str = "scroll down";

/// Prompt used for the model-backed first-run dry run.
pub const DEMO_PROMPT_TEXT: &str =
    "Find the most obvious button on screen and say what it does. Dry run: do not change anything.";

/// Short warning shown on the companion pill when microphone PCM stalls.
pub const NO_AUDIO_WARNING: &str = "No microphone audio";

/// Default timeout (seconds) before [`MicrophoneAudioWatch`] warns of a PCM stall.
pub const MICROPHONE_AUDIO_WATCH_DEFAULT_TIMEOUT: f64 = 2.0;

/// Total stall duration (seconds) after which active microphone capture is stopped.
pub const MIC_STOP_AFTER_SECS: f64 = MICROPHONE_AUDIO_WATCH_DEFAULT_TIMEOUT + 10.0;

/// Error shown when a microphone stall ends a Live session.
pub const LIVE_MIC_STOPPED: &str = "Microphone stopped: Live is off";

/// Error shown when a microphone stall ends push-to-talk listening.
pub const TALK_MIC_STOPPED: &str = "Microphone stopped: no sound";

/// Maximum number of finished/stale task records kept in persisted history.
pub const MAX_RETAINED_HISTORY: usize = 200;

/// Scripted provider used during onboarding's pre-disclosure "first look".
pub const FIRST_LOOK_PROVIDER: &str = "Demo";

/// Default Live provider spec when none (or an unsupported vendor) is saved.
pub const DEFAULT_LIVE_PROVIDER: &str = "gemini-live:gemini-live-1";

/// Number of rotated previous brain logs (`brain.1.log .. brain.3.log`) kept.
pub const BRAIN_LOGS_KEPT: usize = 3;

/// Plain-words notice shown whenever the scripted Demo model is active.
pub const DEMO_MODEL_NOTICE: &str = "This is the Demo model. It is a scripted demo: it shows a plan and where it would act, but it never clicks or types. Pick a real model to get work done.";

/// Message shown when auto-start is on for a local URL but no owned brain is running.
pub const OWN_BRAIN_MISSING_NOTE: &str = "The brain Freefall started is not running, so Freefall did not connect. Retry, or to use a brain you started yourself, turn off Start the brain automatically in Settings > Brain.";

/// Default Ollama OpenAI-compatible base URL.
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434/v1";

/// Allowed speech-to-text language codes for `--stt-language` (ISO 639-1; `""` = auto-detect).
pub const STT_LANGUAGES: &[(&str, &str)] = &[
    ("", "Detect automatically"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese (Brazil)"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
];

static NEXT_RECORD_ID: AtomicU64 = AtomicU64::new(1);

fn next_generated_id() -> String {
    let seq = NEXT_RECORD_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("task-{nanos:x}-{seq}")
}

fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

// ============================================================================
// Step, TaskRecord, PendingText, TaskBook & HistoryStore
// ============================================================================

/// Execution status of one step or sidebar task glyph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Done,
    Active,
    Waiting,
    #[default]
    Todo,
    Failed,
}

/// One executed command line and its six latency clocks (ms), for the popover and History.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Step {
    /// Command identifier (`cmd_id`).
    pub id: String,
    /// Raw command DSL line.
    pub line: String,
    /// Plain-words description (e.g. `Typed "Jev"`).
    pub text: String,
    pub status: StepStatus,
    pub ok: bool,
    pub via: String,
    pub see: Option<f64>,
    pub send: Option<f64>,
    pub think: Option<f64>,
    pub act: Option<f64>,
    pub app: Option<f64>,
    pub check: Option<f64>,
    /// Confirmation wait duration (ms) folded inside `act`.
    #[serde(rename = "waitedMs", alias = "waited_ms")]
    pub waited_ms: Option<f64>,
}

impl Default for Step {
    fn default() -> Self {
        Self {
            id: String::new(),
            line: String::new(),
            text: String::new(),
            status: StepStatus::Todo,
            ok: true,
            via: String::new(),
            see: None,
            send: None,
            think: None,
            act: None,
            app: None,
            check: None,
            waited_ms: None,
        }
    }
}

impl Step {
    /// Total elapsed milliseconds across all present clocks.
    pub fn total_ms(&self) -> f64 {
        [
            self.see, self.send, self.think, self.act, self.app, self.check,
        ]
        .into_iter()
        .flatten()
        .sum()
    }

    /// The text this step typed, or `None` for any non-typing step.
    pub fn typed_text(&self) -> Option<String> {
        match parse_step_command(&self.line)? {
            StepCommand::Type(t) | StepCommand::TypeElement { text: t, .. } => Some(t),
            _ => None,
        }
    }

    /// Persisted form of this step for `history.json`: a typed value is stored
    /// only as its Unicode-scalar length (`Typed 12 chars`), never the text.
    pub fn persisted(&self) -> Self {
        let (n, prefix) = match parse_step_command(&self.line) {
            Some(StepCommand::Type(t)) => (t.chars().count(), "type".to_owned()),
            Some(StepCommand::TypeElement { el, text }) => {
                (text.chars().count(), format!("type #{el}"))
            }
            _ => return self.clone(),
        };
        let mut s = self.clone();
        let chars = if n == 1 { "char" } else { "chars" };
        s.line = format!("{prefix} [typed {n} {chars}]");
        s.text = format!("Typed {n} {chars}");
        s
    }

    /// Plain-words description for a command line (`"click 712 116"` -> `"Clicked"`).
    pub fn words(line: &str) -> String {
        let Some(cmd) = parse_step_command(line) else {
            return line.to_owned();
        };
        match cmd {
            StepCommand::Type(t) | StepCommand::TypeElement { text: t, .. } => {
                format!("Typed \"{t}\"")
            }
            StepCommand::Click => "Clicked".to_owned(),
            StepCommand::Double => "Double-clicked".to_owned(),
            StepCommand::Press(keys) => format!("Pressed {}", keys.join("+")),
            StepCommand::Scroll => "Scrolled".to_owned(),
            StepCommand::Drag => "Dragged".to_owned(),
            StepCommand::Move => "Moved".to_owned(),
            StepCommand::Wait(ms) => format!("Waited {ms} ms"),
            StepCommand::Say(t) => format!("Said \"{t}\""),
            StepCommand::Done(t) => {
                if t.is_empty() {
                    "Done".to_owned()
                } else {
                    t
                }
            }
            StepCommand::Inspect => "Looked closer".to_owned(),
            StepCommand::PressElement => "Pressed".to_owned(),
            StepCommand::FocusElement => "Focused".to_owned(),
            StepCommand::Open(name) => format!("Opened {name}"),
            StepCommand::Point(label) => {
                if label.is_empty() {
                    "Pointed".to_owned()
                } else {
                    format!("Pointed at \"{label}\"")
                }
            }
            StepCommand::Draw { shape, step, text } => {
                draw_words_done(shape, step, text.as_deref())
            }
            StepCommand::ClearInk => "Cleared the drawings".to_owned(),
            StepCommand::Other => line.to_owned(),
        }
    }
}

/// Minimal parsed command view used by [`Step::typed_text`], [`Step::persisted`],
/// and [`Step::words`] without requiring a live accessibility element table.
#[derive(Debug, Clone, PartialEq, Eq)]
enum StepCommand {
    Type(String),
    TypeElement {
        el: i64,
        text: String,
    },
    Click,
    Double,
    Press(Vec<String>),
    Scroll,
    Drag,
    Move,
    Wait(i64),
    Say(String),
    Done(String),
    Inspect,
    PressElement,
    FocusElement,
    Open(String),
    Point(String),
    Draw {
        shape: DrawShape,
        step: Option<u32>,
        text: Option<String>,
    },
    ClearInk,
    Other,
}

fn draw_words_done(shape: DrawShape, step: Option<u32>, text: Option<&str>) -> String {
    let what = match shape {
        DrawShape::Box | DrawShape::Highlight => "Highlighted".to_owned(),
        DrawShape::Circle | DrawShape::Ellipse => "Circled".to_owned(),
        DrawShape::Line => "Drew a line".to_owned(),
        DrawShape::Arrow => "Drew an arrow".to_owned(),
        DrawShape::Stroke | DrawShape::Pen => "Drew".to_owned(),
        DrawShape::Marker => "Marked".to_owned(),
        DrawShape::Step => format!("Showed step {}", step.unwrap_or(1)),
        DrawShape::Label | DrawShape::Text => "Labelled".to_owned(),
        DrawShape::Card => "Showed a note".to_owned(),
        DrawShape::Erase => return "Erased a drawing".to_owned(),
        DrawShape::Answer => return "Answered".to_owned(),
    };
    if let Some(t) = text
        && !t.is_empty()
        && shape != DrawShape::Card
    {
        let prefix: String = t.chars().take(40).collect();
        return format!("{what} \"{prefix}\"");
    }
    what
}

fn parse_element_id_prefix(rest: &str) -> Option<(i64, &str)> {
    let after_hash = rest.trim_start().strip_prefix('#')?;
    let digit_end = after_hash
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after_hash.len());
    if digit_end == 0 {
        return None;
    }
    let id = after_hash[..digit_end].parse::<i64>().ok()?;
    Some((id, after_hash[digit_end..].trim()))
}

fn extract_quoted_tail(raw: &str) -> Option<String> {
    let trimmed = raw.trim().strip_prefix(':').unwrap_or(raw.trim()).trim();
    if trimmed.is_empty() {
        return None;
    }
    let first = trimmed.chars().next()?;
    if matches!(first, '"' | '\'' | '“' | '‘') {
        Some(unquote(trimmed))
    } else {
        Some(trimmed.to_owned())
    }
}

fn parse_step_command(line: &str) -> Option<StepCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Handle clear / ink clear and element-targeted commands directly so they
    // work even when no live accessibility element table is attached.
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let raw_verb = parts.next()?.trim_matches('`');
    let rest = parts.next().unwrap_or("").trim();

    if raw_verb.eq_ignore_ascii_case("clear")
        || (raw_verb.eq_ignore_ascii_case("ink") && rest.eq_ignore_ascii_case("clear"))
    {
        return Some(StepCommand::ClearInk);
    }

    if rest.starts_with('#')
        && let Some((el, tail)) = parse_element_id_prefix(rest)
    {
        if raw_verb.eq_ignore_ascii_case("type") || raw_verb.eq_ignore_ascii_case("write") {
            let text = extract_quoted_tail(tail)?;
            return if text.is_empty() {
                None
            } else {
                Some(StepCommand::TypeElement { el, text })
            };
        }
        if raw_verb.eq_ignore_ascii_case("press") || raw_verb.eq_ignore_ascii_case("click") {
            return Some(StepCommand::PressElement);
        }
        if raw_verb.eq_ignore_ascii_case("focus") {
            return Some(StepCommand::FocusElement);
        }
        if raw_verb.eq_ignore_ascii_case("point") {
            return Some(StepCommand::Point(
                extract_quoted_tail(tail).unwrap_or_default(),
            ));
        }
    }

    // Delegate everything else to the canonical Freefall line grammar parser.
    let Parsed::Command(cmd) = parse_line(trimmed, None, None, 0, None, false)? else {
        return None;
    };

    match cmd.verb.as_str() {
        "type" => Some(StepCommand::Type(
            cmd.str_arg("text").unwrap_or("").to_owned(),
        )),
        "el_type" => Some(StepCommand::TypeElement {
            el: cmd.int("el"),
            text: cmd.str_arg("text").unwrap_or("").to_owned(),
        }),
        "click" => Some(StepCommand::Click),
        "double" => Some(StepCommand::Double),
        "press" => {
            let keys = cmd
                .args
                .get("keys")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            Some(StepCommand::Press(keys))
        }
        "scroll" => Some(StepCommand::Scroll),
        "drag" => Some(StepCommand::Drag),
        "move" => Some(StepCommand::Move),
        "wait" => Some(StepCommand::Wait(cmd.int("ms"))),
        "say" => Some(StepCommand::Say(
            cmd.str_arg("text").unwrap_or("").to_owned(),
        )),
        "done" => Some(StepCommand::Done(
            cmd.str_arg("text").unwrap_or("").to_owned(),
        )),
        "inspect" => Some(StepCommand::Inspect),
        "el_press" => Some(StepCommand::PressElement),
        "el_focus" => Some(StepCommand::FocusElement),
        "open" => Some(StepCommand::Open(
            cmd.str_arg("text").unwrap_or("").to_owned(),
        )),
        "point_at" | "el_point" => Some(StepCommand::Point(
            cmd.str_arg("label").unwrap_or("").to_owned(),
        )),
        "point" => Some(StepCommand::Point(
            cmd.str_arg("text").unwrap_or("").to_owned(),
        )),
        "clear" => Some(StepCommand::ClearInk),
        other => {
            if let Some(shape) = DrawShape::from_verb_or_alias(other) {
                let step = cmd
                    .args
                    .get("step")
                    .and_then(|v| v.as_i64())
                    .and_then(|n| u32::try_from(n).ok());
                let text = cmd
                    .str_arg("text")
                    .or_else(|| cmd.str_arg("label"))
                    .map(str::to_owned);
                Some(StepCommand::Draw { shape, step, text })
            } else {
                Some(StepCommand::Other)
            }
        }
    }
}

/// One recorded task run stored in history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TaskRecord {
    /// App-assigned unique ID (older history files may hold raw brain task IDs).
    pub id: String,
    /// `"<brain session>/<task id>"`: uniquely scopes brain-numbered task IDs to one run.
    pub run: Option<String>,
    pub title: String,
    /// `"active"` | `"queued"` | `"done"` | `"stopped"` | `"interrupted"`.
    pub state: String,
    /// Start timestamp in Unix epoch seconds.
    pub started: f64,
    /// End timestamp in Unix epoch seconds (`None` while running).
    pub ended: Option<f64>,
    pub mode: String,
    pub notes: Vec<String>,
    pub steps: Vec<Step>,
}

impl Default for TaskRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            run: None,
            title: String::new(),
            state: "done".to_owned(),
            started: 0.0,
            ended: None,
            mode: InputMode::Background.as_str().to_owned(),
            notes: Vec::new(),
            steps: Vec::new(),
        }
    }
}

impl TaskRecord {
    /// Elapsed duration in seconds as of `now_secs` (or at `ended` if finished).
    pub fn duration(&self, now_secs: f64) -> f64 {
        (self.ended.unwrap_or(now_secs) - self.started).max(0.0)
    }

    /// True when the task completed cleanly (`state == "done"`).
    pub fn landed(&self) -> bool {
        self.state == "done"
    }

    /// Maps the task state to its sidebar glyph status and accessible label.
    pub fn history_status(&self) -> (StepStatus, &'static str) {
        match self.state.as_str() {
            "active" => (StepStatus::Active, "In progress"),
            "queued" => (StepStatus::Todo, "Queued"),
            "done" => (StepStatus::Done, "Completed"),
            "stopped" => (StepStatus::Failed, "Stopped"),
            "interrupted" => (StepStatus::Failed, "Interrupted"),
            _ => (StepStatus::Todo, "Unknown status"),
        }
    }

    /// What `history.json` and Copy log keep of this record:
    /// - Typed steps keep only their length (`Typed N chars`), never the text.
    /// - Values typed by those steps (>= 3 Unicode scalars) are scrubbed from
    ///   notes and other steps (e.g. a `done` or `say` quoting typed text).
    /// - A request title that was itself typing (`type hello world`) matching a
    ///   typed step becomes `type [typed 11 chars]`.
    pub fn persisted(&self) -> Self {
        let mut typed: Vec<String> = Vec::new();
        let mut step_redactions: Vec<Option<(usize, Option<i64>)>> =
            Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            match parse_step_command(&s.line) {
                Some(StepCommand::Type(t)) => {
                    step_redactions.push(Some((t.chars().count(), None)));
                    typed.push(t);
                }
                Some(StepCommand::TypeElement { el, text }) => {
                    step_redactions.push(Some((text.chars().count(), Some(el))));
                    typed.push(text);
                }
                _ => step_redactions.push(None),
            }
        }
        let mut scrub_entries: Vec<(&str, usize)> = typed
            .iter()
            .filter_map(|v| {
                let len = v.chars().count();
                (len >= 3).then_some((v.as_str(), len))
            })
            .collect();
        scrub_entries.sort_by_key(|&(_, len)| Reverse(len));
        let scrub_pairs: Vec<(&str, String)> = scrub_entries
            .into_iter()
            .map(|(v, len)| (v, format!("[typed {len} chars]")))
            .collect();
        let scrub_with = |input: &str| -> String {
            let mut acc = input.to_owned();
            for (value, tag) in &scrub_pairs {
                if acc.contains(*value) {
                    acc = acc.replace(*value, tag);
                }
            }
            acc
        };
        let steps = self
            .steps
            .iter()
            .zip(step_redactions)
            .map(|(s, redaction)| {
                let mut kept = s.clone();
                if let Some((n, el)) = redaction {
                    let chars = if n == 1 { "char" } else { "chars" };
                    kept.line = match el {
                        Some(el) => format!("type #{el} [typed {n} {chars}]"),
                        None => format!("type [typed {n} {chars}]"),
                    };
                    kept.text = format!("Typed {n} {chars}");
                } else if !scrub_pairs.is_empty() {
                    kept.line = scrub_with(&s.line);
                    kept.text = scrub_with(&s.text);
                }
                kept
            })
            .collect();
        let notes = if scrub_pairs.is_empty() {
            self.notes.clone()
        } else {
            self.notes.iter().map(|n| scrub_with(n)).collect()
        };
        let title = if let Some(value) = Self::typed_request(&self.title)
            && typed.iter().any(|t| t == &value)
        {
            let head = self.title.trim().split(' ').next().unwrap_or("type");
            format!("{head} {}", Self::length(&value))
        } else {
            self.title.clone()
        };
        Self {
            id: self.id.clone(),
            run: self.run.clone(),
            title,
            state: self.state.clone(),
            started: self.started,
            ended: self.ended,
            mode: self.mode.clone(),
            notes,
            steps,
        }
    }

    /// True when the title was redacted to a length placeholder (Replay has nothing to run).
    pub fn title_is_redacted(&self) -> bool {
        self.title.contains("[typed ")
    }

    /// Formats the redaction placeholder for `value` using Unicode scalar length.
    pub fn length(value: &str) -> String {
        let n = value.chars().count();
        format!("[typed {n} {}]", if n == 1 { "char" } else { "chars" })
    }

    /// Extracts `X` from `type X` / `write X` (with optional straight or curly quotes).
    pub fn typed_request(title: &str) -> Option<String> {
        let trimmed = title.trim();
        let (verb, rest_raw) = trimmed.split_once(' ')?;

        if !verb.eq_ignore_ascii_case("type") && !verb.eq_ignore_ascii_case("write") {
            return None;
        }
        let mut chars = rest_raw.chars();
        let rest = if let (Some(first), Some(last)) = (chars.next(), chars.next_back())
            && matches!(first, '"' | '\'' | '“' | '‘')
            && matches!(last, '"' | '\'' | '”' | '’')
        {
            chars.as_str()
        } else {
            rest_raw
        };
        if rest.is_empty() {
            None
        } else {
            Some(rest.to_owned())
        }
    }

    /// Replaces every value of 3 or more Unicode scalars (longest first) with its length tag.
    pub fn scrub(s: &str, values: &[String]) -> String {
        let mut ordered: Vec<(&str, usize)> = values
            .iter()
            .filter_map(|v| {
                let len = v.chars().count();
                (len >= 3).then_some((v.as_str(), len))
            })
            .collect();
        if ordered.is_empty() {
            return s.to_owned();
        }
        ordered.sort_by_key(|&(_, len)| Reverse(len));
        let mut acc = s.to_owned();
        for (value, len) in ordered {
            if acc.contains(value) {
                let tag = format!("[typed {len} chars]");
                acc = acc.replace(value, &tag);
            }
        }
        acc
    }
}

/// A request queued while waiting for the brain to connect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingText {
    pub text: String,
    pub replay: bool,
}

impl PendingText {
    pub fn new(text: impl Into<String>, replay: bool) -> Self {
        Self {
            text: text.into(),
            replay,
        }
    }
}

impl From<&str> for PendingText {
    fn from(value: &str) -> Self {
        Self::new(value, false)
    }
}

impl From<String> for PendingText {
    fn from(value: String) -> Self {
        Self::new(value, false)
    }
}

/// Wire payload for `task.updated`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskUpdated {
    pub task_id: String,
    pub title: String,
    pub state: String,
    pub notes: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub started_by_user: bool,
}

fn default_true() -> bool {
    true
}

fn run_matches_session(run: Option<&str>, session: Option<&str>) -> bool {
    let Some(r) = run else {
        return false;
    };
    let s = session.unwrap_or("");
    r.strip_prefix(s).is_some_and(|rest| rest.starts_with('/'))
}

fn run_matches_task(run: Option<&str>, session: Option<&str>, task_id: &str) -> bool {
    let Some(r) = run else {
        return false;
    };
    let s = session.unwrap_or("");
    r.strip_prefix(s)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|rest| rest == task_id)
}

/// History bookkeeping: brain events land strictly on the record of their own session run.
pub struct TaskBook;

impl TaskBook {
    /// Builds the run-scoped key `"<session>/<task>"`.
    pub fn run(session: Option<&str>, task: &str) -> String {
        format!("{}/{task}", session.unwrap_or(""))
    }

    /// Applies a `task.updated` event, inserting a new record (fresh ID, start time,
    /// and mode) on first sight even when an older run used the same task ID.
    pub fn update(
        update: &TaskUpdated,
        session: Option<&str>,
        mode: &str,
        tasks: &mut Vec<TaskRecord>,
        now_secs: f64,
    ) {
        Self::update_with_id(update, session, mode, tasks, now_secs, next_generated_id);
    }

    /// Deterministic variant of [`Self::update`] accepting a custom record ID generator.
    pub fn update_with_id<F>(
        update: &TaskUpdated,
        session: Option<&str>,
        mode: &str,
        tasks: &mut Vec<TaskRecord>,
        now_secs: f64,
        id_gen: F,
    ) where
        F: FnOnce() -> String,
    {
        let is_terminal = update.state == "done" || update.state == "stopped";
        if let Some(i) = tasks
            .iter()
            .position(|r| run_matches_task(r.run.as_deref(), session, &update.task_id))
        {
            tasks[i].state = update.state.clone();
            tasks[i].title = update.title.clone();
            if let Some(notes) = &update.notes {
                tasks[i].notes = notes.clone();
            }
            if is_terminal && tasks[i].ended.is_none() {
                tasks[i].ended = Some(now_secs);
            }
        } else {
            let key = Self::run(session, &update.task_id);
            tasks.insert(
                0,
                TaskRecord {
                    id: id_gen(),
                    run: Some(key),
                    title: update.title.clone(),
                    state: update.state.clone(),
                    started: now_secs,
                    ended: is_terminal.then_some(now_secs),
                    mode: mode.to_owned(),
                    notes: update.notes.clone().unwrap_or_default(),
                    steps: Vec::new(),
                },
            );
        }
        let retained = Self::retaining_history(std::mem::take(tasks), session);
        *tasks = retained;
    }

    /// Keeps the newest 200 finished/stale records plus all unfinished (`active` or
    /// `queued`) runs belonging to the current `session`.
    pub fn retaining_history(mut tasks: Vec<TaskRecord>, session: Option<&str>) -> Vec<TaskRecord> {
        let mut kept = 0usize;
        tasks.retain(|task| {
            let is_current_unfinished = (task.state == "active" || task.state == "queued")
                && run_matches_session(task.run.as_deref(), session);
            if is_current_unfinished {
                return true;
            }
            kept += 1;
            kept <= MAX_RETAINED_HISTORY
        });
        tasks
    }

    /// Index of the active task belonging to `session` (never a stale record from history).
    pub fn active_index(session: Option<&str>, tasks: &[TaskRecord]) -> Option<usize> {
        tasks
            .iter()
            .position(|t| t.state == "active" && run_matches_session(t.run.as_deref(), session))
    }

    /// Records a completed command as a step of the active task, updating in place
    /// if `step.id` already exists within that task.
    pub fn record(step: Step, session: Option<&str>, tasks: &mut [TaskRecord]) {
        let Some(i) = Self::active_index(session, tasks) else {
            return;
        };
        if let Some(j) = tasks[i].steps.iter().position(|s| s.id == step.id) {
            tasks[i].steps[j] = step;
        } else {
            tasks[i].steps.push(step);
        }
    }

    /// Locates `(task_index, step_index)` for a clock report strictly within `session`.
    pub fn step_index(
        cmd_id: &str,
        session: Option<&str>,
        tasks: &[TaskRecord],
    ) -> Option<(usize, usize)> {
        for (i, task) in tasks.iter().enumerate() {
            if run_matches_session(task.run.as_deref(), session)
                && let Some(j) = task.steps.iter().position(|s| s.id == cmd_id)
            {
                return Some((i, j));
            }
        }
        None
    }
}

/// Persists redacted task history to `history.json`.
#[derive(Debug, Clone)]
pub struct HistoryStore {
    pub enabled: bool,
    pub path: PathBuf,
}

impl HistoryStore {
    /// Creates a store targeting an explicit file path.
    pub fn new(path: impl Into<PathBuf>, enabled: bool) -> Self {
        Self {
            enabled,
            path: path.into(),
        }
    }

    /// Default per-user history file path (`<data_dir>/Freefall/history.json`).
    pub fn default_path() -> PathBuf {
        let base = std::env::var_os("APPDATA")
            .or_else(|| std::env::var_os("XDG_DATA_HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".freefall")
            });
        base.join("Freefall").join("history.json")
    }

    /// Encodes retained, redacted task records as JSON bytes.
    pub fn encoded(tasks: &[TaskRecord], session: Option<&str>) -> Option<Vec<u8>> {
        let mut kept = 0usize;
        let persisted: Vec<TaskRecord> = tasks
            .iter()
            .filter(|task| {
                let is_current_unfinished = (task.state == "active" || task.state == "queued")
                    && run_matches_session(task.run.as_deref(), session);
                if is_current_unfinished {
                    return true;
                }
                kept += 1;
                kept <= MAX_RETAINED_HISTORY
            })
            .map(TaskRecord::persisted)
            .collect();
        serde_json::to_vec(&persisted).ok()
    }

    /// Loads task records from disk, returning empty when disabled, missing, or corrupt.
    pub fn load(&self) -> Vec<TaskRecord> {
        if !self.enabled {
            return Vec::new();
        }
        let Ok(bytes) = fs::read(&self.path) else {
            return Vec::new();
        };
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    /// Atomically writes retained, redacted task records when enabled.
    pub fn save(&self, tasks: &[TaskRecord], session: Option<&str>) {
        if !self.enabled {
            return;
        }
        let Some(bytes) = Self::encoded(tasks, session) else {
            return;
        };
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = self.path.with_extension("json.tmp");
        if fs::write(&tmp, &bytes).is_ok() && fs::rename(&tmp, &self.path).is_err() {
            let _ = fs::write(&self.path, &bytes);
            let _ = fs::remove_file(&tmp);
        }
    }
}

// ============================================================================
// Connection, Activity, Demo, Speech, Live & Watchdog Types
// ============================================================================

/// Connection lifecycle state between the UI and the brain.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionStatus {
    #[default]
    Off,
    Connecting,
    Connected,
    Unreachable(String),
}

/// Menu-bar activity computation: the brain uses `Listening` between tasks even
/// when the client microphone is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuBarActivity {
    pub label: CompanionState,
    pub microphone_open: bool,
}

impl MenuBarActivity {
    pub const fn new(label: CompanionState, microphone_open: bool) -> Self {
        Self {
            label,
            microphone_open,
        }
    }

    /// Resting `Idle` / `Listening` reflects the actual microphone open state.
    pub const fn display_label(self) -> CompanionState {
        match self.label {
            CompanionState::Idle | CompanionState::Listening => {
                if self.microphone_open {
                    CompanionState::Listening
                } else {
                    CompanionState::Idle
                }
            }
            other => other,
        }
    }

    /// True while the microphone is open or the agent is thinking, working, or waiting.
    pub const fn is_active(self) -> bool {
        self.microphone_open
            || matches!(
                self.label,
                CompanionState::Thinking | CompanionState::Working | CompanionState::Waiting
            )
    }
}

/// Progress state of the onboarding first-look or dry-run practice demo.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DemoState {
    #[default]
    Idle,
    Running,
    Done {
        planned: usize,
        said: String,
    },
    Failed(String),
}

/// Spoken-reply engine choice (Settings > Voice).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeechEngineKind {
    /// On-device OS speech synthesis (default).
    #[default]
    System,
    /// Optional cloud OpenAI TTS (opt-in).
    OpenAi,
}

impl SpeechEngineKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::OpenAi => "openai",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("system") {
            Some(Self::System)
        } else if trimmed.eq_ignore_ascii_case("openai") {
            Some(Self::OpenAi)
        } else {
            None
        }
    }
}

/// Spoken-reply settings snapshot passed to a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechSettings {
    pub enabled: bool,
    pub engine: SpeechEngineKind,
    pub voice: Option<String>,
    pub rate: f64,
}

impl Default for SpeechSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            engine: SpeechEngineKind::System,
            voice: None,
            rate: 0.5,
        }
    }
}

/// Allowed Live voice/vision backends for the app UI.
pub struct LiveProviders;

impl LiveProviders {
    pub const APP_DEFAULT: &'static str = DEFAULT_LIVE_PROVIDER;
    pub const APP_VENDORS: &'static [&'static str] = &[
        "gemini-live",
        "gemini",
        "gemini-duplex",
        "openai-realtime",
        "realtime",
        "openai",
    ];

    /// Returns `spec` if its vendor is allowed for the app, else [`Self::APP_DEFAULT`].
    pub fn for_app(spec: Option<&str>) -> String {
        let Some(raw) = spec else {
            return Self::APP_DEFAULT.to_owned();
        };
        let vendor = raw.split(':').next().unwrap_or("");
        if Self::APP_VENDORS
            .iter()
            .any(|v| v.eq_ignore_ascii_case(vendor))
        {
            raw.to_owned()
        } else {
            Self::APP_DEFAULT.to_owned()
        }
    }
}

/// Pure, clock-injected PCM arrival watchdog.
///
/// Any PCM callback counts (including silence); only missing callbacks trigger a stall.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrophoneAudioWatch {
    pub timeout: f64,
    started_at: Option<f64>,
    last_pcm: Option<f64>,
    warned: bool,
}

impl Default for MicrophoneAudioWatch {
    fn default() -> Self {
        Self::new(MICROPHONE_AUDIO_WATCH_DEFAULT_TIMEOUT)
    }
}

impl MicrophoneAudioWatch {
    pub const fn new(timeout: f64) -> Self {
        Self {
            timeout,
            started_at: None,
            last_pcm: None,
            warned: false,
        }
    }

    pub const fn is_active(&self) -> bool {
        self.started_at.is_some()
    }

    pub fn start(&mut self, now: f64) {
        self.started_at = Some(now);
        self.last_pcm = None;
        self.warned = false;
    }

    pub fn stop(&mut self) {
        self.started_at = None;
        self.last_pcm = None;
        self.warned = false;
    }

    /// Notes a PCM arrival at `now`. Returns `true` once when recovering from a warned stall.
    pub fn pcm(&mut self, now: f64) -> bool {
        if self.started_at.is_none() {
            return false;
        }
        self.last_pcm = Some(now);
        let recovered = self.warned;
        self.warned = false;
        recovered
    }

    /// Duration (seconds) of an active warned stall, or `None` when not warned.
    pub fn stalled_for(&self, now: f64) -> Option<f64> {
        let start = self.started_at?;
        if !self.warned {
            return None;
        }
        Some(now - self.last_pcm.unwrap_or(start))
    }

    /// Returns `true` once per stall when elapsed time without PCM reaches `timeout`.
    pub fn check(&mut self, now: f64) -> bool {
        let Some(start) = self.started_at else {
            return false;
        };
        if self.warned {
            return false;
        }
        if now - self.last_pcm.unwrap_or(start) >= self.timeout {
            self.warned = true;
            return true;
        }
        false
    }
}

/// Process instance identity (`pid` + start timestamp) resistant to PID reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub start_sec: i64,
    pub start_usec: i64,
}

impl ProcessIdentity {
    pub const fn new(pid: u32, start_sec: i64, start_usec: i64) -> Self {
        Self {
            pid,
            start_sec,
            start_usec,
        }
    }

    /// True iff `current` still represents the exact same process instance as `bound`.
    pub fn still_bound(bound: Self, current: Option<Self>) -> bool {
        current == Some(bound)
    }
}

// ============================================================================
// BrainLaunch, BrainLogs & ModelChoice Helpers
// ============================================================================

/// Static provider descriptor offered in Settings > Models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrainProvider {
    pub name: &'static str,
    pub vendor: &'static str,
    pub key_account: Option<&'static str>,
    pub default_model: &'static str,
    pub key_hint: &'static str,
}

impl BrainProvider {
    /// Scripted providers replay a fixed demo script without looking at the screen.
    pub const fn is_scripted(self) -> bool {
        matches!(self.vendor.as_bytes(), b"fake")
    }
}

/// What a provider, model, or key change does to a running setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrainSettingsChange {
    Nothing,
    Reconnect,
    Restart,
}

/// Host locality classification for brain WebSocket URLs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostKind {
    Loopback,
    Lan,
    Remote,
}

/// Validation outcome for a brain URL configured in Settings > Brain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrainUrlCheck {
    Ok(String),
    Invalid,
    PlainLanNotAllowed { host: String },
    PlainRemote,
}

/// Result of ensuring the local app-owned brain is running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrainOutcome {
    Started,
    AlreadyRunning,
    Failed(String),
}

/// Pure launch, URL-policy, provider-catalog, and redaction helpers matching
/// Freefall's `BrainLaunch.swift`.
pub struct BrainLaunch;

impl BrainLaunch {
    pub const PROVIDERS: &'static [BrainProvider] = &[
        BrainProvider {
            name: "OpenRouter",
            vendor: "openrouter",
            key_account: Some("OPENROUTER_API_KEY"),
            default_model: "anthropic/claude-haiku-5.5",
            key_hint: "One key for many models: openrouter.ai/keys",
        },
        BrainProvider {
            name: "OpenAI",
            vendor: "openai",
            key_account: Some("OPENAI_API_KEY"),
            default_model: "gpt-6-luna",
            key_hint: "platform.openai.com/api-keys",
        },
        BrainProvider {
            name: "Anthropic",
            vendor: "anthropic",
            key_account: Some("ANTHROPIC_API_KEY"),
            default_model: "claude-haiku-5-5",
            key_hint: "console.anthropic.com/settings/keys",
        },
        BrainProvider {
            name: "Gemini",
            vendor: "gemini",
            key_account: Some("GEMINI_API_KEY"),
            default_model: "gemini-3.1-flash-lite",
            key_hint: "aistudio.google.com/apikey",
        },
        BrainProvider {
            name: "DeepSeek",
            vendor: "deepseek",
            key_account: Some("DEEPSEEK_API_KEY"),
            default_model: "deepseek-flash",
            key_hint: "platform.deepseek.com/api_keys",
        },
        BrainProvider {
            name: "Local",
            vendor: "ollama",
            key_account: None,
            default_model: "qwen3-vl:4b-instruct",
            key_hint: "Runs on this Mac with Ollama, no key needed",
        },
        BrainProvider {
            name: CHATGPT_PROVIDER_NAME,
            vendor: "chatgpt",
            key_account: None,
            default_model: "default",
            key_hint: "Uses your own Codex CLI (codex login), no API key",
        },
        BrainProvider {
            name: "Demo",
            vendor: "fake",
            key_account: None,
            default_model: "demo",
            key_hint: "A scripted model for a first look: no key, no network",
        },
    ];

    /// Looks up a provider case-insensitively, defaulting to OpenRouter.
    pub fn provider(name: &str) -> BrainProvider {
        Self::PROVIDERS
            .iter()
            .copied()
            .find(|p| p.name.eq_ignore_ascii_case(name))
            .unwrap_or(Self::PROVIDERS[0])
    }

    /// Formats `"<vendor>:<model>"`, falling back to the provider's default model when blank.
    pub fn spec(provider_name: &str, model: &str) -> String {
        let p = Self::provider(provider_name);
        let m = model.trim();
        format!(
            "{}:{}",
            p.vendor,
            if m.is_empty() { p.default_model } else { m }
        )
    }

    /// Effective mode for a session: scripted Demo forces Dry-run (except Guide),
    /// and Drive without consent falls back to Background.
    pub fn effective_mode(
        requested: InputMode,
        provider_name: &str,
        drive_consent: bool,
    ) -> InputMode {
        if Self::provider(provider_name).is_scripted() {
            return if requested == InputMode::Guide {
                InputMode::Guide
            } else {
                InputMode::DryRun
            };
        }
        if requested == InputMode::Drive && !drive_consent {
            return InputMode::Background;
        }
        requested
    }

    /// Decides whether changing settings requires nothing, a reconnect, or a brain restart.
    pub const fn settings_change(brain_running: bool, session_open: bool) -> BrainSettingsChange {
        if brain_running {
            BrainSettingsChange::Restart
        } else if session_open {
            BrainSettingsChange::Reconnect
        } else {
            BrainSettingsChange::Nothing
        }
    }

    /// Credential accounts handed to an app-owned brain process: selected provider's
    /// key, Live model's key, and `OPENAI_API_KEY` (STT / safety checker).
    pub fn brain_key_accounts(provider_name: &str, live_provider: &str) -> Vec<String> {
        let live_vendor = live_provider.split(':').next().unwrap_or("");
        let live_key = if live_vendor.eq_ignore_ascii_case("gemini-live")
            || live_vendor.eq_ignore_ascii_case("gemini")
            || live_vendor.eq_ignore_ascii_case("gemini-duplex")
        {
            Some("GEMINI_API_KEY")
        } else if live_vendor.eq_ignore_ascii_case("openai-realtime")
            || live_vendor.eq_ignore_ascii_case("realtime")
            || live_vendor.eq_ignore_ascii_case("openai")
        {
            Some("OPENAI_API_KEY")
        } else {
            None
        };
        let mut out = Vec::with_capacity(3);
        for account in [
            Self::provider(provider_name).key_account,
            live_key,
            Some("OPENAI_API_KEY"),
        ]
        .into_iter()
        .flatten()
        {
            if !out.iter().any(|existing| existing == account) {
                out.push(account.to_owned());
            }
        }
        out
    }

    /// Every key account the app could have stored (provider keys, Live keys, plus
    /// any extra accounts present in the vault), used for diagnostic log redaction.
    pub fn every_key_account(stored: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        for p in Self::PROVIDERS {
            if let Some(a) = p.key_account
                && !out.iter().any(|x| x == a)
            {
                out.push(a.to_owned());
            }
        }
        for extra in ["GEMINI_API_KEY", "OPENAI_API_KEY"] {
            if !out.iter().any(|x| x == extra) {
                out.push(extra.to_owned());
            }
        }
        for a in stored {
            if !a.is_empty() && !out.iter().any(|x| x == a) {
                out.push(a.clone());
            }
        }
        out
    }

    /// Extra CLI arguments for `serve` from Voice settings (allowlisted values only).
    pub fn voice_serve_arguments(local: bool, language: &str, speech_model: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(m) = LocalSpeechModelSpec::named(Some(speech_model)) {
            out.push("--stt".to_owned());
            out.push(m.id.to_owned());
        } else if local {
            out.push("--stt".to_owned());
            out.push("whisper-local".to_owned());
        }
        if !language.is_empty() && STT_LANGUAGES.iter().any(|(code, _)| *code == language) {
            out.push("--stt-language".to_owned());
            out.push(language.to_owned());
        }
        out
    }

    /// True only when the connected brain explicitly reported local speech-to-text.
    pub const fn voice_stays_local(brain_reported: Option<bool>) -> bool {
        matches!(brain_reported, Some(true))
    }

    /// Classifies a host literal as loopback, private LAN / `.local`, or remote.
    pub fn host_kind(raw_host: &str) -> HostKind {
        let mut host = raw_host.trim();
        if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            host = inner;
        }
        if let Some(stripped) = host.strip_suffix('.') {
            host = stripped;
        }
        if host.eq_ignore_ascii_case("localhost") || host == "::1" || host == "0:0:0:0:0:0:0:1" {
            return HostKind::Loopback;
        }
        if let Some(o) = parse_strict_ipv4(host) {
            return match (o[0], o[1]) {
                (127, _) => HostKind::Loopback,
                (10, _) | (192, 168) | (169, 254) => HostKind::Lan,
                (172, 16..=31) => HostKind::Lan,
                _ => HostKind::Remote,
            };
        }
        if host.contains(':') {
            let head = host.split(':').next().unwrap_or("");
            let first = u16::from_str_radix(if head.is_empty() { "0" } else { head }, 16).ok();
            return match first {
                Some(v) if (v & 0xFE00) == 0xFC00 || (v & 0xFFC0) == 0xFE80 => HostKind::Lan,
                _ => HostKind::Remote,
            };
        }
        if host.len() > ".local".len()
            && host
                .get(host.len() - ".local".len()..)
                .is_some_and(|tail| tail.eq_ignore_ascii_case(".local"))
            && host
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
        {
            return HostKind::Lan;
        }
        HostKind::Remote
    }

    /// Validates a brain WebSocket URL against plain `ws://` rules.
    pub fn check_session_url(value: &str, allowed_lan_host: Option<&str>) -> BrainUrlCheck {
        let trimmed = value.trim();
        let Some(parsed) = parse_ws_url(trimmed) else {
            return BrainUrlCheck::Invalid;
        };
        if parsed.fragment.is_some() {
            return BrainUrlCheck::Invalid;
        }
        if parsed.scheme == "wss" {
            return BrainUrlCheck::Ok(trimmed.to_owned());
        }
        match Self::host_kind(parsed.host) {
            HostKind::Loopback => BrainUrlCheck::Ok(trimmed.to_owned()),
            HostKind::Lan => {
                let allowed = allowed_lan_host.is_some_and(|h| h.eq_ignore_ascii_case(parsed.host));
                if allowed {
                    BrainUrlCheck::Ok(trimmed.to_owned())
                } else {
                    BrainUrlCheck::PlainLanNotAllowed {
                        host: parsed.host.to_owned(),
                    }
                }
            }
            HostKind::Remote => BrainUrlCheck::PlainRemote,
        }
    }

    /// Plain-words refusal explanation for a rejected [`BrainUrlCheck`].
    pub fn refusal(check: &BrainUrlCheck) -> Option<String> {
        match check {
            BrainUrlCheck::Ok(_) => None,
            BrainUrlCheck::Invalid => {
                Some("Enter a valid ws:// or wss:// address in Settings > Brain.".to_owned())
            }
            BrainUrlCheck::PlainLanNotAllowed { host } => Some(format!(
                "Plain ws:// sends your screen unencrypted. To use the brain at {host} on your network, allow it in Settings > Brain, or use wss://."
            )),
            BrainUrlCheck::PlainRemote => Some(
                "Plain ws:// works only for this Mac or a local network address you allow. Use wss:// for a brain on another machine."
                    .to_owned(),
            ),
        }
    }

    /// Returns `(host, port)` when `url` points at loopback (`127.0.0.1`, `localhost`, `::1`).
    pub fn local_endpoint(url: &str) -> Option<(String, u16)> {
        let parsed = parse_ws_url(url.trim())?;
        if !is_loopback(parsed.host) {
            return None;
        }
        let host = if parsed.host.eq_ignore_ascii_case("localhost") {
            "127.0.0.1".to_owned()
        } else {
            parsed.host.to_ascii_lowercase()
        };
        Some((host, parsed.port.unwrap_or(8765)))
    }

    /// Strips userinfo, query, and fragment from a URL for safe UI display.
    pub fn display_url(url: &str) -> String {
        let Some(parsed) = parse_ws_url(url.trim()) else {
            return "the brain".to_owned();
        };
        display_url_from_parsed(parsed)
    }

    /// Visible remote-brain warning when `url` points off loopback; `None` for loopback.
    pub fn remote_note(url: &str) -> Option<String> {
        let parsed = parse_ws_url(url.trim())?;
        remote_note_from_parsed(parsed)
    }

    /// Plain-words note when talking to an externally started brain.
    pub fn external_brain_note(brain_url: &str, provider_name: &str, key_saved: bool) -> String {
        let p = Self::provider(provider_name);
        let trimmed = brain_url.trim();
        let mut note = String::new();
        if let Some(parsed) = parse_ws_url(trimmed) {
            if let Some(remote) = remote_note_from_parsed(parsed) {
                note.push_str(&remote);
                note.push(' ');
            }
            let _ = write!(
                note,
                "Using the brain already running at {}.",
                display_url_from_parsed(parsed)
            );
        } else {
            note.push_str("Using the brain already running at the address in Settings > Brain.");
        }
        if let Some(account) = p.key_account
            && key_saved
        {
            let _ = write!(
                note,
                " Your {} key is saved in Freefall, but this brain was started outside the app and uses its own environment ({account}).",
                p.name
            );
        }
        note
    }

    /// Plain-words note when another process holds the local brain port.
    pub fn foreign_listener_note(url: &str) -> String {
        let place = Self::local_endpoint(url)
            .map(|(_, port)| format!("port {port}"))
            .unwrap_or_else(|| "the brain's port".to_owned());
        format!(
            "A Freefall brain this app did not start is using {place}, so Freefall did not connect to it. Quit that brain, or to use a brain you started yourself, turn off Start the brain automatically in Settings > Brain."
        )
    }

    /// Extracts credential-bearing segments (userinfo, query values, fragment) from a URL.
    pub fn url_secrets(url: &str) -> Vec<String> {
        let Some(parsed) = parse_ws_url(url.trim()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(u) = parsed.user
            && !u.is_empty()
        {
            out.push(u.to_owned());
        }
        if let Some(p) = parsed.password
            && !p.is_empty()
        {
            out.push(p.to_owned());
        }
        if let Some(q) = parsed.query {
            for pair in q.split('&') {
                if let Some((_, val)) = pair.split_once('=')
                    && !val.is_empty()
                {
                    out.push(val.to_owned());
                }
            }
        }
        if let Some(f) = parsed.fragment
            && !f.is_empty()
        {
            out.push(f.to_owned());
        }
        out
    }

    /// Scrubs a disconnect/error reason by replacing the raw brain URL with its
    /// display form, redacting any embedded URL secrets (>= 4 chars), and running
    /// standard token redaction.
    pub fn scrub(text: &str, url: &str) -> String {
        let mut out = if text.contains(url) {
            text.replace(url, &Self::display_url(url))
        } else {
            text.to_owned()
        };
        let mut secrets = Self::url_secrets(url);
        secrets.retain(|s| s.chars().count() >= 4);
        secrets.sort_by_key(|s| Reverse(s.len()));
        secrets.dedup();
        for s in &secrets {
            if out.contains(s.as_str()) {
                out = out.replace(s, "[redacted]");
            }
        }
        DiagnosticReport::redact(&out, &[])
    }

    /// True when onboarding's pre-disclosure "first look" is permitted.
    pub fn first_look_allowed(auto_start_brain: bool, brain_url: &str, session_open: bool) -> bool {
        auto_start_brain && Self::local_endpoint(brain_url).is_some() && !session_open
    }
}

#[derive(Debug, Clone, Copy)]
struct ParsedWsUrl<'a> {
    scheme: &'static str,
    user: Option<&'a str>,
    password: Option<&'a str>,
    host: &'a str,
    port: Option<u16>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

fn display_url_from_parsed(parsed: ParsedWsUrl<'_>) -> String {
    let needs_brackets = parsed.host.contains(':') && !parsed.host.starts_with('[');
    match (needs_brackets, parsed.port) {
        (true, Some(port)) => format!(
            "{}://[{}]:{port}{}",
            parsed.scheme, parsed.host, parsed.path
        ),
        (true, None) => format!("{}://[{}]{}", parsed.scheme, parsed.host, parsed.path),
        (false, Some(port)) => format!("{}://{}:{port}{}", parsed.scheme, parsed.host, parsed.path),
        (false, None) => format!("{}://{}{}", parsed.scheme, parsed.host, parsed.path),
    }
}

fn remote_note_from_parsed(parsed: ParsedWsUrl<'_>) -> Option<String> {
    let kind = BrainLaunch::host_kind(parsed.host);
    match (kind, parsed.port) {
        (HostKind::Loopback, _) => None,
        (HostKind::Lan, Some(port)) => Some(format!(
            "Your screen frames go to another machine on your network ({}:{port}).",
            parsed.host
        )),
        (HostKind::Lan, None) => Some(format!(
            "Your screen frames go to another machine on your network ({}).",
            parsed.host
        )),
        (HostKind::Remote, Some(port)) => Some(format!(
            "Your screen frames go to another machine ({}:{port}).",
            parsed.host
        )),
        (HostKind::Remote, None) => Some(format!(
            "Your screen frames go to another machine ({}).",
            parsed.host
        )),
    }
}

fn parse_ws_url(raw: &str) -> Option<ParsedWsUrl<'_>> {
    let (scheme_raw, rest) = raw.split_once("://")?;
    let scheme = if scheme_raw.eq_ignore_ascii_case("ws") {
        "ws"
    } else if scheme_raw.eq_ignore_ascii_case("wss") {
        "wss"
    } else {
        return None;
    };
    let (without_frag, fragment) = match rest.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (rest, None),
    };
    let (without_query, query) = match without_frag.split_once('?') {
        Some((before, q)) => (before, Some(q)),
        None => (without_frag, None),
    };
    let (authority, path) = match without_query.find('/') {
        Some(idx) => (&without_query[..idx], &without_query[idx..]),
        None => (without_query, ""),
    };
    if authority.is_empty() || authority.chars().any(char::is_whitespace) {
        return None;
    }
    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((u, hp)) => (Some(u), hp),
        None => (None, authority),
    };
    let (user, password) = match userinfo {
        Some(u) => match u.split_once(':') {
            Some((name, pass)) => (Some(name), Some(pass)),
            None => (Some(u), None),
        },
        None => (None, None),
    };
    let (host, port) = if let Some(after_open) = hostport.strip_prefix('[') {
        let close = after_open.find(']')?;
        let host = &after_open[..close];
        let tail = &after_open[close + 1..];
        let port = if tail.is_empty() {
            None
        } else {
            let p_str = tail.strip_prefix(':')?;
            let p = p_str.parse::<u16>().ok()?;
            if p == 0 {
                return None;
            }
            Some(p)
        };
        (host, port)
    } else if let Some((h, p_str)) = hostport.rsplit_once(':') {
        let p = p_str.parse::<u16>().ok()?;
        if p == 0 {
            return None;
        }
        (h, Some(p))
    } else {
        (hostport, None)
    };
    if host.is_empty() {
        return None;
    }
    Some(ParsedWsUrl {
        scheme,
        user,
        password,
        host,
        port,
        path,
        query,
        fragment,
    })
}

fn parse_strict_ipv4(host: &str) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut parts = host.split('.');
    for slot in &mut out {
        let p = parts.next()?;
        if p.is_empty() || p.len() > 3 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if p.len() > 1 && p.starts_with('0') {
            return None;
        }
        *slot = p.parse::<u8>().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

/// Rotated brain log path helper (`brain.1.log .. brain.3.log`).
pub struct BrainLogs;

impl BrainLogs {
    pub const KEPT: usize = BRAIN_LOGS_KEPT;

    /// Returns `brain.1.log .. brain.<keep>.log` next to `log_path`, newest first.
    pub fn previous(log_path: &Path, keep: usize) -> Vec<PathBuf> {
        if keep == 0 {
            return Vec::new();
        }
        let dir = log_path.parent().unwrap_or_else(|| Path::new(""));
        let stem = log_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("brain");
        let ext = log_path.extension().and_then(|s| s.to_str()).unwrap_or("");
        (1..=keep)
            .map(|i| {
                if ext.is_empty() {
                    dir.join(format!("{stem}.{i}"))
                } else {
                    dir.join(format!("{stem}.{i}.{ext}"))
                }
            })
            .collect()
    }
}

/// One-click popover offer when the selected model cannot do real work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOffer {
    /// Provider to switch to, or `None` when none is ready (open Settings > Models).
    pub provider: Option<String>,
    pub title: String,
    pub note: String,
}

static KEYED_PROVIDERS: LazyLock<Vec<BrainProvider>> = LazyLock::new(|| {
    BrainLaunch::PROVIDERS
        .iter()
        .copied()
        .filter(|p| p.key_account.is_some())
        .collect()
});

static KEYED_VENDORS: LazyLock<Vec<&'static str>> =
    LazyLock::new(|| KEYED_PROVIDERS.iter().map(|p| p.vendor).collect());

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Pure first-model and model-readiness rules matching `ModelChoice.swift`.
pub struct ModelChoice;

impl ModelChoice {
    pub const DEFAULT_PROVIDER: &'static str = "OpenRouter";

    /// True when `provider` is scripted (Demo) or requires a key that is not saved.
    pub fn needs_real_model<F: Fn(&str) -> bool>(provider_name: &str, key_saved: F) -> bool {
        let p = BrainLaunch::provider(provider_name);
        if p.is_scripted() {
            return true;
        }
        p.key_account.is_some_and(|account| !key_saved(account))
    }

    /// Popover upgrade offer when the selected model cannot do real work.
    pub fn offer<F: Fn(&str) -> bool>(
        provider_name: &str,
        chatgpt: SignInStatus,
        key_saved: F,
    ) -> Option<ModelOffer> {
        if !Self::needs_real_model(provider_name, &key_saved) {
            return None;
        }
        let p = BrainLaunch::provider(provider_name);
        let why = if p.is_scripted() {
            DEMO_MODEL_NOTICE.to_owned()
        } else {
            format!("{} needs a key before it can work.", p.name)
        };
        if chatgpt.is_usable() {
            return Some(ModelOffer {
                provider: Some(CHATGPT_PROVIDER_NAME.to_owned()),
                title: "Use my ChatGPT plan".to_owned(),
                note: format!(
                    "{why} You are signed in to ChatGPT in the Codex CLI, so Freefall can use that plan with no API key."
                ),
            });
        }
        if let Some(ready) = BrainLaunch::PROVIDERS
            .iter()
            .find(|q| q.key_account.is_some_and(&key_saved))
        {
            return Some(ModelOffer {
                provider: Some(ready.name.to_owned()),
                title: format!("Use {}", ready.name),
                note: format!("{why} Your {} key is already saved.", ready.name),
            });
        }
        let suffix = if p.is_scripted() {
            ""
        } else {
            " Paste it in Settings > Models, or pick another model."
        };
        Some(ModelOffer {
            provider: None,
            title: "Pick a real model".to_owned(),
            note: format!("{why}{suffix}"),
        })
    }

    /// Model a provider starts on: its safe benchmark `best_overall`, else its default.
    pub fn preselected_model(provider_name: &str, picks: &ModelPicks) -> String {
        let p = BrainLaunch::provider(provider_name);
        picks.default_model(p.vendor, p.default_model)
    }

    /// First pulled Ollama model that supports vision (preferring the Local default).
    pub fn vision_model(pulled: &[String]) -> Option<String> {
        let local_default = BrainLaunch::provider("Local").default_model;
        let mut first_vision: Option<&str> = None;
        for raw in pulled {
            let name = raw.trim();
            if name.is_empty() {
                continue;
            }
            if name == local_default {
                return Some(local_default.to_owned());
            }
            if first_vision.is_none()
                && VISION_HINTS
                    .iter()
                    .any(|hint| contains_ascii_ignore_case(name, hint))
            {
                first_vision = Some(name);
            }
        }
        first_vision.map(str::to_owned)
    }

    /// 5-step first-working model rule matching `ModelChoice.firstWorking` & `first_model.py`.
    pub fn first_working<F: Fn(&str) -> bool>(
        key_saved: F,
        chatgpt: SignInStatus,
        ollama_models: &[String],
        picks: &ModelPicks,
    ) -> (String, String) {
        let keyed = KEYED_PROVIDERS.as_slice();
        let measured = picks.measured_safe_order(KEYED_VENDORS.as_slice());

        for vendor in &measured {
            if let Some(p) = keyed.iter().find(|p| p.vendor == vendor.as_str())
                && let Some(account) = p.key_account
                && key_saved(account)
            {
                return (p.name.to_owned(), Self::preselected_model(p.name, picks));
            }
        }
        if chatgpt.is_usable() {
            let p = BrainLaunch::provider(CHATGPT_PROVIDER_NAME);
            return (p.name.to_owned(), p.default_model.to_owned());
        }
        for p in keyed {
            if measured.iter().any(|v| v == p.vendor) {
                continue;
            }
            let model = Self::preselected_model(p.name, picks);
            if let Some(account) = p.key_account
                && key_saved(account)
                && !picks.is_unsafe(&model)
            {
                return (p.name.to_owned(), model);
            }
        }
        if let Some(vision) = Self::vision_model(ollama_models) {
            return ("Local".to_owned(), vision);
        }
        let demo = BrainLaunch::provider("Demo");
        (demo.name.to_owned(), demo.default_model.to_owned())
    }

    /// True when slow checks (Codex sign-in, Ollama models) could still beat `provider_name`.
    pub fn may_improve(provider_name: &str, picks: &ModelPicks) -> bool {
        if provider_name == CHATGPT_PROVIDER_NAME {
            return false;
        }
        let vendor = BrainLaunch::provider(provider_name).vendor;
        !picks
            .measured_safe_order(KEYED_VENDORS.as_slice())
            .iter()
            .any(|v| v == vendor)
    }

    /// Saving a key while on Demo switches to that key's provider.
    pub fn provider_after_saving_key(current: &str, account: &str) -> Option<String> {
        if !BrainLaunch::provider(current).is_scripted() {
            return None;
        }
        BrainLaunch::PROVIDERS
            .iter()
            .find(|p| p.key_account == Some(account))
            .map(|p| p.name.to_owned())
    }

    /// Turning "Use my ChatGPT plan" off restores the previous real provider, never Demo.
    pub fn provider_after_chatgpt_off(previous: Option<&str>) -> String {
        if let Some(prev) = previous
            && BrainLaunch::PROVIDERS.iter().any(|p| p.name == prev)
            && !BrainLaunch::provider(prev).is_scripted()
            && prev != CHATGPT_PROVIDER_NAME
        {
            return prev.to_owned();
        }
        Self::DEFAULT_PROVIDER.to_owned()
    }
}

// ============================================================================
// Wire Payloads, Session Config & Side-Effect Commands
// ============================================================================

/// Wire payload for `session.created`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCreated {
    pub session: String,
    pub voice_local: Option<bool>,
    pub decider: Option<String>,
    pub provider: Option<String>,
    pub stt: Option<String>,
    pub screen_local: Option<bool>,
}

/// Wire payload for `live.state`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveStateEvent {
    pub on: bool,
    pub provider: Option<String>,
    pub fps: Option<f64>,
    pub error: Option<String>,
}

/// Wire command summary emitted on `command_done`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireCommand {
    pub cmd_id: String,
    pub line: String,
    pub mode: String,
}

/// Execution outcome paired with [`WireCommand`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecOutcome {
    pub ok: bool,
    pub via: String,
}

/// Six-clock latency report (`clock`) for one executed command.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClockReport {
    pub cmd_id: String,
    pub obs: Option<f64>,
    pub net: Option<f64>,
    pub inf: Option<f64>,
    pub disp: Option<f64>,
    pub app: Option<f64>,
    pub fb: Option<f64>,
}

/// Wire error payload (`error`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireError {
    pub code: String,
    pub message: String,
}

/// Owned local brain connection proof (`url` + per-launch HMAC owner `token`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnerConnection {
    pub url: String,
    pub token: String,
}

/// Full session configuration produced by [`AppState::session_config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    pub brain_url: String,
    pub owner_token: Option<String>,
    pub mode: InputMode,
    pub drive_consent: bool,
    pub capture_mode: CaptureMode,
    pub target_app: Option<String>,
    pub confirmations: bool,
    pub confirm_countdown: f64,
    pub capture_enabled: bool,
    pub blank_frames: bool,
    pub input_tap: bool,
    pub fly_to_targets: bool,
    pub pointer_tolerance: PointerTolerance,
    pub include_own_windows: bool,
    pub hide_password_managers: bool,
    pub drawings_visible: bool,
    pub speak_live: bool,
    pub speech: Option<SpeechSettings>,
    pub speech_locale: Option<String>,
    pub on_device_speech_enabled: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            brain_url: DEFAULT_BRAIN_URL.to_owned(),
            owner_token: None,
            mode: InputMode::Background,
            drive_consent: false,
            capture_mode: CaptureMode::Screen,
            target_app: None,
            confirmations: true,
            confirm_countdown: 3.0,
            capture_enabled: false,
            blank_frames: false,
            input_tap: true,
            fly_to_targets: true,
            pointer_tolerance: PointerTolerance::Standard,
            include_own_windows: false,
            hide_password_managers: true,
            drawings_visible: true,
            speak_live: false,
            speech: None,
            speech_locale: None,
            on_device_speech_enabled: true,
        }
    }
}

/// Lightweight handle representing the currently open brain session inside [`AppState`].
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveSession {
    pub id: u64,
    pub config: SessionConfig,
    pub stopped: bool,
    pub last_screen_frame_at: Option<SystemTime>,
}

/// Mirror of overlay UI state mutated by [`AppState`] so overlay invariants (such as
/// never overwriting `Waiting` with a microphone warning) are enforced deterministically.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayMirror {
    pub visible: bool,
    pub follow_pointer: bool,
    pub cursor_speed: FlightSpeed,
    pub drawing_paused: bool,
    pub drawings_visible_to_model: bool,
    pub visible_to_capture: bool,
    pub state: CompanionState,
    pub label_text: String,
    pub last_said: Option<String>,
    pub mic_level: f64,
}

impl Default for OverlayMirror {
    fn default() -> Self {
        Self {
            visible: true,
            follow_pointer: true,
            cursor_speed: FlightSpeed::Normal,
            drawing_paused: false,
            drawings_visible_to_model: true,
            visible_to_capture: false,
            state: CompanionState::Idle,
            label_text: String::new(),
            last_said: None,
            mic_level: 0.0,
        }
    }
}

impl OverlayMirror {
    pub fn set_state(&mut self, state: CompanionState, text: Option<&str>) {
        self.state = state;
        self.label_text = text.unwrap_or_else(|| state.word()).to_owned();
    }

    pub fn show_error(&mut self, text: &str) {
        self.state = CompanionState::Error;
        self.label_text = text.to_owned();
    }

    pub fn say(&mut self, text: &str) {
        self.last_said = Some(text.to_owned());
    }
}

/// Mirror of the app-owned local brain process state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BrainMirror {
    pub running: bool,
    pub log_path: PathBuf,
    pub moved_note: Option<String>,
    pub owner_connection: Option<OwnerConnection>,
}

/// Pending focus-return request in Drive mode while waiting for the previous app to activate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusReturnPending {
    pub request_id: u64,
    pub session_id: u64,
    pub stopped_before: bool,
    pub text: String,
    pub replay: bool,
    pub target: ProcessIdentity,
}

/// Typed side effects emitted by [`AppState`] for the runtime/host shell to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum AppEffect {
    ShowDisclosure,
    EnsureBrain {
        attempt: u64,
        url: String,
        provider_spec: String,
        arguments: Vec<String>,
        key_accounts: Vec<String>,
    },
    StopOwnBrain {
        then_connect: bool,
    },
    RestartBrainForNewSignIn,
    BrainHealth(bool),
    OpenSession {
        session_id: u64,
        config: SessionConfig,
    },
    CloseSession {
        session_id: u64,
    },
    SetSessionConfirmCountdown {
        session_id: u64,
        seconds: f64,
    },
    SetSessionSpeakLive {
        session_id: u64,
        speak_live: bool,
    },
    UpdateSessionSpeech {
        session_id: u64,
        settings: SpeechSettings,
    },
    SendText {
        session_id: u64,
        text: String,
        replay: bool,
    },
    SendAskWithStateReport {
        session_id: u64,
        text: String,
        replay: bool,
    },
    SendAudio {
        session_id: u64,
        seq: u32,
        bytes: Vec<u8>,
    },
    EndAudio {
        session_id: u64,
    },
    BeginTalk {
        session_id: u64,
    },
    ResumeInput {
        session_id: u64,
    },
    StopSpeaking {
        session_id: u64,
    },
    UserStop {
        session_id: u64,
    },
    StartLive {
        session_id: u64,
        provider: String,
    },
    StopLive {
        session_id: u64,
    },
    SetMemory {
        session_id: u64,
        context: String,
    },
    ScheduleInsertAnswer {
        session_id: u64,
        answer: String,
        delay_secs: f64,
    },
    ExecuteInsertAnswer {
        session_id: u64,
        answer: String,
    },
    StartMic {
        device_id: Option<u32>,
        generation: u64,
        requires_live: bool,
    },
    StopMic,
    ScheduleReconnect {
        attempt: usize,
        delay_secs: f64,
    },
    CancelReconnect,
    CloseCommandBox,
    ActivateApp {
        pid: u32,
        request_id: Option<u64>,
    },
    DeactivateOwnApp,
    ShortcutsChanged,
    PlayTestReply {
        text: String,
        settings: SpeechSettings,
    },
    RunOnboarding,
    OpenUpdate,
    RecordReadiness(ReadinessStatus),
    LogSession(String),
}

// ============================================================================
// SettingsStore (UserDefaults equivalent)
// ============================================================================

/// Key-value settings persistence abstraction mirroring macOS `UserDefaults`.
pub trait SettingsStore {
    fn get_string(&self, key: &str) -> Option<String>;
    fn set_string(&mut self, key: &str, value: Option<&str>);
    fn get_bool(&self, key: &str) -> Option<bool>;
    fn set_bool(&mut self, key: &str, value: bool);
    fn get_i64(&self, key: &str) -> Option<i64>;
    fn set_i64(&mut self, key: &str, value: i64);
    fn get_f64(&self, key: &str) -> Option<f64>;
    fn set_f64(&mut self, key: &str, value: f64);
    fn get_string_array(&self, key: &str) -> Option<Vec<String>>;
    fn set_string_array(&mut self, key: &str, value: Option<&[String]>);
    fn contains_key(&self, key: &str) -> bool;
    fn remove(&mut self, key: &str);
}

/// In-memory [`SettingsStore`] backed by a `BTreeMap<String, serde_json::Value>`.
/// Used directly in unit tests and as the backing map for [`JsonFileSettingsStore`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemorySettingsStore {
    entries: BTreeMap<String, serde_json::Value>,
}

impl MemorySettingsStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn entries(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.entries
    }
}

impl SettingsStore for MemorySettingsStore {
    fn get_string(&self, key: &str) -> Option<String> {
        self.entries
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::to_owned)
    }

    fn set_string(&mut self, key: &str, value: Option<&str>) {
        match value {
            Some(v) => {
                self.entries
                    .insert(key.to_owned(), serde_json::Value::String(v.to_owned()));
            }
            None => {
                self.entries.remove(key);
            }
        }
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        self.entries.get(key).and_then(|v| v.as_bool())
    }

    fn set_bool(&mut self, key: &str, value: bool) {
        self.entries
            .insert(key.to_owned(), serde_json::Value::Bool(value));
    }

    fn get_i64(&self, key: &str) -> Option<i64> {
        self.entries.get(key).and_then(|v| v.as_i64())
    }

    fn set_i64(&mut self, key: &str, value: i64) {
        self.entries
            .insert(key.to_owned(), serde_json::Value::Number(value.into()));
    }

    fn get_f64(&self, key: &str) -> Option<f64> {
        self.entries.get(key).and_then(|v| v.as_f64())
    }

    fn set_f64(&mut self, key: &str, value: f64) {
        if let Some(num) = serde_json::Number::from_f64(value) {
            self.entries
                .insert(key.to_owned(), serde_json::Value::Number(num));
        }
    }

    fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        let arr = self.entries.get(key)?.as_array()?;
        arr.iter().map(|v| v.as_str().map(str::to_owned)).collect()
    }

    fn set_string_array(&mut self, key: &str, value: Option<&[String]>) {
        match value {
            Some(list) => {
                let arr = list
                    .iter()
                    .map(|s| serde_json::Value::String(s.clone()))
                    .collect();
                self.entries
                    .insert(key.to_owned(), serde_json::Value::Array(arr));
            }
            None => {
                self.entries.remove(key);
            }
        }
    }

    fn contains_key(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    fn remove(&mut self, key: &str) {
        self.entries.remove(key);
    }
}

/// JSON-file-backed [`SettingsStore`] that persists every mutation atomically.
#[derive(Debug, Clone)]
pub struct JsonFileSettingsStore {
    path: PathBuf,
    inner: MemorySettingsStore,
}

impl JsonFileSettingsStore {
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let inner = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<MemorySettingsStore>(&s).ok())
            .unwrap_or_default();
        Self { path, inner }
    }

    fn flush(&self) {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_vec_pretty(&self.inner) {
            let tmp = self.path.with_extension("json.tmp");
            if fs::write(&tmp, &json).is_ok() && fs::rename(&tmp, &self.path).is_err() {
                let _ = fs::write(&self.path, &json);
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

impl SettingsStore for JsonFileSettingsStore {
    fn get_string(&self, key: &str) -> Option<String> {
        self.inner.get_string(key)
    }

    fn set_string(&mut self, key: &str, value: Option<&str>) {
        self.inner.set_string(key, value);
        self.flush();
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        self.inner.get_bool(key)
    }

    fn set_bool(&mut self, key: &str, value: bool) {
        self.inner.set_bool(key, value);
        self.flush();
    }

    fn get_i64(&self, key: &str) -> Option<i64> {
        self.inner.get_i64(key)
    }

    fn set_i64(&mut self, key: &str, value: i64) {
        self.inner.set_i64(key, value);
        self.flush();
    }

    fn get_f64(&self, key: &str) -> Option<f64> {
        self.inner.get_f64(key)
    }

    fn set_f64(&mut self, key: &str, value: f64) {
        self.inner.set_f64(key, value);
        self.flush();
    }

    fn get_string_array(&self, key: &str) -> Option<Vec<String>> {
        self.inner.get_string_array(key)
    }

    fn set_string_array(&mut self, key: &str, value: Option<&[String]>) {
        self.inner.set_string_array(key, value);
        self.flush();
    }

    fn contains_key(&self, key: &str) -> bool {
        self.inner.contains_key(key)
    }

    fn remove(&mut self, key: &str) {
        self.inner.remove(key);
        self.flush();
    }
}

// ============================================================================
// Injectable Environment / Host Dependencies for AppState
// ============================================================================

/// Injectable host environment for [`AppState`] (keychain/vault lookups,
/// OS permissions, clipboard, clocks, process focus, microphones, and config).
pub struct AppStateHost {
    pub is_app_store: bool,
    pub resolve_host_shortcuts: bool,
    pub symbolic_hot_keys: Option<BTreeMap<String, SymbolicHotKeyEntry>>,
    pub keyboard_sources: usize,
    pub app_path: String,
    pub home_dir: String,
    pub env: HashMap<String, String>,
    pub brain_config_text: Option<String>,
    pub saved_keys: BTreeMap<String, String>,
    pub permissions: Permissions,
    pub microphones: Vec<AudioInputDevice>,
    pub mic_start_ok: bool,
    pub pasteboard_ok: bool,
    pub last_pasteboard_text: Option<String>,
    pub own_pid: u32,
    pub frontmost_pid: Option<u32>,
    pub process_identities: HashMap<u32, ProcessIdentity>,
    pub activate_app_ok: bool,
    pub command_box_has_keyboard: bool,
    pub audio_clock_secs: f64,
    pub wall_clock_secs: f64,
    pub model_picks: ModelPicks,
    pub history_store: HistoryStore,
}

impl Default for AppStateHost {
    fn default() -> Self {
        let home_dir = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_else(|_| ".".to_owned());
        Self {
            is_app_store: false,
            resolve_host_shortcuts: false,
            symbolic_hot_keys: None,
            keyboard_sources: 1,
            app_path: std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            home_dir,
            env: HashMap::new(),
            brain_config_text: None,
            saved_keys: BTreeMap::new(),
            permissions: Permissions::new(false, false, MicrophoneState::NotAsked),
            microphones: Vec::new(),
            mic_start_ok: true,
            pasteboard_ok: true,
            last_pasteboard_text: None,
            own_pid: std::process::id(),
            frontmost_pid: None,
            process_identities: HashMap::new(),
            activate_app_ok: true,
            command_box_has_keyboard: false,
            audio_clock_secs: 0.0,
            wall_clock_secs: unix_now_secs(),
            model_picks: ModelPicks::builtin_defaults(),
            history_store: HistoryStore::new(HistoryStore::default_path(), false),
        }
    }
}

impl AppStateHost {
    /// Returns whether an API key is saved for `account`.
    pub fn key_is_saved(&self, account: &str) -> bool {
        self.saved_keys
            .get(account)
            .is_some_and(|v| !v.trim().is_empty())
    }

    /// Returns saved account names (never key values).
    pub fn saved_key_accounts(&self) -> Vec<String> {
        self.saved_keys
            .iter()
            .filter(|(_, v)| !v.trim().is_empty())
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// Reads requested key values (used only for launching own brain or report redaction).
    pub fn read_keys(&self, accounts: &[String]) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for a in accounts {
            if let Some(v) = self.saved_keys.get(a)
                && !v.trim().is_empty()
            {
                out.insert(a.clone(), v.clone());
            }
        }
        out
    }

    /// Writes `text` to the clipboard mirror; returns whether it succeeded.
    pub fn write_pasteboard(&mut self, text: String) -> bool {
        if !self.pasteboard_ok {
            return false;
        }
        self.last_pasteboard_text = Some(text);
        true
    }
}

// ============================================================================
// AppState (AppState.swift + AppState+FirstModel.swift + AppState+Report.swift)
// ============================================================================

/// App-wide state machine. Settings persist in a [`SettingsStore`], task history
/// in [`HistoryStore`], and secrets stay out of settings and history files.
pub struct AppState<S: SettingsStore = MemorySettingsStore> {
    pub store: S,
    pub host: AppStateHost,
    pub memory: MemoryStore,
    pub overlay: OverlayMirror,
    pub brain: BrainMirror,

    // Persisted settings
    mode: InputMode,
    brain_url: String,
    allowed_lan_brain_host: Option<String>,
    provider: String,
    model: String,
    picking_first_model: bool,
    drive_consent: bool,
    confirm_risky: bool,
    countdown: i64,
    show_buddy: bool,
    follow_cursor: bool,
    speed: f64,
    let_model_see_freefall: bool,
    hide_password_managers: bool,
    drawing_on: bool,
    drawings_visible: bool,
    cursor_speed: FlightSpeed,
    onboarded: bool,
    capture_mode: CaptureMode,
    private_app: String,
    consent: Consent,
    auto_start_brain: bool,
    update_daily: bool,
    voice_local: bool,
    voice_language: String,
    pointer_tolerance: PointerTolerance,
    voice_on: bool,
    voice_engine: SpeechEngineKind,
    voice_name: String,
    voice_rate: f64,
    companion: CompanionSettings,
    speech_model: String,
    live_provider: String,

    // Runtime & UI state
    pub wants_live: bool,
    needs_disclosure: bool,
    disclosure_asked_for: Vec<String>,
    pub update_note: Option<String>,
    pub shortcut_note: Option<String>,
    pub open_shortcut_note: Option<String>,
    pub talk_moved_note: Option<String>,
    pub answer: Option<String>,
    pub answer_note: Option<String>,
    pub answer_is_problem: bool,
    pub reconnect_policy: ReconnectPolicy,
    reconnect_attempt: usize,
    reconnect_scheduled: bool,

    pub status: ConnectionStatus,
    pub label: CompanionState,
    pub tasks: Vec<TaskRecord>,
    pub draft: String,
    pub listening: bool,
    pub live: bool,
    pub live_detail: Option<String>,
    pub live_error: Option<String>,
    pub live_ran: bool,
    pub brain_note: Option<String>,
    pub chatgpt_sign_in: SignInStatus,
    pub chatgpt_signing_in: SignInProgress,
    pub agent_accounts: BTreeMap<AgentCli, AccountStatus>,

    // Brain-reported telemetry (cleared on every connect)
    pub brain_reports_voice_local: Option<bool>,
    pub brain_reports_specs: Vec<String>,
    pub brain_reports_speech: Option<String>,
    pub brain_reports_screen_local: Option<bool>,
    pub brain_reports_decider: Option<String>,

    // Demo & first look
    pub demo: DemoState,
    pub first_look: bool,
    pub first_look_state: DemoState,
    pub first_look_ms: Option<i64>,
    pub first_look_task_id: Option<String>,
    pub first_look_started: Option<f64>,
    pub demo_said: String,
    pub demo_task_id: Option<String>,
    pub demo_instant: bool,

    // Session & execution state
    pub quiet_sessions: bool,
    pub pending_text: Vec<PendingText>,
    pub forced_mode: Option<InputMode>,
    pub session: Option<ActiveSession>,
    pub brain_session: Option<String>,
    pub persists_history: bool,
    pub insert_pending: bool,
    pub remembered_task_ids: HashSet<String>,
    pub confirm_started: HashMap<String, f64>,

    // Drive focus return
    pub app_before_box: Option<ProcessIdentity>,
    pub pending_focus_return: Option<FocusReturnPending>,

    // Audio streaming & watchdog
    pub audio_seq: u32,
    audio_watch: Mutex<AudioWatchState>,
    audio_warning_showing: bool,

    // Monotonic counters & emitted effects
    connection_attempt: u64,
    next_session_id: u64,
    next_focus_request_id: u64,
    effects: Vec<AppEffect>,
}

#[derive(Debug, Default)]
struct AudioWatchState {
    generation: u64,
    watch: MicrophoneAudioWatch,
}

impl<S: SettingsStore> AppState<S> {
    /// Initializes `AppState` from `store`, `memory`, and `host`, applying
    /// first-model selection on fresh installs, migrating legacy disclosure
    /// consent, and retiring any unfinished tasks left over from a prior run.
    pub fn new(mut store: S, memory: MemoryStore, host: AppStateHost) -> Self {
        let mut talk_moved = false;
        let companion = {
            let stored_companion = store
                .get_string(CompanionSettings::DEFAULTS_KEY)
                .and_then(|raw| serde_json::from_str::<CompanionSettings>(&raw).ok());
            if host.resolve_host_shortcuts {
                let already_moved = store
                    .get_bool(CompanionSettings::TALK_MOVED_KEY)
                    .unwrap_or(false);
                let res = CompanionSettings::resolve_for_host(
                    stored_companion,
                    already_moved,
                    host.symbolic_hot_keys.as_ref(),
                    host.keyboard_sources,
                );
                talk_moved = res.moved;
                if res.should_persist {
                    if let Ok(json) = serde_json::to_string(&res.settings) {
                        store.set_string(CompanionSettings::DEFAULTS_KEY, Some(&json));
                    }
                    store.set_bool(CompanionSettings::TALK_MOVED_KEY, true);
                }
                res.settings
            } else {
                let mut loaded = stored_companion.unwrap_or_default();
                loaded.sanitize();
                loaded
            }
        };

        let mode = store
            .get_string("mode")
            .as_deref()
            .and_then(InputMode::parse)
            .unwrap_or(InputMode::Background);
        let brain_url = store
            .get_string("brainURL")
            .unwrap_or_else(|| DEFAULT_BRAIN_URL.to_owned());
        let allowed_lan_brain_host = store.get_string("allowedLANBrainHost");

        let (provider, model) = if let Some(saved) = store.get_string("provider") {
            let m = store
                .get_string("model")
                .unwrap_or_else(|| BrainLaunch::provider(&saved).default_model.to_owned());
            (saved, m)
        } else if Self::existing_install(&store) {
            let kept = store
                .get_string("model")
                .unwrap_or_else(|| "gpt-6-luna".to_owned());
            store.set_string("provider", Some("OpenAI"));
            store.set_string("model", Some(&kept));
            ("OpenAI".to_owned(), kept)
        } else {
            let (first_provider, first_model) = ModelChoice::first_working(
                |acc| host.key_is_saved(acc),
                SignInStatus::Unchecked,
                &[],
                &host.model_picks,
            );
            store.set_string("provider", Some(&first_provider));
            store.set_string("model", Some(&first_model));
            store.set_bool("providerPickedForMe", true);
            (first_provider, first_model)
        };

        let drive_consent = store.get_bool("driveConsent").unwrap_or(false);
        let confirm_risky = store.get_bool("confirmRisky").unwrap_or(true);
        let countdown = store.get_i64("countdown").unwrap_or(3).clamp(1, 10);
        let show_buddy = store.get_bool("showBuddy").unwrap_or(true);
        let follow_cursor = store.get_bool("followCursor").unwrap_or(true);
        let speed = store.get_f64("speed").unwrap_or(0.5);
        let let_model_see_freefall = store.get_bool("seeFreefall").unwrap_or(false);
        let hide_password_managers = store.get_bool("hidePasswordManagers").unwrap_or(true);
        let drawing_on = store.get_bool("drawingOn").unwrap_or(true);
        let drawings_visible = store.get_bool("drawingsVisible").unwrap_or(true);
        let cursor_speed = match store.get_string("cursorSpeed").as_deref() {
            Some("slow") => FlightSpeed::Slow,
            Some("fast") => FlightSpeed::Fast,
            _ => FlightSpeed::Normal,
        };
        let onboarded = store.get_bool("onboarded").unwrap_or(false);
        let capture_mode = match store.get_string("captureMode").as_deref() {
            Some("app") => CaptureMode::App,
            _ => CaptureMode::Screen,
        };
        let private_app = store.get_string("privateApp").unwrap_or_default();
        let speech_model = store
            .get_string("speechModel")
            .as_deref()
            .and_then(|id| LocalSpeechModelSpec::named(Some(id)))
            .map(|spec| spec.id.to_owned())
            .unwrap_or_default();
        let live_provider = LiveProviders::for_app(store.get_string("liveProvider").as_deref());
        let auto_start_brain = store.get_bool("autoStartBrain").unwrap_or(true);
        let update_daily = store.get_bool("updateDailyCheck").unwrap_or(false);
        let voice_local = store.get_bool("voiceLocal").unwrap_or(false);
        let voice_language = store.get_string("voiceLanguage").unwrap_or_default();
        let voice_on = FREEFALL_VOICE_OUTPUT && store.get_bool("voiceOn").unwrap_or(false);
        let voice_engine = store
            .get_string("voiceEngine")
            .as_deref()
            .and_then(SpeechEngineKind::parse)
            .unwrap_or(SpeechEngineKind::System);
        let voice_name = store.get_string("voiceName").unwrap_or_default();
        let voice_rate = store.get_f64("voiceRate").unwrap_or(0.5);
        let pointer_tolerance = store
            .get_string("pointerTolerance")
            .as_deref()
            .and_then(PointerTolerance::parse)
            .unwrap_or(PointerTolerance::Standard);

        let persists_history = host.is_app_store;
        let tasks = if persists_history {
            host.history_store.load()
        } else {
            Vec::new()
        };

        let talk_moved_note = talk_moved.then(|| {
            SystemShortcuts::moved_note(
                &Shortcut::default_talk(),
                &SystemShortcuts::fallback_talk(),
            )
        });

        let overlay = OverlayMirror {
            visible: show_buddy,
            follow_pointer: follow_cursor,
            cursor_speed,
            drawing_paused: !drawing_on,
            drawings_visible_to_model: drawings_visible,
            visible_to_capture: let_model_see_freefall,
            ..OverlayMirror::default()
        };

        let mut state = Self {
            store,
            host,
            memory,
            overlay,
            brain: BrainMirror::default(),
            mode,
            brain_url,
            allowed_lan_brain_host,
            provider,
            model,
            picking_first_model: false,
            drive_consent,
            confirm_risky,
            countdown,
            show_buddy,
            follow_cursor,
            speed,
            let_model_see_freefall,
            hide_password_managers,
            drawing_on,
            drawings_visible,
            cursor_speed,
            onboarded,
            capture_mode,
            private_app,
            consent: Consent::new(),
            auto_start_brain,
            update_daily,
            voice_local,
            voice_language,
            pointer_tolerance,
            voice_on,
            voice_engine,
            voice_name,
            voice_rate,
            companion,
            speech_model,
            live_provider,
            wants_live: false,
            needs_disclosure: false,
            disclosure_asked_for: Vec::new(),
            update_note: None,
            shortcut_note: None,
            open_shortcut_note: None,
            talk_moved_note,
            answer: None,
            answer_note: None,
            answer_is_problem: false,
            reconnect_policy: ReconnectPolicy::default(),
            reconnect_attempt: 0,
            reconnect_scheduled: false,
            status: ConnectionStatus::Off,
            label: CompanionState::Idle,
            tasks,
            draft: String::new(),
            listening: false,
            live: false,
            live_detail: None,
            live_error: None,
            live_ran: false,
            brain_note: None,
            chatgpt_sign_in: SignInStatus::Unchecked,
            chatgpt_signing_in: SignInProgress::Idle,
            agent_accounts: BTreeMap::new(),
            brain_reports_voice_local: None,
            brain_reports_specs: Vec::new(),
            brain_reports_speech: None,
            brain_reports_screen_local: None,
            brain_reports_decider: None,
            demo: DemoState::Idle,
            first_look: false,
            first_look_state: DemoState::Idle,
            first_look_ms: None,
            first_look_task_id: None,
            first_look_started: None,
            demo_said: String::new(),
            demo_task_id: None,
            demo_instant: false,
            quiet_sessions: false,
            pending_text: Vec::new(),
            forced_mode: None,
            session: None,
            brain_session: None,
            persists_history,
            insert_pending: false,
            remembered_task_ids: HashSet::new(),
            confirm_started: HashMap::new(),
            app_before_box: None,
            pending_focus_return: None,
            audio_seq: 0,
            audio_watch: Mutex::new(AudioWatchState::default()),
            audio_warning_showing: false,
            connection_attempt: 0,
            next_session_id: 0,
            next_focus_request_id: 0,
            effects: Vec::new(),
        };

        // Migrate legacy boolean disclosure flag into recipient-set consent.
        let stored_recipients = state.store.get_string_array("disclosureRecipients");
        let legacy_present = state.store.contains_key("disclosureAccepted");
        let legacy_accepted = state.store.get_bool("disclosureAccepted").unwrap_or(false);
        let loaded_consent = Consent::load(stored_recipients.as_deref(), legacy_accepted, || {
            state.recipients(false)
        });
        state.consent = loaded_consent;
        if legacy_present {
            let stored = state.consent.stored();
            state
                .store
                .set_string_array("disclosureRecipients", stored.as_deref());
            state.store.remove("disclosureAccepted");
        }

        // Tasks left running at the last quit belong to a dead brain.
        state.retire_unfinished_tasks();
        state
    }

    /// Drains all queued side effects emitted since the last call.
    pub fn take_effects(&mut self) -> Vec<AppEffect> {
        std::mem::take(&mut self.effects)
    }

    /// Read-only view of currently queued side effects.
    pub fn effects(&self) -> &[AppEffect] {
        &self.effects
    }

    fn emit(&mut self, effect: AppEffect) {
        self.effects.push(effect);
    }

    // ------------------------------------------------------------------------
    // Persisted Setting Getters & Setters (mirroring Swift @Published didSet)
    // ------------------------------------------------------------------------

    pub const fn mode(&self) -> InputMode {
        self.mode
    }

    pub fn set_mode(&mut self, new_mode: InputMode) {
        let old = self.mode;
        self.mode = new_mode;
        self.store.set_string("mode", Some(new_mode.as_str()));
        if new_mode != old
            && let Some(active) = self.session.take()
        {
            self.emit(AppEffect::CloseSession {
                session_id: active.id,
            });
            self.status = ConnectionStatus::Off;
            self.cancel_first_look("Stopped: the mode changed.");
            self.connect();
        }
    }

    pub fn brain_url(&self) -> &str {
        &self.brain_url
    }

    pub fn set_brain_url(&mut self, url: impl Into<String>) {
        self.brain_url = url.into();
        self.store.set_string("brainURL", Some(&self.brain_url));
    }

    pub fn allowed_lan_brain_host(&self) -> Option<&str> {
        self.allowed_lan_brain_host.as_deref()
    }

    pub fn set_allowed_lan_brain_host(&mut self, host: Option<String>) {
        self.allowed_lan_brain_host = host;
        self.store.set_string(
            "allowedLANBrainHost",
            self.allowed_lan_brain_host.as_deref(),
        );
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn set_provider(&mut self, provider: impl Into<String>) {
        self.provider = provider.into();
        self.store.set_string("provider", Some(&self.provider));
        if !self.picking_first_model {
            self.set_provider_picked_for_me(false);
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn set_model(&mut self, model: impl Into<String>) {
        self.model = model.into();
        self.store.set_string("model", Some(&self.model));
        if !self.picking_first_model {
            self.set_provider_picked_for_me(false);
        }
    }

    pub fn provider_picked_for_me(&self) -> bool {
        self.store.get_bool("providerPickedForMe").unwrap_or(false)
    }

    pub fn set_provider_picked_for_me(&mut self, picked: bool) {
        self.store.set_bool("providerPickedForMe", picked);
    }

    pub const fn drive_consent(&self) -> bool {
        self.drive_consent
    }

    pub fn set_drive_consent(&mut self, allowed: bool) {
        self.drive_consent = allowed;
        self.store.set_bool("driveConsent", allowed);
        if !allowed && self.mode == InputMode::Drive {
            self.set_mode(InputMode::Background);
        }
    }

    pub const fn confirm_risky(&self) -> bool {
        self.confirm_risky
    }

    pub fn set_confirm_risky(&mut self, confirm: bool) {
        let changed = self.confirm_risky != confirm;
        self.confirm_risky = confirm;
        self.store.set_bool("confirmRisky", confirm);
        self.capture_changed(changed);
    }

    pub const fn countdown(&self) -> i64 {
        self.countdown
    }

    pub fn set_countdown(&mut self, seconds: i64) {
        let clamped = seconds.clamp(1, 10);
        self.countdown = clamped;
        self.store.set_i64("countdown", clamped);
        if let Some(session) = self.session.as_mut() {
            session.config.confirm_countdown = clamped as f64;
            let session_id = session.id;
            self.emit(AppEffect::SetSessionConfirmCountdown {
                session_id,
                seconds: clamped as f64,
            });
        }
    }

    pub const fn show_buddy(&self) -> bool {
        self.show_buddy
    }

    pub fn set_show_buddy(&mut self, show: bool) {
        self.show_buddy = show;
        self.store.set_bool("showBuddy", show);
        self.overlay.visible = show;
    }

    pub const fn follow_cursor(&self) -> bool {
        self.follow_cursor
    }

    pub fn set_follow_cursor(&mut self, follow: bool) {
        self.follow_cursor = follow;
        self.store.set_bool("followCursor", follow);
        self.overlay.follow_pointer = follow;
    }

    pub const fn speed(&self) -> f64 {
        self.speed
    }

    pub fn set_speed(&mut self, speed: f64) {
        self.speed = speed;
        self.store.set_f64("speed", speed);
    }

    pub const fn let_model_see_freefall(&self) -> bool {
        self.let_model_see_freefall
    }

    pub fn set_let_model_see_freefall(&mut self, visible: bool) {
        self.let_model_see_freefall = visible;
        self.store.set_bool("seeFreefall", visible);
    }

    pub const fn hide_password_managers(&self) -> bool {
        self.hide_password_managers
    }

    pub fn set_hide_password_managers(&mut self, hide: bool) {
        let changed = self.hide_password_managers != hide;
        self.hide_password_managers = hide;
        self.store.set_bool("hidePasswordManagers", hide);
        self.capture_changed(changed);
    }

    pub const fn drawing_on(&self) -> bool {
        self.drawing_on
    }

    pub fn set_drawing_on(&mut self, on: bool) {
        self.drawing_on = on;
        self.store.set_bool("drawingOn", on);
        self.overlay.drawing_paused = !on;
    }

    pub const fn drawings_visible(&self) -> bool {
        self.drawings_visible
    }

    pub fn set_drawings_visible(&mut self, visible: bool) {
        let changed = self.drawings_visible != visible;
        self.drawings_visible = visible;
        self.store.set_bool("drawingsVisible", visible);
        self.overlay.drawings_visible_to_model = visible;
        self.capture_changed(changed);
    }

    pub const fn cursor_speed(&self) -> FlightSpeed {
        self.cursor_speed
    }

    pub fn set_cursor_speed(&mut self, speed: FlightSpeed) {
        self.cursor_speed = speed;
        let raw = match speed {
            FlightSpeed::Slow => "slow",
            FlightSpeed::Normal => "normal",
            FlightSpeed::Fast => "fast",
        };
        self.store.set_string("cursorSpeed", Some(raw));
        self.overlay.cursor_speed = speed;
    }

    pub const fn onboarded(&self) -> bool {
        self.onboarded
    }

    pub fn set_onboarded(&mut self, onboarded: bool) {
        self.onboarded = onboarded;
        self.store.set_bool("onboarded", onboarded);
    }

    pub fn onboarding_resume_step(&self) -> Option<String> {
        self.store.get_string("onboardingStep")
    }

    pub fn set_onboarding_resume_step(&mut self, step: Option<&str>) {
        self.store.set_string("onboardingStep", step);
    }

    pub const fn capture_mode(&self) -> CaptureMode {
        self.capture_mode
    }

    pub fn set_capture_mode(&mut self, mode: CaptureMode) {
        let changed = self.capture_mode != mode;
        self.capture_mode = mode;
        let raw = match mode {
            CaptureMode::Screen => "screen",
            CaptureMode::App => "app",
        };
        self.store.set_string("captureMode", Some(raw));
        self.capture_changed(changed);
    }

    pub fn private_app(&self) -> &str {
        &self.private_app
    }

    pub fn set_private_app(&mut self, app: impl Into<String>) {
        let app = app.into();
        let changed = self.private_app != app;
        self.private_app = app;
        self.store.set_string("privateApp", Some(&self.private_app));
        self.capture_changed(changed && self.capture_mode == CaptureMode::App);
    }

    pub fn consent(&self) -> &Consent {
        &self.consent
    }

    pub fn set_consent(&mut self, consent: Consent) {
        self.consent = consent;
        let stored = self.consent.stored();
        self.store
            .set_string_array("disclosureRecipients", stored.as_deref());
    }

    pub const fn needs_disclosure(&self) -> bool {
        self.needs_disclosure
    }

    pub fn set_needs_disclosure(&mut self, needed: bool) {
        self.needs_disclosure = needed;
        self.disclosure_asked_for = if needed {
            let shown = self.shown_recipients();
            self.consent.unaccepted(&shown)
        } else {
            Vec::new()
        };
    }

    pub const fn auto_start_brain(&self) -> bool {
        self.auto_start_brain
    }

    pub fn set_auto_start_brain(&mut self, auto_start: bool) {
        self.auto_start_brain = auto_start;
        self.store.set_bool("autoStartBrain", auto_start);
    }

    pub const fn update_daily(&self) -> bool {
        self.update_daily
    }

    pub fn set_update_daily(&mut self, enabled: bool) {
        self.update_daily = enabled;
        self.store.set_bool("updateDailyCheck", enabled);
    }

    pub const fn voice_local(&self) -> bool {
        self.voice_local
    }

    /// Turning "Voice stays on this Mac" on ends Live (Live streams the mic),
    /// then restarts the owned brain.
    pub fn set_voice_local(&mut self, on: bool) {
        self.voice_local = on;
        self.store.set_bool("voiceLocal", on);
        if on && self.live {
            self.end_live(true);
        }
        self.brain_settings_changed();
    }

    pub fn voice_language(&self) -> &str {
        &self.voice_language
    }

    pub fn set_voice_language(&mut self, language: impl Into<String>) {
        self.voice_language = language.into();
        self.store
            .set_string("voiceLanguage", Some(&self.voice_language));
    }

    pub const fn pointer_tolerance(&self) -> PointerTolerance {
        self.pointer_tolerance
    }

    pub fn set_pointer_tolerance(&mut self, tolerance: PointerTolerance) {
        let changed = self.pointer_tolerance != tolerance;
        self.pointer_tolerance = tolerance;
        let raw = match tolerance {
            PointerTolerance::Sensitive => "sensitive",
            PointerTolerance::Standard => "standard",
            PointerTolerance::Assistive => "assistive",
        };
        self.store.set_string("pointerTolerance", Some(raw));
        if changed && self.session.is_some() {
            self.connect();
        }
    }

    pub const fn voice_on(&self) -> bool {
        self.voice_on
    }

    pub fn set_voice_on(&mut self, on: bool) {
        self.voice_on = on;
        self.store.set_bool("voiceOn", on);
        self.speech_changed();
    }

    pub const fn voice_engine(&self) -> SpeechEngineKind {
        self.voice_engine
    }

    pub fn set_voice_engine(&mut self, engine: SpeechEngineKind) {
        self.voice_engine = engine;
        self.store.set_string("voiceEngine", Some(engine.as_str()));
        self.speech_changed();
    }

    pub fn voice_name(&self) -> &str {
        &self.voice_name
    }

    pub fn set_voice_name(&mut self, name: impl Into<String>) {
        self.voice_name = name.into();
        self.store.set_string("voiceName", Some(&self.voice_name));
        self.speech_changed();
    }

    pub const fn voice_rate(&self) -> f64 {
        self.voice_rate
    }

    pub fn set_voice_rate(&mut self, rate: f64) {
        self.voice_rate = rate;
        self.store.set_f64("voiceRate", rate);
        self.speech_changed();
    }

    pub fn speech_model(&self) -> &str {
        &self.speech_model
    }

    pub fn set_speech_model(&mut self, model: impl Into<String>) {
        let model = model.into();
        if model == self.speech_model {
            return;
        }
        self.speech_model = model;
        self.store
            .set_string("speechModel", Some(&self.speech_model));
        if !self.speech_model.is_empty() && self.live {
            self.end_live(true);
        }
        self.brain_settings_changed();
    }

    pub fn live_provider(&self) -> &str {
        &self.live_provider
    }

    pub fn set_live_provider(&mut self, spec: impl Into<String>) {
        self.live_provider = spec.into();
        self.store
            .set_string("liveProvider", Some(&self.live_provider));
    }

    pub fn companion(&self) -> &CompanionSettings {
        &self.companion
    }

    pub fn set_companion(&mut self, mut next: CompanionSettings) {
        next.sanitize();
        let old = std::mem::replace(&mut self.companion, next);
        if let Ok(json) = serde_json::to_string(&self.companion) {
            self.store
                .set_string(CompanionSettings::DEFAULTS_KEY, Some(&json));
        }
        if self.companion.talk != old.talk {
            self.store.set_bool(CompanionSettings::TALK_MOVED_KEY, true);
        }
        if self.companion.talk != old.talk
            || self.companion.stop != old.stop
            || self.companion.open != old.open
        {
            self.emit(AppEffect::ShortcutsChanged);
        }
        if self.companion.memory_enabled != old.memory_enabled {
            self.send_memory();
        }
    }

    pub fn working_open_shortcut(&self) -> Option<&Shortcut> {
        if self.open_shortcut_note.is_none() {
            self.companion.open.as_ref()
        } else {
            None
        }
    }

    pub const fn reconnect_attempt(&self) -> usize {
        self.reconnect_attempt
    }

    // ------------------------------------------------------------------------
    // Spoken Replies & Onboarding Triggers
    // ------------------------------------------------------------------------

    pub const fn live_voice(&self) -> bool {
        FREEFALL_VOICE_OUTPUT && self.voice_on && !self.quiet_sessions
    }

    pub fn speech_settings(&self) -> SpeechSettings {
        SpeechSettings {
            enabled: self.voice_on,
            engine: self.voice_engine,
            voice: (!self.voice_name.is_empty()).then(|| self.voice_name.clone()),
            rate: self.voice_rate,
        }
    }

    pub fn speech_changed(&mut self) {
        let speak_live = self.live_voice();
        if let Some(session) = self.session.as_mut() {
            session.config.speak_live = speak_live;
            let session_id = session.id;
            self.emit(AppEffect::SetSessionSpeakLive {
                session_id,
                speak_live,
            });
            if FREEFALL_VOICE_OUTPUT {
                let settings = self.speech_settings();
                self.emit(AppEffect::UpdateSessionSpeech {
                    session_id,
                    settings,
                });
            }
        }
    }

    pub fn play_test_reply(&mut self, text: Option<&str>) {
        if !FREEFALL_VOICE_OUTPUT {
            return;
        }
        let mut settings = self.speech_settings();
        settings.enabled = true;
        self.emit(AppEffect::PlayTestReply {
            text: text.unwrap_or(TEST_REPLY_TEXT).to_owned(),
            settings,
        });
    }

    pub fn trigger_onboarding(&mut self) {
        self.emit(AppEffect::RunOnboarding);
    }

    pub fn trigger_open_update(&mut self) {
        self.emit(AppEffect::OpenUpdate);
    }

    // ------------------------------------------------------------------------
    // Brain Specs, Disclosure & What Leaves This Machine
    // ------------------------------------------------------------------------

    pub fn provider_spec(&self) -> String {
        BrainLaunch::spec(&self.provider, &self.model)
    }

    pub fn voice_kept_local(&self) -> bool {
        self.voice_local || !self.speech_model.is_empty()
    }

    pub fn brain_arguments(&self) -> Vec<String> {
        BrainLaunch::voice_serve_arguments(
            self.voice_local,
            &self.voice_language,
            &self.speech_model,
        )
    }

    pub const fn voice_stays_local(&self) -> bool {
        BrainLaunch::voice_stays_local(self.brain_reports_voice_local)
    }

    pub fn brain_base_url(&self, vendor: &str) -> Option<String> {
        disclosure_base_url(
            vendor,
            &self.host.env,
            self.host.brain_config_text.as_deref(),
        )
    }

    pub fn local_base_url(&self) -> Option<String> {
        self.brain_base_url("ollama")
    }

    pub fn decider_spec(&self) -> Option<String> {
        if let Some(reported) = &self.brain_reports_decider {
            return Some(reported.clone());
        }
        disclosure_decider_spec(&self.host.env, self.host.brain_config_text.as_deref())
    }

    pub fn recipients(&self, include_live: bool) -> Vec<String> {
        let live_spec = include_live.then(|| LiveProviders::for_app(Some(&self.live_provider)));
        let local_base = self.local_base_url();
        let decider = self.decider_spec();
        let brain_spec_refs: Vec<&str> = self
            .brain_reports_specs
            .iter()
            .map(String::as_str)
            .collect();
        let cfg = RecipientConfig {
            provider: &self.provider,
            model: Some(&self.model),
            live_provider: live_spec.as_deref(),
            openai_key: self.host.key_is_saved("OPENAI_API_KEY"),
            local_base_url: local_base.as_deref(),
            voice_local: self.voice_stays_local(),
            decider: decider.as_deref(),
            brain_specs: &brain_spec_refs,
        };
        disclosure_recipients_with_base_url(&cfg, |vendor| self.brain_base_url(vendor))
    }

    pub fn shown_recipients(&self) -> Vec<String> {
        self.recipients(self.live || self.wants_live)
    }

    pub fn disclosure_accepted(&self) -> bool {
        let shown = self.shown_recipients();
        self.consent.covers(&shown)
    }

    pub fn offers_retry(&self) -> bool {
        matches!(self.status, ConnectionStatus::Unreachable(_))
            || (self.status == ConnectionStatus::Off && self.needs_disclosure)
    }

    fn only_voice_leaves_for(&self, recs: &[String]) -> bool {
        disclosure_only_voice_leaves(
            recs,
            self.brain_reports_speech.as_deref(),
            self.brain_reports_screen_local,
            self.live,
            self.voice_on && self.voice_engine == SpeechEngineKind::OpenAi,
            |vendor| self.brain_base_url(vendor),
        )
    }

    pub fn only_voice_leaves(&self) -> bool {
        let recs = self.recipients(self.live);
        self.only_voice_leaves_for(&recs)
    }

    pub fn notes_recipient(&self) -> Option<String> {
        let local_base = self.local_base_url();
        disclosure_notes_recipient(&self.provider, Some(&self.model), local_base.as_deref())
    }

    pub fn disclosure_text(&self) -> String {
        let shown = self.shown_recipients();
        disclosure_first_run(
            &shown,
            self.voice_stays_local(),
            self.companion.memory_enabled,
        )
    }

    pub fn disclosure_new_line(&self) -> Option<String> {
        self.consent.accepted()?;
        let shown = self.shown_recipients();
        let unaccepted = self.consent.unaccepted(&shown);
        disclosure_new_recipients_line(&unaccepted)
    }

    pub fn shared_app(&self) -> Option<&str> {
        (!self.private_app.is_empty()).then_some(self.private_app.as_str())
    }

    pub fn menu_bar_activity(&self) -> MenuBarActivity {
        MenuBarActivity::new(
            if self.status == ConnectionStatus::Connected {
                self.label
            } else {
                CompanionState::Idle
            },
            self.listening || self.live,
        )
    }

    pub fn sending_text(&self) -> String {
        let recs = self.recipients(self.live);
        let only_voice = self.only_voice_leaves_for(&recs);
        disclosure_indicator(
            self.capture_mode,
            self.shared_app(),
            &recs,
            self.menu_bar_activity().is_active(),
            self.voice_stays_local(),
            only_voice,
        )
    }

    pub fn menu_bar_title(&self) -> String {
        let recs = self.recipients(self.live);
        let only_voice = self.only_voice_leaves_for(&recs);
        disclosure_menu_bar_title(
            self.capture_mode,
            self.shared_app(),
            &recs,
            self.menu_bar_activity().is_active(),
            only_voice,
        )
    }

    pub fn capture_changed(&mut self, changed: bool) {
        if changed && self.session.is_some() {
            self.connect();
        }
    }

    /// User clicked "I understand" on the disclosure window.
    pub fn accept_disclosure(&mut self) {
        let wanted = self.needs_disclosure;
        let live_wanted = self.wants_live;
        let shown = self.shown_recipients();
        self.consent.accept(&shown);
        let stored = self.consent.stored();
        self.store
            .set_string_array("disclosureRecipients", stored.as_deref());
        self.set_needs_disclosure(false);
        self.wants_live = false;
        if live_wanted {
            self.set_live(true);
        } else if wanted || !self.pending_text.is_empty() || self.demo == DemoState::Running {
            self.connect();
        }
    }

    pub fn effective_mode(&self) -> InputMode {
        BrainLaunch::effective_mode(
            self.forced_mode.unwrap_or(self.mode),
            &self.provider,
            self.drive_consent,
        )
    }

    pub fn key_accounts_for_brain(&self) -> Vec<String> {
        BrainLaunch::brain_key_accounts(
            &self.provider,
            &LiveProviders::for_app(Some(&self.live_provider)),
        )
    }

    pub fn brain_url_check(&self) -> BrainUrlCheck {
        BrainLaunch::check_session_url(&self.brain_url, self.allowed_lan_brain_host.as_deref())
    }

    pub fn remote_brain_note(&self) -> Option<String> {
        match self.brain_url_check() {
            BrainUrlCheck::Ok(url) => BrainLaunch::remote_note(&url),
            _ => None,
        }
    }

    pub fn connected_remote_note(&self) -> Option<String> {
        self.session
            .as_ref()
            .and_then(|s| BrainLaunch::remote_note(&s.config.brain_url))
    }

    pub fn lan_host_awaiting_allow(&self) -> Option<String> {
        match self.brain_url_check() {
            BrainUrlCheck::PlainLanNotAllowed { host } => Some(host),
            _ => None,
        }
    }

    pub fn external_brain_note(&self) -> String {
        let key_saved = BrainLaunch::provider(&self.provider)
            .key_account
            .is_some_and(|acc| self.host.key_is_saved(acc));
        BrainLaunch::external_brain_note(&self.brain_url, &self.provider, key_saved)
    }

    // ------------------------------------------------------------------------
    // Readiness & Permissions
    // ------------------------------------------------------------------------

    pub fn current_permissions(&self, now: SystemTime) -> Permissions {
        let mut p = self.host.permissions;
        let last_frame = self.session.as_ref().and_then(|s| s.last_screen_frame_at);
        p.screen_frames_seen = InputReadiness::frames_seen(last_frame, now);
        p
    }

    pub fn record_status(&mut self, permissions: Option<Permissions>, now: SystemTime) {
        let perms = permissions.unwrap_or_else(|| self.current_permissions(now));
        let key = BrainLaunch::provider(&self.provider)
            .key_account
            .map(|acc| {
                if self.host.key_is_saved(acc) {
                    "saved"
                } else {
                    "missing"
                }
            })
            .unwrap_or("not-needed");
        let status = ReadinessStatus::new(
            now,
            self.host.app_path.clone(),
            perms,
            self.provider.clone(),
            key,
            self.shortcut_note.clone(),
        );
        self.emit(AppEffect::RecordReadiness(status));
    }

    pub fn check_readiness(
        &mut self,
        input: ReadinessInput,
        now: SystemTime,
    ) -> Option<ReadinessProblem> {
        let perms = self.current_permissions(now);
        self.record_status(Some(perms), now);
        if self.quiet_sessions {
            return None;
        }
        InputReadiness::blocking(&perms, input, false)
    }

    pub fn missing_key(&self) -> Option<String> {
        let p = BrainLaunch::provider(&self.provider);
        let account = p.key_account?;
        if self.host.key_is_saved(account) {
            None
        } else {
            Some(format!(
                "{} needs a key. Paste it in Settings > Models.",
                p.name
            ))
        }
    }

    pub fn current_task(&self) -> Option<&TaskRecord> {
        TaskBook::active_index(self.brain_session.as_deref(), &self.tasks)
            .map(|idx| &self.tasks[idx])
    }

    pub fn recent_tasks(&self) -> Vec<&TaskRecord> {
        self.tasks
            .iter()
            .filter(|t| t.state != "active")
            .take(3)
            .collect()
    }

    // ------------------------------------------------------------------------
    // Session & Brain Lifecycle
    // ------------------------------------------------------------------------

    fn save_history(&self) {
        if self.persists_history {
            self.host
                .history_store
                .save(&self.tasks, self.brain_session.as_deref());
        }
    }

    /// Marks any `active` or `queued` tasks as `stopped` when a session ends or on relaunch.
    pub fn retire_unfinished_tasks(&mut self) {
        self.brain_session = None;
        let mut changed = false;
        for task in &mut self.tasks {
            if task.state == "active" || task.state == "queued" {
                task.state = "stopped".to_owned();
                changed = true;
            }
        }
        if changed {
            self.save_history();
        }
    }

    fn close_session(&mut self) {
        if let Some(old) = self.session.take() {
            self.emit(AppEffect::CloseSession { session_id: old.id });
        }
        self.retire_unfinished_tasks();
    }

    /// Starts the local brain if needed (and allowed), then opens a session.
    pub fn connect(&mut self) {
        if self.reconnect_scheduled {
            self.reconnect_scheduled = false;
            self.emit(AppEffect::CancelReconnect);
        }
        self.connection_attempt = self.connection_attempt.wrapping_add(1);
        let attempt = self.connection_attempt;
        self.close_session();
        self.brain_reports_voice_local = None;
        self.brain_reports_specs.clear();
        self.brain_reports_speech = None;
        self.brain_reports_screen_local = None;
        self.brain_reports_decider = None;

        if !(self.disclosure_accepted() || self.first_look) {
            self.status = ConnectionStatus::Off;
            if self.live {
                self.end_live(false);
            }
            self.set_needs_disclosure(true);
            self.emit(AppEffect::ShowDisclosure);
            return;
        }

        let check = self.brain_url_check();
        let url = match check {
            BrainUrlCheck::Ok(url) => url,
            other => {
                let why = BrainLaunch::refusal(&other).unwrap_or_else(|| {
                    "Enter a valid ws:// or wss:// address in Settings > Brain.".to_owned()
                });
                self.status = ConnectionStatus::Unreachable(why.clone());
                self.brain_note = Some(why.clone());
                self.fail_pending(&why);
                self.end_live_without_session();
                return;
            }
        };

        if self.first_look && !BrainLaunch::first_look_allowed(self.auto_start_brain, &url, false) {
            self.status = ConnectionStatus::Off;
            self.fail_pending(
                "The first look needs Freefall to start its own brain on this Mac (Settings > Brain).",
            );
            return;
        }

        self.status = ConnectionStatus::Connecting;
        let local = BrainLaunch::local_endpoint(&url).is_some();
        if !(self.auto_start_brain && local) {
            self.brain_note = if self.brain.running && local {
                None
            } else {
                Some(self.external_brain_note())
            };
            self.open_session(&url);
            return;
        }

        self.brain_note = if self.brain.running {
            None
        } else {
            Some("Starting the brain".to_owned())
        };
        let provider_spec = self.brain_provider_spec();
        let arguments = self.brain_arguments();
        let key_accounts = self.brain_accounts();
        self.emit(AppEffect::EnsureBrain {
            attempt,
            url,
            provider_spec,
            arguments,
            key_accounts,
        });
    }

    /// Completion handler for [`AppEffect::EnsureBrain`].
    pub fn handle_brain_outcome(&mut self, attempt: u64, url: &str, outcome: BrainOutcome) {
        if attempt != self.connection_attempt {
            return;
        }
        match &outcome {
            BrainOutcome::Failed(_) => self.emit(AppEffect::BrainHealth(false)),
            BrainOutcome::Started => self.emit(AppEffect::BrainHealth(true)),
            BrainOutcome::AlreadyRunning => {}
        }
        match outcome {
            BrainOutcome::Started => {
                self.brain.running = true;
                self.brain_note = self.brain.moved_note.clone();
                self.open_session(url);
            }
            BrainOutcome::AlreadyRunning if !self.brain.running => {
                let why = BrainLaunch::foreign_listener_note(url);
                self.brain_note = Some(why.clone());
                self.status = ConnectionStatus::Unreachable(why.clone());
                self.fail_pending(&why);
                self.end_live_without_session();
            }
            BrainOutcome::AlreadyRunning => {
                self.brain_note = None;
                self.open_session(url);
            }
            BrainOutcome::Failed(why) => {
                self.brain_note = Some(why.clone());
                self.status = ConnectionStatus::Unreachable(why.clone());
                self.fail_pending(&why);
                self.end_live_without_session();
                if self.reconnect_attempt > 0 {
                    self.recover(&why);
                }
            }
        }
    }

    fn end_live_without_session(&mut self) {
        if !self.live {
            return;
        }
        self.end_live(false);
        self.overlay.show_error("No brain to talk to: Live is off");
    }

    /// Restarts or reconnects when a provider, model, key, or voice setting changes.
    pub fn brain_settings_changed(&mut self) {
        let first_consent_pending =
            self.consent.accepted().is_none() || (!self.onboarded && !self.disclosure_accepted());
        if first_consent_pending && !self.first_look {
            if self.brain.running {
                self.brain.running = false;
                self.emit(AppEffect::StopOwnBrain {
                    then_connect: false,
                });
            }
            return;
        }
        match BrainLaunch::settings_change(self.brain.running, self.session.is_some()) {
            BrainSettingsChange::Nothing => {
                if self.needs_disclosure {
                    let shown = self.shown_recipients();
                    if self.consent.unaccepted(&shown) != self.disclosure_asked_for {
                        self.set_needs_disclosure(false);
                        self.connect();
                    }
                }
            }
            BrainSettingsChange::Reconnect => self.connect(),
            BrainSettingsChange::Restart => {
                self.brain.running = false;
                self.emit(AppEffect::StopOwnBrain { then_connect: true });
            }
        }
    }

    /// Completion callback after [`AppEffect::StopOwnBrain`] finishes when `then_connect == true`.
    pub fn handle_own_brain_stopped(&mut self, then_connect: bool) {
        self.brain.running = false;
        if then_connect {
            self.connect();
        }
    }

    /// Onboarding model-card selection.
    pub fn choose_model(&mut self, name: &str) {
        self.set_provider_picked_for_me(false);
        if name == CHATGPT_PROVIDER_NAME {
            self.set_use_chatgpt_plan(true);
            return;
        }
        if self.provider == name {
            return;
        }
        if name == "Demo" {
            self.use_demo_model();
        } else {
            let preselected = ModelChoice::preselected_model(name, &self.host.model_picks);
            self.set_provider(name);
            self.set_model(preselected);
        }
        self.brain_settings_changed();
    }

    /// True while the selected provider is the ChatGPT subscription plan.
    pub fn use_chatgpt_plan(&self) -> bool {
        self.provider == CHATGPT_PROVIDER_NAME
    }

    /// Toggles "Use my ChatGPT plan", saving/restoring the previous real provider.
    pub fn set_use_chatgpt_plan(&mut self, on: bool) {
        if on == self.use_chatgpt_plan() {
            return;
        }
        if on {
            self.store
                .set_string("providerBeforeChatGPT", Some(&self.provider));
            self.store
                .set_string("modelBeforeChatGPT", Some(&self.model));
            let default_model = BrainLaunch::provider(CHATGPT_PROVIDER_NAME)
                .default_model
                .to_owned();
            self.set_provider(CHATGPT_PROVIDER_NAME);
            self.set_model(default_model);
        } else {
            let before = self.store.get_string("providerBeforeChatGPT");
            let restored = ModelChoice::provider_after_chatgpt_off(before.as_deref());
            let model = if before.as_deref() == Some(restored.as_str()) {
                self.store.get_string("modelBeforeChatGPT")
            } else {
                None
            }
            .unwrap_or_else(|| ModelChoice::preselected_model(&restored, &self.host.model_picks));
            self.set_provider(restored);
            self.set_model(model);
        }
        self.brain_settings_changed();
    }

    /// Popover readiness offer when the current model cannot do real work.
    pub fn model_offer(&self) -> Option<ModelOffer> {
        ModelChoice::offer(&self.provider, self.chatgpt_sign_in, |acc| {
            self.host.key_is_saved(acc)
        })
    }

    /// Accepts the popover model offer; returns `false` when caller should open Settings > Models.
    pub fn accept_model_offer(&mut self) -> bool {
        let Some(name) = self.model_offer().and_then(|o| o.provider) else {
            return false;
        };
        if name == CHATGPT_PROVIDER_NAME {
            self.set_use_chatgpt_plan(true);
        } else {
            let model = ModelChoice::preselected_model(&name, &self.host.model_picks);
            self.set_provider(name);
            self.set_model(model);
            self.brain_settings_changed();
        }
        if self.session.is_none() {
            self.connect();
        }
        true
    }

    /// Called after saving a key for `account`: leaves Demo automatically and restarts brain.
    pub fn key_saved(&mut self, account: &str) {
        if let Some(name) = ModelChoice::provider_after_saving_key(&self.provider, account) {
            let model = ModelChoice::preselected_model(&name, &self.host.model_picks);
            self.set_provider(name);
            self.set_model(model);
        }
        self.brain_settings_changed();
    }

    /// Called when an interactive ChatGPT sign-in succeeds.
    pub fn use_new_chatgpt_sign_in(&mut self) {
        if !self.agent_accounts.is_empty() {
            self.agent_accounts
                .insert(AgentCli::Codex, AccountStatus::SignedIn);
        }
        if !self.use_chatgpt_plan() {
            self.set_use_chatgpt_plan(true);
        } else if self.brain.running {
            self.emit(AppEffect::RestartBrainForNewSignIn);
        }
    }

    pub fn fail_pending(&mut self, why: &str) {
        self.pending_text.clear();
        if self.first_look {
            self.first_look_state = DemoState::Failed(why.to_owned());
            self.end_first_look();
            return;
        }
        if self.demo == DemoState::Running {
            self.demo = DemoState::Failed(why.to_owned());
            self.forced_mode = None;
        }
    }

    /// Builds a fail-safe [`SessionConfig`] for `url`.
    pub fn session_config(&self, url: &str) -> SessionConfig {
        let mut cfg = SessionConfig {
            brain_url: url.to_owned(),
            owner_token: None,
            mode: self.effective_mode(),
            drive_consent: self.drive_consent,
            capture_mode: self.capture_mode,
            target_app: if self.capture_mode == CaptureMode::App {
                self.shared_app().map(str::to_owned)
            } else {
                None
            },
            confirmations: self.confirm_risky,
            confirm_countdown: self.countdown as f64,
            capture_enabled: self.disclosure_accepted(),
            blank_frames: false,
            input_tap: true,
            fly_to_targets: true,
            pointer_tolerance: self.pointer_tolerance,
            include_own_windows: self.let_model_see_freefall,
            hide_password_managers: self.hide_password_managers,
            drawings_visible: self.drawings_visible,
            speak_live: self.live_voice(),
            speech: FREEFALL_VOICE_OUTPUT.then(|| self.speech_settings()),
            speech_locale: (!self.voice_language.is_empty()).then(|| self.voice_language.clone()),
            on_device_speech_enabled: true,
        };
        if self.quiet_sessions || self.first_look {
            cfg = Self::without_capture(cfg, !self.quiet_sessions);
        }
        cfg
    }

    /// Strips capture, input tap, voice, and on-device speech from `base` (for first-look or self-test).
    pub fn without_capture(mut cfg: SessionConfig, draw_on_screen: bool) -> SessionConfig {
        cfg.capture_enabled = false;
        cfg.blank_frames = true;
        cfg.input_tap = false;
        cfg.fly_to_targets = draw_on_screen && cfg.fly_to_targets;
        cfg.speak_live = false;
        cfg.speech = None;
        cfg.on_device_speech_enabled = false;
        cfg
    }

    pub fn open_session(&mut self, url: &str) {
        self.close_session();
        let mut cfg = self.session_config(url);
        if let Some(own) = self.brain.owner_connection.clone() {
            cfg.brain_url = own.url;
            cfg.owner_token = Some(own.token);
        } else if self.auto_start_brain && BrainLaunch::local_endpoint(url).is_some() {
            let why = OWN_BRAIN_MISSING_NOTE.to_owned();
            self.brain_note = Some(why.clone());
            self.status = ConnectionStatus::Unreachable(why.clone());
            self.fail_pending(&why);
            self.end_live_without_session();
            if self.reconnect_attempt > 0 {
                self.recover(&why);
            }
            return;
        }
        self.overlay.visible_to_capture = self.let_model_see_freefall;
        self.overlay.drawings_visible_to_model = self.drawings_visible;
        self.next_session_id = self.next_session_id.wrapping_add(1);
        let session_id = self.next_session_id;
        self.status = ConnectionStatus::Connecting;
        self.session = Some(ActiveSession {
            id: session_id,
            config: cfg.clone(),
            stopped: false,
            last_screen_frame_at: None,
        });
        self.emit(AppEffect::OpenSession {
            session_id,
            config: cfg,
        });
    }

    // ------------------------------------------------------------------------
    // Session Event Handlers (mirroring wire(_:))
    // ------------------------------------------------------------------------

    fn is_current_session(&self, session_id: u64) -> bool {
        self.session.as_ref().is_some_and(|s| s.id == session_id)
    }

    /// Handles `session.created` for `session_id`.
    pub fn handle_session_connected(&mut self, session_id: u64, created: SessionCreated) {
        if !self.is_current_session(session_id) {
            return;
        }
        let brain_is_here = self
            .session
            .as_ref()
            .is_some_and(|s| BrainLaunch::local_endpoint(&s.config.brain_url).is_some());

        self.status = ConnectionStatus::Connected;
        self.brain_session = Some(created.session);
        self.brain_reports_voice_local = created.voice_local;
        self.brain_reports_decider = created.decider.clone();

        let reports_jobs = created.provider.is_some() || created.decider.is_some();
        let stt = if created.voice_local == Some(true) {
            None
        } else {
            created
                .stt
                .or_else(|| reports_jobs.then(|| UNKNOWN_SPEECH_SPEC.to_owned()))
        };
        self.brain_reports_specs = [created.provider, created.decider, stt.clone()]
            .into_iter()
            .flatten()
            .collect();
        self.brain_reports_speech = stt;

        self.brain_reports_screen_local = if brain_is_here {
            created.screen_local
        } else {
            Some(false)
        };

        // Re-check consent against what the connected brain actually reported.
        if !(self.disclosure_accepted() || self.first_look) {
            if let Some(old) = self.session.take() {
                self.emit(AppEffect::CloseSession { session_id: old.id });
            }
            self.status = ConnectionStatus::Off;
            if self.live {
                self.end_live(false);
            }
            self.set_needs_disclosure(true);
            self.emit(AppEffect::ShowDisclosure);
            return;
        }

        self.remembered_task_ids.clear();
        if !self.first_look {
            self.send_memory();
        }
        let queued = std::mem::take(&mut self.pending_text);
        for item in queued {
            self.emit(AppEffect::SendText {
                session_id,
                text: item.text,
                replay: item.replay,
            });
        }
        if self.reconnect_attempt > 0 {
            self.reconnect_attempt = 0;
            self.notify(CompanionNotice::reconnected(), CompanionState::Done);
        }
        if self.live && !self.voice_kept_local() && !self.voice_stays_local() {
            self.live_ran = false;
            let live_provider = LiveProviders::for_app(Some(&self.live_provider));
            self.emit(AppEffect::StartLive {
                session_id,
                provider: live_provider,
            });
        } else if self.live {
            self.end_live(false);
        }
    }

    /// Handles a session disconnect for `session_id`.
    pub fn handle_session_disconnected(&mut self, session_id: u64, reason: &str) {
        if !self.is_current_session(session_id) {
            return;
        }
        let url = self
            .session
            .as_ref()
            .map(|s| s.config.brain_url.clone())
            .unwrap_or_default();
        let lost = self.status == ConnectionStatus::Connected || self.reconnect_attempt > 0;
        self.retire_unfinished_tasks();
        let why = BrainLaunch::scrub(reason, &url);
        self.status = ConnectionStatus::Unreachable(why.clone());
        self.fail_pending(&why);
        if self.live {
            self.end_live(false);
        }
        if lost {
            self.recover(&why);
        }
        if why == DRIVE_NEEDS_INPUT_MONITORING {
            let problem = InputReadiness::input_monitoring();
            self.notify(
                CompanionNotice::new(problem.short, problem.full),
                CompanionState::Error,
            );
        }
    }

    /// Handles `live.state` for `session_id`.
    pub fn handle_live_state(&mut self, session_id: u64, event: LiveStateEvent) {
        if !self.is_current_session(session_id) {
            return;
        }
        self.live_detail = event.error.clone().or_else(|| {
            event.provider.as_deref().map(|p| {
                let name = p.rsplit(':').next().unwrap_or("");
                let fps = event.fps.unwrap_or(1.0).round() as i64;
                format!("{name} · {fps} fps")
            })
        });
        if event.on {
            self.live_error = None;
            self.live_ran = true;
        }
        if !event.on && self.live {
            self.end_live(false);
            if let Some(error) = event.error
                && !error.is_empty()
            {
                let short = if error.starts_with("Live needs") {
                    "Live needs an API key"
                } else if self.live_ran {
                    "Live stopped"
                } else {
                    "Live did not start"
                };
                self.live_error = Some(error);
                self.overlay.show_error(short);
            }
        }
    }

    /// Handles `say` text from the brain.
    pub fn handle_say(&mut self, text: &str) {
        self.demo_said = text.to_owned();
        self.show_answer(text);
    }

    /// Handles `computer.label.updated`.
    pub fn handle_label(&mut self, label: &str) {
        self.label = CompanionState::from_label(label);
    }

    /// True while either push-to-talk or Live has the microphone open.
    pub const fn microphone_open(&self) -> bool {
        self.listening || self.live
    }

    /// Handles `task.updated` strictly for the current open session.
    pub fn handle_task_updated(&mut self, session_id: u64, update: TaskUpdated) {
        if !self.is_current_session(session_id) || self.brain_session.is_none() {
            return;
        }
        self.task_updated(update);
    }

    /// Handles `command_done` for a wire command.
    pub fn handle_command_done(&mut self, cmd: WireCommand, outcome: ExecOutcome) {
        if cmd.line.starts_with("type ") {
            self.insert_finished(outcome.ok, cmd.mode == InputMode::DryRun.as_str());
        }
        self.command_done(cmd, outcome);
    }

    /// Handles a wire `error` event.
    pub fn handle_error(&mut self, err: WireError) {
        if err.code == "insert" || err.code == "bad_event" {
            self.insert_finished(false, false);
        }
        let notice = CompanionNotice::error(&err.code, &err.message);
        if notice.full != notice.short {
            self.show_problem(&notice.full);
        }
    }

    /// Handles a `clock` timing report.
    pub fn handle_clock(&mut self, report: ClockReport) {
        self.clock(report);
    }

    /// PID of the app to restore keyboard focus to in Drive mode, if still bound.
    pub fn app_to_give_back(&self) -> Option<u32> {
        let back = self.app_before_box?;
        let current = self.host.process_identities.get(&back.pid).copied();
        ProcessIdentity::still_bound(back, current).then_some(back.pid)
    }

    // ------------------------------------------------------------------------
    // Ask & Drive Focus Return
    // ------------------------------------------------------------------------

    /// Sends a typed (or replayed) user request, honoring readiness gates and
    /// Drive focus return.
    pub fn ask(&mut self, text: &str, replay: bool, now: SystemTime) {
        let t = text.trim();
        if t.is_empty() {
            return;
        }
        if let Some(problem) = self.check_readiness(ReadinessInput::Typed, now) {
            self.notify(
                CompanionNotice::new(problem.short, problem.full),
                CompanionState::Error,
            );
            return;
        }
        self.draft.clear();

        let back = self.take_focus_return();
        let release_box = back.is_none() && self.box_keeps_keyboard();
        if release_box {
            self.emit(AppEffect::CloseCommandBox);
        }

        if let Some(session) = self.session.as_ref()
            && self.status == ConnectionStatus::Connected
            && self.disclosure_accepted()
        {
            let session_id = session.id;
            let stopped_before = session.stopped;
            if release_box {
                self.emit(AppEffect::SendAskWithStateReport {
                    session_id,
                    text: t.to_owned(),
                    replay,
                });
            } else if let Some(back) = back {
                self.next_focus_request_id = self.next_focus_request_id.wrapping_add(1);
                let request_id = self.next_focus_request_id;
                let activated = self.return_focus(back, Some(request_id));
                if !activated {
                    // Process exited or could not activate: dispatch immediately (ask is never dropped).
                    self.dispatch_after_focus_return(
                        session_id,
                        stopped_before,
                        t.to_owned(),
                        replay,
                    );
                } else {
                    self.pending_focus_return = Some(FocusReturnPending {
                        request_id,
                        session_id,
                        stopped_before,
                        text: t.to_owned(),
                        replay,
                        target: back,
                    });
                }
            } else {
                self.emit(AppEffect::SendText {
                    session_id,
                    text: t.to_owned(),
                    replay,
                });
            }
        } else {
            if let Some(back) = back {
                let _ = self.return_focus(back, None);
            }
            self.pending_text.push(PendingText::new(t, replay));
            if self.status != ConnectionStatus::Connecting {
                self.connect();
            }
        }
    }

    /// Completes a pending Drive focus-return wait (when the target app becomes
    /// frontmost or `focus_return_wait` expires).
    pub fn complete_focus_return(&mut self, request_id: u64) {
        let Some(pending) = self.pending_focus_return.take() else {
            return;
        };
        if pending.request_id != request_id {
            self.pending_focus_return = Some(pending);
            return;
        }
        self.dispatch_after_focus_return(
            pending.session_id,
            pending.stopped_before,
            pending.text,
            pending.replay,
        );
    }

    fn dispatch_after_focus_return(
        &mut self,
        session_id: u64,
        stopped_before: bool,
        text: String,
        replay: bool,
    ) {
        let Some(current) = self.session.as_ref() else {
            self.pending_text.push(PendingText::new(text, replay));
            if self.status != ConnectionStatus::Connecting {
                self.connect();
            }
            return;
        };
        if current.id != session_id {
            self.pending_text.push(PendingText::new(text, replay));
            if self.status != ConnectionStatus::Connecting {
                self.connect();
            }
            return;
        }
        if current.stopped && !stopped_before {
            if self.draft.is_empty() {
                self.draft = text;
            }
            return;
        }
        self.emit(AppEffect::SendAskWithStateReport {
            session_id,
            text,
            replay,
        });
    }

    /// Command box opened but another app kept keyboard focus.
    pub fn keyboard_missed(&mut self) {
        self.emit(AppEffect::LogSession(
            "command box open without the keyboard (another app kept it)".to_owned(),
        ));
        self.notify(
            CompanionNotice::new(
                "Typing is not reaching Freefall",
                "The app in front kept the keyboard. Click the Freefall box, then type.",
            ),
            CompanionState::Error,
        );
    }

    /// Notes that `pid` became frontmost (ignores our own process).
    pub fn app_activated(&mut self, pid: u32) {
        if pid == self.host.own_pid {
            return;
        }
        self.app_before_box = self.host.process_identities.get(&pid).copied();
    }

    /// Notes the current frontmost app just before opening the command box.
    pub fn note_box_opening(&mut self) {
        if let Some(pid) = self.host.frontmost_pid {
            self.app_activated(pid);
        }
    }

    /// App to give keyboard focus back to in Drive mode when Freefall is frontmost.
    pub fn take_focus_return(&self) -> Option<ProcessIdentity> {
        let mode = self
            .session
            .as_ref()
            .map_or_else(|| self.effective_mode(), |s| s.config.mode);
        if mode != InputMode::Drive || self.host.frontmost_pid != Some(self.host.own_pid) {
            return None;
        }
        self.app_before_box
    }

    /// True in Drive mode when the non-activating command box currently holds the keyboard.
    pub fn box_keeps_keyboard(&self) -> bool {
        let mode = self
            .session
            .as_ref()
            .map_or_else(|| self.effective_mode(), |s| s.config.mode);
        mode == InputMode::Drive && self.host.command_box_has_keyboard
    }

    /// Closes the command box and activates `back` if it is still the same process instance.
    /// Returns `true` when activation was requested (caller waits for completion/timeout).
    pub fn return_focus(&mut self, back: ProcessIdentity, request_id: Option<u64>) -> bool {
        self.emit(AppEffect::CloseCommandBox);
        let current = self.host.process_identities.get(&back.pid).copied();
        if !ProcessIdentity::still_bound(back, current) || !self.host.activate_app_ok {
            return false;
        }
        self.emit(AppEffect::ActivateApp {
            pid: back.pid,
            request_id,
        });
        true
    }

    // ------------------------------------------------------------------------
    // First-Run Dry Run & Pre-Disclosure First Look
    // ------------------------------------------------------------------------

    pub fn use_demo_model(&mut self) {
        let default_model = BrainLaunch::provider("Demo").default_model.to_owned();
        self.set_provider("Demo");
        self.set_model(default_model);
    }

    pub fn run_demo(&mut self) {
        if let Some(missing) = self.missing_key() {
            self.demo = DemoState::Failed(format!("{missing} Or go back and pick the Demo model."));
            return;
        }
        self.demo = DemoState::Running;
        self.demo_instant = false;
        self.demo_said.clear();
        self.demo_task_id = None;
        self.forced_mode = Some(InputMode::DryRun);
        self.pending_text = vec![PendingText::from(DEMO_PROMPT_TEXT)];
        self.connect();
    }

    pub fn run_instant_demo(&mut self) {
        self.demo = DemoState::Running;
        self.demo_instant = true;
        self.demo_said.clear();
        self.demo_task_id = None;
        self.forced_mode = Some(InputMode::DryRun);
        self.pending_text = vec![PendingText::from(INSTANT_DEMO_TEXT)];
        self.connect();
    }

    pub fn first_look_available(&self) -> bool {
        BrainLaunch::first_look_allowed(
            self.auto_start_brain,
            &self.brain_url,
            self.session.is_some(),
        )
    }

    pub fn brain_accounts(&self) -> Vec<String> {
        if self.first_look {
            Vec::new()
        } else {
            self.key_accounts_for_brain()
        }
    }

    pub fn brain_provider_spec(&self) -> String {
        if self.first_look {
            BrainLaunch::spec(FIRST_LOOK_PROVIDER, "")
        } else {
            self.provider_spec()
        }
    }

    /// Starts onboarding's pre-disclosure "See it work first" dry run.
    pub fn run_first_look(&mut self) {
        if !self.first_look_available() || self.first_look {
            return;
        }
        self.first_look = true;
        self.first_look_state = DemoState::Running;
        self.first_look_ms = None;
        self.first_look_task_id = None;
        self.first_look_started = Some(self.host.audio_clock_secs);
        self.forced_mode = Some(InputMode::DryRun);
        self.pending_text = vec![PendingText::from(INSTANT_DEMO_TEXT)];
        self.connect();
    }

    /// Closes the first look session and stops its Demo brain if consent is not yet given.
    pub fn end_first_look(&mut self) {
        self.first_look = false;
        self.forced_mode = None;
        self.pending_text.clear();
        if let Some(old) = self.session.take() {
            self.emit(AppEffect::CloseSession { session_id: old.id });
        }
        self.status = ConnectionStatus::Off;
        if !self.disclosure_accepted() && self.brain.running {
            self.brain.running = false;
            self.emit(AppEffect::StopOwnBrain {
                then_connect: false,
            });
        }
    }

    pub fn cancel_first_look(&mut self, why: &str) {
        if !self.first_look {
            return;
        }
        self.first_look_state = DemoState::Failed(why.to_owned());
        self.end_first_look();
    }

    pub fn demo_progress(&mut self, update: &TaskUpdated) {
        if self.first_look {
            if self.first_look_task_id.is_none() {
                self.first_look_task_id = Some(update.task_id.clone());
            }
            if self.first_look_task_id.as_deref() != Some(update.task_id.as_str())
                || (update.state != "done" && update.state != "stopped")
            {
                return;
            }
            self.first_look_ms = self
                .first_look_started
                .map(|start| ((self.host.audio_clock_secs - start) * 1000.0).round() as i64);
            self.first_look_state = if update.state == "done" {
                DemoState::Done {
                    planned: 0,
                    said: String::new(),
                }
            } else {
                DemoState::Failed(
                    update
                        .notes
                        .as_ref()
                        .and_then(|n| n.last().cloned())
                        .unwrap_or_else(|| "The first look stopped before it finished.".to_owned()),
                )
            };
            self.end_first_look();
            return;
        }

        if self.demo != DemoState::Running {
            return;
        }
        if self.demo_task_id.is_none() {
            self.demo_task_id = Some(update.task_id.clone());
        }
        if self.demo_task_id.as_deref() != Some(update.task_id.as_str())
            || (update.state != "done" && update.state != "stopped")
        {
            return;
        }
        let planned = self
            .tasks
            .iter()
            .find(|r| {
                run_matches_task(
                    r.run.as_deref(),
                    self.brain_session.as_deref(),
                    &update.task_id,
                )
            })
            .map_or(0, |r| r.steps.len());
        self.demo = if update.state == "done" {
            DemoState::Done {
                planned,
                said: self.demo_said.clone(),
            }
        } else {
            DemoState::Failed(
                update
                    .notes
                    .as_ref()
                    .and_then(|n| n.last().cloned())
                    .unwrap_or_else(|| "The dry run stopped before it finished.".to_owned()),
            )
        };
        self.forced_mode = None;
        self.connect();
    }

    /// Stops any active task, drops queued requests, and cancels an active first look.
    pub fn stop(&mut self) {
        self.pending_text.clear();
        if let Some(session) = self.session.as_mut() {
            session.stopped = true;
            let session_id = session.id;
            self.emit(AppEffect::UserStop { session_id });
        }
        self.cancel_first_look("Stopped before it finished.");
    }

    // ------------------------------------------------------------------------
    // Microphone Audio Arrival Watchdog, Live & Push-to-Talk
    // ------------------------------------------------------------------------

    fn begin_audio_capture(&mut self, requires_live: bool) -> u64 {
        self.audio_warning_showing = false;
        let now = self.host.audio_clock_secs;
        let generation = {
            let mut guard = self.audio_watch.lock();
            guard.generation = guard.generation.wrapping_add(1);
            guard.watch.start(now);
            guard.generation
        };
        self.emit(AppEffect::StartMic {
            device_id: self.chosen_microphone(),
            generation,
            requires_live,
        });
        generation
    }

    fn end_audio_capture(&mut self) {
        self.audio_warning_showing = false;
        {
            let mut guard = self.audio_watch.lock();
            guard.generation = guard.generation.wrapping_add(1);
            guard.watch.stop();
        }
        self.overlay.mic_level = 0.0;
    }

    /// Current audio capture generation (passed into `on_mic_chunk` / `on_mic_level`).
    pub fn current_audio_generation(&self) -> u64 {
        self.audio_watch.lock().generation
    }

    /// Delivers a microphone RMS level update for `generation` (stale generations are dropped).
    pub fn on_mic_level(&mut self, generation: u64, level: f64) {
        if self.audio_watch.lock().generation != generation {
            return;
        }
        self.overlay.mic_level = level;
    }

    /// Delivers a microphone PCM chunk for `generation`.
    pub fn on_mic_chunk(&mut self, generation: u64, chunk: Vec<u8>, requires_live: bool) {
        if requires_live && !self.live {
            return;
        }
        let now = self.host.audio_clock_secs;
        let recovered = {
            let mut guard = self.audio_watch.lock();
            if guard.generation != generation {
                return;
            }
            guard.watch.pcm(now)
        };
        self.audio_seq = self.audio_seq.wrapping_add(1);
        let seq = self.audio_seq;
        if let Some(session) = self.session.as_ref() {
            let session_id = session.id;
            self.emit(AppEffect::SendAudio {
                session_id,
                seq,
                bytes: chunk,
            });
        }
        if recovered {
            self.clear_audio_warning();
        }
    }

    fn pill_shows_mic_state(&self) -> bool {
        matches!(
            self.overlay.state,
            CompanionState::Idle | CompanionState::Listening
        ) || (self.overlay.state == CompanionState::Error
            && self.overlay.label_text == NO_AUDIO_WARNING)
    }

    fn clear_audio_warning(&mut self) {
        if !self.audio_warning_showing {
            return;
        }
        self.audio_warning_showing = false;
        if (self.listening || self.live) && self.pill_shows_mic_state() {
            self.overlay.set_state(CompanionState::Listening, None);
        }
    }

    /// Periodic watchdog tick while capture is active: warns after 2 s without PCM,
    /// preserves the warning without clobbering `Waiting`/`Thinking`/`Working`, and
    /// stops Live or push-to-talk after 12 s (`MIC_STOP_AFTER_SECS`) without PCM.
    pub fn check_microphone_audio(&mut self) {
        if !(self.listening || self.live) {
            return;
        }
        let now = self.host.audio_clock_secs;
        let (stalled, stalled_for) = {
            let mut guard = self.audio_watch.lock();
            let s = guard.watch.check(now);
            let sf = guard.watch.stalled_for(now);
            (s, sf)
        };
        if let Some(sf) = stalled_for
            && sf >= MIC_STOP_AFTER_SECS
        {
            if self.live {
                self.end_live(true);
                self.overlay.show_error(LIVE_MIC_STOPPED);
            } else {
                self.stop_listening();
                self.overlay.show_error(TALK_MIC_STOPPED);
            }
            return;
        }
        if stalled {
            self.audio_warning_showing = true;
        }
        if self.audio_warning_showing
            && stalled_for.is_some()
            && self.pill_shows_mic_state()
            && self.overlay.label_text != NO_AUDIO_WARNING
        {
            self.overlay.show_error(NO_AUDIO_WARNING);
        }
    }

    /// Turns continuous Live mode on or off.
    pub fn set_live(&mut self, on: bool) {
        if on == self.live {
            return;
        }
        self.live_error = None;
        if !on {
            self.wants_live = false;
            self.end_live(true);
            return;
        }
        if self.voice_kept_local() || self.voice_stays_local() {
            self.wants_live = false;
            let notice = CompanionNotice::live_refused_for_spec(
                LocalSpeechModelSpec::named(Some(&self.speech_model)),
                self.voice_local,
            );
            self.notify(notice, CompanionState::Error);
            return;
        }
        let live_recs = self.recipients(true);
        if !self.consent.covers(&live_recs) {
            self.wants_live = true;
            self.set_needs_disclosure(true);
            self.emit(AppEffect::ShowDisclosure);
            return;
        }
        if self.listening {
            self.stop_listening();
        }
        self.begin_audio_capture(true);
        if !self.host.mic_start_ok {
            self.end_audio_capture();
            self.overlay.show_error("Microphone unavailable");
            return;
        }
        self.live = true;
        self.live_detail = Some("Starting".to_owned());
        self.live_ran = false;
        if let Some(session) = self.session.as_ref()
            && self.status == ConnectionStatus::Connected
        {
            let session_id = session.id;
            let provider = LiveProviders::for_app(Some(&self.live_provider));
            self.emit(AppEffect::StartLive {
                session_id,
                provider,
            });
        } else if self.status != ConnectionStatus::Connecting {
            self.connect();
        }
        self.overlay.set_state(CompanionState::Listening, None);
    }

    /// Stops Live mode and closes the microphone.
    pub fn end_live(&mut self, notify: bool) {
        if !self.live {
            return;
        }
        self.live = false;
        self.live_detail = None;
        self.emit(AppEffect::StopMic);
        self.end_audio_capture();
        if notify && let Some(session) = self.session.as_ref() {
            self.emit(AppEffect::StopLive {
                session_id: session.id,
            });
        }
        self.overlay.set_state(CompanionState::Idle, None);
    }

    /// Starts push-to-talk capture (silences speaking immediately).
    pub fn start_listening(&mut self, now: SystemTime) {
        if let Some(session) = self.session.as_ref() {
            self.emit(AppEffect::StopSpeaking {
                session_id: session.id,
            });
        }
        if self.listening || self.live {
            return;
        }
        if !self.disclosure_accepted() {
            self.set_needs_disclosure(true);
            self.emit(AppEffect::ShowDisclosure);
            return;
        }
        if let Some(problem) = self.check_readiness(ReadinessInput::Spoken, now) {
            self.notify(
                CompanionNotice::new(problem.short, problem.full),
                CompanionState::Error,
            );
            return;
        }
        if self.session.is_none() || self.status != ConnectionStatus::Connected {
            self.connect();
        }
        if let Some(session) = self.session.as_mut() {
            session.stopped = false;
            let session_id = session.id;
            self.emit(AppEffect::ResumeInput { session_id });
            self.emit(AppEffect::BeginTalk { session_id });
        }
        self.begin_audio_capture(false);
        if self.host.mic_start_ok {
            self.listening = true;
            self.overlay.set_state(CompanionState::Listening, None);
        } else {
            self.end_audio_capture();
            self.overlay.show_error("Microphone unavailable");
        }
    }

    /// Stops push-to-talk capture and transitions overlay to `Thinking`.
    pub fn stop_listening(&mut self) {
        if !self.listening || self.live {
            return;
        }
        self.emit(AppEffect::StopMic);
        self.end_audio_capture();
        self.listening = false;
        if let Some(session) = self.session.as_ref() {
            self.emit(AppEffect::EndAudio {
                session_id: session.id,
            });
        }
        self.overlay.set_state(CompanionState::Thinking, None);
    }

    // ------------------------------------------------------------------------
    // Companion: Microphone, Answer Card, Reconnect, Memory
    // ------------------------------------------------------------------------

    /// Device ID of the saved microphone if currently connected; `None` = system default.
    pub fn chosen_microphone(&self) -> Option<u32> {
        let uid = self.companion.microphone_uid.as_deref()?;
        MicrophoneChoice::resolve(Some(uid), &self.host.microphones).map(|d| d.id)
    }

    pub fn show_answer(&mut self, text: &str) {
        let t = text.trim();
        if t.is_empty() || self.forced_mode.is_some() {
            return;
        }
        self.answer = Some(t.to_owned());
        self.answer_note = None;
        self.answer_is_problem = false;
    }

    pub fn show_problem(&mut self, text: &str) {
        let t = text.trim();
        if t.is_empty() {
            return;
        }
        self.answer = Some(t.to_owned());
        self.answer_note = None;
        self.answer_is_problem = true;
    }

    pub fn notify(&mut self, notice: CompanionNotice, state: CompanionState) {
        self.overlay.set_state(state, Some(&notice.short));
        self.overlay.say(&notice.full);
        self.show_problem(&notice.full);
    }

    /// Schedules automatic reconnection on the backoff schedule after an unexpected drop.
    pub fn recover(&mut self, why: &str) {
        if !self.disclosure_accepted() {
            self.reconnect_attempt = 0;
            return;
        }
        self.reconnect_attempt += 1;
        let Some(delay) = self.reconnect_policy.delay_before(self.reconnect_attempt) else {
            let tries = self.reconnect_policy.tries();
            self.reconnect_attempt = 0;
            self.notify(CompanionNotice::gave_up(why, tries), CompanionState::Error);
            return;
        };
        let tries = self.reconnect_policy.tries();
        self.notify(
            CompanionNotice::reconnecting(why, self.reconnect_attempt, tries),
            CompanionState::Error,
        );
        self.reconnect_scheduled = true;
        self.emit(AppEffect::ScheduleReconnect {
            attempt: self.reconnect_attempt,
            delay_secs: delay,
        });
    }

    /// Fires when the scheduled reconnect delay elapses.
    pub fn fire_reconnect(&mut self) {
        if !self.reconnect_scheduled || self.reconnect_attempt == 0 {
            return;
        }
        self.reconnect_scheduled = false;
        self.connect();
    }

    pub fn copy_answer(&mut self) {
        let Some(answer) = self.answer.as_deref() else {
            return;
        };
        let ok =
            AnswerText::for_copy(answer).is_some_and(|clean| self.host.write_pasteboard(clean));
        self.answer_note = Some(if ok { "Copied" } else { "Could not copy" }.to_owned());
    }

    /// Requests typing the latest answer into the previously focused app after `delay_secs`.
    pub fn insert_answer(&mut self, delay_secs: f64) {
        let Some(answer) = self.answer.clone() else {
            return;
        };
        let Some(session) = self.session.as_ref() else {
            self.answer_note = Some("Not connected to the brain.".to_owned());
            return;
        };
        if self.status != ConnectionStatus::Connected {
            self.answer_note = Some("Not connected to the brain.".to_owned());
            return;
        }
        let session_id = session.id;
        self.emit(AppEffect::DeactivateOwnApp);
        self.emit(AppEffect::ScheduleInsertAnswer {
            session_id,
            answer,
            delay_secs,
        });
    }

    /// Fires after the `insert_answer` deactivation delay completes.
    pub fn complete_insert_answer(&mut self, session_id: u64, answer: &str) {
        if !self.is_current_session(session_id) {
            return;
        }
        if let Some(sanitized) = AnswerText::for_insert(answer) {
            self.insert_pending = true;
            self.answer_note = Some("Inserting".to_owned());
            self.emit(AppEffect::ExecuteInsertAnswer {
                session_id,
                answer: sanitized,
            });
        } else {
            self.insert_pending = false;
            self.answer_note = Some("Nothing to insert".to_owned());
        }
    }

    pub fn insert_finished(&mut self, ok: bool, dry_run: bool) {
        if !self.insert_pending {
            return;
        }
        self.insert_pending = false;
        self.answer_note = Some(
            if !ok {
                "Insert did not run"
            } else if dry_run {
                "Dry run: planned, nothing typed"
            } else {
                "Inserted"
            }
            .to_owned(),
        );
    }

    pub fn remember_task(&mut self, task: &str) {
        self.memory.record(task, self.host.wall_clock_secs as i64);
        self.send_memory();
    }

    pub fn memory_context(&self) -> String {
        if self.companion.memory_enabled {
            self.memory.context()
        } else {
            String::new()
        }
    }

    pub fn send_memory(&mut self) {
        if self.status != ConnectionStatus::Connected {
            return;
        }
        if let Some(session) = self.session.as_ref() {
            let session_id = session.id;
            let context = self.memory_context();
            self.emit(AppEffect::SetMemory {
                session_id,
                context,
            });
        }
    }

    pub fn clear_memory(&mut self) {
        let _ = self.memory.clear();
        self.send_memory();
    }

    // ------------------------------------------------------------------------
    // Task Bookkeeping
    // ------------------------------------------------------------------------

    pub fn task_updated(&mut self, update: TaskUpdated) {
        let mode_str = self.effective_mode().as_str();
        TaskBook::update(
            &update,
            self.brain_session.as_deref(),
            mode_str,
            &mut self.tasks,
            self.host.wall_clock_secs,
        );
        if MemoryPolicy::remembers(
            update.started_by_user,
            &update.state,
            self.companion.memory_enabled,
            self.forced_mode.is_some(),
        ) && self.remembered_task_ids.insert(update.task_id.clone())
        {
            self.remember_task(&update.title);
        }
        self.save_history();
        self.demo_progress(&update);
    }

    pub fn command_done(&mut self, cmd: WireCommand, outcome: ExecOutcome) {
        let waited_ms = self
            .confirm_started
            .remove(&cmd.cmd_id)
            .map(|started| (self.host.wall_clock_secs - started) * 1000.0);
        let step = Step {
            id: cmd.cmd_id,
            text: Step::words(&cmd.line),
            line: cmd.line,
            status: if outcome.ok {
                StepStatus::Done
            } else {
                StepStatus::Failed
            },
            ok: outcome.ok,
            via: outcome.via,
            waited_ms,
            ..Step::default()
        };
        TaskBook::record(step, self.brain_session.as_deref(), &mut self.tasks);
    }

    pub fn clock(&mut self, report: ClockReport) {
        let Some((i, j)) =
            TaskBook::step_index(&report.cmd_id, self.brain_session.as_deref(), &self.tasks)
        else {
            return;
        };
        let step = &mut self.tasks[i].steps[j];
        step.see = report.obs;
        step.send = report.net;
        step.think = report.inf;
        step.act = report.disp;
        step.app = report.app;
        step.check = report.fb;
        self.save_history();
    }

    // ------------------------------------------------------------------------
    // First-Model Auto-Selection (AppState+FirstModel.swift)
    // ------------------------------------------------------------------------

    /// True if `store` holds settings from a pre-first-model installation.
    pub fn existing_install(store: &dyn SettingsStore) -> bool {
        store.get_bool("onboarded").unwrap_or(false)
            || ["model", "disclosureRecipients", "disclosureAccepted"]
                .iter()
                .any(|key| store.contains_key(key))
    }

    /// Applies an automatic first-model pick without clearing `provider_picked_for_me`.
    pub fn apply_first_model(&mut self, provider: &str, model: &str) {
        if self.provider == provider && self.model == model {
            return;
        }
        self.picking_first_model = true;
        self.set_provider(provider);
        self.set_model(model);
        self.picking_first_model = false;
        self.brain_settings_changed();
    }

    /// Synchronous first phase of `pickFirstModel`: applies the saved-key pick and
    /// returns `true` when slow checks (Codex sign-in + Ollama list) could still
    /// improve the pick.
    pub fn pick_first_model_immediate(&mut self) -> bool {
        if !self.provider_picked_for_me() {
            return false;
        }
        let (p, m) = ModelChoice::first_working(
            |acc| self.host.key_is_saved(acc),
            SignInStatus::Unchecked,
            &[],
            &self.host.model_picks,
        );
        self.apply_first_model(&p, &m);
        ModelChoice::may_improve(&self.provider, &self.host.model_picks)
    }

    /// Second phase of `pickFirstModel` after Codex sign-in and Ollama list complete.
    /// Does nothing if the user chose a provider in the meantime.
    pub fn complete_first_model_checks(&mut self, chatgpt: SignInStatus, ollama_models: &[String]) {
        self.chatgpt_sign_in = chatgpt;
        if self.provider_picked_for_me() {
            let (p, m) = ModelChoice::first_working(
                |acc| self.host.key_is_saved(acc),
                self.chatgpt_sign_in,
                ollama_models,
                &self.host.model_picks,
            );
            self.apply_first_model(&p, &m);
        }
    }

    /// Convenience helper running both immediate and slow first-model selection steps.
    pub fn pick_first_model_with<FCodex, FOllama>(
        &mut self,
        check_codex: FCodex,
        list_ollama: FOllama,
    ) where
        FCodex: FnOnce() -> SignInStatus,
        FOllama: FnOnce() -> Vec<String>,
    {
        if !self.pick_first_model_immediate() {
            return;
        }
        let chatgpt = check_codex();
        let pulled = list_ollama();
        self.complete_first_model_checks(chatgpt, &pulled);
    }

    /// Validates and builds the loopback-only `<base>/models` URL for Ollama.
    pub fn pulled_ollama_models_url(base_url: Option<&str>) -> Option<String> {
        let base = base_url
            .unwrap_or(DEFAULT_OLLAMA_BASE_URL)
            .trim_matches(|c: char| c == '/' || c == ' ');
        let full = format!("{base}/models");
        let rest = full
            .strip_prefix("http://")
            .or_else(|| full.strip_prefix("https://"))?;
        let authority = rest.split('/').next()?;
        let hostport = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
        let host = if let Some(after_open) = hostport.strip_prefix('[') {
            after_open.split(']').next()?
        } else {
            hostport.split(':').next()?
        };
        if !is_loopback(host) {
            return None;
        }
        Some(full)
    }

    /// Parses `{"data": [{"id": "qwen3-vl:4b-instruct"}, ...]}` into model IDs.
    pub fn ollama_model_names(data: &[u8]) -> Option<Vec<String>> {
        let obj = serde_json::from_slice::<serde_json::Value>(data).ok()?;
        let rows = obj.get("data")?.as_array()?;
        Some(
            rows.iter()
                .filter_map(|row| row.get("id")?.as_str().map(str::to_owned))
                .collect(),
        )
    }

    /// Fetches pulled Ollama models from loopback only, with no proxy and a 1 s timeout.
    /// Any error returns an empty list.
    pub async fn pulled_ollama_models(base_url: Option<&str>) -> Vec<String> {
        let Some(url) = Self::pulled_ollama_models_url(base_url) else {
            return Vec::new();
        };
        let Ok(client) = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(1))
            .build()
        else {
            return Vec::new();
        };
        let Ok(resp) = client.get(url).send().await else {
            return Vec::new();
        };
        let Ok(bytes) = resp.bytes().await else {
            return Vec::new();
        };
        Self::ollama_model_names(&bytes).unwrap_or_default()
    }

    // ------------------------------------------------------------------------
    // Diagnostic Reporting (AppState+Report.swift)
    // ------------------------------------------------------------------------

    /// Reads the last `max_bytes` (default 64 KiB) of the current brain log and
    /// up to 3 rotated previous logs, skipping missing files.
    pub fn brain_logs_for_report(&self, max_bytes: usize) -> Vec<DiagnosticLogInput> {
        if self.brain.log_path.as_os_str().is_empty() {
            return Vec::new();
        }
        let mut paths = vec![self.brain.log_path.clone()];
        paths.extend(BrainLogs::previous(&self.brain.log_path, BrainLogs::KEPT));
        paths
            .into_iter()
            .filter_map(|path| {
                let bytes = fs::read(&path).ok()?;
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("brain.log")
                    .to_owned();
                Some(DiagnosticLogInput::from_tail_bytes(name, &bytes, max_bytes))
            })
            .collect()
    }

    /// Builds [`DiagnosticFacts`] for "Copy a report" without including keys,
    /// request text, or screen content.
    pub fn report_facts(&self, now: SystemTime) -> DiagnosticFacts {
        let key = BrainLaunch::provider(&self.provider)
            .key_account
            .map(|acc| {
                if self.host.key_is_saved(acc) {
                    "saved"
                } else {
                    "missing"
                }
            })
            .unwrap_or("not-needed");
        let brain_state = match &self.status {
            ConnectionStatus::Off => "off".to_owned(),
            ConnectionStatus::Connecting => "connecting".to_owned(),
            ConnectionStatus::Connected => "connected".to_owned(),
            ConnectionStatus::Unreachable(why) => format!("unreachable ({why})"),
        };
        let now_secs = now
            .duration_since(UNIX_EPOCH)
            .map_or(self.host.wall_clock_secs, |d| d.as_secs_f64());
        let last_task = self.tasks.first().map(|t| LastTaskSummary {
            state: t.state.clone(),
            mode: t.mode.clone(),
            steps: t.steps.len(),
            seconds: t.duration(now_secs),
        });
        let perms = self.current_permissions(now);
        let perm_snapshot = PermissionSnapshot {
            screen_recording: perms.screen_recording,
            accessibility: perms.accessibility,
            microphone: map_microphone_permission(perms.microphone),
            screen_frames_seen: perms.screen_frames_seen,
            input_monitoring: perms.input_monitoring,
        };
        let capture_mode = match self.capture_mode {
            CaptureMode::Screen => "screen",
            CaptureMode::App => "app",
        };
        DiagnosticFacts {
            app_version: APP_VERSION.to_owned(),
            os_version: format!("{} {}", std::env::consts::OS, std::env::consts::FAMILY),
            machine_model: Self::machine_model(),
            mode: self.mode.as_str().to_owned(),
            capture_mode: capture_mode.to_owned(),
            provider: self.provider.clone(),
            model: self.model.clone(),
            model_key: key.to_owned(),
            brain: format!("{brain_state} at {}", self.brain_url),
            permissions: perm_snapshot,
            last_task,
            last_problem: if self.answer_is_problem {
                self.answer.clone()
            } else {
                None
            },
        }
    }

    /// Generates the full zero-leak diagnostic report text. Every saved key
    /// across all providers is read strictly to strip it from rotated logs.
    pub fn diagnostic_report(&self, now: SystemTime) -> String {
        let accounts = BrainLaunch::every_key_account(&self.host.saved_key_accounts());
        let secrets: Vec<String> = self.host.read_keys(&accounts).into_values().collect();
        let facts = self.report_facts(now);
        let logs = self.brain_logs_for_report(DEFAULT_LOG_TAIL_BYTES);
        DiagnosticReport::text(&facts, &logs, &secrets, &self.host.home_dir)
    }

    /// Copies the diagnostic report to the clipboard and updates `answer_note`.
    pub fn copy_report(&mut self, now: SystemTime) {
        let report = self.diagnostic_report(now);
        let ok = self.host.write_pasteboard(report);
        self.answer_note = Some(
            if ok {
                "Report copied"
            } else {
                "Could not copy"
            }
            .to_owned(),
        );
    }

    /// Hardware/machine identifier without `unsafe` syscalls (`"unknown"` fallback).
    pub fn machine_model() -> String {
        std::env::var("PROCESSOR_IDENTIFIER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                let arch = std::env::consts::ARCH;
                if arch.is_empty() {
                    "unknown".to_owned()
                } else {
                    format!("{}-{arch}", std::env::consts::OS)
                }
            })
    }
}

fn map_microphone_permission(state: MicrophoneState) -> MicrophonePermission {
    match state {
        MicrophoneState::Allowed => MicrophonePermission::Allowed,
        MicrophoneState::NotAsked => MicrophonePermission::NotAsked,
        MicrophoneState::Denied => MicrophonePermission::Denied,
        MicrophoneState::Restricted => MicrophonePermission::Restricted,
    }
}

// ============================================================================
// ModelPicksNote (AppState+FirstModel.swift SwiftUI View -> egui Widget)
// ============================================================================

/// Planner benchmark picks summary widget for Settings > Models and onboarding.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPicksNote {
    pub provider: String,
    pub model: Option<String>,
    pub picks: ModelPicks,
}

impl ModelPicksNote {
    pub fn new(provider: impl Into<String>, model: Option<String>, picks: ModelPicks) -> Self {
        Self {
            provider: provider.into(),
            model,
            picks,
        }
    }

    /// Computes the caption lines shown under the model picker.
    pub fn lines(&self) -> Vec<String> {
        let p = BrainLaunch::provider(&self.provider);
        if p.is_scripted()
            || (self.provider == "Local" && !self.picks.providers.contains_key("ollama"))
        {
            return Vec::new();
        }
        let effective_model = self.model.as_deref().unwrap_or(p.default_model);
        self.picks
            .format_lines(p.vendor, p.name, Some(effective_model))
    }

    /// Renders the caption-sized secondary stack of lines in `egui`.
    pub fn show(&self, ui: &mut Ui) {
        let lines = self.lines();
        if lines.is_empty() {
            return;
        }
        let muted = Color32::from_rgb(148, 163, 184);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            for line in lines {
                ui.label(
                    RichText::new(line)
                        .font(FontId::proportional(11.5))
                        .color(muted),
                );
            }
        });
    }
}

// ============================================================================
// PermissionsModel (AppState.swift)
// ============================================================================

/// Non-prompting OS permission status poller (matching `PermissionsModel`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionsModel {
    pub screen: bool,
    pub accessibility: bool,
    pub microphone: MicrophoneState,
    pub input_monitoring: bool,
    pub polling: bool,
}

impl Default for PermissionsModel {
    fn default() -> Self {
        Self {
            screen: false,
            accessibility: false,
            microphone: MicrophoneState::NotAsked,
            input_monitoring: true,
            polling: false,
        }
    }
}

impl PermissionsModel {
    pub fn new(perms: Permissions) -> Self {
        Self {
            screen: perms.screen_recording,
            accessibility: perms.accessibility,
            microphone: perms.microphone,
            input_monitoring: perms.input_monitoring,
            polling: false,
        }
    }

    pub fn poll<F: FnOnce() -> Permissions>(&mut self, read: F) {
        self.polling = true;
        self.refresh(read);
    }

    pub fn stop_polling(&mut self) {
        self.polling = false;
    }

    pub fn refresh<F: FnOnce() -> Permissions>(&mut self, read: F) {
        let p = read();
        self.screen = p.screen_recording;
        self.accessibility = p.accessibility;
        self.microphone = p.microphone;
        self.input_monitoring = p.input_monitoring;
    }

    /// Returns the current grants snapshot as [`Permissions`].
    pub fn current(&self) -> Permissions {
        Permissions::new(self.screen, self.accessibility, self.microphone)
            .with_input_monitoring(self.input_monitoring)
    }

    /// True when Accessibility, Screen Recording, and Microphone are all allowed.
    pub fn all_granted(&self) -> bool {
        self.accessibility && self.screen && self.microphone == MicrophoneState::Allowed
    }

    /// Maps a Freefall privacy pane key to the platform Settings URI.
    pub fn settings_uri(pane: &str) -> Option<&'static str> {
        #[cfg(target_os = "windows")]
        {
            match pane {
                "Privacy_Microphone" => Some("ms-settings:privacy-microphone"),
                "Privacy_ScreenCapture" => Some("ms-settings:privacy-graphics"),
                "Privacy_Accessibility" => Some("ms-settings:easeofaccess"),
                "Privacy_ListenEvent" => Some("ms-settings:privacy"),
                _ => None,
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            match pane {
                "Privacy_Microphone" => Some(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
                ),
                "Privacy_ScreenCapture" => Some(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
                ),
                "Privacy_Accessibility" => Some(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
                ),
                "Privacy_ListenEvent" => Some(
                    "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
                ),
                _ => None,
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "skystrike-ff-app-state-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    fn ready_host() -> AppStateHost {
        AppStateHost {
            permissions: Permissions::new(true, true, MicrophoneState::Allowed)
                .with_input_monitoring(true),
            wall_clock_secs: 1_700_000_000.0,
            audio_clock_secs: 100.0,
            ..AppStateHost::default()
        }
    }

    fn make_state(store: MemorySettingsStore, host: AppStateHost) -> AppState<MemorySettingsStore> {
        let mem_dir = test_temp_dir("mem");
        AppState::new(store, MemoryStore::new(mem_dir), host)
    }

    fn make_connected_state() -> (AppState<MemorySettingsStore>, u64) {
        let mut host = ready_host();
        host.saved_keys
            .insert("OPENAI_API_KEY".to_owned(), "sk-test-1234567890".to_owned());
        let mut state = make_state(MemorySettingsStore::new(), host);
        state.accept_disclosure();
        state.brain.running = true;
        state.brain.owner_connection = Some(OwnerConnection {
            url: DEFAULT_BRAIN_URL.to_owned(),
            token: "0".repeat(64),
        });
        state.connect();
        let attempt = state.connection_attempt;
        state.handle_brain_outcome(attempt, DEFAULT_BRAIN_URL, BrainOutcome::Started);
        let sid = state.session.as_ref().unwrap().id;
        state.handle_session_connected(
            sid,
            SessionCreated {
                session: "sess-1".to_owned(),
                voice_local: Some(false),
                decider: Some("openai:gpt-6-luna".to_owned()),
                provider: Some("openai:gpt-6-luna".to_owned()),
                stt: Some("openai:whisper-1".to_owned()),
                screen_local: Some(false),
            },
        );
        state.take_effects();
        (state, sid)
    }

    // -- Step & TaskRecord redaction & words ---------------------------------

    #[test]
    fn step_words_and_persisted_redaction() {
        assert_eq!(Step::words("click 712 116"), "Clicked");
        assert_eq!(Step::words("double 100 200"), "Double-clicked");
        assert_eq!(Step::words("press cmd+shift+p"), "Pressed cmd+shift+p");
        assert_eq!(Step::words("wait 250"), "Waited 250 ms");
        assert_eq!(Step::words("say \"Hello\""), "Said \"Hello\"");
        assert_eq!(Step::words("done \"\""), "Done");
        assert_eq!(Step::words("done \"All set\""), "All set");
        assert_eq!(Step::words("open \"Safari\""), "Opened Safari");
        assert_eq!(Step::words("press #4"), "Pressed");
        assert_eq!(Step::words("focus #2"), "Focused");
        assert_eq!(Step::words("point #3 \"Save\""), "Pointed at \"Save\"");
        assert_eq!(Step::words("clear"), "Cleared the drawings");
        assert_eq!(Step::words("type \"Jev\""), "Typed \"Jev\"");
        assert_eq!(Step::words("type #5 \"s3cr3t\""), "Typed \"s3cr3t\"");

        let step = Step {
            id: "c1".to_owned(),
            line: "type #5 \"mySecret99\"".to_owned(),
            text: "Typed \"mySecret99\"".to_owned(),
            status: StepStatus::Done,
            ok: true,
            via: "ax".to_owned(),
            see: Some(10.0),
            send: Some(5.0),
            think: Some(100.0),
            act: Some(20.0),
            app: Some(15.0),
            check: Some(30.0),
            waited_ms: None,
        };
        assert_eq!(step.total_ms(), 180.0);
        assert_eq!(step.typed_text().as_deref(), Some("mySecret99"));
        let p = step.persisted();
        assert_eq!(p.line, "type #5 [typed 10 chars]");
        assert_eq!(p.text, "Typed 10 chars");

        let one = Step {
            line: "type \"a\"".to_owned(),
            text: "Typed \"a\"".to_owned(),
            ..Step::default()
        };
        assert_eq!(one.persisted().line, "type [typed 1 char]");
        assert_eq!(one.persisted().text, "Typed 1 char");
    }

    #[test]
    fn task_record_persisted_scrubs_typed_values_and_title() {
        let rec = TaskRecord {
            id: "r1".to_owned(),
            run: Some("s1/1".to_owned()),
            title: "type \"hello world\"".to_owned(),
            state: "done".to_owned(),
            started: 10.0,
            ended: Some(15.0),
            mode: "background".to_owned(),
            notes: vec!["Entered hello world into box".to_owned()],
            steps: vec![
                Step {
                    id: "c1".to_owned(),
                    line: "type \"hello world\"".to_owned(),
                    text: "Typed \"hello world\"".to_owned(),
                    ..Step::default()
                },
                Step {
                    id: "c2".to_owned(),
                    line: "done \"Typed hello world\"".to_owned(),
                    text: "Typed hello world".to_owned(),
                    ..Step::default()
                },
            ],
        };
        let p = rec.persisted();
        assert_eq!(p.title, "type [typed 11 chars]");
        assert!(p.title_is_redacted());
        assert_eq!(p.steps[0].line, "type [typed 11 chars]");
        assert_eq!(p.steps[1].text, "Typed [typed 11 chars]");
        assert_eq!(p.notes[0], "Entered [typed 11 chars] into box");
    }

    #[test]
    fn task_book_scopes_by_session_and_retains_200_finished() {
        let mut tasks = Vec::new();
        for i in 0..210 {
            TaskBook::update_with_id(
                &TaskUpdated {
                    task_id: format!("{i}"),
                    title: format!("Task {i}"),
                    state: "done".to_owned(),
                    notes: None,
                    started_by_user: true,
                },
                Some("s1"),
                "background",
                &mut tasks,
                i as f64,
                || format!("id-{i}"),
            );
        }
        assert_eq!(tasks.len(), MAX_RETAINED_HISTORY);

        // Current session active task is kept on top of the 200 finished records.
        TaskBook::update_with_id(
            &TaskUpdated {
                task_id: "active-1".to_owned(),
                title: "Running".to_owned(),
                state: "active".to_owned(),
                notes: None,
                started_by_user: true,
            },
            Some("s1"),
            "background",
            &mut tasks,
            300.0,
            || "id-active".to_owned(),
        );
        assert_eq!(tasks.len(), MAX_RETAINED_HISTORY + 1);
        assert_eq!(TaskBook::active_index(Some("s1"), &tasks), Some(0));
        assert_eq!(TaskBook::active_index(Some("s2"), &tasks), None);

        TaskBook::record(
            Step {
                id: "cmd-1".to_owned(),
                line: "click 10 20".to_owned(),
                text: "Clicked".to_owned(),
                ..Step::default()
            },
            Some("s1"),
            &mut tasks,
        );
        assert_eq!(
            TaskBook::step_index("cmd-1", Some("s1"), &tasks),
            Some((0, 0))
        );
        assert_eq!(TaskBook::step_index("cmd-1", Some("s2"), &tasks), None);
    }

    // -- MenuBarActivity -----------------------------------------------------

    #[test]
    fn menu_bar_activity_distinguishes_resting_listening_and_mic_open() {
        let closed = MenuBarActivity::new(CompanionState::Listening, false);
        assert_eq!(closed.display_label(), CompanionState::Idle);
        assert!(!closed.is_active());

        let open = MenuBarActivity::new(CompanionState::Idle, true);
        assert_eq!(open.display_label(), CompanionState::Listening);
        assert!(open.is_active());

        let working = MenuBarActivity::new(CompanionState::Working, false);
        assert_eq!(working.display_label(), CompanionState::Working);
        assert!(working.is_active());
    }

    // -- First Model Selection (AppState+FirstModel.swift) -------------------

    #[test]
    fn fresh_install_picks_first_working_and_refines_until_user_chooses() {
        let host = ready_host();
        let mut state = make_state(MemorySettingsStore::new(), host);
        assert_eq!(state.provider(), "Demo");
        assert!(state.provider_picked_for_me());

        // Slow check discovers signed-in ChatGPT plan -> upgrades from Demo.
        state.pick_first_model_with(|| SignInStatus::ChatGpt, Vec::new);
        assert_eq!(state.provider(), CHATGPT_PROVIDER_NAME);
        assert!(state.provider_picked_for_me());

        // User explicitly chooses Local -> providerPickedForMe clears permanently.
        state.choose_model("Local");
        assert_eq!(state.provider(), "Local");
        assert!(!state.provider_picked_for_me());
        assert!(!state.pick_first_model_immediate());
    }

    #[test]
    fn existing_install_without_provider_keeps_openai() {
        let mut store = MemorySettingsStore::new();
        store.set_bool("onboarded", true);
        store.set_string("model", Some("gpt-custom"));
        let state = make_state(store, ready_host());
        assert_eq!(state.provider(), "OpenAI");
        assert_eq!(state.model(), "gpt-custom");
        assert!(!state.provider_picked_for_me());
    }

    #[test]
    fn ollama_models_url_enforces_loopback_and_parses_ids() {
        assert_eq!(
            AppState::<MemorySettingsStore>::pulled_ollama_models_url(None).as_deref(),
            Some("http://127.0.0.1:11434/v1/models")
        );
        assert_eq!(
            AppState::<MemorySettingsStore>::pulled_ollama_models_url(Some(
                "http://localhost:11434/v1/"
            ))
            .as_deref(),
            Some("http://localhost:11434/v1/models")
        );
        assert!(
            AppState::<MemorySettingsStore>::pulled_ollama_models_url(Some(
                "https://ollama.example.com/v1"
            ))
            .is_none()
        );
        let parsed = AppState::<MemorySettingsStore>::ollama_model_names(
            br#"{"data":[{"id":"llama3:8b"},{"id":"qwen3-vl:4b-instruct"}]}"#,
        )
        .unwrap();
        assert_eq!(parsed, vec!["llama3:8b", "qwen3-vl:4b-instruct"]);
        assert_eq!(
            ModelChoice::vision_model(&parsed).as_deref(),
            Some("qwen3-vl:4b-instruct")
        );
    }

    #[test]
    fn model_picks_note_hides_demo_and_formats_measured_providers() {
        let picks = ModelPicks::builtin_defaults();
        let demo = ModelPicksNote::new("Demo", None, picks.clone());
        assert!(demo.lines().is_empty());

        let openai = ModelPicksNote::new("OpenAI", None, picks);
        let lines = openai.lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("Best overall: gpt-6-luna"));
    }

    // -- Disclosure Gate, Session & Brain URL Policy -------------------------

    #[test]
    fn connect_stops_at_disclosure_gate_until_accepted() {
        let mut host = ready_host();
        host.saved_keys
            .insert("OPENAI_API_KEY".to_owned(), "sk-test-1234567890".to_owned());
        let mut state = make_state(MemorySettingsStore::new(), host);
        state.connect();
        assert_eq!(state.status, ConnectionStatus::Off);
        assert!(state.needs_disclosure());
        assert!(state.offers_retry());
        assert!(state.effects().contains(&AppEffect::ShowDisclosure));

        state.take_effects();
        state.accept_disclosure();
        assert!(!state.needs_disclosure());
        assert_eq!(state.status, ConnectionStatus::Connecting);
        assert!(
            state
                .effects()
                .iter()
                .any(|e| matches!(e, AppEffect::EnsureBrain { .. }))
        );
    }

    #[test]
    fn brain_url_policy_enforces_wss_outside_loopback_unless_lan_allowed() {
        assert!(matches!(
            BrainLaunch::check_session_url("ws://127.0.0.1:8765/v1/session", None),
            BrainUrlCheck::Ok(_)
        ));
        assert_eq!(
            BrainLaunch::check_session_url("ws://192.168.1.20:8765/v1/session", None),
            BrainUrlCheck::PlainLanNotAllowed {
                host: "192.168.1.20".to_owned()
            }
        );
        assert!(matches!(
            BrainLaunch::check_session_url(
                "ws://192.168.1.20:8765/v1/session",
                Some("192.168.1.20")
            ),
            BrainUrlCheck::Ok(_)
        ));
        assert_eq!(
            BrainLaunch::check_session_url("ws://brain.example.com/v1/session", None),
            BrainUrlCheck::PlainRemote
        );
        assert!(matches!(
            BrainLaunch::check_session_url("wss://brain.example.com/v1/session", None),
            BrainUrlCheck::Ok(_)
        ));
    }

    #[test]
    fn first_look_runs_before_disclosure_with_blank_frames_and_no_keys() {
        let mut host = ready_host();
        host.saved_keys
            .insert("OPENAI_API_KEY".to_owned(), "sk-test-1234567890".to_owned());
        let mut state = make_state(MemorySettingsStore::new(), host);
        assert!(!state.disclosure_accepted());
        assert!(state.first_look_available());

        state.run_first_look();
        assert!(state.first_look);
        assert_eq!(state.first_look_state, DemoState::Running);
        assert!(state.brain_accounts().is_empty());
        assert_eq!(state.brain_provider_spec(), "fake:demo");

        let cfg = state.session_config(DEFAULT_BRAIN_URL);
        assert!(!cfg.capture_enabled);
        assert!(cfg.blank_frames);
        assert!(!cfg.input_tap);
        assert!(cfg.speech.is_none());

        state.host.audio_clock_secs = 100.45;
        state.demo_progress(&TaskUpdated {
            task_id: "1".to_owned(),
            title: INSTANT_DEMO_TEXT.to_owned(),
            state: "done".to_owned(),
            notes: None,
            started_by_user: true,
        });
        assert!(!state.first_look);
        assert_eq!(state.first_look_ms, Some(450));
        assert_eq!(
            state.first_look_state,
            DemoState::Done {
                planned: 0,
                said: String::new()
            }
        );
    }

    // -- Microphone Audio Watchdog & Live ------------------------------------

    #[test]
    fn microphone_audio_watchdog_warns_recovers_and_stops_on_extended_stall() {
        let (mut state, _sid) = make_connected_state();
        state.start_listening(SystemTime::now());
        assert!(state.listening);
        let generation = state.current_audio_generation();

        // Advance past 2 s timeout -> shows warning.
        state.host.audio_clock_secs = 102.5;
        state.check_microphone_audio();
        assert_eq!(state.overlay.state, CompanionState::Error);
        assert_eq!(state.overlay.label_text, NO_AUDIO_WARNING);

        // A PCM chunk recovers back to Listening.
        state.host.audio_clock_secs = 103.0;
        state.on_mic_chunk(generation, vec![0, 1, 2, 3], false);
        assert_eq!(state.overlay.state, CompanionState::Listening);

        // Stall over Waiting must NOT overwrite the confirmation pill.
        state.overlay.set_state(CompanionState::Waiting, None);
        state.host.audio_clock_secs = 105.5;
        state.check_microphone_audio();
        assert_eq!(state.overlay.state, CompanionState::Waiting);

        // Stall past 12 s stops listening with clear message.
        state.host.audio_clock_secs = 116.0;
        state.check_microphone_audio();
        assert!(!state.listening);
        assert_eq!(state.overlay.state, CompanionState::Error);
        assert_eq!(state.overlay.label_text, TALK_MIC_STOPPED);
    }

    #[test]
    fn live_refused_when_voice_kept_local() {
        let (mut state, _sid) = make_connected_state();
        state.set_voice_local(true);
        state.set_live(true);
        assert!(!state.live);
        assert!(state.answer_is_problem);
        assert_eq!(state.overlay.state, CompanionState::Error);
    }

    // -- Reconnect Backoff & Drive Focus Return ------------------------------

    #[test]
    fn disconnect_triggers_reconnect_backoff_and_recovers() {
        let (mut state, sid) = make_connected_state();
        state.handle_session_disconnected(sid, "socket closed");
        assert_eq!(state.reconnect_attempt(), 1);
        assert!(state.effects().iter().any(|e| matches!(
            e,
            AppEffect::ScheduleReconnect {
                attempt: 1,
                delay_secs
            } if (*delay_secs - 0.5).abs() < 1e-6
        )));

        state.take_effects();
        state.fire_reconnect();
        let attempt = state.connection_attempt;
        state.handle_brain_outcome(attempt, DEFAULT_BRAIN_URL, BrainOutcome::AlreadyRunning);
        let new_sid = state.session.as_ref().unwrap().id;
        state.handle_session_connected(
            new_sid,
            SessionCreated {
                session: "sess-2".to_owned(),
                voice_local: Some(false),
                decider: Some("openai:gpt-6-luna".to_owned()),
                provider: Some("openai:gpt-6-luna".to_owned()),
                stt: Some("openai:whisper-1".to_owned()),
                screen_local: Some(false),
            },
        );
        assert_eq!(state.reconnect_attempt(), 0);
        assert_eq!(state.overlay.state, CompanionState::Done);
    }

    #[test]
    fn drive_ask_returns_focus_and_restores_draft_if_stopped_during_wait() {
        let (mut state, sid) = make_connected_state();
        state.set_drive_consent(true);
        state.set_mode(InputMode::Drive);
        // Re-complete connection after mode change.
        let attempt = state.connection_attempt;
        state.handle_brain_outcome(attempt, DEFAULT_BRAIN_URL, BrainOutcome::AlreadyRunning);
        let drive_sid = state.session.as_ref().unwrap().id;
        assert_ne!(drive_sid, sid);
        state.handle_session_connected(
            drive_sid,
            SessionCreated {
                session: "sess-drive".to_owned(),
                voice_local: Some(false),
                decider: Some("openai:gpt-6-luna".to_owned()),
                provider: Some("openai:gpt-6-luna".to_owned()),
                stt: Some("openai:whisper-1".to_owned()),
                screen_local: Some(false),
            },
        );
        state.take_effects();

        let target = ProcessIdentity::new(4242, 1000, 50);
        state.host.process_identities.insert(4242, target);
        state.app_activated(4242);
        state.host.frontmost_pid = Some(state.host.own_pid);

        state.ask("Open settings", false, SystemTime::now());
        let req_id = state.pending_focus_return.as_ref().unwrap().request_id;
        assert!(state.effects().iter().any(|e| matches!(
            e,
            AppEffect::ActivateApp {
                pid: 4242,
                request_id: Some(id)
            } if *id == req_id
        )));

        // Simulate double-Esc stop during focus return -> ask goes back into draft.
        state.stop();
        state.take_effects();
        state.complete_focus_return(req_id);
        assert_eq!(state.draft, "Open settings");
        assert!(
            !state
                .effects()
                .iter()
                .any(|e| matches!(e, AppEffect::SendAskWithStateReport { .. }))
        );
    }

    // -- Diagnostic Report (AppState+Report.swift) ---------------------------

    #[test]
    fn diagnostic_report_reads_rotated_logs_redacts_secrets_and_copies() {
        let log_dir = test_temp_dir("logs");
        let current_log = log_dir.join("brain.log");
        let prev_log = log_dir.join("brain.1.log");
        let secret = "sk-super-secret-token-value-9999";
        fs::write(
            &current_log,
            format!(
                "brain listening on 127.0.0.1:8765\nERROR failed with {secret} and \"private prompt\"\ntask 1 done: secret screen summary\n"
            ),
        )
        .unwrap();
        fs::write(&prev_log, "WARNING previous run warning\n").unwrap();

        let mut host = ready_host();
        host.saved_keys
            .insert("OPENAI_API_KEY".to_owned(), secret.to_owned());
        let mut state = make_state(MemorySettingsStore::new(), host);
        state.brain.log_path = current_log;
        state.show_problem("Connection dropped");
        state.tasks.push(TaskRecord {
            id: "t1".to_owned(),
            run: Some("s1/1".to_owned()),
            title: "Read my private email".to_owned(),
            state: "done".to_owned(),
            started: 1_699_999_990.0,
            ended: Some(1_700_000_000.0),
            mode: "background".to_owned(),
            notes: Vec::new(),
            steps: vec![Step::default()],
        });

        let now = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let report = state.diagnostic_report(now);
        assert!(!report.contains(secret));
        assert!(!report.contains("Read my private email"));
        assert!(!report.contains("secret screen summary"));
        assert!(!report.contains("private prompt"));
        assert!(report.contains("brain.log"));
        assert!(report.contains("brain.1.log"));
        assert!(report.contains("Last task: done, background mode, 1 steps, 10.0 s"));
        assert!(report.contains("Last problem: Connection dropped"));

        state.copy_report(now);
        assert_eq!(state.answer_note.as_deref(), Some("Report copied"));
        assert_eq!(
            state.host.last_pasteboard_text.as_deref(),
            Some(report.as_str())
        );
    }

    // -- PermissionsModel ----------------------------------------------------

    #[test]
    fn permissions_model_tracks_grants_and_settings_uris() {
        let mut model = PermissionsModel::default();
        assert!(!model.all_granted());
        model.poll(|| {
            Permissions::new(true, true, MicrophoneState::Allowed).with_input_monitoring(true)
        });
        assert!(model.polling);
        assert!(model.all_granted());
        assert!(PermissionsModel::settings_uri("Privacy_Microphone").is_some());
        model.stop_polling();
        assert!(!model.polling);
    }
}
