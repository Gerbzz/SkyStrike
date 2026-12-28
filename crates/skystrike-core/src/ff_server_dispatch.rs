//! Freefall server command dispatcher and event routing table.
//!
//! Pure-Rust clean-room rewrite of `freefall/server/dispatch.py`:
//! - Command targeting, staleness detection, Windows Drive length guards, and
//!   crop-box clipping.
//! - Held-key normalization (`WireGate`) and confirmation summary formatting.
//! - Client refusal classification, recovery hints, Drive escalation state
//!   machine, and `open_not_found` link blocking.
//! - Focus-report freshness and cross-app switch guards (`client_focus`,
//!   `focus_due`, `fresh_front`, `keys_elsewhere`, `link_front`).
//! - Typed wire event routing table (`DispatchEvent`, `EventRoute`,
//!   `lookup_event_route`) and stateful `SessionDispatcher` mirroring `WireSink` +
//!   `SessionBrain`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Notice emitted once per task when `copy` replaces the user's clipboard.
pub const CLIPBOARD_NOTICE: &str =
    "I copied a picture to your clipboard. It replaced what you had copied before.";

/// Maximum characters allowed in one Windows Drive `type` line (15 ms/char
/// SendInput stays well inside the 30 s command ack timeout).
pub const WINDOWS_DRIVE_TYPE_CHARS: usize = 1_000;

/// Maximum command lines allowed in a single direct `act` batch.
pub const MAX_ACT_LINES: usize = 12;

/// Seconds during which a frame difference is ignored for stale-target checks.
pub const STALE_GRACE_S: f64 = 1.5;

/// Refusals in a row before the task stops.
pub const MAX_RECOVERIES: usize = 2;

/// Seconds after a focus move before a `client.state` focus report counts.
pub const FOCUS_REPORT_LAG_S: f64 = 1.2;

/// Seconds after the frontmost app changes before a non-bundle-tagged focus
/// report counts (avoids reading the previous app's timer tick).
pub const FRONT_STALE_S: f64 = 0.4;

/// Seconds after a focus-moving command until a settled focus report is due.
pub const FOCUS_SETTLED_S: f64 = FOCUS_REPORT_LAG_S + 0.6;

/// Maximum seconds to wait for a due focus report.
pub const FOCUS_WAIT_S: f64 = 0.6;

/// Background `pid-events` clicks/Returns with no visible change before asking
/// for Drive escalation.
pub const NO_EFFECT_ASKS: usize = 2;

/// Seconds before an unanswered `drive.request` defaults to denial.
pub const DRIVE_ASK_TIMEOUT_S: u64 = 60;

/// Seconds before an unanswered `confirm.request` defaults to denial.
pub const CONFIRM_TIMEOUT_S: u64 = 60;

/// Seconds to wait for a `computer.commands` acknowledgement.
pub const COMMAND_ACK_TIMEOUT_S: u64 = 30;

/// Reason passed to bounded release when a run ends with an error or cancel.
pub const RUN_ENDED: &str = "run ended with an error or a cancel";

/// Error string when a stop or interrupt lands before posting to the client.
pub const STOPPED_BEFORE_SEND: &str = "stopped before send";

/// Error string when a command was sent and the client never acknowledged it.
pub const NO_ACKNOWLEDGEMENT: &str = "no acknowledgement from the app";

/// Prefix identifying task-level commit confirmations.
pub const TASK_COMMIT_ASK: &str = "Send/submit confirmation";

/// Error message when a scripted (`fake:`) planner tries to act outside dry-run.
pub const DRY_RUN_ONLY_MESSAGE: &str = "The Demo model is scripted and runs in dry-run only. \
Switch to Dry-run, or pick a real model for Background or Drive.";

/// Canonical modifier key names used by the safety gate.
pub const MODIFIER_KEYS: &[&str] = &["control", "option", "shift", "cmd"];

/// Verbs that post no input and read the turn's own frame.
pub const READS_ITS_FRAME: &[&str] = &["inspect"];

/// Vendor prefixes that replay a fixed script instead of inspecting the screen.
pub const SCRIPTED_VENDORS: &[&str] = &["fake"];

/// Allowed values of `observed.open` reported by the client.
pub const OPEN_KINDS: &[&str] = &["app", "folder", "url", "draft"];

/// Refusal codes from which Drive mode may attempt one recovery turn.
pub const DRIVE_RECOVERABLE: &[&str] = &["open_not_found"];

/// Run outcomes that display only the final held `say` line in quiet mode.
pub const QUIET_BLOCKED: &[&str] = &["stuck", "max_turns", "timeout", "error"];

/// Accessibility element action verbs.
pub const ELEMENT_VERBS: &[&str] = &["el_press", "el_type", "el_focus"];

/// Pointer verbs using screenshot coordinates.
pub const POINTER_VERBS: &[&str] = &["move", "click", "double", "drag", "scroll", "inspect"];

/// Verbs that change the outside world.
pub const MUTATING_VERBS: &[&str] = &[
    "click", "double", "drag", "type", "press", "hold", "scroll", "open", "copy", "el_press",
    "el_type", "el_focus",
];

/// Overlay drawing verbs.
pub const DRAW_VERBS: &[&str] = &[
    "box",
    "highlight",
    "circle",
    "ellipse",
    "line",
    "arrow",
    "stroke",
    "step",
    "label",
    "card",
    "text",
    "pen",
    "marker",
    "erase",
    "answer",
    "clear",
];

/// Element-addressed overlay drawing verbs.
pub const ELEMENT_DRAW_VERBS: &[&str] = &[
    "el_box",
    "el_highlight",
    "el_circle",
    "el_ellipse",
    "el_arrow",
    "el_step",
    "el_label",
    "el_card",
    "el_answer",
];

/// Element-reference verbs resolved by the client from its table.
pub const ELEMENT_REF_VERBS: &[&str] = &[
    "el_press",
    "el_type",
    "el_focus",
    "el_point",
    "el_box",
    "el_highlight",
    "el_circle",
    "el_ellipse",
    "el_arrow",
    "el_step",
    "el_label",
    "el_card",
    "el_answer",
];

/// Verbs carrying screenshot coordinates.
pub const COORD_VERBS: &[&str] = &[
    "move",
    "click",
    "double",
    "drag",
    "scroll",
    "inspect",
    "point_at",
    "circle",
    "arrow",
    "highlight",
    "copy",
];

/// Verbs permitted in Guide mode.
pub const GUIDE_VERBS: &[&str] = &[
    "say",
    "done",
    "note",
    "task",
    "wait",
    "inspect",
    "point_at",
    "el_point",
    "box",
    "highlight",
    "circle",
    "ellipse",
    "line",
    "arrow",
    "stroke",
    "step",
    "label",
    "card",
    "text",
    "pen",
    "marker",
    "erase",
    "answer",
    "clear",
    "el_box",
    "el_highlight",
    "el_circle",
    "el_ellipse",
    "el_arrow",
    "el_step",
    "el_label",
    "el_card",
    "el_answer",
];

/// Display names for keyed model vendors (`Settings > Models`).
pub const VENDOR_NAMES: &[(&str, &str)] = &[
    ("openrouter", "OpenRouter"),
    ("openai", "OpenAI"),
    ("anthropic", "Anthropic"),
    ("gemini", "Gemini"),
    ("deepseek", "DeepSeek"),
    ("vercel", "Vercel AI Gateway"),
    ("typesafe", "Typesafe"),
];

/// Client refusal prefixes mapped to planner recovery hints (Background / Dry-run).
pub const RECOVERY_HINTS: &[(&str, &str)] = &[
    (
        "no_target_app",
        "no app is receiving input yet. Write open \"App name\" for the app you need, or click \
inside one of its windows first; system-wide shortcuts such as Spotlight do not work here.",
    ),
    (
        "open_not_found",
        "no app or folder has that name on this computer. Use the exact app name, or do the job \
in an app that is already open.",
    ),
    (
        "off_target_app",
        "this session is limited to one app, so another app or a folder cannot be opened. Do the \
task inside the shared app, or tell the user with say what you need them to share.",
    ),
    (
        "background_web_click",
        "the page did not take that click: in this browser a Background click works only on a \
link, button, field or other element with a press action. Click one of those, use press #N or \
keys such as Tab and Return, or ask the user with say to switch to Drive mode.",
    ),
    (
        "element_disabled",
        "that element is disabled right now. Look at the screenshot for what must happen first.",
    ),
    (
        "off_target_element",
        "that element is not in the app you are working in. Use the elements listed this turn.",
    ),
    (
        "background_focus",
        "focusing that element would bring its app to the front, which Background mode never \
does. Click it by its position, or type into it with type #N; for a password field, click it, \
then type (type \"text\", not type #N); if it really needs focus, say so with say and ask the \
user to switch to Drive mode.",
    ),
    (
        "element_no_press",
        "that control has no press action, so nothing was pressed. Click it by its position, use \
another listed element that leads to the same place, or say so with say.",
    ),
    (
        "element_read_only",
        "that field cannot be written to, so nothing was typed. Look for another way to change it, \
or say so with say.",
    ),
    (
        "background_drag",
        "the mouse button cannot be held down in Background mode on Windows, so nothing was drawn, \
selected or moved. Use the listed elements, menus or single keys instead, or say so with say.",
    ),
];

/// Recovery hints specific to Drive mode.
pub const DRIVE_HINTS: &[(&str, &str)] = &[(
    "open_not_found",
    "no app or folder has that name on this computer. You get one more try: write open with \
the app's exact name if you know it (a spelling fix or its full name). Do not search the web, \
open a link or download anything instead. If it is not installed, tell the user with say and end \
with done.",
)];

/// Windows `bad_command:` messages mapped to canonical refusal codes.
pub const WINDOWS_REFUSALS: &[(&str, &str)] = &[
    (
        "bad_command: element has no press action",
        "element_no_press",
    ),
    ("bad_command: the field is read-only", "element_read_only"),
    (
        "bad_command: could not read the current field value",
        "element_read_only",
    ),
    ("bad_command: no point for the click", "background_drag"),
];

/// Background refusal codes that escalate to a Drive request and their reason.
pub const DRIVE_NEEDS: &[(&str, &str)] = &[
    ("background_web_click", "pointer"),
    ("background_drag", "pointer"),
    ("background_focus", "keys"),
];

/// User-facing prompt text for Drive escalation reasons.
pub const DRIVE_ASKS: &[(&str, &str)] = &[
    (
        "keys",
        "This task needs control of your keyboard. Allow Drive for this task?",
    ),
    (
        "pointer",
        "This task needs control of your mouse. Allow Drive for this task?",
    ),
];

/// Normalized affirmative replies to an open Drive ask.
pub const DRIVE_YES: &[&str] = &[
    "yes",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "allow",
    "allow it",
    "yes please",
    "do it",
    "oui",
    "vas-y",
    "d'accord",
];

/// Normalized negative replies to an open Drive ask.
pub const DRIVE_NO: &[&str] = &[
    "no",
    "nope",
    "no thanks",
    "don't",
    "do not",
    "deny",
    "not now",
    "non",
];

/// File-like TLDs where a one-dot bare name is treated as a file, not a site.
const FILE_LIKE_TLDS: &[&str] = &[
    "am", "bz", "cc", "java", "mk", "ml", "mm", "mov", "pl", "pm", "ps", "py", "rs", "sc", "sh",
    "so", "tf", "zip",
];

/// Apps in front that make a one-dot bare name a local file rather than a site.
const FILE_APPS: &[&str] = &[
    "finder",
    "xcode",
    "visual studio code",
    "code",
    "cursor",
    "windsurf",
    "zed",
    "nova",
    "bbedit",
    "sublime text",
    "textedit",
    "file explorer",
    "explorer",
    "files",
    "nautilus",
    "dolphin",
];

/// Common app names shaped like hostnames.
const APP_NAMES_LIKE_HOSTS: &[&str] = &["zoom.us", "draw.io", "battle.net"];

/// Maximum link length accepted by the client.
const MAX_LINK_CHARS: usize = 200;

/// Common real TLDs recognized offline for bare-domain `open` links.
const COMMON_TLDS: &[&str] = &[
    "com", "org", "net", "edu", "gov", "io", "ai", "dev", "app", "co", "me", "tv", "fm", "uk",
    "us", "ca", "de", "fr", "jp", "au", "in", "nl", "se", "no", "ch", "es", "it", "br", "mx", "nz",
    "eu", "info", "biz", "xyz", "site", "cloud", "tech", "page", "link", "live", "news", "pro",
    "ac", "cr", "st", "tk", "gg", "sh", "rs", "py", "tf", "zip", "mov", "cc", "pl",
];

// ---------------------------------------------------------------------------
// Verb predicates
// ---------------------------------------------------------------------------

pub fn is_mutating_verb(verb: &str) -> bool {
    MUTATING_VERBS.contains(&verb)
}

pub fn is_coord_verb(verb: &str) -> bool {
    COORD_VERBS.contains(&verb)
}

pub fn is_element_ref_verb(verb: &str) -> bool {
    ELEMENT_REF_VERBS.contains(&verb)
}

pub fn is_guide_verb(verb: &str) -> bool {
    GUIDE_VERBS.contains(&verb)
}

pub fn is_draw_verb(verb: &str) -> bool {
    DRAW_VERBS.contains(&verb) || ELEMENT_DRAW_VERBS.contains(&verb)
}

pub fn is_reads_its_frame_verb(verb: &str) -> bool {
    READS_ITS_FRAME.contains(&verb)
}

pub fn is_open_kind(kind: &str) -> bool {
    OPEN_KINDS.contains(&kind)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by the dispatcher and wire sink.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DispatchError {
    #[error("{0}")]
    DryRunOnly(String),
    #[error("{0}")]
    MissingKey(String),
    #[error("guide_mode: Guide never acts")]
    GuideMode,
    #[error("mode_unavailable: Drive is no longer allowed")]
    ModeUnavailable,
    #[error("stale_target")]
    StaleTarget,
    #[error("no element table")]
    NoElementTable,
    #[error("bad_command: {0}")]
    BadCommand(String),
    #[error("invalid command batch: {0}")]
    InvalidBatch(String),
    #[error(
        "invalid command batch: {count} lines; one act call takes at most {MAX_ACT_LINES} and none ran"
    )]
    TooManyLines { count: usize },
    #[error("need a frame and at least one command")]
    EmptyBatchOrNoFrame,
    #[error("{NO_ACKNOWLEDGEMENT}")]
    NoAcknowledgement,
    #[error("{0}")]
    Refused(String),
}

impl DispatchError {
    pub fn dry_run_only() -> Self {
        Self::DryRunOnly(DRY_RUN_ONLY_MESSAGE.to_string())
    }

    pub fn missing_key(
        vendor: &str,
        env_var: &str,
        platform: Option<&str>,
        app_keys_env: bool,
    ) -> Self {
        Self::MissingKey(missing_key_message(vendor, env_var, platform, app_keys_env))
    }
}

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// Session execution mode used by the dispatcher.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DispatchMode {
    #[default]
    DryRun,
    Background,
    Drive,
    Guide,
}

impl DispatchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DryRun => "dry-run",
            Self::Background => "background",
            Self::Drive => "drive",
            Self::Guide => "guide",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("dry-run")
            || s.eq_ignore_ascii_case("dry_run")
            || s.eq_ignore_ascii_case("dryrun")
        {
            Some(Self::DryRun)
        } else if s.eq_ignore_ascii_case("background") {
            Some(Self::Background)
        } else if s.eq_ignore_ascii_case("drive") {
            Some(Self::Drive)
        } else if s.eq_ignore_ascii_case("guide") {
            Some(Self::Guide)
        } else {
            None
        }
    }

    pub const fn is_live(self) -> bool {
        !matches!(self, Self::DryRun)
    }

    /// Safety gate mode: `"off"` only applies in dry-run; live modes always
    /// enforce `"mutating"`.
    pub fn safety_mode(self, configured: &str) -> &str {
        if self.is_live() {
            "mutating"
        } else {
            configured
        }
    }
}

impl fmt::Display for DispatchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reason a Background task requested Drive control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DriveNeed {
    Keys,
    Pointer,
}

impl DriveNeed {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keys => "keys",
            Self::Pointer => "pointer",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "keys" => Some(Self::Keys),
            "pointer" => Some(Self::Pointer),
            _ => None,
        }
    }

    pub const fn prompt(self) -> &'static str {
        match self {
            Self::Keys => "This task needs control of your keyboard. Allow Drive for this task?",
            Self::Pointer => "This task needs control of your mouse. Allow Drive for this task?",
        }
    }

    pub fn from_error_code(code: &str) -> Option<Self> {
        DRIVE_NEEDS
            .iter()
            .find(|(c, _)| *c == code)
            .and_then(|(_, reason)| Self::parse(reason))
    }
}

/// Resolved target pixel point and display index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetPoint {
    pub x: i32,
    pub y: i32,
    pub display: i32,
}

/// Bounding rectangle `[x, y, x + w, y + h]` clipped to an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropBox {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

/// Frame metadata used for coordinate mapping, staleness, and clock sync.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMeta {
    pub display: i32,
    pub scale: Option<f64>,
    pub region: Option<[i32; 4]>,
    pub meta_received: bool,
    pub client_ts: Option<f64>,
}

/// Lightweight frame descriptor consumed by the dispatcher.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DispatchFrame {
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    pub t: f64,
    pub jpeg_hash: u64,
    pub meta: FrameMeta,
}

/// Element target attached to `el_*` commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementRef {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub table: Option<String>,
    pub el: u32,
    pub ax_only: bool,
}

impl ElementRef {
    pub const fn center(&self) -> (i32, i32) {
        (
            self.x.saturating_add(self.w.div_euclid(2)),
            self.y.saturating_add(self.h.div_euclid(2)),
        )
    }
}

/// Wire element descriptor sent inside `computer.commands`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireElementRef {
    pub table: String,
    pub n: u32,
}

/// Parsed command payload passed into the dispatcher.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DispatchCommand {
    pub verb: String,
    pub raw: String,
    pub as_written: String,
    pub source: Option<String>,
    pub index: usize,
    pub text: Option<String>,
    pub x: Option<i32>,
    pub y: Option<i32>,
    pub x1: Option<i32>,
    pub y1: Option<i32>,
    pub x2: Option<i32>,
    pub y2: Option<i32>,
    pub w: Option<i32>,
    pub h: Option<i32>,
    pub dx: i32,
    pub dy: i32,
    pub key: Option<String>,
    pub keys: Vec<String>,
    pub element: Option<ElementRef>,
    pub confirmed: bool,
}

impl DispatchCommand {
    /// Returns the original line if rewritten by `as_sent`, otherwise `as_written`.
    pub fn canonical_written(&self) -> &str {
        if self.as_written.is_empty() {
            &self.raw
        } else {
            &self.as_written
        }
    }
}

/// Safety gate action outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SafetyAction {
    Allow,
    Confirm,
    Deny,
}

impl SafetyAction {
    /// Wire outcome emitted in `computer.safety.finished` (`Deny` -> `"block"`).
    pub const fn wire_outcome(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Confirm => "confirm",
            Self::Deny => "block",
        }
    }
}

/// Safety verdict used to format confirmation prompts and safety events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyVerdict {
    pub action: SafetyAction,
    pub risk: f64,
    pub reason: String,
    pub force: bool,
    pub soft: bool,
}

/// Normalized accessibility focus element passed to the safety gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateElement {
    pub role: String,
    pub title: Option<String>,
    pub dialog: Option<String>,
}

/// Raw `client.state.ax_focus` report from the client.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportedFocus {
    pub role: Option<String>,
    pub title: Option<String>,
    pub context: Option<String>,
    pub after_cmd: Option<String>,
    pub bundle: Option<String>,
}

/// Snapshot of client-reported runtime state (`client.state`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientState {
    pub held: Option<Vec<String>>,
    pub frontmost_app: Option<String>,
    pub frontmost_bundle: Option<String>,
    pub keys_bundle: Option<String>,
    pub ax_focus: Option<ReportedFocus>,
    pub state_t: f64,
    pub front_changed_t: f64,
    pub focus_moved_t: f64,
    pub focus_moved_serial: u64,
    pub serial: u64,
    pub sent_cmd_id: Option<String>,
    pub frame_hold_active: bool,
}

/// One command item inside a `computer.commands` wire event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireCommandItem {
    pub cmd_id: String,
    pub line: String,
    pub seq: u64,
    pub frame_seq: u64,
    pub mode: String,
    pub task_id: Option<String>,
    pub target: Option<TargetPoint>,
    pub activate: bool,
    pub element: Option<WireElementRef>,
    pub ax_only: bool,
    pub confirmed: bool,
    pub has_image: bool,
}

/// Result returned by the client for a dispatched command.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExecReply {
    pub ok: bool,
    pub error: Option<String>,
    pub at: Option<f64>,
    pub via: Option<String>,
    pub opened_kind: Option<String>,
    pub opened_app: Option<String>,
    pub retargeted: bool,
}

/// Timing record for a mutating command acknowledged by the client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionTimeRecord {
    pub line: String,
    pub frame_t: f64,
    pub decided_t: f64,
    pub posted_t: Option<f64>,
    pub acked_t: f64,
}

/// Latency breakdown emitted on `clock.report`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandClocks {
    pub obs: Option<f64>,
    pub net: Option<f64>,
    pub inf: Option<f64>,
    pub line: Option<f64>,
    pub disp: Option<f64>,
    pub app: Option<f64>,
    pub fb: Option<f64>,
}

/// Active Drive grant tied to a single task and request id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveGrant {
    pub task_id: String,
    pub request_id: String,
}

// ---------------------------------------------------------------------------
// Event Routing Table
// ---------------------------------------------------------------------------

/// Channel class on which a dispatched event travels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventChannel {
    /// Fire-and-forget notification (`s.emit(...)`).
    Emit,
    /// Request awaiting a correlated client reply (`s.request(...)`).
    Request,
    /// Local session task-list broadcast (`s.publish_tasks()`).
    Session,
}

/// Routing metadata for one event in Freefall's dispatcher event table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventRoute {
    pub wire_name: &'static str,
    pub channel: EventChannel,
    pub required_capability: Option<&'static str>,
    pub timeout_s: Option<u64>,
    pub suppress_errors: bool,
}

/// Static routing table of every event emitted by Freefall's `dispatch.py`.
pub const EVENT_ROUTES: &[EventRoute] = &[
    EventRoute {
        wire_name: "say",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "say.partial",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: true,
    },
    EventRoute {
        wire_name: "ink.draw",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "label",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "computer.safety.started",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "computer.safety.finished",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: true,
    },
    EventRoute {
        wire_name: "confirm.request",
        channel: EventChannel::Request,
        required_capability: None,
        timeout_s: Some(CONFIRM_TIMEOUT_S),
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "drive.request",
        channel: EventChannel::Request,
        required_capability: Some("drive.ask"),
        timeout_s: Some(DRIVE_ASK_TIMEOUT_S),
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "drive.task",
        channel: EventChannel::Emit,
        required_capability: Some("drive.ask"),
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "computer.commands",
        channel: EventChannel::Request,
        required_capability: None,
        timeout_s: Some(COMMAND_ACK_TIMEOUT_S),
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "clock.report",
        channel: EventChannel::Emit,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
    EventRoute {
        wire_name: "model.call",
        channel: EventChannel::Emit,
        required_capability: Some("activity.log"),
        timeout_s: None,
        suppress_errors: true,
    },
    EventRoute {
        wire_name: "tasks.publish",
        channel: EventChannel::Session,
        required_capability: None,
        timeout_s: None,
        suppress_errors: false,
    },
];

/// Look up an event route by wire name.
pub fn lookup_event_route(wire_name: &str) -> Option<&'static EventRoute> {
    EVENT_ROUTES.iter().find(|r| r.wire_name == wire_name)
}

/// Typed wire events produced by the dispatcher.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum DispatchEvent {
    Say {
        text: String,
    },
    SayPartial {
        text: String,
        withdrawn: bool,
    },
    InkDraw {
        shape: String,
        color: String,
        ttl_ms: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    Label {
        text: String,
    },
    SafetyStarted {
        cmd_id: String,
        target: Option<TargetPoint>,
        frame_seq: Option<u64>,
    },
    SafetyFinished {
        cmd_id: String,
        outcome: Option<String>,
        risk: Option<f64>,
        reason: Option<String>,
        withdrawn: bool,
    },
    ConfirmRequest {
        confirm_id: String,
        cmd_id: String,
        summary: String,
        countdown_s: u64,
    },
    DriveRequest {
        request_id: String,
        task_id: String,
        reason: String,
        summary: String,
        countdown_s: u64,
    },
    DriveTask {
        task_id: String,
        request_id: String,
        active: bool,
    },
    ComputerCommands {
        cmds: Vec<WireCommandItem>,
        await_reply: bool,
    },
    ClockReport {
        cmd_id: String,
        clocks: CommandClocks,
    },
    ModelCall {
        source: String,
        provider_name: String,
        task_id: Option<String>,
        turn: u32,
        cmd_ids: Vec<String>,
        images: usize,
    },
    PublishTasks,
}

impl DispatchEvent {
    /// Returns the wire event name for routing.
    pub const fn wire_name(&self) -> &'static str {
        match self {
            Self::Say { .. } => "say",
            Self::SayPartial { .. } => "say.partial",
            Self::InkDraw { .. } => "ink.draw",
            Self::Label { .. } => "label",
            Self::SafetyStarted { .. } => "computer.safety.started",
            Self::SafetyFinished { .. } => "computer.safety.finished",
            Self::ConfirmRequest { .. } => "confirm.request",
            Self::DriveRequest { .. } => "drive.request",
            Self::DriveTask { .. } => "drive.task",
            Self::ComputerCommands { .. } => "computer.commands",
            Self::ClockReport { .. } => "clock.report",
            Self::ModelCall { .. } => "model.call",
            Self::PublishTasks => "tasks.publish",
        }
    }

    /// Looks up the static route entry for this event.
    pub fn route(&self) -> &'static EventRoute {
        lookup_event_route(self.wire_name()).expect("every DispatchEvent has a route")
    }
}

/// Returns whether `event` is allowed to be sent given the client's declared
/// capabilities and local-session flag.
pub fn event_allowed_for_client(
    event: &DispatchEvent,
    capabilities: &BTreeSet<String>,
    local: bool,
) -> bool {
    let route = event.route();
    if route.wire_name == "model.call" && local {
        return false;
    }
    match route.required_capability {
        Some(cap) => capabilities.contains(cap),
        None => true,
    }
}

// ---------------------------------------------------------------------------
// Pure Helper Functions
// ---------------------------------------------------------------------------

/// Compute the target point `(x, y, display)` for a command against a frame.
pub fn command_target(cmd: &DispatchCommand, frame_display: i32) -> Option<TargetPoint> {
    if is_element_ref_verb(&cmd.verb) {
        let el = cmd.element.as_ref()?;
        let (x, y) = el.center();
        return Some(TargetPoint {
            x,
            y,
            display: frame_display,
        });
    }
    if !is_coord_verb(&cmd.verb) {
        return None;
    }
    let x = cmd.x.or(cmd.x1)?;
    let y = cmd.y.or(cmd.y1)?;
    Some(TargetPoint {
        x,
        y,
        display: frame_display,
    })
}

/// Returns the refusal message for a Windows Drive `type` line exceeding
/// `WINDOWS_DRIVE_TYPE_CHARS`, or `None` when allowed.
pub fn type_too_long(
    verb: &str,
    text: &str,
    mode: DispatchMode,
    platform: Option<&str>,
) -> Option<String> {
    if verb != "type" || mode != DispatchMode::Drive || !is_windows_platform(platform) {
        return None;
    }
    let n = text.chars().count();
    if n <= WINDOWS_DRIVE_TYPE_CHARS {
        return None;
    }
    Some(format!(
        "type of {n} characters refused: Windows Drive types at most {WINDOWS_DRIVE_TYPE_CHARS} \
characters in one type line. Nothing was typed. Split the text into type lines of at most \
{WINDOWS_DRIVE_TYPE_CHARS} characters each."
    ))
}

fn is_windows_platform(platform: Option<&str>) -> bool {
    match platform {
        Some(p) => {
            let p = p.trim();
            p.eq_ignore_ascii_case("windows")
                || p.eq_ignore_ascii_case("win32")
                || p.eq_ignore_ascii_case("win")
        }
        None => cfg!(windows),
    }
}

/// Clip a `copy X Y W H` region to image dimensions; returns `None` when the
/// clipped width or height is smaller than 2 pixels.
pub fn clip_crop_box(img_w: u32, img_h: u32, x: i32, y: i32, w: i32, h: i32) -> Option<CropBox> {
    let x0 = x.max(0).min(img_w as i32);
    let y0 = y.max(0).min(img_h as i32);
    let x1 = x.saturating_add(w).max(0).min(img_w as i32);
    let y1 = y.saturating_add(h).max(0).min(img_h as i32);
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw < 2 || ch < 2 {
        return None;
    }
    Some(CropBox {
        x: x0,
        y: y0,
        w: cw as u32,
        h: ch as u32,
    })
}

/// Crop an RGB pixel buffer (`img_w * img_h * 3` bytes) to `copy X Y W H`.
pub fn crop_rgb_bytes(
    rgb: &[u8],
    img_w: u32,
    img_h: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) -> Option<(Vec<u8>, u32, u32)> {
    let expected = (img_w as usize)
        .checked_mul(img_h as usize)?
        .checked_mul(3)?;
    if rgb.len() < expected {
        return None;
    }
    let box_ = clip_crop_box(img_w, img_h, x, y, w, h)?;
    let row_bytes = (box_.w as usize) * 3;
    let src_stride = (img_w as usize) * 3;
    let mut out = Vec::with_capacity(row_bytes * box_.h as usize);
    for dy in 0..box_.h as usize {
        let sy = box_.y as usize + dy;
        let start = sy * src_stride + box_.x as usize * 3;
        out.extend_from_slice(&rgb[start..start + row_bytes]);
    }
    Some((out, box_.w, box_.h))
}

/// Bounding box `(left, top, right, bottom)` inspected for visual staleness.
pub fn stale_crop_box(x: i32, y: i32, x2: Option<i32>, y2: Option<i32>) -> (i32, i32, i32, i32) {
    let u = x2.unwrap_or(x);
    let v = y2.unwrap_or(y);
    (
        x.min(u).saturating_sub(8),
        y.min(v).saturating_sub(8),
        x.max(u).saturating_add(9),
        y.max(v).saturating_add(9),
    )
}

/// Determine whether a command's target frame has gone stale relative to
/// `latest`. `region_pixels_equal` is evaluated lazily only when frames differ.
pub fn is_stale_frame<F>(
    cmd: &DispatchCommand,
    frame: &DispatchFrame,
    latest: &DispatchFrame,
    now: f64,
    region_pixels_equal: F,
) -> bool
where
    F: FnOnce((i32, i32, i32, i32)) -> bool,
{
    if is_element_ref_verb(&cmd.verb) || is_reads_its_frame_verb(&cmd.verb) {
        return false;
    }
    let Some(point) = command_target(cmd, frame.meta.display) else {
        return false;
    };
    if frame.seq == latest.seq {
        return false;
    }
    if (frame.width, frame.height) != (latest.width, latest.height) {
        return true;
    }
    if frame.meta.display != latest.meta.display
        || frame.meta.scale != latest.meta.scale
        || frame.meta.region != latest.meta.region
    {
        return true;
    }
    if now - frame.t <= STALE_GRACE_S || frame.jpeg_hash == latest.jpeg_hash {
        return false;
    }
    let box_ = stale_crop_box(point.x, point.y, cmd.x2, cmd.y2);
    !region_pixels_equal(box_)
}

/// Strip left/right side prefixes/suffixes from a modifier name.
pub fn unside_key(name: &str) -> &str {
    match name {
        "lctrl" | "rctrl" | "leftctrl" | "rightctrl" | "leftcontrol" | "rightcontrol" => "control",
        "lalt" | "ralt" | "leftalt" | "rightalt" | "leftoption" | "rightoption" => "option",
        "lshift" | "rshift" | "leftshift" | "rightshift" => "shift",
        "lcmd" | "rcmd" | "leftcmd" | "rightcmd" | "leftcommand" | "rightcommand" | "lwin"
        | "rwin" | "leftwin" | "rightwin" | "lmeta" | "rmeta" | "leftmeta" | "rightmeta"
        | "lsuper" | "rsuper" | "leftsuper" | "rightsuper" => "cmd",
        other => other,
    }
}

/// Normalize a client-reported held-key name to the safety gate's naming.
pub fn reported_key_name(name: &str) -> String {
    let k = name.trim();
    if k.len() >= 5 && k.as_bytes()[..5].eq_ignore_ascii_case(b"mouse") {
        return "mouse".to_string();
    }
    let normalized = if k.eq_ignore_ascii_case("ctrl")
        || k.eq_ignore_ascii_case("control")
        || k.eq_ignore_ascii_case("ctl")
        || k == "⌃"
    {
        "control"
    } else if k.eq_ignore_ascii_case("alt")
        || k.eq_ignore_ascii_case("opt")
        || k.eq_ignore_ascii_case("option")
        || k == "⌥"
    {
        "option"
    } else if k.eq_ignore_ascii_case("shift") || k.eq_ignore_ascii_case("shft") || k == "⇧" {
        "shift"
    } else if k.eq_ignore_ascii_case("win")
        || k.eq_ignore_ascii_case("windows")
        || k.eq_ignore_ascii_case("super")
        || k.eq_ignore_ascii_case("meta")
        || k.eq_ignore_ascii_case("cmd")
        || k.eq_ignore_ascii_case("command")
        || k == "⌘"
    {
        "cmd"
    } else {
        let lower = k.to_ascii_lowercase();
        let un = unside_key(&lower);
        return if un.len() == lower.len() {
            lower
        } else {
            un.to_string()
        };
    };
    normalized.to_string()
}

/// Convert `client.state.held` to the gate's held-key set. A missing or
/// unreadable (`None`) report fails closed to all `MODIFIER_KEYS` held.
pub fn reported_held_keys(names: Option<&[String]>, report_valid: bool) -> BTreeSet<String> {
    if !report_valid {
        return MODIFIER_KEYS.iter().map(|s| (*s).to_string()).collect();
    }
    match names {
        None => BTreeSet::new(),
        Some(list) => list.iter().map(|k| reported_key_name(k)).collect(),
    }
}

/// Union of the gate's own held set and the client's reported held set.
pub fn combined_held_keys(
    gate_held: &BTreeSet<String>,
    reported_held: &BTreeSet<String>,
) -> BTreeSet<String> {
    gate_held.union(reported_held).cloned().collect()
}

/// Format the confirmation summary sent in `confirm.request`.
pub fn format_confirm_summary(
    cmd_raw: &str,
    cmd_description: &str,
    verdict: &SafetyVerdict,
    held: &BTreeSet<String>,
) -> String {
    let target = if let Some(rest) = verdict.reason.strip_prefix("target is ") {
        rest
    } else if verdict.reason.starts_with("the focused element") {
        verdict.reason.as_str()
    } else {
        ""
    };
    let mut what = if !target.is_empty() {
        format!("{cmd_raw} ({target})")
    } else {
        cmd_description.to_string()
    };
    if verdict.reason.starts_with(TASK_COMMIT_ASK) {
        what = verdict.reason.clone();
    }
    if verdict.force && verdict.reason != target {
        what.push_str(" (");
        what.push_str(&verdict.reason);
        what.push(')');
    }
    if !held.is_empty() {
        what.push_str(" (held: ");
        for (i, key) in held.iter().enumerate() {
            if i > 0 {
                what.push_str(", ");
            }
            what.push_str(key);
        }
        what.push(')');
    }
    what
}

/// Human-friendly display name for a keyed model vendor.
pub fn vendor_display_name(vendor: &str) -> &str {
    VENDOR_NAMES
        .iter()
        .find(|(id, _)| *id == vendor)
        .map(|(_, name)| *name)
        .unwrap_or(vendor)
}

/// Platform-specific missing-API-key message (leads with `"No key for <name>."`).
pub fn missing_key_message(
    vendor: &str,
    env_var: &str,
    platform: Option<&str>,
    app_keys_env: bool,
) -> String {
    let name = vendor_display_name(vendor);
    if app_keys_env {
        format!("No key for {name}. Paste it in Settings > Models.")
    } else if platform == Some("windows") {
        format!(
            "No key for {name}. Run setx {env_var} <your key> in a terminal, then start Freefall again."
        )
    } else if platform == Some("linux") {
        format!(
            "No key for {name}. Run export {env_var}=<your key>, then start Freefall from that terminal."
        )
    } else {
        format!("No key for {name}. Add it in Settings > Models, or export {env_var}=<your key>.")
    }
}

/// Split a provider spec like `"fake:demo"` into `(vendor, model)`.
pub fn split_provider_spec(spec: &str) -> (&str, &str) {
    match spec.split_once(':') {
        Some((v, m)) => (v.trim(), m.trim()),
        None => (spec.trim(), ""),
    }
}

/// True for scripted providers (`fake:*`) that replay a fixed script.
pub fn is_scripted_spec(spec: Option<&str>) -> bool {
    let Some(s) = spec else {
        return false;
    };
    let vendor = split_provider_spec(s).0;
    SCRIPTED_VENDORS
        .iter()
        .any(|v| v.eq_ignore_ascii_case(vendor))
}

/// True for the scripted Demo model (`fake:demo`).
pub fn is_demo_planner(spec: Option<&str>) -> bool {
    let Some(s) = spec else {
        return false;
    };
    let (vendor, model) = split_provider_spec(s);
    vendor.eq_ignore_ascii_case("fake") && model.eq_ignore_ascii_case("demo")
}

/// True when a `say` line asks the user a question (`?`, `¿`, or `？`).
pub fn must_say(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '?' | '¿' | '？'))
}

/// True when a task asks a question rather than requesting desktop action.
pub fn is_question_task(task: &str) -> bool {
    let t = task.trim();
    if t.is_empty() {
        return false;
    }
    if t.ends_with('?') || t.ends_with('？') {
        return true;
    }
    let first = t
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_ascii_alphabetic());
    [
        "what",
        "whats",
        "who",
        "where",
        "when",
        "why",
        "how",
        "which",
        "whose",
        "whom",
        "can",
        "could",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "explain",
        "summarize",
        "describe",
        "tell",
    ]
    .iter()
    .any(|w| first.eq_ignore_ascii_case(w))
}

/// Parse a typed or spoken yes/no reply to an open Drive ask.
pub fn drive_answer(text: &str) -> Option<bool> {
    if text.chars().count() > 40 {
        return None;
    }
    let trimmed = text.trim_matches(|c: char| matches!(c, ' ' | '.' | '!' | '?' | ','));
    let mut normalized = String::with_capacity(trimmed.len());
    let mut need_space = false;
    for c in trimmed.chars() {
        if c.is_whitespace() {
            if !normalized.is_empty() {
                need_space = true;
            }
        } else {
            if need_space {
                normalized.push(' ');
                need_space = false;
            }
            if c == '’' {
                normalized.push('\'');
            } else {
                for lc in c.to_lowercase() {
                    normalized.push(lc);
                }
            }
        }
    }
    if DRIVE_YES.contains(&normalized.as_str()) {
        return Some(true);
    }
    if DRIVE_NO.contains(&normalized.as_str()) {
        return Some(false);
    }
    None
}

/// Plain-language description of the step left undone (never includes typed text).
pub fn drive_step(verb: &str, keys: &[String], key: Option<&str>) -> String {
    if verb == "press" || verb == "hold" {
        if !keys.is_empty() {
            return format!("pressing {}", keys.join("+"));
        }
        if let Some(k) = key.filter(|s| !s.is_empty()) {
            return format!("pressing {k}");
        }
        return "pressing keys".to_string();
    }
    match verb {
        "type" => "typing",
        "drag" => "a drag",
        "open" => "opening an app",
        _ => "a click",
    }
    .to_string()
}

/// Stop reason when Drive control was refused or not consented on this machine.
pub fn drive_refused(verb: &str, keys: &[String], key: Option<&str>, consent: bool) -> String {
    let step = drive_step(verb, keys, key);
    if !consent {
        format!(
            "This task needs Drive (control of your keyboard and mouse), and Drive is not allowed \
in Freefall on this computer. Left undone: {step} and the rest of the task."
        )
    } else {
        format!(
            "This task needs control of your keyboard and mouse (Drive), which was not allowed. \
Left undone: {step} and the rest of the task."
        )
    }
}

/// Extract the canonical refusal code from a client error string.
pub fn error_code(error: &str) -> &str {
    for (prefix, code) in WINDOWS_REFUSALS {
        if error.starts_with(prefix) {
            return code;
        }
    }
    error.split(':').next().unwrap_or("").trim()
}

/// Clean untrusted app text into a single printable line.
pub fn clean_report_text(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len().min(256));
    let mut need_space = false;
    for c in s.chars() {
        if c.is_control() || c.is_whitespace() {
            if !out.is_empty() {
                need_space = true;
            }
        } else {
            if need_space {
                out.push(' ');
                need_space = false;
            }
            out.push(c);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Extract the client's `did_you_mean=` suggestion from an `open_not_found` error.
pub fn did_you_mean(error: &str) -> Option<String> {
    if error_code(error) != "open_not_found" {
        return None;
    }
    let (_, guess) = error.split_once("did_you_mean=")?;
    let cleaned = clean_report_text(guess)?;
    let stripped =
        cleaned.trim_matches(|c: char| matches!(c, '"' | '\'' | '“' | '”' | '‘' | '’' | ' '));
    if stripped.is_empty() {
        return None;
    }
    Some(stripped.chars().take(80).collect())
}

/// Planner hint appended when the client supplied a `did_you_mean` guess.
pub fn guess_hint(guess: Option<&str>) -> String {
    match guess.filter(|g| !g.is_empty()) {
        None => String::new(),
        Some(g) => format!(
            " The app looked for a close match: did you mean \"{g}\"? If that is the app the user \
meant, write open \"{g}\"."
        ),
    }
}

/// Stop reason when a Drive `open` finds no app after its recovery turn.
pub fn not_installed_message(name: &str, guess: Option<&str>) -> String {
    let trimmed = name.trim();
    let end = trimmed
        .char_indices()
        .nth(80)
        .map_or(trimmed.len(), |(idx, _)| idx);
    let shown = if end == 0 {
        "that app"
    } else {
        &trimmed[..end]
    };
    if let Some(g) = guess.filter(|g| !g.is_empty()) {
        format!(
            "I could not find an app called “{shown}”; did you mean “{g}”? \
Freefall does not search the web or download apps for it."
        )
    } else {
        format!(
            "No app named “{shown}” is on this Mac. Freefall does not search the web or download \
apps for it."
        )
    }
}

/// Return the planner recovery hint for a client refusal in `mode`, if any.
pub fn recoverable_hint(error: &str, mode: DispatchMode) -> Option<&'static str> {
    if mode == DispatchMode::Guide {
        return None;
    }
    let code = error_code(error);
    if mode == DispatchMode::Drive {
        if !DRIVE_RECOVERABLE.contains(&code) {
            return None;
        }
        return DRIVE_HINTS
            .iter()
            .find(|(c, _)| *c == code)
            .map(|(_, h)| *h);
    }
    RECOVERY_HINTS
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, h)| *h)
}

/// True when the Windows app sends `cmd` as multiple messages that may be
/// partially completed if covered mid-way.
pub fn in_parts(cmd: &DispatchCommand) -> bool {
    matches!(cmd.verb.as_str(), "click" | "double" | "drag")
        || (cmd.verb == "scroll" && cmd.dx != 0 && cmd.dy != 0)
        || (cmd.verb == "type"
            && cmd
                .text
                .as_deref()
                .is_some_and(|t| t.chars().any(|c| matches!(c, '\n' | '\r' | '\t'))))
}

/// Feedback for a Windows Background command refused with `off_target_window`.
pub fn covered_feedback(
    error: &str,
    cmd: &DispatchCommand,
    mode: DispatchMode,
    platform: Option<&str>,
) -> Option<String> {
    if error != "off_target_window"
        || mode != DispatchMode::Background
        || platform != Some("windows")
    {
        return None;
    }
    if cmd.verb == "drag" {
        return None;
    }
    let instead = "Use a listed element (press #N, type #N) where there is one: that works behind \
other windows. If there is none, ask the user with say to bring the window back.";
    if in_parts(cmd) {
        Some(format!(
            "{} was refused: another window is over that place. It may have been partly done, so \
look at the new screenshot before you try again. {instead}",
            cmd.raw
        ))
    } else {
        Some(format!(
            "{} did not run: another window is in front there, or the app's window is minimized. \
{instead}",
            cmd.raw
        ))
    }
}

/// True when a command did not run because frames were held back.
pub fn held_back(error: &str, frame_held: bool) -> bool {
    error.starts_with("held:")
        || (matches!(error, "stale_target" | "off_target_window") && frame_held)
}

/// True when a refusal guarantees the client posted nothing.
pub fn posted_nothing(
    error: &str,
    cmd: &DispatchCommand,
    mode: DispatchMode,
    platform: Option<&str>,
    frame_held: bool,
) -> bool {
    if error == "off_target_window" && in_parts(cmd) {
        return false;
    }
    held_back(error, frame_held)
        || covered_feedback(error, cmd, mode, platform).is_some()
        || recoverable_hint(error, mode).is_some()
}

/// Map a client-clock timestamp onto the session clock using the newest frame.
pub fn client_to_session(at: Option<f64>, frame_t: f64, client_ts: Option<f64>) -> Option<f64> {
    let (at, ts) = (at?, client_ts?);
    if !at.is_finite() || !ts.is_finite() {
        return None;
    }
    Some(at + (frame_t - ts))
}

/// Parse `"c_000000000012"` -> `12`; returns `0` for anything else.
pub fn cmd_serial(cmd_id: Option<&str>) -> u64 {
    let Some(id) = cmd_id else {
        return 0;
    };
    if id.len() > 24 {
        return 0;
    }
    let Some(digits) = id.strip_prefix("c_") else {
        return 0;
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return 0;
    }
    digits.parse::<u64>().unwrap_or(0)
}

/// Format a command serial as `"c_000000000012"`.
pub fn format_cmd_id(serial: u64) -> String {
    format!("c_{serial:012}")
}

/// Format a Drive request serial as `"d_0001"`.
pub fn format_drive_request_id(serial: u64) -> String {
    format!("d_{serial:04}")
}

/// Case-insensitive bundle identifier equality (1..=255 chars).
pub fn same_app_bundle(a: Option<&str>, b: Option<&str>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return false;
    };
    !a.is_empty() && a.len() <= 255 && !b.is_empty() && b.len() <= 255 && a.eq_ignore_ascii_case(b)
}

/// Convert a raw `ax_focus` report into a gate element `{role, title?, dialog?}`.
pub fn report_element(focus: &ReportedFocus) -> Option<GateElement> {
    let role_raw = focus.role.as_deref()?;
    let mut role = clean_report_text(role_raw)?;
    if let Some((idx, _)) = role.char_indices().nth(64) {
        role.truncate(idx);
    }
    let title = focus.title.as_deref().and_then(clean_report_text);
    let dialog = focus.context.as_deref().and_then(clean_report_text);
    Some(GateElement {
        role,
        title,
        dialog,
    })
}

/// True when `s` starts with a URL scheme (`[A-Za-z][A-Za-z0-9+.-]*:`).
pub fn has_url_scheme(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    for c in chars {
        if c == ':' {
            return true;
        }
        if !(c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-')) {
            return false;
        }
    }
    false
}

/// Extract lowercase hostname without `www.` or port from an HTTP/HTTPS URL.
pub fn extract_host(link: &str) -> Option<String> {
    let (_, rest) = link.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = host_port.split(':').next().unwrap_or(host_port);
    if host.is_empty() {
        return None;
    }
    let stripped = if host
        .get(..4)
        .is_some_and(|p| p.eq_ignore_ascii_case("www."))
    {
        &host[4..]
    } else {
        host
    };
    Some(stripped.to_ascii_lowercase())
}

/// Pure-Rust offline equivalent of `open_links.planner_link`.
pub fn planner_link(name: &str, front: Option<&str>) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('~')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
    {
        return None;
    }
    if has_url_scheme(trimmed) || trimmed.contains(char::is_whitespace) {
        return None;
    }
    let host_port = trimmed.split(['/', '?', '#']).next().unwrap_or(trimmed);
    let (domain, port) = match host_port.split_once(':') {
        Some((d, p)) => (d, Some(p)),
        None => (host_port, None),
    };
    if let Some(p) = port
        && (p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let dots = domain.bytes().filter(|&b| b == b'.').count();
    if dots == 0 {
        return None;
    }
    let lower = domain.to_ascii_lowercase();
    let local = (lower.starts_with("com.")
        || lower.starts_with("org.")
        || lower.starts_with("net.")
        || lower.starts_with("io."))
        && dots >= 2
        || lower.ends_with(".app")
        || lower.ends_with(".exe")
        || lower.ends_with(".txt")
        || lower.ends_with(".md")
        || lower.ends_with(".pdf")
        || lower.ends_with(".docx")
        || lower.ends_with(".xlsx")
        || APP_NAMES_LIKE_HOSTS.contains(&lower.as_str());
    if local {
        return None;
    }
    let tld = lower.rsplit('.').next()?;
    if !COMMON_TLDS.contains(&tld) {
        return None;
    }
    if !domain.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    }) {
        return None;
    }
    if dots == 1 {
        if FILE_LIKE_TLDS.contains(&tld) {
            return None;
        }
        if let Some(f) = front {
            let ft = f.trim();
            if FILE_APPS.iter().any(|app| ft.eq_ignore_ascii_case(app)) {
                return None;
            }
        }
    }
    let url = format!("https://{trimmed}");
    if url.len() > MAX_LINK_CHARS {
        return None;
    }
    Some(url)
}

/// Rewrite a planner `open "youtube.com"` into `open "https://youtube.com"` for
/// execution while preserving `source`.
pub fn as_sent(cmd: &DispatchCommand, front: Option<&str>) -> DispatchCommand {
    if cmd.verb != "open" {
        return cmd.clone();
    }
    let Some(text) = cmd.text.as_deref() else {
        return cmd.clone();
    };
    let Some(link) = planner_link(text, front) else {
        return cmd.clone();
    };
    let mut raw = String::with_capacity(link.len() + 7);
    raw.push_str("open \"");
    for c in link.chars() {
        match c {
            '\\' => raw.push_str("\\\\"),
            '"' => raw.push_str("\\\""),
            other => raw.push(other),
        }
    }
    raw.push('"');
    let mut out = cmd.clone();
    out.source = Some(cmd.canonical_written().to_string());
    out.text = Some(link);
    out.raw = raw;
    out
}

/// Determine which held `say` lines to display when a quiet run finishes.
pub fn quiet_shown_says<'a>(
    status: &str,
    held_says: &'a [String],
    ran_action: bool,
    answered: bool,
) -> &'a [String] {
    if status == "asked" {
        held_says
    } else if QUIET_BLOCKED.contains(&status) {
        let start = held_says.len().saturating_sub(1);
        &held_says[start..]
    } else if status == "done" && !ran_action && !answered {
        held_says
    } else {
        &[]
    }
}

/// Validate a direct `act` command batch before parsing or dispatching any line.
pub fn validate_batch(lines: &[&str]) -> Result<(), DispatchError> {
    if lines.is_empty() {
        return Err(DispatchError::EmptyBatchOrNoFrame);
    }
    if lines.len() > MAX_ACT_LINES {
        return Err(DispatchError::TooManyLines { count: lines.len() });
    }
    for line in lines {
        if line.contains('\n') || line.contains('\r') {
            return Err(DispatchError::InvalidBatch(
                "command line must not contain newlines".to_string(),
            ));
        }
    }
    Ok(())
}

/// True when `model.call` should be emitted for this turn.
pub fn should_emit_model_call(
    capabilities: &BTreeSet<String>,
    local: bool,
    provider_name: &str,
) -> bool {
    !local
        && capabilities.contains("activity.log")
        && !provider_name.is_empty()
        && provider_name != "instant"
}

/// Truncate an `observed.via` tag to 32 chars.
pub fn normalize_observed_via(via: Option<&str>) -> Option<String> {
    let s = via?;
    Some(s.chars().take(32).collect())
}

/// Validate an `observed.open` kind against `OPEN_KINDS`.
pub fn normalize_opened_kind(kind: Option<&str>) -> Option<&'static str> {
    let k = kind?;
    OPEN_KINDS.iter().copied().find(|v| *v == k)
}

/// Validate an `observed.opened_app` display name (printable, <= 256 chars).
pub fn normalize_opened_app(app: Option<&str>) -> Option<String> {
    let s = app?;
    if s.chars().count() > 256 || s.chars().any(char::is_control) {
        return None;
    }
    Some(s.to_string())
}

/// True when a command sends keyboard input to the frontmost app in Drive mode.
pub fn is_keys_verb(verb: &str, hold_key: Option<&str>) -> bool {
    matches!(verb, "type" | "press") || (verb == "hold" && hold_key != Some("mouse"))
}

/// True when a Drive `open` after an earlier `open_not_found` attempts to open
/// a link (other than the `https://` site of the same bare domain).
pub fn is_link_after_not_found_blocked(
    not_found_name: Option<&str>,
    mode: DispatchMode,
    verb: &str,
    text: Option<&str>,
    front_app: Option<&str>,
) -> bool {
    let Some(missed_name) = not_found_name else {
        return false;
    };
    if mode != DispatchMode::Drive || verb != "open" {
        return false;
    }
    let raw_text = text.unwrap_or("").trim();
    let link = planner_link(raw_text, front_app).or_else(|| {
        if has_url_scheme(raw_text) {
            Some(raw_text.to_string())
        } else {
            None
        }
    });
    let Some(link) = link else {
        return false;
    };
    if let Some(missed_link) = planner_link(missed_name, None)
        && link.starts_with("https://")
        && extract_host(&missed_link) == extract_host(&link)
    {
        return false;
    }
    true
}

/// Quote a string with Python-like double quotes for synthetic wire lines.
pub fn quote_line_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Post-Dispatch Classification
// ---------------------------------------------------------------------------

/// High-level action the session loop takes after a command finishes dispatch.
#[derive(Debug, Clone, PartialEq)]
pub enum PostDispatchOutcome {
    Succeeded {
        publish_tasks: bool,
        record_mutating: bool,
        clipboard_notice: bool,
        update_last_scroll: bool,
        retargeted_to: Option<String>,
    },
    SoftIgnored,
    HeldBackWaitFrames,
    StaleWaitFreshFrame,
    Recover {
        code: String,
        feedback: String,
        wait_fresh_frame: bool,
        may_have_run: bool,
        not_found_guess: Option<String>,
    },
    AskDrive {
        reason: DriveNeed,
    },
    Stop {
        reason: String,
        drive_end_why: Option<String>,
    },
    RepeatBlockedPass,
    Skipped,
}

/// Reply-level result produced by `SessionDispatcher::process_exec_reply`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedReply {
    pub error: Option<String>,
    pub posted_client_t: Option<f64>,
    pub via: Option<String>,
    pub opened_kind: Option<&'static str>,
    pub opened_app: Option<String>,
    pub retargeted_from_to: Option<(Option<String>, String)>,
    pub events: Vec<DispatchEvent>,
}

/// Configuration snapshot for a `SessionDispatcher`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatcherConfig {
    pub mode: DispatchMode,
    pub platform: Option<String>,
    pub local: bool,
    pub scripted: bool,
    pub provider_spec: Option<String>,
    pub target_app: Option<String>,
    pub private_capture: bool,
    pub activate_open: bool,
    pub consent_drive: bool,
    pub confirmations: bool,
    pub capabilities: BTreeSet<String>,
    pub current_task_id: String,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            mode: DispatchMode::DryRun,
            platform: None,
            local: false,
            scripted: false,
            provider_spec: None,
            target_app: None,
            private_capture: false,
            activate_open: false,
            consent_drive: true,
            confirmations: true,
            capabilities: BTreeSet::new(),
            current_task_id: "0".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Stateful Session Dispatcher (`WireSink` + `SessionBrain`)
// ---------------------------------------------------------------------------

/// Pure-Rust stateful command dispatcher and event router for a single task
/// brain session.
#[derive(Debug, Clone)]
pub struct SessionDispatcher {
    pub cfg: DispatcherConfig,
    pub serial: u64,
    pub cmd_id: Option<String>,
    pub sent_cmd_id: Option<String>,
    pub drive_serial: u64,
    pub drive_open: Option<String>,
    pub drive_asked: bool,
    pub drive_grant: Option<DriveGrant>,
    pub drive_end_why: Option<String>,
    pub clipboard_said: bool,
    pub quiet: bool,
    pub say_open: bool,
    pub held_says: Vec<String>,
    pub gate_held: BTreeSet<String>,
    pub asked_cmd: Option<String>,
    pub recoveries: usize,
    pub refused_line: Option<String>,
    pub refused_turn_no: u32,
    pub ran_turn_no: Option<u32>,
    pub turn_no: u32,
    pub not_found: Option<(u32, String)>,
    pub guess: Option<String>,
    pub no_effect: usize,
    pub opened_kind: Option<&'static str>,
    pub key_app: Option<String>,
    pub key_anchored: bool,
    pub keys_refused: bool,
    pub last_scroll: Option<(f64, i32, i32)>,
    pub focus_planned_t: f64,
    pub acted: Vec<(f64, String, String)>,
    pub action_times: Vec<ActionTimeRecord>,
    reported_clocks: BTreeMap<String, (Option<u64>, Option<u64>)>,
}

impl SessionDispatcher {
    pub fn new(cfg: DispatcherConfig) -> Self {
        Self {
            cfg,
            serial: 0,
            cmd_id: None,
            sent_cmd_id: None,
            drive_serial: 0,
            drive_open: None,
            drive_asked: false,
            drive_grant: None,
            drive_end_why: None,
            clipboard_said: false,
            quiet: false,
            say_open: false,
            held_says: Vec::new(),
            gate_held: BTreeSet::new(),
            asked_cmd: None,
            recoveries: 0,
            refused_line: None,
            refused_turn_no: 0,
            ran_turn_no: None,
            turn_no: 0,
            not_found: None,
            guess: None,
            no_effect: 0,
            opened_kind: None,
            key_app: None,
            key_anchored: false,
            keys_refused: false,
            last_scroll: None,
            focus_planned_t: 0.0,
            acted: Vec::new(),
            action_times: Vec::new(),
            reported_clocks: BTreeMap::new(),
        }
    }

    /// Mode a command goes out in: `Drive` while a Drive grant holds, else the
    /// session mode.
    pub fn item_mode(&self) -> DispatchMode {
        if self.drive_grant.is_some() {
            DispatchMode::Drive
        } else {
            self.cfg.mode
        }
    }

    /// Whether a scripted planner is permitted to execute in `mode`.
    pub fn scripted_ok(&self, mode: DispatchMode) -> bool {
        !self.cfg.scripted || mode == DispatchMode::DryRun
    }

    /// Whether this task may ask the user for Drive escalation right now.
    pub fn can_ask_drive(&self, stopped: bool, is_planning_self: bool) -> bool {
        !self.cfg.scripted
            && !stopped
            && !self.cfg.local
            && self.cfg.mode == DispatchMode::Background
            && self.cfg.capabilities.contains("drive.ask")
            && !self.cfg.private_capture
            && is_planning_self
            && !self.drive_asked
            && self.drive_grant.is_none()
    }

    /// Allocate the next `drive.request` event and mark the ask open.
    pub fn begin_drive_ask(&mut self, reason: DriveNeed) -> DispatchEvent {
        self.drive_asked = true;
        self.drive_serial += 1;
        let rid = format_drive_request_id(self.drive_serial);
        let task_id = self.cfg.current_task_id.clone();
        self.drive_open = Some(rid.clone());
        DispatchEvent::DriveRequest {
            request_id: rid,
            task_id,
            reason: reason.as_str().to_string(),
            summary: reason.prompt().to_string(),
            countdown_s: DRIVE_ASK_TIMEOUT_S,
        }
    }

    /// Complete an open `drive.request`. Returns `Some(drive.task)` when
    /// approved with consent, otherwise `Err(stop_reason)`.
    pub fn finish_drive_ask(
        &mut self,
        request_id: &str,
        approved: bool,
        cmd: &DispatchCommand,
    ) -> Result<DispatchEvent, String> {
        self.drive_open = None;
        if !(approved && self.cfg.consent_drive) {
            return Err(drive_refused(
                &cmd.verb,
                &cmd.keys,
                cmd.key.as_deref(),
                self.cfg.consent_drive,
            ));
        }
        let grant = DriveGrant {
            task_id: self.cfg.current_task_id.clone(),
            request_id: request_id.to_string(),
        };
        self.drive_grant = Some(grant.clone());
        Ok(DispatchEvent::DriveTask {
            task_id: grant.task_id,
            request_id: grant.request_id,
            active: true,
        })
    }

    /// Carry an existing Drive ask/grant from a replayed routine to the planner.
    pub fn carry_drive_from(&mut self, replayed: &mut SessionDispatcher) {
        self.drive_asked = replayed.drive_asked;
        if let Some(grant) = replayed.drive_grant.take() {
            self.drive_grant = Some(grant);
        }
    }

    /// Carry an `open_not_found` state from a replayed routine to the planner.
    pub fn carry_not_found_from(&mut self, replayed: &SessionDispatcher) {
        self.not_found = replayed.not_found.clone();
        self.guess = replayed.guess.clone();
    }

    /// Record a Background `pid-events` action with no visible change. Returns
    /// `true` when the threshold is met and a Drive ask should be issued.
    pub fn record_no_effect(
        &mut self,
        via: Option<&str>,
        turn_no: u32,
        max_turns: u32,
        stopped: bool,
        is_planning_self: bool,
    ) -> bool {
        if via != Some("pid-events") || self.item_mode() != DispatchMode::Background {
            return false;
        }
        self.no_effect += 1;
        self.no_effect >= NO_EFFECT_ASKS
            && turn_no < max_turns
            && !stopped
            && self.can_ask_drive(stopped, is_planning_self)
    }

    /// Streaming `say.partial` event, suppressed while quiet mode is active.
    pub fn say_partial(&mut self, text: &str) -> Option<DispatchEvent> {
        if self.quiet {
            return None;
        }
        self.say_open = true;
        Some(DispatchEvent::SayPartial {
            text: text.to_string(),
            withdrawn: false,
        })
    }

    /// Withdraw previously streamed `say.partial` words when a line is dropped.
    pub fn withdraw_partial(&mut self) -> Option<DispatchEvent> {
        if !self.say_open {
            return None;
        }
        self.say_open = false;
        Some(DispatchEvent::SayPartial {
            text: String::new(),
            withdrawn: true,
        })
    }

    /// Handle a `say` verb: emits immediately if not quiet or if it asks a
    /// question, otherwise buffers into `held_says`.
    pub fn handle_say(&mut self, text: &str) -> Option<DispatchEvent> {
        self.say_open = false;
        if self.quiet && !must_say(text) {
            self.held_says.push(text.to_string());
            None
        } else {
            Some(DispatchEvent::Say {
                text: text.to_string(),
            })
        }
    }

    /// Discard narration buffered from the previous turn when a new turn starts.
    pub fn clear_held_says_for_new_turn(&mut self) -> usize {
        if !self.quiet {
            return 0;
        }
        let n = self.held_says.len();
        self.held_says.clear();
        n
    }

    /// Emit the held `say` lines required when a quiet run ends.
    pub fn finish_quiet_run(
        &mut self,
        status: &str,
        ran_action: bool,
        answered: bool,
    ) -> Vec<DispatchEvent> {
        self.quiet = false;
        let held = std::mem::take(&mut self.held_says);
        quiet_shown_says(status, &held, ran_action, answered)
            .iter()
            .map(|text| DispatchEvent::Say { text: text.clone() })
            .collect()
    }

    /// Number a command and produce its `computer.safety.started` event.
    pub fn start_command(
        &mut self,
        cmd: &DispatchCommand,
        frame: &DispatchFrame,
    ) -> (String, Option<TargetPoint>, DispatchEvent) {
        self.serial += 1;
        let id = format_cmd_id(self.serial);
        self.cmd_id = Some(id.clone());
        let preview = if is_mutating_verb(&cmd.verb)
            && cmd.verb != "copy"
            && self.cfg.mode != DispatchMode::Guide
        {
            command_target(cmd, frame.meta.display)
        } else {
            None
        };
        let frame_seq = preview.map(|_| frame.seq);
        let event = DispatchEvent::SafetyStarted {
            cmd_id: id.clone(),
            target: preview,
            frame_seq,
        };
        (id, preview, event)
    }

    /// Withdraw a preview overlay if the command was numbered but never sent.
    pub fn finish_if_unsent(&self, preview: Option<TargetPoint>) -> Option<DispatchEvent> {
        if preview.is_none() || self.sent_cmd_id == self.cmd_id {
            return None;
        }
        let cmd_id = self.cmd_id.clone()?;
        Some(DispatchEvent::SafetyFinished {
            cmd_id,
            outcome: None,
            risk: None,
            reason: None,
            withdrawn: true,
        })
    }

    /// Pre-flight checks executed before assigning a command id (matches
    /// `WireSink.execute` + `SessionBrain._dispatch`).
    pub fn preflight_wire(
        &self,
        cmd: &DispatchCommand,
        mode: DispatchMode,
    ) -> Result<(), DispatchError> {
        if !self.scripted_ok(mode) {
            return Err(DispatchError::dry_run_only());
        }
        if self.cfg.mode == DispatchMode::Guide && !is_guide_verb(&cmd.verb) {
            return Err(DispatchError::GuideMode);
        }
        if mode == DispatchMode::Drive && self.drive_grant.is_some() && !self.cfg.consent_drive {
            return Err(DispatchError::ModeUnavailable);
        }
        Ok(())
    }

    /// Build the `WireCommandItem` payload for `computer.commands`.
    pub fn build_wire_item(
        &self,
        cmd: &DispatchCommand,
        frame: &DispatchFrame,
        has_image: bool,
    ) -> Result<WireCommandItem, DispatchError> {
        let mode = self.item_mode();
        self.preflight_wire(cmd, mode)?;
        let cmd_id = self
            .cmd_id
            .clone()
            .unwrap_or_else(|| format_cmd_id(self.serial));
        let mut element = None;
        let mut ax_only = false;
        if is_element_ref_verb(&cmd.verb) {
            let el = cmd.element.as_ref().ok_or(DispatchError::NoElementTable)?;
            let table = el.table.clone().ok_or(DispatchError::NoElementTable)?;
            element = Some(WireElementRef { table, n: el.el });
            ax_only = el.ax_only;
        }
        let activate = cmd.verb == "open"
            && self.cfg.mode == DispatchMode::Background
            && self.cfg.activate_open;
        Ok(WireCommandItem {
            cmd_id,
            line: cmd.raw.clone(),
            seq: frame.seq,
            frame_seq: frame.seq,
            mode: mode.as_str().to_string(),
            task_id: self.drive_grant.as_ref().map(|g| g.task_id.clone()),
            target: command_target(cmd, frame.meta.display),
            activate,
            element,
            ax_only,
            confirmed: cmd.confirmed,
            has_image,
        })
    }

    /// Build the `ink.draw` highlight emitted before sending an `inspect` line.
    pub fn inspect_ink_event(&self, cmd: &DispatchCommand) -> Option<DispatchEvent> {
        if cmd.verb != "inspect" {
            return None;
        }
        Some(DispatchEvent::InkDraw {
            shape: "rect".to_string(),
            color: "#4285ff".to_string(),
            ttl_ms: 1200,
            x: cmd.x.unwrap_or(0),
            y: cmd.y.unwrap_or(0),
            w: cmd.w.unwrap_or(0),
            h: cmd.h.unwrap_or(0),
        })
    }

    /// Process a client reply to a sent `computer.commands` item.
    pub fn process_exec_reply(
        &mut self,
        cmd: &DispatchCommand,
        frame: &DispatchFrame,
        newest_frame: Option<&DispatchFrame>,
        decided_t: f64,
        acked_t: f64,
        reply: Option<&ExecReply>,
    ) -> ProcessedReply {
        let mut events = Vec::new();
        let Some(reply) = reply else {
            return ProcessedReply {
                error: Some(NO_ACKNOWLEDGEMENT.to_string()),
                posted_client_t: None,
                via: None,
                opened_kind: None,
                opened_app: None,
                retargeted_from_to: None,
                events,
            };
        };
        if !reply.ok {
            return ProcessedReply {
                error: Some(
                    reply
                        .error
                        .clone()
                        .unwrap_or_else(|| "refused by the app".to_string()),
                ),
                posted_client_t: None,
                via: None,
                opened_kind: None,
                opened_app: None,
                retargeted_from_to: None,
                events,
            };
        }
        let posted_client_t = reply.at.filter(|v| v.is_finite());
        if is_mutating_verb(&cmd.verb) {
            self.acted
                .push((acked_t, cmd.verb.clone(), cmd.raw.clone()));
            let posted_t = client_to_session(
                posted_client_t,
                newest_frame.map(|f| f.t).unwrap_or(frame.t),
                newest_frame.and_then(|f| f.meta.client_ts),
            );
            self.action_times.push(ActionTimeRecord {
                line: cmd.raw.clone(),
                frame_t: frame.t,
                decided_t,
                posted_t,
                acked_t,
            });
        }
        if cmd.verb == "copy" && self.cfg.mode != DispatchMode::DryRun && !self.clipboard_said {
            self.clipboard_said = true;
            events.push(DispatchEvent::Say {
                text: CLIPBOARD_NOTICE.to_string(),
            });
        }
        if cmd.verb == "scroll" {
            self.last_scroll = Some((acked_t, cmd.dx, cmd.dy));
        }
        let via = normalize_observed_via(reply.via.as_deref());
        let opened_kind = if cmd.verb == "open" {
            let k = normalize_opened_kind(reply.opened_kind.as_deref());
            self.opened_kind = k;
            k
        } else {
            None
        };
        let mode = self.item_mode();
        let switches = cmd.verb == "open"
            && self.cfg.mode == DispatchMode::Background
            && self.cfg.capabilities.contains("target.switch")
            && !self.cfg.private_capture;
        let brought = self.cfg.mode == DispatchMode::Background && self.cfg.activate_open;
        let opened_app =
            if cmd.verb == "open" && (mode == DispatchMode::Drive || switches || brought) {
                normalize_opened_app(reply.opened_app.as_deref())
            } else {
                None
            };
        let mut retargeted_from_to = None;
        if switches
            && reply.retargeted
            && let Some(ref next_app) = opened_app
        {
            let before = self.cfg.target_app.replace(next_app.clone());
            retargeted_from_to = Some((before, next_app.clone()));
        }
        if cmd.verb == "open" {
            self.on_key_app_opened(opened_app.as_deref(), opened_kind, cmd.text.as_deref());
        }
        ProcessedReply {
            error: None,
            posted_client_t,
            via,
            opened_kind,
            opened_app,
            retargeted_from_to,
            events,
        }
    }

    /// Update `key_app` after a Drive `open` completes.
    pub fn on_key_app_opened(
        &mut self,
        opened_app: Option<&str>,
        opened_kind: Option<&str>,
        arg_text: Option<&str>,
    ) {
        if self.item_mode() != DispatchMode::Drive {
            return;
        }
        if let Some(app) = opened_app {
            self.key_app = Some(app.to_string());
        } else if opened_kind == Some("app") {
            self.key_app = arg_text.and_then(clean_report_text).map(|mut s| {
                if let Some((idx, _)) = s.char_indices().nth(80) {
                    s.truncate(idx);
                }
                s
            });
        } else {
            self.key_app = None;
        }
    }

    /// Anchor `key_app` once at the start of the first planner turn.
    pub fn anchor_key_app(&mut self, state: &ClientState) {
        if self.key_anchored {
            return;
        }
        self.key_anchored = true;
        self.key_app = self
            .fresh_front(state)
            .map(str::to_string)
            .or_else(|| state.frontmost_app.clone());
    }

    /// Return the client's focus report only when fresh after the last focus
    /// move and read from the same app that receives keys now.
    pub fn client_focus(&self, state: &ClientState) -> Option<GateElement> {
        if state.state_t < state.focus_moved_t + FOCUS_REPORT_LAG_S {
            return None;
        }
        if self.read_in_another_app(state) {
            return None;
        }
        let f = state.ax_focus.as_ref()?;
        let after = cmd_serial(f.after_cmd.as_deref());
        if after < state.focus_moved_serial || after > state.serial {
            return None;
        }
        report_element(f)
    }

    /// True when the last focus report may have been read in a different app
    /// than the one receiving keys now.
    pub fn read_in_another_app(&self, state: &ClientState) -> bool {
        if self.cfg.capabilities.contains("focus.bundle") {
            if let Some(ref f) = state.ax_focus {
                return !same_app_bundle(f.bundle.as_deref(), state.keys_bundle.as_deref());
            }
            return false;
        }
        state.state_t < state.front_changed_t + FRONT_STALE_S
    }

    /// True when the focus report passed every check except `read_in_another_app`.
    pub fn report_held_back(&self, state: &ClientState) -> bool {
        if state.state_t < state.focus_moved_t + FOCUS_REPORT_LAG_S {
            return false;
        }
        let Some(ref f) = state.ax_focus else {
            return false;
        };
        if report_element(f).is_none() {
            return false;
        }
        let after = cmd_serial(f.after_cmd.as_deref());
        if after < state.focus_moved_serial || after > state.serial {
            return false;
        }
        self.read_in_another_app(state)
    }

    /// True when focus is unknown after an app switch and focus-needing lines
    /// should ask for confirmation.
    pub fn focus_unknown_after_switch(&self, state: &ClientState) -> bool {
        if self.report_held_back(state) {
            return true;
        }
        if state.front_changed_t <= self.focus_planned_t {
            return false;
        }
        if (state.front_changed_t - state.focus_moved_t).abs() < FOCUS_REPORT_LAG_S {
            return false;
        }
        self.client_focus(state).is_none()
    }

    /// True when a settled focus report is expected soon after the last sent line.
    pub fn focus_due(&self, state: &ClientState, now: f64) -> bool {
        if state.focus_moved_serial == 0
            || state.focus_moved_serial != cmd_serial(state.sent_cmd_id.as_deref())
            || state.ax_focus.is_none()
        {
            return false;
        }
        if now >= state.focus_moved_t + FOCUS_SETTLED_S {
            return false;
        }
        self.client_focus(state).is_none()
    }

    /// Fresh frontmost app report relative to `focus_moved_serial` / `focus_moved_t`.
    pub fn fresh_front<'a>(&self, state: &'a ClientState) -> Option<&'a str> {
        let name = state.frontmost_app.as_deref()?;
        if let Some(after) = state.ax_focus.as_ref().and_then(|f| f.after_cmd.as_deref()) {
            let s = cmd_serial(Some(after));
            if s < state.focus_moved_serial || s > state.serial {
                return None;
            }
        } else if state.state_t <= state.focus_moved_t {
            return None;
        }
        Some(name)
    }

    /// App used when disambiguating one-dot bare domains in `planner_link`.
    pub fn link_front<'a>(&'a self, state: &'a ClientState) -> Option<&'a str> {
        if self.item_mode() == DispatchMode::Background {
            return self.cfg.target_app.as_deref();
        }
        if state.state_t < state.focus_moved_t + FOCUS_REPORT_LAG_S {
            return None;
        }
        let after = state
            .ax_focus
            .as_ref()
            .map(|f| cmd_serial(f.after_cmd.as_deref()))
            .unwrap_or(0);
        if after < state.focus_moved_serial || after > state.serial {
            return None;
        }
        state.frontmost_app.as_deref()
    }

    /// Bundle identifier trusted only when read after `serial` completed.
    pub fn reported_app<'a>(&self, state: &'a ClientState, serial: u64) -> Option<&'a str> {
        let bundle = state.frontmost_bundle.as_deref()?;
        if bundle.len() > 255 || self.client_focus(state).is_none() {
            return None;
        }
        let f = state.ax_focus.as_ref()?;
        if cmd_serial(f.after_cmd.as_deref()) != serial {
            return None;
        }
        Some(bundle)
    }

    /// Check whether a Drive key line would land in an unexpected frontmost app.
    /// Returns `Some(feedback)` when the line must be refused as `stale_target`.
    pub fn check_keys_elsewhere(
        &mut self,
        cmd: &DispatchCommand,
        state: &ClientState,
    ) -> Option<String> {
        self.keys_refused = false;
        if !is_keys_verb(&cmd.verb, cmd.key.as_deref())
            || self.item_mode() != DispatchMode::Drive
            || matches!(self.cfg.platform.as_deref(), Some("windows" | "linux"))
            || state.frontmost_app.is_none()
        {
            return None;
        }
        let expected = self.cfg.target_app.as_deref().or(self.key_app.as_deref());
        if let Some(front) = self.fresh_front(state)
            && (expected.is_none() || expected.is_some_and(|e| front.eq_ignore_ascii_case(e)))
        {
            if self.cfg.target_app.is_none() {
                self.key_app = Some(front.to_string());
            }
            return None;
        }
        self.keys_refused = true;
        let shown: String = state
            .frontmost_app
            .as_deref()
            .and_then(clean_report_text)
            .map(|mut s| {
                if let Some((idx, _)) = s.char_indices().nth(80) {
                    s.truncate(idx);
                }
                s
            })
            .unwrap_or_default();
        let exp_clean: String = expected
            .and_then(clean_report_text)
            .map(|mut s| {
                if let Some((idx, _)) = s.char_indices().nth(80) {
                    s.truncate(idx);
                }
                s
            })
            .unwrap_or_default();
        if !exp_clean.is_empty() && !shown.is_empty() && !shown.eq_ignore_ascii_case(&exp_clean) {
            Some(format!(
                "{} did not run: {shown} is in front, not {exp_clean}, so its keys would have gone \
to {shown}. Write open \"{exp_clean}\" to go back first, or open \"{shown}\" if that is the app \
you need.",
                cmd.raw
            ))
        } else {
            Some(format!(
                "{} did not run: the app in front is not known yet. Look at the screen, and open \
the app you mean before typing.",
                cmd.raw
            ))
        }
    }

    /// Reset `recoveries` once a prior turn executed a mutating line and ended
    /// without refusal after the last refused turn.
    pub fn ended_unrefused(&mut self) {
        if let Some(ran) = self.ran_turn_no
            && self.refused_turn_no < ran
            && ran < self.turn_no
        {
            self.recoveries = 0;
        }
    }

    /// Record a refusal and return the consecutive refusal count before it.
    pub fn count_refusal(&mut self) -> usize {
        if self.turn_no >= 1 {
            self.ended_unrefused();
            self.refused_turn_no = self.turn_no;
        }
        self.recoveries
    }

    /// Classify a completed command dispatch into the next loop action.
    #[allow(clippy::too_many_arguments)]
    pub fn classify_post_dispatch(
        &mut self,
        cmd: &DispatchCommand,
        error: Option<&str>,
        verdict: Option<SafetyAction>,
        stop_reason: Option<&str>,
        repeat_skipped: bool,
        skipped: bool,
        repeat_blocked: bool,
        frame_held: bool,
        stopped: bool,
        is_planning_self: bool,
        retargeted_to: Option<String>,
        clipboard_notice: bool,
    ) -> PostDispatchOutcome {
        let written = cmd.canonical_written();
        if repeat_skipped && self.refused_line.as_deref() == Some(written) {
            return PostDispatchOutcome::Stop {
                reason: "command failed or denied".to_string(),
                drive_end_why: None,
            };
        }
        if repeat_skipped || skipped {
            return PostDispatchOutcome::Skipped;
        }
        if error.is_some() && (is_draw_verb(&cmd.verb) || is_reads_its_frame_verb(&cmd.verb)) {
            return PostDispatchOutcome::SoftIgnored;
        }
        if error.is_some() || verdict == Some(SafetyAction::Deny) {
            let err_str = error.unwrap_or("");
            self.refused_line = Some(written.to_string());
            if held_back(err_str, frame_held) {
                return PostDispatchOutcome::HeldBackWaitFrames;
            }
            if err_str == "stale_target" {
                return PostDispatchOutcome::StaleWaitFreshFrame;
            }
            let mode = self.item_mode();
            let covered = covered_feedback(err_str, cmd, mode, self.cfg.platform.as_deref());
            if let Some(why) = covered.as_deref()
                && self.count_refusal() < MAX_RECOVERIES
            {
                self.recoveries += 1;
                let parts = in_parts(cmd);
                return PostDispatchOutcome::Recover {
                    code: error_code(err_str).to_string(),
                    feedback: why.to_string(),
                    wait_fresh_frame: parts,
                    may_have_run: parts,
                    not_found_guess: None,
                };
            }
            let code = error_code(err_str);
            if mode == DispatchMode::Drive && DRIVE_RECOVERABLE.contains(&code) {
                if self.not_found.is_none() && self.count_refusal() < MAX_RECOVERIES {
                    let arg_name = cmd.text.clone().unwrap_or_default();
                    let guess = did_you_mean(err_str);
                    self.not_found = Some((self.turn_no, arg_name));
                    self.guess = guess.clone();
                    self.recoveries += 1;
                    let hint = recoverable_hint(err_str, mode).unwrap_or("");
                    let feedback = format!(
                        "{} did not run (open_not_found): {hint}{}",
                        cmd.raw,
                        guess_hint(guess.as_deref())
                    );
                    return PostDispatchOutcome::Recover {
                        code: code.to_string(),
                        feedback,
                        wait_fresh_frame: false,
                        may_have_run: false,
                        not_found_guess: guess,
                    };
                }
                let name = self
                    .not_found
                    .as_ref()
                    .map(|(_, n)| n.as_str())
                    .or(cmd.text.as_deref())
                    .unwrap_or("");
                let guess = did_you_mean(err_str).or_else(|| self.guess.clone());
                return PostDispatchOutcome::Stop {
                    reason: not_installed_message(name, guess.as_deref()),
                    drive_end_why: None,
                };
            }
            if self.can_ask_drive(stopped, is_planning_self)
                && let Some(reason) = DriveNeed::from_error_code(code)
            {
                return PostDispatchOutcome::AskDrive { reason };
            }
            if self.drive_grant.is_some() && code == "mode_unavailable" {
                self.drive_end_why = Some("mode_unavailable".to_string());
                let step = drive_step(&cmd.verb, &cmd.keys, cmd.key.as_deref());
                return PostDispatchOutcome::Stop {
                    reason: format!(
                        "Drive for this task ended before it was done. Left undone: {step} and \
the rest of the task."
                    ),
                    drive_end_why: Some("mode_unavailable".to_string()),
                };
            }
            let hint = recoverable_hint(err_str, mode);
            if let Some(h) = hint
                && self.count_refusal() < MAX_RECOVERIES
            {
                self.recoveries += 1;
                let short = err_str.split(':').next().unwrap_or("");
                return PostDispatchOutcome::Recover {
                    code: code.to_string(),
                    feedback: format!("{} did not run ({short}): {h}", cmd.raw),
                    wait_fresh_frame: false,
                    may_have_run: false,
                    not_found_guess: None,
                };
            }
            if repeat_blocked && (covered.is_some() || hint.is_some()) {
                return PostDispatchOutcome::RepeatBlockedPass;
            }
            return PostDispatchOutcome::Stop {
                reason: stop_reason
                    .unwrap_or("command failed or denied")
                    .to_string(),
                drive_end_why: None,
            };
        }
        if cmd.verb == "note" {
            return PostDispatchOutcome::Succeeded {
                publish_tasks: true,
                record_mutating: false,
                clipboard_notice: false,
                update_last_scroll: false,
                retargeted_to: None,
            };
        }
        if is_mutating_verb(&cmd.verb) {
            if self.turn_no >= 1 {
                self.ended_unrefused();
                self.ran_turn_no = Some(self.turn_no);
            } else {
                self.recoveries = 0;
            }
            self.refused_line = None;
            self.not_found = None;
            return PostDispatchOutcome::Succeeded {
                publish_tasks: false,
                record_mutating: true,
                clipboard_notice,
                update_last_scroll: cmd.verb == "scroll",
                retargeted_to,
            };
        }
        PostDispatchOutcome::Succeeded {
            publish_tasks: false,
            record_mutating: false,
            clipboard_notice: false,
            update_last_scroll: false,
            retargeted_to: None,
        }
    }

    /// Emit `release mouse` without waiting for ack after a stalled move back.
    pub fn release_after_stalled_move(&mut self, frame: &DispatchFrame) -> Option<DispatchEvent> {
        if self.cfg.local {
            return None;
        }
        self.serial += 1;
        let id = format_cmd_id(self.serial);
        self.cmd_id = Some(id.clone());
        self.sent_cmd_id = Some(id.clone());
        let item = WireCommandItem {
            cmd_id: id,
            line: "release mouse".to_string(),
            seq: frame.seq,
            frame_seq: frame.seq,
            mode: self.item_mode().as_str().to_string(),
            task_id: self.drive_grant.as_ref().map(|g| g.task_id.clone()),
            target: None,
            activate: false,
            element: None,
            ax_only: false,
            confirmed: false,
            has_image: false,
        };
        Some(DispatchEvent::ComputerCommands {
            cmds: vec![item],
            await_reply: false,
        })
    }

    /// Build a `clock.report` event only if `(app_response_t, feedback_t)`
    /// changed since the previous report for `cmd_id`.
    pub fn maybe_report_clock(
        &mut self,
        cmd_id: &str,
        app_response_t: Option<f64>,
        feedback_t: Option<f64>,
        clocks: CommandClocks,
    ) -> Option<DispatchEvent> {
        let key = (
            app_response_t.map(f64::to_bits),
            feedback_t.map(f64::to_bits),
        );
        if self.reported_clocks.get(cmd_id) == Some(&key) {
            return None;
        }
        self.reported_clocks.insert(cmd_id.to_string(), key);
        Some(DispatchEvent::ClockReport {
            cmd_id: cmd_id.to_string(),
            clocks,
        })
    }

    /// True when clicks keep sending keys to `target_app` regardless of hit window.
    pub fn clicks_keep_app(&self) -> bool {
        self.cfg.target_app.is_some()
            && (self.item_mode() == DispatchMode::Background || self.cfg.private_capture)
    }

    /// Check whether a Windows Drive `type` line should be refused before
    /// assigning a command id.
    pub fn check_refuse_long_type(&mut self, cmd: &DispatchCommand) -> Option<(String, bool)> {
        let text = cmd.text.as_deref().unwrap_or("");
        let why = type_too_long(
            &cmd.verb,
            text,
            self.item_mode(),
            self.cfg.platform.as_deref(),
        )?;
        self.refused_line = Some(cmd.canonical_written().to_string());
        if self.recoveries < MAX_RECOVERIES {
            self.recoveries += 1;
            Some((why, true))
        } else {
            Some(("command failed or denied".to_string(), false))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frame(seq: u64, t: f64, hash: u64) -> DispatchFrame {
        DispatchFrame {
            seq,
            width: 1280,
            height: 720,
            t,
            jpeg_hash: hash,
            meta: FrameMeta {
                display: 0,
                scale: Some(2.0),
                region: None,
                meta_received: true,
                client_ts: Some(100.0 + t),
            },
        }
    }

    fn click_cmd(x: i32, y: i32) -> DispatchCommand {
        DispatchCommand {
            verb: "click".to_string(),
            raw: format!("click {x} {y}"),
            as_written: format!("click {x} {y}"),
            x: Some(x),
            y: Some(y),
            ..Default::default()
        }
    }

    fn open_cmd(target: &str) -> DispatchCommand {
        let raw = format!("open {}", quote_line_text(target));
        DispatchCommand {
            verb: "open".to_string(),
            raw: raw.clone(),
            as_written: raw,
            text: Some(target.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn command_target_coords_and_elements() {
        assert_eq!(
            command_target(&click_cmd(100, 200), 1),
            Some(TargetPoint {
                x: 100,
                y: 200,
                display: 1
            })
        );
        let el_cmd = DispatchCommand {
            verb: "el_press".to_string(),
            element: Some(ElementRef {
                x: 10,
                y: 20,
                w: 40,
                h: 30,
                table: Some("t1".to_string()),
                el: 2,
                ax_only: false,
            }),
            ..Default::default()
        };
        assert_eq!(
            command_target(&el_cmd, 0),
            Some(TargetPoint {
                x: 30,
                y: 35,
                display: 0
            })
        );
        let say_cmd = DispatchCommand {
            verb: "say".to_string(),
            text: Some("hi".to_string()),
            ..Default::default()
        };
        assert_eq!(command_target(&say_cmd, 0), None);
    }

    #[test]
    fn windows_drive_type_too_long() {
        let ok = "a".repeat(WINDOWS_DRIVE_TYPE_CHARS);
        let bad = "a".repeat(WINDOWS_DRIVE_TYPE_CHARS + 1);
        assert_eq!(
            type_too_long("type", &ok, DispatchMode::Drive, Some("windows")),
            None
        );
        assert!(type_too_long("type", &bad, DispatchMode::Drive, Some("windows")).is_some());
        assert_eq!(
            type_too_long("type", &bad, DispatchMode::Background, Some("windows")),
            None
        );
        assert_eq!(
            type_too_long("type", &bad, DispatchMode::Drive, Some("macos")),
            None
        );
    }

    #[test]
    fn crop_clipping_and_rgb_extract() {
        assert_eq!(clip_crop_box(10, 10, -2, -2, 3, 3), None); // 1x1 after clip
        assert_eq!(
            clip_crop_box(10, 10, -1, 1, 4, 5),
            Some(CropBox {
                x: 0,
                y: 1,
                w: 3,
                h: 5
            })
        );
        let rgb: Vec<u8> = (0..(4 * 4 * 3)).map(|i| i as u8).collect();
        let (cropped, w, h) = crop_rgb_bytes(&rgb, 4, 4, 1, 1, 2, 2).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(cropped.len(), 12);
        // First pixel at (1, 1) -> byte offset (1*4 + 1)*3 = 15
        assert_eq!(&cropped[0..3], &[15, 16, 17]);
    }

    #[test]
    fn stale_frame_checks() {
        let f1 = sample_frame(1, 1.0, 111);
        let f2 = sample_frame(2, 3.0, 222);
        let click = click_cmd(50, 50);

        // Same frame
        assert!(!is_stale_frame(&click, &f1, &f1, 5.0, |_| false));
        // Within grace window
        assert!(!is_stale_frame(&click, &f1, &f2, 2.0, |_| false));
        // Past grace window, pixels changed
        assert!(is_stale_frame(&click, &f1, &f2, 3.0, |box_| {
            assert_eq!(box_, (42, 42, 59, 59));
            false
        }));
        // Past grace window, pixels identical
        assert!(!is_stale_frame(&click, &f1, &f2, 3.0, |_| true));
        // inspect never goes stale
        let inspect = DispatchCommand {
            verb: "inspect".to_string(),
            x: Some(10),
            y: Some(10),
            ..Default::default()
        };
        assert!(!is_stale_frame(&inspect, &f1, &f2, 10.0, |_| false));
        // Changed dimensions always stale
        let mut f3 = f2.clone();
        f3.width = 1920;
        assert!(is_stale_frame(&click, &f1, &f3, 1.1, |_| true));
    }

    #[test]
    fn held_key_normalization_and_fail_closed() {
        assert_eq!(reported_key_name("mouse_left"), "mouse");
        assert_eq!(reported_key_name("ctrl"), "control");
        assert_eq!(reported_key_name("rightctrl"), "control");
        assert_eq!(reported_key_name("ALT"), "option");
        assert_eq!(reported_key_name("win"), "cmd");
        assert_eq!(reported_key_name("lshift"), "shift");

        let invalid = reported_held_keys(None, false);
        assert_eq!(invalid.len(), 4);
        assert!(invalid.contains("control") && invalid.contains("cmd"));

        let parsed =
            reported_held_keys(Some(&["ctrl".to_string(), "mouse_left".to_string()]), true);
        assert!(parsed.contains("control"));
        assert!(parsed.contains("mouse"));
    }

    #[test]
    fn confirm_summary_and_missing_key_messages() {
        let held = BTreeSet::from(["shift".to_string()]);
        let verdict = SafetyVerdict {
            action: SafetyAction::Confirm,
            risk: 0.9,
            reason: "target is button \"Send\"".to_string(),
            force: true,
            soft: false,
        };
        let s = format_confirm_summary("press space", "Press Space", &verdict, &held);
        assert!(s.contains("press space (button \"Send\")"));
        assert!(s.contains("(held: shift)"));
        assert_eq!(SafetyAction::Deny.wire_outcome(), "block");

        assert!(
            missing_key_message("openai", "OPENAI_API_KEY", Some("windows"), true)
                .contains("Settings > Models")
        );
        assert!(
            missing_key_message("anthropic", "ANTHROPIC_API_KEY", Some("windows"), false)
                .contains("setx ANTHROPIC_API_KEY")
        );
        assert!(
            missing_key_message("gemini", "GEMINI_API_KEY", Some("linux"), false)
                .contains("export GEMINI_API_KEY=")
        );
    }

    #[test]
    fn scripted_questions_and_drive_answers() {
        assert!(is_scripted_spec(Some("fake:demo")));
        assert!(is_demo_planner(Some("fake:demo")));
        assert!(!is_demo_planner(Some("fake:other")));
        assert!(!is_scripted_spec(Some("openai:gpt-5")));

        assert!(must_say("Continue?"));
        assert!(must_say("¿Seguir?"));
        assert!(must_say("続ける？"));
        assert!(!must_say("Done."));

        assert!(is_question_task("What is on the screen?"));
        assert!(is_question_task("これは何ですか？"));
        assert!(!is_question_task("Open Safari and search Rust"));

        assert_eq!(drive_answer("Yes, please!"), None); // comma inside words
        assert_eq!(drive_answer("yes please!"), Some(true));
        assert_eq!(drive_answer("d’accord."), Some(true));
        assert_eq!(drive_answer("Not now"), Some(false));
        assert_eq!(drive_answer("open settings instead"), None);
    }

    #[test]
    fn refusal_codes_hints_and_did_you_mean() {
        assert_eq!(
            error_code("bad_command: element has no press action"),
            "element_no_press"
        );
        assert_eq!(
            error_code("open_not_found: did_you_mean=\"Visual Studio Code\""),
            "open_not_found"
        );
        assert_eq!(
            did_you_mean("open_not_found: did_you_mean=“Visual Studio Code”"),
            Some("Visual Studio Code".to_string())
        );
        assert!(
            recoverable_hint("open_not_found: missing", DispatchMode::Drive)
                .unwrap()
                .contains("one more try")
        );
        assert_eq!(
            recoverable_hint("element_disabled: grayed", DispatchMode::Drive),
            None
        );
        assert!(recoverable_hint("element_disabled: grayed", DispatchMode::Background).is_some());
        assert!(
            covered_feedback(
                "off_target_window",
                &click_cmd(10, 10),
                DispatchMode::Background,
                Some("windows"),
            )
            .unwrap()
            .contains("partly done")
        );
        assert!(!posted_nothing(
            "off_target_window",
            &click_cmd(10, 10),
            DispatchMode::Background,
            Some("windows"),
            false,
        ));
        assert!(held_back("held: minimized", false));
    }

    #[test]
    fn planner_link_and_link_after_not_found() {
        assert_eq!(
            planner_link("youtube.com", None),
            Some("https://youtube.com".to_string())
        );
        assert_eq!(planner_link("invoice.zip", None), None);
        assert_eq!(planner_link("logo.ai", Some("Finder")), None);
        assert_eq!(
            planner_link("claude.ai", Some("Safari")),
            Some("https://claude.ai".to_string())
        );
        let rewritten = as_sent(&open_cmd("youtube.com"), None);
        assert_eq!(rewritten.text.as_deref(), Some("https://youtube.com"));
        assert_eq!(rewritten.source.as_deref(), Some("open \"youtube.com\""));

        // Different link after open_not_found is blocked
        assert!(is_link_after_not_found_blocked(
            Some("Sketch"),
            DispatchMode::Drive,
            "open",
            Some("https://example.com"),
            None,
        ));
        // Same bare domain stays allowed over https
        assert!(!is_link_after_not_found_blocked(
            Some("claude.ai"),
            DispatchMode::Drive,
            "open",
            Some("https://claude.ai"),
            None,
        ));
    }

    #[test]
    fn event_routing_table_and_capabilities() {
        let route = lookup_event_route("drive.request").unwrap();
        assert_eq!(route.channel, EventChannel::Request);
        assert_eq!(route.required_capability, Some("drive.ask"));
        assert_eq!(route.timeout_s, Some(DRIVE_ASK_TIMEOUT_S));

        let ev = DispatchEvent::ModelCall {
            source: "planner".to_string(),
            provider_name: "openai".to_string(),
            task_id: Some("1".to_string()),
            turn: 1,
            cmd_ids: vec!["c_000000000001".to_string()],
            images: 1,
        };
        let mut caps = BTreeSet::new();
        assert!(!event_allowed_for_client(&ev, &caps, false));
        caps.insert("activity.log".to_string());
        assert!(event_allowed_for_client(&ev, &caps, false));
        assert!(!event_allowed_for_client(&ev, &caps, true));
    }

    #[test]
    fn quiet_say_buffering_and_completion() {
        let mut d = SessionDispatcher::new(DispatcherConfig::default());
        d.quiet = true;
        assert!(d.say_partial("Working").is_none());
        assert!(d.handle_say("Clicking button").is_none());
        assert!(d.handle_say("Which account?").is_some());
        assert_eq!(d.clear_held_says_for_new_turn(), 1);

        assert!(d.handle_say("First").is_none());
        assert!(d.handle_say("Last blocker").is_none());
        let shown = d.finish_quiet_run("stuck", true, false);
        assert_eq!(shown.len(), 1);
        assert_eq!(
            shown[0],
            DispatchEvent::Say {
                text: "Last blocker".to_string()
            }
        );
    }

    #[test]
    fn drive_escalation_and_post_dispatch_lifecycle() {
        let mut cfg = DispatcherConfig {
            mode: DispatchMode::Background,
            capabilities: BTreeSet::from(["drive.ask".to_string()]),
            current_task_id: "42".to_string(),
            ..Default::default()
        };
        cfg.target_app = Some("Safari".to_string());
        let mut d = SessionDispatcher::new(cfg);
        assert!(d.can_ask_drive(false, true));
        assert!(!d.record_no_effect(Some("pid-events"), 1, 10, false, true));
        assert!(d.record_no_effect(Some("pid-events"), 1, 10, false, true));

        let req = d.begin_drive_ask(DriveNeed::Pointer);
        assert_eq!(req.wire_name(), "drive.request");
        let task_ev = d
            .finish_drive_ask("d_0001", true, &click_cmd(10, 10))
            .unwrap();
        assert_eq!(task_ev.wire_name(), "drive.task");
        assert_eq!(d.item_mode(), DispatchMode::Drive);

        // Drive open_not_found gives one recovery turn, then stops
        d.turn_no = 1;
        let bad_open = open_cmd("NonexistentApp");
        let first = d.classify_post_dispatch(
            &bad_open,
            Some("open_not_found: did_you_mean=Notes"),
            Some(SafetyAction::Allow),
            None,
            false,
            false,
            false,
            false,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(first, PostDispatchOutcome::Recover { .. }));
        let second = d.classify_post_dispatch(
            &bad_open,
            Some("open_not_found"),
            Some(SafetyAction::Allow),
            None,
            false,
            false,
            false,
            false,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(second, PostDispatchOutcome::Stop { .. }));
    }

    #[test]
    fn focus_freshness_and_keys_elsewhere() {
        let mut cfg = DispatcherConfig {
            mode: DispatchMode::Drive,
            platform: Some("macos".to_string()),
            capabilities: BTreeSet::from(["focus.bundle".to_string()]),
            ..Default::default()
        };
        cfg.target_app = None;
        let mut d = SessionDispatcher::new(cfg);

        let mut state = ClientState {
            frontmost_app: Some("Notes".to_string()),
            keys_bundle: Some("com.apple.Notes".to_string()),
            ax_focus: Some(ReportedFocus {
                role: Some("TextArea".to_string()),
                title: Some("Body".to_string()),
                after_cmd: Some("c_000000000002".to_string()),
                bundle: Some("com.apple.notes".to_string()),
                ..Default::default()
            }),
            state_t: 10.0,
            focus_moved_t: 8.0,
            focus_moved_serial: 2,
            serial: 3,
            sent_cmd_id: Some("c_000000000002".to_string()),
            ..Default::default()
        };
        assert!(d.client_focus(&state).is_some());
        d.anchor_key_app(&state);
        assert_eq!(d.key_app.as_deref(), Some("Notes"));

        // Mismatched bundle holds report back
        state.keys_bundle = Some("com.apple.Mail".to_string());
        assert!(d.report_held_back(&state));
        assert!(d.focus_unknown_after_switch(&state));
        assert!(d.client_focus(&state).is_none());

        // Keys elsewhere refuses typing into wrong frontmost app
        state.frontmost_app = Some("Mail".to_string());
        let type_cmd = DispatchCommand {
            verb: "type".to_string(),
            raw: "type \"hi\"".to_string(),
            text: Some("hi".to_string()),
            ..Default::default()
        };
        let refused = d.check_keys_elsewhere(&type_cmd, &state);
        assert!(refused.unwrap().contains("Mail is in front, not Notes"));
        assert!(d.keys_refused);
    }

    #[test]
    fn batch_validation_cmd_serial_and_clock_dedup() {
        assert!(validate_batch(&["click 1 2", "type \"ok\""]).is_ok());
        assert!(matches!(
            validate_batch(&[]),
            Err(DispatchError::EmptyBatchOrNoFrame)
        ));
        let too_many = vec!["wait 10"; MAX_ACT_LINES + 1];
        assert!(matches!(
            validate_batch(&too_many),
            Err(DispatchError::TooManyLines { .. })
        ));
        assert!(matches!(
            validate_batch(&["type \"a\nb\""]),
            Err(DispatchError::InvalidBatch(_))
        ));

        assert_eq!(cmd_serial(Some("c_000000000012")), 12);
        assert_eq!(cmd_serial(Some("bad")), 0);
        assert_eq!(format_cmd_id(12), "c_000000000012");
        assert_eq!(format_drive_request_id(3), "d_0003");
        assert_eq!(
            client_to_session(Some(105.0), 10.0, Some(104.0)),
            Some(11.0)
        );

        let mut d = SessionDispatcher::new(DispatcherConfig::default());
        assert!(
            d.maybe_report_clock(
                "c_000000000001",
                Some(1.0),
                Some(2.0),
                CommandClocks::default()
            )
            .is_some()
        );
        assert!(
            d.maybe_report_clock(
                "c_000000000001",
                Some(1.0),
                Some(2.0),
                CommandClocks::default()
            )
            .is_none()
        );
        assert!(
            d.maybe_report_clock(
                "c_000000000001",
                Some(1.0),
                Some(2.5),
                CommandClocks::default()
            )
            .is_some()
        );
    }
}
