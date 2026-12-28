//! Freefall client OS seams, client-side safety arbitration, and hosted-service
//! data disclosure.
//!
//! Clean-room Rust 2024 port of three `freefall/clients/core/src/` modules:
//! - `backend.rs`: OS-neutral [`Capture`], [`Accessibility`], [`Input`], and
//!   [`ProcessProbe`] traits bundled in [`Backends`].
//! - `safety.rs`: double-`Esc` [`KillSwitch`], user-takeover [`InputArbiter`],
//!   [`ConfirmPolicy`] (defaulting to [`ConfirmPolicy::Deny`]), and session mode
//!   gating via [`check_mode`] / [`check_mode_typed`].
//! - `disclosure.rs`: hosted-service attribution for planner, safety check,
//!   speech-to-text, and remote brain URLs ([`recipient`], [`brain_recipient`],
//!   [`recipients`], [`line`], [`env_base_url`]).
//!
//! This module is intentionally self-contained (mirroring the minimal protocol,
//! privacy, and plan types it references) using only `std`, `serde`,
//! `thiserror`, and [`crate::types::AgentMode`], with zero `unsafe`.

use std::fmt;
use std::net::IpAddr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::AgentMode;

// ===========================================================================
// Seam mirror types (protocol, privacy, lines, plan)
// ===========================================================================

/// Session execution mode matching Freefall's `protocol::Mode` (`kebab-case`
/// on the wire).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Plan every event, post nothing. The default.
    #[default]
    DryRun,
    /// Act on the bound target app only, without the user's pointer.
    Background,
    /// Post real input; needs explicit drive consent.
    Drive,
    /// Explain, point and draw; never act. The client refuses every
    /// input-posting command itself, whatever the brain sends.
    Guide,
}

impl Mode {
    /// Wire representation (`"dry-run"`, `"background"`, `"drive"`, `"guide"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DryRun => "dry-run",
            Self::Background => "background",
            Self::Drive => "drive",
            Self::Guide => "guide",
        }
    }

    /// Parses a wire mode string, returning `None` for unknown values.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "dry-run" => Some(Self::DryRun),
            "background" => Some(Self::Background),
            "drive" => Some(Self::Drive),
            "guide" => Some(Self::Guide),
            _ => None,
        }
    }

    /// Modes where nothing is ever posted to an app.
    pub const fn posts_nothing(self) -> bool {
        matches!(self, Self::DryRun | Self::Guide)
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<AgentMode> for Mode {
    fn from(mode: AgentMode) -> Self {
        match mode {
            AgentMode::DryRun => Self::DryRun,
            AgentMode::Background => Self::Background,
            AgentMode::Drive => Self::Drive,
            AgentMode::Guide => Self::Guide,
        }
    }
}

impl From<Mode> for AgentMode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::DryRun => Self::DryRun,
            Mode::Background => Self::Background,
            Mode::Drive => Self::Drive,
            Mode::Guide => Self::Guide,
        }
    }
}

/// Display geometry in global points as reported by the OS capture backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    pub id: u32,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    pub origin: [f64; 2],
}

/// One app instance. A pid alone can be reused; the start time pins it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetBinding {
    pub pid: u32,
    /// OS process start time (Windows: creation FILETIME, Linux: `/proc` start ticks).
    pub start_time: u64,
}

/// A top-level window as the OS lists it, rect in global points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub owner: TargetBinding,
    pub rect: [f64; 4],
    pub on_screen: bool,
}

/// What a capture call is permitted to include and what must be blacked out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapturePlan {
    /// Area captured, `[x, y, w, h]` in global points.
    pub region: [f64; 4],
    /// Private mode: everything outside these rects (global points) is blacked out.
    pub keep: Option<Vec<[f64; 4]>>,
    /// Private mode: number of the target's windows in the frame.
    pub windows: Option<u32>,
    /// Visible parts of password manager windows (global points), read before
    /// the grab: blacked out of the frame in both scopes, before encoding.
    /// Empty when the user turned it off.
    pub hide: Vec<[f64; 4]>,
    /// Private mode: the bound target's pid. Its vaults are covered only by
    /// its own windows, since only those are in the frame. `None` in full screen.
    pub target_pid: Option<u32>,
    /// Hiding is on: the backend reads the windows again right after it grabs
    /// the pixels and blacks out both sets (covering vaults opened mid-grab).
    pub hide_password_managers: bool,
}

impl CapturePlan {
    /// `self.hide` plus whatever `now` (the list read after the grab) adds
    /// inside `self.region`.
    pub fn hidden_after_grab(&self, now: impl FnOnce() -> Vec<[f64; 4]>) -> Vec<[f64; 4]> {
        let mut hide = self.hide.clone();
        if self.hide_password_managers {
            hide.extend(
                now()
                    .into_iter()
                    .filter_map(|r| intersect_rect(r, self.region)),
            );
        }
        hide
    }
}

fn intersect_rect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// One accessibility node as an OS backend reads it, rect in frame pixels.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AxNode {
    /// Normalized role: button, field, link, tab, menuitem, cell, row, checkbox,
    /// radio, combobox, slider, text, image, group, window, ...
    pub role: String,
    pub title: Option<String>,
    pub label: Option<String>,
    pub placeholder: Option<String>,
    pub id: Option<String>,
    pub value: Option<String>,
    pub enabled: bool,
    /// Password or other protected text: listed by role and frame only, never
    /// a name or value, and nothing under it is listed.
    pub secure: bool,
    /// Whether this node has keyboard focus (never sent over the wire).
    pub focused: bool,
    pub owner: Option<TargetBinding>,
    pub rect: [i64; 4],
    /// A dialog, sheet, or alert whose title and text propagate to children
    /// for the brain's safety gate.
    pub dialog: bool,
    /// Out of view (scrolled or collapsed away): kept for the safety gate only.
    pub offscreen: bool,
    /// Included in the initial read budget before out-of-view elements were excluded.
    pub first_read: bool,
    pub children: Vec<AxNode>,
}

/// One wire-formatted accessibility element sent to the planner and safety gate.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AxElement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// `Some(false)` for a disabled element; omitted when enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Title and text of the dialog, sheet, or alert containing this element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dialog: Option<String>,
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

/// Mouse button for planned pointer events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    #[default]
    Left,
    Right,
    Middle,
}

impl Button {
    /// Short lowercase button name (`"left"`, `"right"`, `"middle"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Middle => "middle",
        }
    }
}

impl fmt::Display for Button {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// OS-neutral event emitted by the planner and consumed by [`Input::post`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlannedEvent {
    MouseMove {
        x: f64,
        y: f64,
    },
    MouseDown {
        button: Button,
    },
    MouseUp {
        button: Button,
    },
    /// Wheel lines, positive up and left (CGEvent sign convention).
    Scroll {
        dx: i64,
        dy: i64,
    },
    KeyDown {
        key: String,
    },
    KeyUp {
        key: String,
    },
    /// Text typed as Unicode (no clipboard, no keyboard layout dependence).
    Unicode {
        text: String,
    },
    Sleep {
        ms: u64,
    },
}

impl fmt::Display for PlannedEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MouseMove { x, y } => write!(f, "mouse_move {x:.1} {y:.1}"),
            Self::MouseDown { button } => write!(f, "mouse_down {button}"),
            Self::MouseUp { button } => write!(f, "mouse_up {button}"),
            Self::Scroll { dx, dy } => write!(f, "scroll {dx} {dy}"),
            Self::KeyDown { key } => write!(f, "key_down {key}"),
            Self::KeyUp { key } => write!(f, "key_up {key}"),
            Self::Unicode { text } => write!(f, "unicode {} chars", text.chars().count()),
            Self::Sleep { ms } => write!(f, "sleep {ms}"),
        }
    }
}

/// Payload of the brain's `session.created` message inspected for disclosure.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SessionCreated {
    pub session: String,
    pub brain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_key_env: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub decider: Option<String>,
    /// The brain's speech-to-text spec. Absent from older brains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stt: Option<String>,
    /// Speech-to-text runs on this computer. Absent from older brains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_local: Option<bool>,
    /// HMAC-SHA256 owner-proof response, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_proof: Option<String>,
}

/// Answers whether a pid is still the same process instance.
pub trait ProcessProbe {
    fn start_time(&self, pid: u32) -> Option<u64>;
}

// ===========================================================================
// Backend traits (port of `freefall/clients/core/src/backend.rs`)
// ===========================================================================

/// One encoded frame produced by a [`Capture`] backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// The process the pixels came from: `Some(binding)` for a Private-mode
    /// frame built only from that process's windows, `None` for full screen.
    pub owner: Option<TargetBinding>,
}

/// Screen/window capture seam implemented per OS (or by fakes in tests).
pub trait Capture {
    /// Re-read the display layout before bounds are used for a frame.
    /// Default: no-op for backends that already read live coordinates or
    /// receive immutable snapshots.
    fn refresh(&mut self) {}

    /// All currently attached displays.
    fn displays(&self) -> Vec<DisplayInfo>;

    /// `[x, y, w, h]` of a display in global points.
    fn display_bounds(&self, display: u32) -> Option<[f64; 4]>;

    /// Top-level windows with their owning process (for Private mode).
    fn windows(&self) -> Vec<WindowInfo>;

    /// On-screen windows of password managers, `[x, y, w, h]` in global points:
    /// [`grab`](Self::grab) blacks them out when the plan lists them.
    /// Default: none, for backends that cannot enumerate windows.
    fn password_manager_windows(&self) -> Vec<[f64; 4]> {
        Vec::new()
    }

    /// Private mode: password manager windows when only `target_pid`'s own
    /// windows can cover its vaults. Default: same as
    /// [`password_manager_windows`](Self::password_manager_windows).
    fn password_manager_windows_for(&self, _target_pid: Option<u32>) -> Vec<[f64; 4]> {
        self.password_manager_windows()
    }

    /// Capture what `plan` allows: its region, masked to `plan.keep` when set,
    /// with `plan.hide` blacked out before encoding.
    ///
    /// Windows: Windows.Graphics.Capture (per window in Private mode).
    /// Linux: X11 per-window capture, or the ScreenCast portal on Wayland.
    fn grab(&mut self, display: u32, plan: &CapturePlan) -> Result<Frame, String>;
}

/// Semantic accessibility action executed without moving the pointer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxAction {
    Press,
    Focus,
    Insert(String),
}

/// Process-scoped accessibility seam (UI Automation on Windows, AT-SPI on Linux).
pub trait Accessibility {
    /// The bound target's accessibility tree, rects in pixels of the frame
    /// that shows `region` at `frame` size. Reads only that process.
    fn tree(
        &mut self,
        target: TargetBinding,
        region: [f64; 4],
        frame: [u32; 2],
    ) -> Result<Vec<AxNode>, String>;

    /// Act on an element without the pointer (invoke, focus, set value).
    /// Returns the `observed.via` value: `ax-press`, `ax-focus`, `ax-insert`,
    /// or `ax-value`.
    fn act(
        &mut self,
        target: TargetBinding,
        element: &AxElement,
        action: &AxAction,
    ) -> Result<&'static str, String>;
}

/// Input injection seam (background target-only delivery or system input in Drive).
pub trait Input {
    /// `input_backend` identifier reported in `session.create`.
    fn name(&self) -> &'static str;

    /// Post events. Background mode delivers to `target` only (no pointer
    /// takeover); Drive mode posts system input. Returns `observed.via`.
    fn post(
        &mut self,
        events: &[PlannedEvent],
        mode: Mode,
        target: Option<TargetBinding>,
    ) -> Result<&'static str, String>;

    /// Keys and buttons the agent currently holds down. A backend that posts
    /// system input tracks them, excludes them from its "user holds a modifier"
    /// check, and releases them in [`release_all`](Self::release_all).
    fn held(&self) -> Vec<String> {
        Vec::new()
    }

    /// Release everything the agent holds; returns the names released. Called on
    /// double-`Esc`, user takeover, a failed post, `release all`, and exit. A
    /// backend whose post fails mid-way also releases before returning `Err`.
    fn release_all(&mut self) -> Result<Vec<String>, String> {
        Ok(Vec::new())
    }

    /// Release as a stop does (double-`Esc`, takeover, failed post, exit): a
    /// held mouse button first returns to where it went down so the control it
    /// was dragged onto does not fire. Backends that hold a button override it.
    fn let_go(&mut self) -> Result<Vec<String>, String> {
        self.release_all()
    }
}

/// Every OS seam a client needs, boxed so the session remains OS-neutral.
pub struct Backends {
    pub capture: Box<dyn Capture>,
    pub ax: Box<dyn Accessibility>,
    pub input: Box<dyn Input>,
    pub probe: Box<dyn ProcessProbe>,
}

// ===========================================================================
// Client-side safety (port of `freefall/clients/core/src/safety.rs`)
// ===========================================================================

/// Tag stamped on every input event the agent posts so the OS monitor can tell
/// agent input from user input. Matches the Python core and Swift client.
pub const EVENT_TAG: i64 = 0x05C7_D1FE;

/// Default double-`Esc` detection window in seconds.
pub const DEFAULT_KILL_WINDOW_S: f64 = 1.0;

/// Sliding window in seconds used to count consecutive user mouse moves.
pub const MOUSE_MOVE_WINDOW_S: f64 = 0.25;

/// Number of user mouse moves within [`MOUSE_MOVE_WINDOW_S`] that interrupts.
pub const MOUSE_MOVE_THRESHOLD: usize = 3;

/// Double-`Esc` kill switch latch. Once triggered, [`stopped`](Self::stopped)
/// stays `true` until [`reset`](Self::reset) is called.
#[derive(Debug, Clone)]
pub struct KillSwitch {
    window_s: f64,
    last_escape: Option<f64>,
    reason: Option<String>,
}

impl Default for KillSwitch {
    fn default() -> Self {
        Self::new()
    }
}

impl KillSwitch {
    /// Creates a kill switch with the default 1.0-second double-`Esc` window.
    pub fn new() -> Self {
        Self::with_window(DEFAULT_KILL_WINDOW_S)
    }

    /// Creates a kill switch with a custom double-`Esc` window (clamped non-negative).
    pub fn with_window(window_s: f64) -> Self {
        Self {
            window_s: if window_s.is_finite() && window_s >= 0.0 {
                window_s
            } else {
                DEFAULT_KILL_WINDOW_S
            },
            last_escape: None,
            reason: None,
        }
    }

    /// Returns `true` if the kill switch is latched.
    pub fn stopped(&self) -> bool {
        self.reason.is_some()
    }

    /// Returns the reason the kill switch was triggered, if latched.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Records an `Esc` press at timestamp `t` (seconds). Returns `true` when
    /// this press is the second within the active window.
    pub fn on_escape(&mut self, t: f64) -> bool {
        if let Some(last) = self.last_escape {
            let dt = t - last;
            if dt >= 0.0 && dt <= self.window_s {
                self.trigger("Esc pressed twice");
                self.last_escape = None;
                return true;
            }
        }
        self.last_escape = Some(t);
        false
    }

    /// Latches the kill switch with `why`, preserving the first reason if
    /// already stopped.
    pub fn trigger(&mut self, why: &str) {
        if self.reason.is_none() {
            self.reason = Some(why.to_string());
        }
    }

    /// Clears the latch and last-`Esc` timestamp.
    pub fn reset(&mut self) {
        self.reason = None;
        self.last_escape = None;
    }
}

/// Classification of an observed OS input event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserEventKind {
    KeyDown { escape: bool },
    KeyUp,
    MouseDown,
    MouseUp,
    MouseMove,
    Scroll,
}

/// One observed OS input event fed to [`InputArbiter::observe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserEvent {
    pub kind: UserEventKind,
    /// The tag the OS reports for the event ([`EVENT_TAG`] for agent input).
    pub tag: i64,
    /// Event timestamp in seconds (monotonic clock).
    pub t: f64,
}

/// Arbitration outcome for an observed input event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Ignore,
    /// The user took over: NACK pending commands and release held input.
    Interrupt,
    /// `Esc` pressed twice: stop everything, end Live, and release everything.
    KillAll,
}

/// Distinguishes agent-injected input from user takeover and double-`Esc`.
#[derive(Debug, Clone, Default)]
pub struct InputArbiter {
    pub kill: KillSwitch,
    moves: Vec<f64>,
}

impl InputArbiter {
    pub fn new() -> Self {
        Self {
            kill: KillSwitch::new(),
            moves: Vec::new(),
        }
    }

    /// Evaluates an observed OS event given whether the agent is currently busy.
    pub fn observe(&mut self, e: UserEvent, agent_busy: bool) -> Decision {
        if e.tag == EVENT_TAG {
            return Decision::Ignore;
        }
        if let UserEventKind::KeyDown { escape: true } = e.kind {
            if self.kill.on_escape(e.t) {
                return Decision::KillAll;
            }
            return if agent_busy {
                Decision::Interrupt
            } else {
                Decision::Ignore
            };
        }
        if !agent_busy {
            return Decision::Ignore;
        }
        match e.kind {
            UserEventKind::KeyDown { .. } | UserEventKind::MouseDown | UserEventKind::Scroll => {
                Decision::Interrupt
            }
            UserEventKind::MouseMove => {
                self.moves.retain(|t| {
                    let dt = e.t - t;
                    (0.0..=MOUSE_MOVE_WINDOW_S).contains(&dt)
                });
                self.moves.push(e.t);
                if self.moves.len() >= MOUSE_MOVE_THRESHOLD {
                    Decision::Interrupt
                } else {
                    Decision::Ignore
                }
            }
            UserEventKind::KeyUp | UserEventKind::MouseUp => Decision::Ignore,
        }
    }
}

/// What a headless client without UI answers to `confirm.request`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmPolicy {
    #[default]
    Deny,
    Approve,
}

/// Typed reason a command was refused by session mode gating.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModeError {
    #[error("bad_command: mode {cmd} in a {session} session")]
    Mismatch { cmd: Mode, session: Mode },
    #[error("bad_command: guide mode never acts")]
    GuideNeverActs,
    #[error("no_target_app")]
    NoTargetApp,
    #[error("bad_command: drive needs consent")]
    DriveNeedsConsent,
}

/// Typed variant of [`check_mode`].
pub fn check_mode_typed(
    session_mode: Mode,
    cmd_mode: Option<Mode>,
    drive_consent: bool,
    bound: bool,
) -> Result<(), ModeError> {
    if let Some(m) = cmd_mode
        && m != session_mode
    {
        return Err(ModeError::Mismatch {
            cmd: m,
            session: session_mode,
        });
    }
    match session_mode {
        Mode::DryRun => Ok(()),
        // Defense in depth: the brain never sends acting lines in guide mode,
        // and the client refuses them anyway.
        Mode::Guide => Err(ModeError::GuideNeverActs),
        Mode::Background if !bound => Err(ModeError::NoTargetApp),
        Mode::Background => Ok(()),
        Mode::Drive if !drive_consent => Err(ModeError::DriveNeedsConsent),
        Mode::Drive => Ok(()),
    }
}

/// May a command with `cmd_mode` run in a session in `session_mode`?
/// `Err` is the exact `bad_command` / `no_target_app` reason sent back.
pub fn check_mode(
    session_mode: Mode,
    cmd_mode: Option<Mode>,
    drive_consent: bool,
    bound: bool,
) -> Result<(), String> {
    check_mode_typed(session_mode, cmd_mode, drive_consent, bound).map_err(|e| e.to_string())
}

// ===========================================================================
// Hosted-service disclosure (port of `freefall/clients/core/src/disclosure.rs`)
// ===========================================================================

/// Specs that send nothing anywhere, including the speech models the brain
/// runs itself (`audio/local_speech.py`).
const OFFLINE: &[&str] = &[
    "local",
    "heuristic",
    "none",
    "fake",
    "off",
    "whisper-local",
    "parakeet",
    "canary",
    "whisper",
];

fn company(vendor: &str) -> Option<&'static str> {
    Some(match vendor {
        "openrouter" => "OpenRouter",
        "openai" | "openai-responses" | "openai-realtime" | "realtime" | "openai-decisions"
        | "decisions" | "chatgpt" | "codex" => "OpenAI",
        "anthropic" | "claude" => "Anthropic",
        "gemini" | "google" | "gemini-live" | "gemini-computer-use" => "Google",
        "deepseek" => "DeepSeek",
        "dashscope" | "qwen" | "qwen-omni" => "Alibaba Cloud",
        "vercel" => "Vercel",
        "groq" => "Groq",
        "jev" | "typesafe" => "TypeSafe",
        _ => return None,
    })
}

/// The company behind a routed model id (for example `google/gemini-3.1-flash-lite`).
fn model_company(model: &str) -> Option<&'static str> {
    let (prefix, _) = model.split_once('/')?;
    Some(match prefix.to_ascii_lowercase().as_str() {
        "google" => "Google",
        "openai" => "OpenAI",
        "anthropic" => "Anthropic",
        "meta-llama" | "meta" => "Meta",
        "mistralai" | "mistral" => "Mistral",
        "qwen" => "Alibaba Cloud",
        "x-ai" | "xai" => "xAI",
        "deepseek" => "DeepSeek",
        "moonshotai" => "Moonshot AI",
        "z-ai" => "Zhipu AI",
        "amazon" => "Amazon",
        "microsoft" => "Microsoft",
        "cohere" => "Cohere",
        _ => return None,
    })
}

fn self_hosted(vendor: &str) -> Option<&'static str> {
    Some(match vendor {
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        "vllm" => "vLLM",
        "nemotron" => "Nemotron",
        "openai-compatible" => "OpenAI-compatible",
        _ => return None,
    })
}

/// Extracts the host of `url` without scheme, credentials, port, or IPv6 brackets.
fn host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.split(':').next().unwrap_or("")
}

fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Identifies who `spec` sends data to, or `None` when it stays on this computer.
/// `base_url` returns a self-hosted vendor's address as the brain reads it.
pub fn recipient(spec: &str, base_url: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let spec = spec.trim();
    if spec.is_empty() {
        return None;
    }
    let (vendor, rest) = spec.split_once(':').unwrap_or((spec, ""));
    let vendor = vendor.trim().to_ascii_lowercase();
    let rest = rest.trim();
    if OFFLINE.contains(&vendor.as_str()) {
        return None;
    }
    if vendor == "structured" {
        return recipient(rest, base_url);
    }
    if (vendor == "jev" || vendor == "typesafe")
        && rest.to_ascii_lowercase().starts_with("openrouter:")
    {
        return Some("OpenRouter".into());
    }
    if let Some(label) = self_hosted(&vendor) {
        return match base_url(&vendor).filter(|u| !u.trim().is_empty()) {
            Some(url) if is_loopback(host(url.trim())) => None,
            Some(url) => Some(format!("the {label} server at {}", host(url.trim()))),
            // Ollama, LM Studio, vLLM, and Nemotron default to this computer.
            None if vendor != "openai-compatible" => None,
            None => Some(format!("the {label} server set in the brain's config")),
        };
    }
    let Some(company) = company(&vendor) else {
        // Unknown vendor: name what the brain reported rather than hiding it.
        return Some(vendor);
    };
    match model_company(rest) {
        Some(routed) if routed != company => Some(format!("{company} ({routed} model)")),
        _ => Some(company.into()),
    }
}

/// Identifies the brain itself when `brain_url` is not on this computer.
pub fn brain_recipient(brain_url: &str) -> Option<String> {
    let host = host(brain_url.trim());
    (!host.is_empty() && !is_loopback(host)).then(|| format!("the brain at {host}"))
}

fn env_base_url_with(vendor: &str, lookup: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let upper = vendor.to_ascii_uppercase().replace('-', "_");
    let name = format!("FREEFALL_{upper}_BASE_URL");
    lookup(&name).filter(|v| !v.is_empty())
}

/// Reads `FREEFALL_<VENDOR>_BASE_URL` from the current environment: the
/// override read first by a brain started from the same shell.
pub fn env_base_url(vendor: &str) -> Option<String> {
    env_base_url_with(vendor, &|name| std::env::var(name).ok())
}

/// Groups hosted services with the brain jobs that send to each, preserving the
/// order `planner`, `safety check`, `speech-to-text`.
fn recipients_with_jobs(
    created: &SessionCreated,
    base_url: &dyn Fn(&str) -> Option<String>,
) -> Vec<(String, Vec<&'static str>)> {
    // A job the brain did not report (an older brain) may leave the computer,
    // so it is surfaced as "an unknown service". Local STT is omitted.
    let stt = if created.voice_local == Some(true) {
        Some(None)
    } else {
        created.stt.as_deref().map(Some)
    };
    let jobs = [
        ("planner", created.provider.as_deref().map(Some)),
        ("safety check", created.decider.as_deref().map(Some)),
        ("speech-to-text", stt),
    ];
    let mut to: Vec<(String, Vec<&'static str>)> = Vec::new();
    for (job, spec) in jobs {
        let name = match spec {
            None => "an unknown service".to_string(),
            Some(spec) => match spec.and_then(|s| recipient(s, base_url)) {
                Some(name) => name,
                None => continue,
            },
        };
        match to.iter_mut().find(|(n, _)| *n == name) {
            Some((_, js)) => js.push(job),
            None => to.push((name, vec![job])),
        }
    }
    to
}

/// The hosted services the brain sends to, in display order. Empty when
/// everything stays on this computer.
pub fn recipients(
    created: &SessionCreated,
    base_url: &dyn Fn(&str) -> Option<String>,
) -> Vec<String> {
    recipients_with_jobs(created, base_url)
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// One summary line for the start of a run naming who receives what.
pub fn line(created: &SessionCreated, base_url: &dyn Fn(&str) -> Option<String>) -> String {
    let to = recipients_with_jobs(created, base_url);
    if to.is_empty() {
        return "hosted services: none, the brain's planner, safety check and speech-to-text stay on this computer"
            .into();
    }
    let parts: Vec<String> = to
        .iter()
        .map(|(n, js)| format!("{n} ({})", js.join(", ")))
        .collect();
    format!(
        "hosted services the brain sends screen, text or audio to: {}",
        parts.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<String> {
        None
    }

    fn key(escape: bool, t: f64) -> UserEvent {
        UserEvent {
            kind: UserEventKind::KeyDown { escape },
            tag: 0,
            t,
        }
    }

    fn created(provider: &str, decider: &str, stt: &str, voice_local: bool) -> SessionCreated {
        SessionCreated {
            session: "s".into(),
            brain: "freefall/0.2".into(),
            missing_key_env: None,
            provider: Some(provider.into()),
            decider: Some(decider.into()),
            stt: Some(stt.into()),
            voice_local: Some(voice_local),
            owner_proof: None,
        }
    }

    struct StubCapture {
        pm_windows: Vec<[f64; 4]>,
    }

    impl Capture for StubCapture {
        fn displays(&self) -> Vec<DisplayInfo> {
            vec![DisplayInfo {
                id: 1,
                width_pt: 1920.0,
                height_pt: 1080.0,
                scale: 1.0,
                origin: [0.0, 0.0],
            }]
        }

        fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
            (display == 1).then_some([0.0, 0.0, 1920.0, 1080.0])
        }

        fn windows(&self) -> Vec<WindowInfo> {
            Vec::new()
        }

        fn password_manager_windows(&self) -> Vec<[f64; 4]> {
            self.pm_windows.clone()
        }

        fn grab(&mut self, _display: u32, plan: &CapturePlan) -> Result<Frame, String> {
            Ok(Frame {
                jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
                width: plan.region[2] as u32,
                height: plan.region[3] as u32,
                owner: plan
                    .target_pid
                    .map(|pid| TargetBinding { pid, start_time: 1 }),
            })
        }
    }

    struct StubAx;

    impl Accessibility for StubAx {
        fn tree(
            &mut self,
            target: TargetBinding,
            _region: [f64; 4],
            _frame: [u32; 2],
        ) -> Result<Vec<AxNode>, String> {
            Ok(vec![AxNode {
                role: "window".into(),
                enabled: true,
                owner: Some(target),
                ..Default::default()
            }])
        }

        fn act(
            &mut self,
            _target: TargetBinding,
            _element: &AxElement,
            action: &AxAction,
        ) -> Result<&'static str, String> {
            Ok(match action {
                AxAction::Press => "ax-press",
                AxAction::Focus => "ax-focus",
                AxAction::Insert(_) => "ax-insert",
            })
        }
    }

    struct StubInput;

    impl Input for StubInput {
        fn name(&self) -> &'static str {
            "stub"
        }

        fn post(
            &mut self,
            _events: &[PlannedEvent],
            _mode: Mode,
            _target: Option<TargetBinding>,
        ) -> Result<&'static str, String> {
            Ok("stub-post")
        }
    }

    struct StubProbe;

    impl ProcessProbe for StubProbe {
        fn start_time(&self, pid: u32) -> Option<u64> {
            (pid == 42).then_some(99)
        }
    }

    #[test]
    fn backend_trait_defaults_and_boxed_dispatch() {
        let mut backends = Backends {
            capture: Box::new(StubCapture {
                pm_windows: vec![[10.0, 20.0, 300.0, 200.0]],
            }),
            ax: Box::new(StubAx),
            input: Box::new(StubInput),
            probe: Box::new(StubProbe),
        };

        backends.capture.refresh();
        assert_eq!(backends.capture.displays().len(), 1);
        assert_eq!(
            backends.capture.display_bounds(1),
            Some([0.0, 0.0, 1920.0, 1080.0])
        );
        assert_eq!(backends.capture.display_bounds(2), None);
        assert_eq!(
            backends.capture.password_manager_windows_for(Some(42)),
            vec![[10.0, 20.0, 300.0, 200.0]]
        );
        assert_eq!(backends.input.name(), "stub");
        assert!(backends.input.held().is_empty());
        assert_eq!(backends.input.release_all(), Ok(Vec::new()));
        assert_eq!(backends.input.let_go(), Ok(Vec::new()));
        assert_eq!(backends.probe.start_time(42), Some(99));
        assert_eq!(backends.probe.start_time(7), None);

        let binding = TargetBinding {
            pid: 42,
            start_time: 99,
        };
        let plan = CapturePlan {
            region: [0.0, 0.0, 100.0, 100.0],
            keep: None,
            windows: Some(1),
            hide: vec![[0.0, 0.0, 10.0, 10.0]],
            target_pid: Some(42),
            hide_password_managers: true,
        };
        let merged = plan.hidden_after_grab(|| vec![[50.0, 50.0, 100.0, 100.0]]);
        assert_eq!(
            merged,
            vec![[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 50.0, 50.0]]
        );

        let frame = backends.capture.grab(1, &plan).expect("grab ok");
        assert_eq!(frame.width, 100);
        assert_eq!(
            frame.owner,
            Some(TargetBinding {
                pid: 42,
                start_time: 1
            })
        );

        let nodes = backends
            .ax
            .tree(binding, plan.region, [100, 100])
            .expect("tree ok");
        assert_eq!(nodes[0].role, "window");
        assert_eq!(
            backends
                .ax
                .act(binding, &AxElement::default(), &AxAction::Press),
            Ok("ax-press")
        );
        assert_eq!(
            backends
                .ax
                .act(binding, &AxElement::default(), &AxAction::Focus),
            Ok("ax-focus")
        );
        assert_eq!(
            backends.ax.act(
                binding,
                &AxElement::default(),
                &AxAction::Insert("hi".into())
            ),
            Ok("ax-insert")
        );
        assert_eq!(
            backends.input.post(&[], Mode::DryRun, Some(binding)),
            Ok("stub-post")
        );
    }

    #[test]
    fn mode_conversions_and_event_display() {
        for mode in [Mode::DryRun, Mode::Background, Mode::Drive, Mode::Guide] {
            let agent: AgentMode = mode.into();
            assert_eq!(Mode::from(agent), mode);
            assert_eq!(Mode::parse(mode.as_str()), Some(mode));
            assert_eq!(mode.to_string(), mode.as_str());
        }
        assert!(Mode::DryRun.posts_nothing());
        assert!(Mode::Guide.posts_nothing());
        assert!(!Mode::Background.posts_nothing());
        assert!(!Mode::Drive.posts_nothing());
        assert_eq!(Mode::parse("invalid"), None);

        let ev = PlannedEvent::MouseMove { x: 12.34, y: 56.78 };
        assert_eq!(ev.to_string(), "mouse_move 12.3 56.8");
        assert_eq!(
            PlannedEvent::MouseDown {
                button: Button::Right
            }
            .to_string(),
            "mouse_down right"
        );
        assert_eq!(
            PlannedEvent::Unicode {
                text: "café".into()
            }
            .to_string(),
            "unicode 4 chars"
        );
    }

    #[test]
    fn escape_twice_within_a_second_kills() {
        let mut a = InputArbiter::new();
        assert_eq!(a.observe(key(true, 0.0), false), Decision::Ignore);
        assert_eq!(a.observe(key(true, 1.5), false), Decision::Ignore);
        assert_eq!(a.observe(key(true, 2.2), true), Decision::KillAll);
        assert!(a.kill.stopped());
        assert_eq!(a.kill.reason(), Some("Esc pressed twice"));
    }

    #[test]
    fn kill_switch_default_reset_and_first_reason() {
        let mut k = KillSwitch::default();
        assert!(!k.on_escape(1.0));
        assert!(!k.on_escape(0.5)); // negative delta must not trigger
        assert!(k.on_escape(1.4));
        k.trigger("second reason");
        assert_eq!(k.reason(), Some("Esc pressed twice"));
        k.reset();
        assert!(!k.stopped());
        assert_eq!(k.reason(), None);
    }

    #[test]
    fn agent_input_is_ignored_and_user_input_interrupts() {
        let mut a = InputArbiter::new();
        let ours = UserEvent {
            kind: UserEventKind::MouseDown,
            tag: EVENT_TAG,
            t: 0.0,
        };
        assert_eq!(a.observe(ours, true), Decision::Ignore);
        assert_eq!(
            a.observe(
                UserEvent {
                    kind: UserEventKind::MouseDown,
                    tag: 0,
                    t: 0.1,
                },
                true,
            ),
            Decision::Interrupt
        );
        assert_eq!(a.observe(key(false, 0.2), false), Decision::Ignore);
        assert_eq!(a.observe(key(false, 0.25), true), Decision::Interrupt);
        assert_eq!(
            a.observe(
                UserEvent {
                    kind: UserEventKind::Scroll,
                    tag: 0,
                    t: 0.3,
                },
                true,
            ),
            Decision::Interrupt
        );
        assert_eq!(
            a.observe(
                UserEvent {
                    kind: UserEventKind::KeyUp,
                    tag: 0,
                    t: 0.31,
                },
                true,
            ),
            Decision::Ignore
        );
        assert_eq!(
            a.observe(
                UserEvent {
                    kind: UserEventKind::MouseUp,
                    tag: 0,
                    t: 0.32,
                },
                true,
            ),
            Decision::Ignore
        );

        let mv = |t| UserEvent {
            kind: UserEventKind::MouseMove,
            tag: 0,
            t,
        };
        assert_eq!(a.observe(mv(1.0), true), Decision::Ignore);
        assert_eq!(a.observe(mv(1.1), true), Decision::Ignore);
        assert_eq!(a.observe(mv(1.2), true), Decision::Interrupt);

        // Stale moves expire out of the 0.25s window.
        let mut b = InputArbiter::new();
        assert_eq!(b.observe(mv(1.0), true), Decision::Ignore);
        assert_eq!(b.observe(mv(1.2), true), Decision::Ignore);
        assert_eq!(b.observe(mv(1.3), true), Decision::Ignore);
    }

    #[test]
    fn modes_gate_commands() {
        assert!(check_mode(Mode::DryRun, Some(Mode::DryRun), false, false).is_ok());
        assert_eq!(
            check_mode(Mode::DryRun, Some(Mode::Drive), true, true),
            Err("bad_command: mode drive in a dry-run session".into())
        );
        assert_eq!(
            check_mode(Mode::Background, None, false, false),
            Err("no_target_app".into())
        );
        assert!(check_mode(Mode::Background, None, false, true).is_ok());
        assert_eq!(
            check_mode(Mode::Drive, None, false, true),
            Err("bad_command: drive needs consent".into())
        );
        assert!(check_mode(Mode::Drive, None, true, false).is_ok());
        assert_eq!(
            check_mode(Mode::Guide, None, true, true),
            Err("bad_command: guide mode never acts".into())
        );
        assert!(check_mode(Mode::Guide, Some(Mode::Guide), true, true).is_err());
        assert_eq!(ConfirmPolicy::default(), ConfirmPolicy::Deny);
    }

    #[test]
    fn a_key_in_the_shell_shows_up_as_a_named_company() {
        let c = created(
            "anthropic:claude-sonnet-5",
            "openai:gpt-6-luna",
            "openai:gpt-4o-mini-transcribe",
            false,
        );
        assert_eq!(
            line(&c, &none),
            "hosted services the brain sends screen, text or audio to: Anthropic (planner); \
             OpenAI (safety check, speech-to-text)"
        );
    }

    #[test]
    fn recipients_are_the_companies_the_line_names() {
        let c = created(
            "anthropic:claude-sonnet-5",
            "openai:gpt-6-luna",
            "openai:gpt-4o-mini-transcribe",
            false,
        );
        assert_eq!(recipients(&c, &none), ["Anthropic", "OpenAI"]);
        let local = created("ollama:qwen2.5vl:7b", "local", "off", false);
        assert!(recipients(&local, &none).is_empty());
    }

    #[test]
    fn an_older_brain_that_does_not_say_is_named_as_unknown() {
        let mut old = created("ollama:qwen2.5vl:7b", "local", "", false);
        old.stt = None;
        old.voice_local = None;
        assert_eq!(
            line(&old, &none),
            "hosted services the brain sends screen, text or audio to: an unknown service (speech-to-text)"
        );
        old.voice_local = Some(true);
        assert!(line(&old, &none).starts_with("hosted services: none"));
    }

    #[test]
    fn offline_jobs_and_local_voice_are_not_named() {
        let c = created(
            "ollama:qwen2.5vl:7b",
            "local",
            "openai:gpt-4o-mini-transcribe",
            true,
        );
        assert_eq!(
            line(&c, &none),
            "hosted services: none, the brain's planner, safety check and speech-to-text stay on this computer"
        );
        let off = created(
            "openrouter:google/gemini-3.1-flash-lite",
            "local",
            "off",
            false,
        );
        assert_eq!(
            line(&off, &none),
            "hosted services the brain sends screen, text or audio to: OpenRouter (Google model) (planner)"
        );
    }

    #[test]
    fn specs_name_their_company_like_the_app() {
        assert_eq!(
            recipient("openai:gpt-6-luna", &none).as_deref(),
            Some("OpenAI")
        );
        assert_eq!(
            recipient("openai:openai/gpt-6-luna", &none).as_deref(),
            Some("OpenAI")
        );
        assert_eq!(
            recipient("structured:openrouter:google/gemini-2.5-flash", &none).as_deref(),
            Some("OpenRouter (Google model)")
        );
        assert_eq!(
            recipient("jev:openrouter:typesafe/jev-1.14", &none).as_deref(),
            Some("OpenRouter")
        );
        assert_eq!(
            recipient("typesafe:openrouter:x", &none).as_deref(),
            Some("OpenRouter")
        );
        assert_eq!(recipient("jev", &none).as_deref(), Some("TypeSafe"));
        assert_eq!(
            recipient("groq:whisper-large-v3", &none).as_deref(),
            Some("Groq")
        );
        assert_eq!(recipient("   ", &none), None);
        assert_eq!(recipient("whisper-local", &none), None);
        for local in ["parakeet:v3", "canary:180m-flash", "whisper:small", "off"] {
            assert_eq!(recipient(local, &none), None, "{local}");
        }
        assert_eq!(recipient("someco:model", &none).as_deref(), Some("someco"));
    }

    #[test]
    fn self_hosted_servers_are_named_only_off_this_computer() {
        let lan = |_: &str| Some("http://gpu-box.lan:8000/v1".to_string());
        let lo = |_: &str| Some("http://127.0.0.1:11434".to_string());
        let v6 = |_: &str| Some("http://[::1]:8000/v1".to_string());
        assert_eq!(recipient("nemotron", &none), None);
        assert_eq!(recipient("ollama:qwen2.5vl:7b", &lo), None);
        assert_eq!(recipient("vllm:x", &v6), None);
        assert_eq!(
            recipient("nemotron", &lan).as_deref(),
            Some("the Nemotron server at gpu-box.lan")
        );
        assert_eq!(
            recipient("openai-compatible:x", &none).as_deref(),
            Some("the OpenAI-compatible server set in the brain's config")
        );
    }

    #[test]
    fn a_brain_on_another_machine_is_a_recipient() {
        assert_eq!(
            brain_recipient("ws://gpu-box.lan:8765/v1/session").as_deref(),
            Some("the brain at gpu-box.lan")
        );
        assert_eq!(
            brain_recipient("wss://user:pass@brain.example:9000/v1/session?k=v").as_deref(),
            Some("the brain at brain.example")
        );
        assert_eq!(brain_recipient("ws://127.0.0.1:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://[::1]:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://LOCALHOST:8765/v1/session"), None);
    }

    #[test]
    fn env_base_url_normalizes_vendor_name() {
        let got = env_base_url_with("openai-compatible", &|name| {
            (name == "FREEFALL_OPENAI_COMPATIBLE_BASE_URL").then(|| "http://lan:8000".into())
        });
        assert_eq!(got.as_deref(), Some("http://lan:8000"));
        let empty = env_base_url_with("ollama", &|_| Some(String::new()));
        assert_eq!(empty, None);
    }
}
