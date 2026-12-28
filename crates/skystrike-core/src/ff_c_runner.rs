//! Freefall client step-runner state machine, CLI argument validation,
//! display/scope selection, consent & keepalive orchestration, and adaptive
//! frame-refresh cadence.
//!
//! Clean-room Rust port of `freefall/clients/core/src/runner.rs` adapted to
//! `skystrike-core` with zero external transport or JSON crate dependencies so
//! both headless CLI clients and interactive GUI runners can drive the exact
//! same deterministic state machine.
//!
//! # Core Invariants
//!
//! 1. **Dry-run default, Drive refused headlessly**: Without `--mode`, runs
//!    default to [`AgentMode::DryRun`]. [`AgentMode::Drive`] requires an
//!    interactive consent flow, and [`AgentMode::Background`] requires
//!    `--private APP`.
//! 2. **No silent flag drops**: Repeated `--text` or `--private` flags fail
//!    immediately instead of silently overwriting the earlier value.
//! 3. **Bare launches never capture**: A run without `--text` checks the brain
//!    connection, emits disclosure/verification output, and exits without
//!    prompting for consent or grabbing a frame.
//! 4. **Missing key reported before consent**: When the brain reports a missing
//!    model key, the fix hint is printed before the consent prompt and first
//!    capture, while the run continues so key-free instant commands still work.
//! 5. **Consent keepalive without premature execution**: While waiting on user
//!    consent, the runner pumps keepalive reads so the brain does not time out
//!    the session, without acting on any queued brain commands before approval.
//! 6. **Burst-coalescing 4 fps refresh cadence**: Background actions schedule a
//!    follow-up frame after [`REPAINT_INTERVAL`] (or `2 * REPAINT_INTERVAL` for
//!    bursts), bounded so bursts never starve the 1 s [`REGULAR_REFRESH_PERIOD`]
//!    check and two frames are never captured back-to-back.
//! 7. **Guaranteed teardown summary**: Input release, command results, `say`
//!    lines, double-Esc stop notice, refusal hints, and run-length-encoded logs
//!    are always emitted even when the task fails or times out.

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::AgentMode;

/// Default WebSocket endpoint for the local brain server.
pub const DEFAULT_BRAIN_URL: &str = "ws://127.0.0.1:8765/v1/session";

/// Environment variable carrying a launcher-generated brain owner token.
pub const OWNER_TOKEN_ENV: &str = "FREEFALL_OWNER_TOKEN";

/// Environment variable naming the brain URL that [`OWNER_TOKEN_ENV`] belongs to.
pub const OWNER_BRAIN_ENV: &str = "FREEFALL_OWNER_BRAIN";

/// Error returned when `--text` is supplied more than once.
pub const REPEATED_TEXT: &str = concat!(
    "--text was given more than once: this client takes one --text per run ",
    "(for several tasks, put them in one --text as a numbered list, one task per line)"
);

/// Error returned when `--private` is supplied more than once.
pub const REPEATED_PRIVATE: &str = "--private was given more than once: a run shares one app";

/// CLI usage banner printed on `--help` / `-h` or unknown flags.
pub const USAGE: &str = "usage: [--fake] [--brain URL] [--text TEXT] [--mode dry-run|background|guide] [--private NAME] [--seconds N] [--yes] [--show-password-managers]
Without --text, check the brain connection and exit. The default mode is dry-run.
--fake uses a simulated desktop. It does not select an offline model.";

/// The fake app instance `--private` binds to in `--fake` runs.
pub const FAKE_TARGET: TargetBinding = TargetBinding {
    pid: 4242,
    start_time: 1,
};

/// Error message when a task exceeds its `--seconds` time budget.
pub const TASK_TIMEOUT: &str = "timed out before the task ended";

/// Brain error codes that refuse a request before any task exists: the model
/// has no key, a scripted demo model was asked to act outside dry-run, or the
/// model specification is malformed.
pub const REFUSED_REQUEST: [&str; 3] = ["missing_key", "dry_run_only", "bad_config"];

/// Output line emitted by a bare launch without `--text`.
pub const NO_SCREEN_SENT: &str = "connected, no screen sent (no --text: connection check only)";

/// Prefix printed when the client did not launch (and therefore could not
/// cryptographically verify) the brain at the target URL.
pub const NOT_VERIFIED: &str = "brain not verified: this launch did not start the brain";

/// Line printed when the brain proved ownership of the launcher's token.
pub const BRAIN_VERIFIED: &str = "brain verified: it is the brain this launch started";

/// Note appended to dry-run command result lines so `ok=true` never reads as
/// real input having reached the target app.
pub const DRY_RUN_NOTE: &str =
    "dry run: nothing was typed, clicked or pressed (add --mode background --private APP to act)";

/// Plain-language error prefix when another Freefall instance owns the brain.
pub const ANOTHER_FREEFALL: &str = "another Freefall is running, and its brain serves only the Freefall that started it, \
so this run sent nothing. Close that Freefall first (on Windows, the \"Freefall brain\" window on the taskbar), \
then start Freefall again";

/// Process exit code when [`ANOTHER_FREEFALL`] is reported.
pub const ANOTHER_FREEFALL_EXIT: i32 = 3;

/// Default timeout for connecting to the brain and completing `session.created`.
pub const START_TIMEOUT: Duration = Duration::from_secs(5);

/// How long one keepalive socket poll waits while the consent question is open.
pub const KEEP_ALIVE_READ: Duration = Duration::from_millis(100);

/// One repaint interval at the 4 fps cadence of the desktop clients.
pub const REPAINT_INTERVAL: Duration = Duration::from_millis(250);

/// Regular periodic capture interval while a task is active.
pub const REGULAR_REFRESH_PERIOD: Duration = Duration::from_secs(1);

/// Upper bound on each individual `pump()` slice so user-input polling and
/// kill-switch checks remain responsive.
pub const MAX_PUMP_SLICE: Duration = Duration::from_millis(100);

/// Typed error surface for callers that prefer structured errors over raw strings.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RunnerError {
    /// Invalid or refused CLI arguments.
    #[error("{0}")]
    InvalidArgs(String),
    /// Private-mode display or target-window resolution failed.
    #[error("{0}")]
    ScopeResolution(String),
    /// Consent was declined or could not be collected interactively.
    #[error("{0}")]
    ConsentDenied(String),
    /// The brain refused the request or stopped the task.
    #[error("{0}")]
    TaskFailed(String),
    /// The task exceeded its `--seconds` time budget.
    #[error("{TASK_TIMEOUT}")]
    TimedOut,
    /// Transport, session, or backend failure.
    #[error("{0}")]
    Session(String),
}

/// One OS app instance pinned by PID plus process start timestamp so PID reuse
/// cannot hijack Private mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetBinding {
    pub pid: u32,
    /// OS process start timestamp (Windows creation FILETIME, Linux `/proc` start ticks).
    pub start_time: u64,
}

/// Display geometry needed to pick the startup monitor in Private mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RunnerDisplayInfo {
    pub id: u32,
    pub width_pt: f64,
    pub height_pt: f64,
    pub scale: f64,
    /// Top-left display origin `[x, y]` in global desktop points.
    pub origin: [f64; 2],
}

/// Top-level window geometry used to match a [`TargetBinding`] to a display.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RunnerWindowInfo {
    pub owner: TargetBinding,
    /// `[x, y, width, height]` in global desktop points.
    pub rect: [f64; 4],
    pub on_screen: bool,
}

/// Capture scope negotiated for a runner session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureScope {
    /// Capture the full display `display`.
    FullScreen { display: u32 },
    /// Capture only windows owned by `binding` on `display`.
    Private {
        display: u32,
        binding: TargetBinding,
        name: String,
    },
}

impl CaptureScope {
    /// Returns the bound target instance when in Private mode.
    pub fn binding(&self) -> Option<TargetBinding> {
        match self {
            CaptureScope::Private { binding, .. } => Some(*binding),
            CaptureScope::FullScreen { .. } => None,
        }
    }

    /// Returns the selected display ID.
    pub fn display(&self) -> u32 {
        match self {
            CaptureScope::FullScreen { display } | CaptureScope::Private { display, .. } => {
                *display
            }
        }
    }
}

/// Parsed command-line arguments shared by headless client binaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Args {
    pub brain: String,
    pub text: Option<String>,
    pub mode: AgentMode,
    pub private: Option<String>,
    pub fake: bool,
    pub seconds: u64,
    /// Accept the recipients named by the run without prompting interactively.
    pub yes: bool,
    /// Send password manager windows unmodified (`--show-password-managers`);
    /// by default every frame blacks them out.
    pub show_password_managers: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            brain: DEFAULT_BRAIN_URL.into(),
            text: None,
            mode: AgentMode::DryRun,
            private: None,
            fake: false,
            seconds: 30,
            yes: false,
            show_password_managers: false,
        }
    }
}

/// Parses a CLI `--mode` string into an [`AgentMode`].
pub fn parse_mode(s: &str) -> Option<AgentMode> {
    match s {
        "dry-run" => Some(AgentMode::DryRun),
        "background" => Some(AgentMode::Background),
        "drive" => Some(AgentMode::Drive),
        "guide" => Some(AgentMode::Guide),
        _ => None,
    }
}

/// Canonical CLI / wire string for an [`AgentMode`].
pub fn mode_as_str(mode: AgentMode) -> &'static str {
    match mode {
        AgentMode::DryRun => "dry-run",
        AgentMode::Background => "background",
        AgentMode::Drive => "drive",
        AgentMode::Guide => "guide",
    }
}

/// Parses and validates command-line arguments (excluding `argv[0]`).
pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .map(String::as_str)
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--brain" => a.brain = value()?.to_owned(),
            // Given twice, the first request or app would otherwise be silently dropped:
            // refuse immediately before anything is sent or shared.
            "--text" if a.text.is_some() => return Err(REPEATED_TEXT.into()),
            "--text" => a.text = Some(value()?.to_owned()),
            "--mode" => {
                a.mode =
                    parse_mode(value()?).ok_or("mode is dry-run, background, guide or drive")?;
            }
            "--private" if a.private.is_some() => return Err(REPEATED_PRIVATE.into()),
            "--private" => a.private = Some(value()?.to_owned()),
            "--seconds" => {
                a.seconds = value()?.parse().map_err(|_| "seconds must be a number")?;
            }
            "--fake" => a.fake = true,
            "--yes" => a.yes = true,
            "--show-password-managers" => a.show_password_managers = true,
            "--help" | "-h" => return Err(USAGE.into()),
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if a.mode == AgentMode::Drive {
        return Err(
            "drive mode needs the app's consent flow, which this headless client does not have"
                .into(),
        );
    }
    if a.mode == AgentMode::Background && a.private.is_none() {
        return Err(
            "background mode acts on one app: add --private APP, for example --private notepad"
                .into(),
        );
    }
    if a.text.as_ref().is_some_and(|text| text.trim().is_empty()) {
        return Err("--text needs a non-empty request".into());
    }
    Ok(a)
}

/// Parses arguments with injectable stdout/stderr sinks so CLI exit codes are
/// directly unit-testable.
pub fn cli_args_from(
    args: &[String],
    stdout: &mut impl FnMut(&str),
    stderr: &mut impl FnMut(&str),
) -> Result<Args, i32> {
    parse_args(args).map_err(|message| {
        if message == USAGE {
            stdout(&message);
            0
        } else {
            stderr(&message);
            2
        }
    })
}

/// Handle help and argument errors from `std::env::args()` before opening any
/// desktop backend.
pub fn cli_args() -> Result<Args, i32> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    cli_args_from(&args, &mut |msg| println!("{msg}"), &mut |msg| {
        eprintln!("{msg}")
    })
}

/// Maps a runner outcome to a process exit code using an injectable stderr sink:
/// `0` on success, [`ANOTHER_FREEFALL_EXIT`] (`3`) when another Freefall brain
/// owns the port, or `1` otherwise.
pub fn exit_code_with_stderr(result: Result<(), String>, stderr: &mut impl FnMut(String)) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            stderr(format!("error: {e}"));
            if e.starts_with(ANOTHER_FREEFALL) {
                ANOTHER_FREEFALL_EXIT
            } else {
                1
            }
        }
    }
}

/// Maps a runner outcome to a process exit code, printing errors to `stderr`.
pub fn exit_code(result: Result<(), String>) -> i32 {
    exit_code_with_stderr(result, &mut |line| eprintln!("{line}"))
}

/// Infers the wire `platform` (`"windows"` or `"linux"`) from a client binary
/// identifier such as `"freefall-windows/0.2"` or `"skystrike-windows/0.4"`.
/// Other identifiers return `None` (defaulting to macOS conventions).
pub fn platform_of(client_name: &str) -> Option<&'static str> {
    let base = client_name.split('/').next().unwrap_or_default();
    match base {
        "freefall-windows" | "skystrike-windows" => Some("windows"),
        "freefall-linux" | "skystrike-linux" => Some("linux"),
        _ => None,
    }
}

/// Platforms whose `--private` session starts on the display showing the bound
/// app ([`private_display`]) instead of display `1`.
pub fn picks_private_display(platform: Option<&str>) -> bool {
    matches!(platform, Some("windows" | "linux"))
}

fn intersect_rect(a: [f64; 4], b: [f64; 4]) -> Option<[f64; 4]> {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2 - x1, y2 - y1])
}

/// Picks the display showing the largest portion of the topmost visible window
/// belonging to `binding`. On equal intersection areas, keeps the earlier
/// display (primary first).
pub fn private_display(
    binding: TargetBinding,
    displays: &[RunnerDisplayInfo],
    windows: &[RunnerWindowInfo],
) -> Option<u32> {
    for window in windows.iter().filter(|w| w.owner == binding && w.on_screen) {
        let mut best = None;
        let mut area = 0.0;
        for d in displays {
            let [x, y] = d.origin;
            if let Some([_, _, w, h]) = intersect_rect(window.rect, [x, y, d.width_pt, d.height_pt])
                && w * h > area
            {
                area = w * h;
                best = Some(d.id);
            }
        }
        if best.is_some() {
            return best;
        }
    }
    None
}

/// The display a `--private` session starts on when multiple displays exist.
///
/// On Linux (X11), a newly tracked window may not count as painted yet at
/// startup, so falling back to display `1` allows capture to begin while still
/// verifying the bound target on every frame. Windows refuses when no visible
/// window of the target is found (`None`).
pub fn startup_private_display(
    platform: Option<&str>,
    binding: TargetBinding,
    displays: &[RunnerDisplayInfo],
    windows: &[RunnerWindowInfo],
) -> Option<u32> {
    private_display(binding, displays, windows).or_else(|| (platform == Some("linux")).then_some(1))
}

/// Resolves the [`CaptureScope`] for a run from platform, optional `--private`
/// app name, target binding, and the current display/window snapshots.
pub fn resolve_capture_scope(
    platform: Option<&str>,
    private: Option<&str>,
    target: TargetBinding,
    displays: &[RunnerDisplayInfo],
    windows: &[RunnerWindowInfo],
) -> Result<CaptureScope, String> {
    let Some(name) = private else {
        return Ok(CaptureScope::FullScreen { display: 1 });
    };
    let display = if picks_private_display(platform) {
        match displays {
            [] => return Err("no display".into()),
            [only] => only.id,
            many => startup_private_display(platform, target, many, windows)
                .ok_or_else(|| format!("no visible window of {name:?} on any display"))?,
        }
    } else {
        1
    };
    Ok(CaptureScope::Private {
        display,
        binding: target,
        name: name.to_string(),
    })
}

/// Extracts the host portion of a URL without scheme, userinfo, port, or IPv6 brackets.
fn url_host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("");
    }
    authority.split(':').next().unwrap_or("")
}

fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Returns a consent recipient entry for `brain_url` when the brain runs on a
/// non-loopback machine (since the screen travels to that host before any model
/// sees it).
pub fn brain_recipient(brain_url: &str) -> Option<String> {
    let host = url_host(brain_url.trim());
    (!host.is_empty() && !is_loopback_host(host)).then(|| format!("the brain at {host}"))
}

/// Looks up the launcher's owner token for `brain_url` using an injectable
/// environment lookup function.
pub fn owner_token_from_env_with(
    brain_url: &str,
    env_var: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let token = env_var(OWNER_TOKEN_ENV).filter(|t| t.len() >= 32)?;
    let url = env_var(OWNER_BRAIN_ENV)?;
    (url == brain_url).then_some(token)
}

/// Reads the launcher's owner token for `brain_url` from process environment
/// variables ([`OWNER_TOKEN_ENV`] / [`OWNER_BRAIN_ENV`]).
pub fn owner_token_from_env(brain_url: &str) -> Option<String> {
    owner_token_from_env_with(brain_url, |k| std::env::var(k).ok())
}

/// Summary of one executed (or dry-run-planned) command for terminal output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandOutcome {
    pub cmd_id: String,
    pub ok: bool,
    pub at: f64,
    pub error: Option<String>,
    /// Execution pathway reported in `observed.via` (e.g. `"dry-run"`,
    /// `"hid-events"`, `"noop"`).
    pub via: Option<String>,
}

/// Formats one command result line for terminal display.
///
/// Dry-run commands explicitly note [`DRY_RUN_NOTE`] so `ok=true` never reads
/// as input having been typed or clicked in the target app.
pub fn result_line(r: &CommandOutcome) -> String {
    let planned_only = r.ok && r.via.as_deref() == Some("dry-run");
    let note = if planned_only {
        DRY_RUN_NOTE
    } else {
        r.error.as_deref().unwrap_or_default()
    };
    format!("{} ok={} {}", r.cmd_id, r.ok, note)
}

/// Formats the user-facing hint for a missing model API key.
///
/// Only a plain ASCII identifier (`[A-Za-z0-9_]{1,128}`) is echoed verbatim;
/// any untrusted or malformed string falls back to `"the model API key"`.
pub fn missing_key_fix(env: &str, platform: Option<&str>) -> String {
    let plain = !env.is_empty()
        && env.len() <= 128
        && env.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    let name = if plain { env } else { "the model API key" };
    if platform == Some("windows") || !plain {
        format!(
            "Missing model key. Set {name} in your user environment variables, then restart the brain and Freefall."
        )
    } else {
        format!(
            "Missing model key. Run export {name}=<your key>, then restart the brain and Freefall from that terminal."
        )
    }
}

/// Formats session log lines with `prefix`, collapsing consecutive identical
/// entries with a `(xN)` repeat counter.
pub fn log_lines(prefix: &str, log: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut current: Option<(String, usize)> = None;
    let push_run = |out: &mut Vec<String>, line: String, count: usize| {
        if count == 1 {
            out.push(format!("{prefix}: {line}"));
        } else {
            out.push(format!("{prefix}: {line} (x{count})"));
        }
    };
    for line in log {
        match &mut current {
            Some((last, n)) if *last == line => *n += 1,
            slot => {
                if let Some((prev, count)) = slot.replace((line, 1)) {
                    push_run(&mut out, prev, count);
                }
            }
        }
    }
    if let Some((prev, count)) = current {
        push_run(&mut out, prev, count);
    }
    out
}

/// High-level phase of the step runner lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunnerPhase {
    Idle,
    Preflight,
    Connecting,
    Started,
    AwaitingConsent,
    FirstCapture,
    WaitingForTask,
    Releasing,
    Completed,
    Failed(String),
}

/// Metadata returned by the brain in `session.created`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCreatedMeta {
    pub session: String,
    pub brain: String,
    /// Optional environment variable name the brain reported as missing.
    pub missing_key_env: Option<String>,
    /// Disclosure summary line describing which hosted services receive data.
    pub disclosure_line: Option<String>,
    /// Named hosted recipients extracted from `session.created`.
    pub recipients: Vec<String>,
}

/// Brain events relevant to the task-waiting state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunnerBrainEvent {
    TaskUpdated {
        task_id: u64,
        state: String,
        title: String,
    },
    Error {
        code: String,
        message: String,
    },
    Other,
}

/// Resolved configuration passed to [`RunnerSession::start`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerConfig {
    pub client_name: String,
    pub mode: AgentMode,
    pub scope: CaptureScope,
    pub platform: Option<String>,
    pub owner_token: Option<String>,
    pub hide_password_managers: bool,
}

impl RunnerConfig {
    /// Creates a safe default configuration (`DryRun`, display `1`, password
    /// managers hidden).
    pub fn new(client_name: &str) -> Self {
        Self {
            client_name: client_name.to_string(),
            mode: AgentMode::DryRun,
            scope: CaptureScope::FullScreen { display: 1 },
            platform: platform_of(client_name).map(str::to_string),
            owner_token: None,
            hide_password_managers: true,
        }
    }
}

/// Pure, sans-I/O adaptive refresh scheduler for an active task.
///
/// Mirrors the exact cadence rules of Freefall's `wait_for_task`:
/// - One follow-up repaint [`REPAINT_INTERVAL`] (250 ms) after a single
///   background action, or `2 * REPAINT_INTERVAL` (500 ms) after a burst.
/// - Regular periodic refresh every [`REGULAR_REFRESH_PERIOD`] (1 s).
/// - A sustained burst can delay the regular check by at most one
///   [`REPAINT_INTERVAL`] so it never starves.
/// - Two frames are never captured closer than [`REPAINT_INTERVAL`] apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshCadence {
    budget: Duration,
    response: Option<Duration>,
    regular: Duration,
    last_frame: Duration,
}

impl RefreshCadence {
    /// Starts a new cadence schedule for a task with total time `budget`.
    pub fn new(budget: Duration) -> Self {
        Self {
            budget,
            response: None,
            regular: REGULAR_REFRESH_PERIOD,
            last_frame: Duration::ZERO,
        }
    }

    /// The task's total timeout budget.
    pub fn budget(&self) -> Duration {
        self.budget
    }

    /// Pending post-action repaint deadline, if any.
    pub fn pending_response(&self) -> Option<Duration> {
        self.response
    }

    /// Next scheduled regular periodic capture time.
    pub fn regular_due(&self) -> Duration {
        self.regular
    }

    /// Timestamp of the most recent completed capture.
    pub fn last_frame(&self) -> Duration {
        self.last_frame
    }

    /// Computes when the next frame capture is due.
    pub fn due(&self) -> Duration {
        self.response
            .unwrap_or(self.regular)
            .min(self.regular.saturating_add(REPAINT_INTERVAL))
            .max(self.last_frame.saturating_add(REPAINT_INTERVAL))
    }

    /// Returns the remaining task budget at `now`, or `None` once expired.
    pub fn remaining(&self, now: Duration) -> Option<Duration> {
        let rem = self.budget.saturating_sub(now);
        (!rem.is_zero()).then_some(rem)
    }

    /// Computes the next `pump()` timeout slice at `now`, or `None` if the
    /// budget has expired.
    pub fn pump_timeout(&self, now: Duration) -> Option<Duration> {
        let remaining = self.remaining(now)?;
        let until_due = self.due().saturating_sub(now);
        Some(remaining.min(until_due).min(MAX_PUMP_SLICE))
    }

    /// Records `actions` successful background input actions observed at `now`.
    pub fn record_background_actions(&mut self, now: Duration, actions: u8) {
        if actions != 0 {
            let delay = if actions > 1 || self.response.is_some() {
                REPAINT_INTERVAL * 2
            } else {
                REPAINT_INTERVAL
            };
            self.response = Some(now.saturating_add(delay));
        }
    }

    /// Returns `true` when a frame capture should fire at `now`.
    pub fn capture_due(&self, now: Duration) -> bool {
        now >= self.due()
    }

    /// Updates cadence state after a capture triggered at `at_trigger` finished
    /// at `completed_at`.
    pub fn record_capture(&mut self, at_trigger: Duration, completed_at: Duration) {
        // A regular capture may have preceded the last action's repaint.
        self.response = self.response.filter(|at| *at > at_trigger);
        self.last_frame = completed_at;
        if at_trigger >= self.regular {
            self.regular = self.last_frame.saturating_add(REGULAR_REFRESH_PERIOD);
        }
    }
}

/// Next action requested by [`TaskWaitMachine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskStepAction {
    /// Pump the session transport for up to `timeout`.
    Pump(Duration),
    /// Poll user input again and capture a fresh frame if not stopped.
    CaptureFrame,
    /// Terminate the task loop with `outcome`.
    Finish(Result<(), String>),
}

/// Sans-I/O step-by-step state machine for [`wait_for_task`].
///
/// Useful when embedding the Freefall task-wait loop into async runtimes or UI
/// event loops without blocking threads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskWaitMachine {
    cadence: RefreshCadence,
    pending_capture_at: Option<Duration>,
    finished: Option<Result<(), String>>,
}

impl TaskWaitMachine {
    /// Creates a new wait state machine with the given time `budget`.
    pub fn new(budget: Duration) -> Self {
        Self {
            cadence: RefreshCadence::new(budget),
            pending_capture_at: None,
            finished: None,
        }
    }

    /// Inspects the underlying [`RefreshCadence`].
    pub fn cadence(&self) -> &RefreshCadence {
        &self.cadence
    }

    /// Evaluates the next step before pumping at elapsed time `now`.
    pub fn poll_step(&mut self, now: Duration, user_stopped: bool) -> TaskStepAction {
        if let Some(outcome) = self.finished.clone() {
            return TaskStepAction::Finish(outcome);
        }
        if let Some(timeout) = self.cadence.pump_timeout(now) {
            if user_stopped {
                let res = Ok(());
                self.finished = Some(res.clone());
                return TaskStepAction::Finish(res);
            }
            TaskStepAction::Pump(timeout)
        } else {
            let res = Err(TASK_TIMEOUT.into());
            self.finished = Some(res.clone());
            TaskStepAction::Finish(res)
        }
    }

    /// Feeds the result of a `pump()` call back into the state machine.
    pub fn on_pumped(
        &mut self,
        now: Duration,
        user_stopped: bool,
        event: Option<RunnerBrainEvent>,
        background_actions: u8,
    ) -> Option<TaskStepAction> {
        if user_stopped {
            let res = Ok(());
            self.finished = Some(res.clone());
            return Some(TaskStepAction::Finish(res));
        }
        match event {
            Some(RunnerBrainEvent::TaskUpdated { state, .. }) => match state.as_str() {
                "done" => {
                    let res = Ok(());
                    self.finished = Some(res.clone());
                    return Some(TaskStepAction::Finish(res));
                }
                "stopped" => {
                    let res = Err("task stopped".into());
                    self.finished = Some(res.clone());
                    return Some(TaskStepAction::Finish(res));
                }
                _ => {}
            },
            Some(RunnerBrainEvent::Error { code, message })
                if REFUSED_REQUEST.contains(&code.as_str()) =>
            {
                let res = Err(message);
                self.finished = Some(res.clone());
                return Some(TaskStepAction::Finish(res));
            }
            _ => {}
        }
        if now >= self.cadence.budget() {
            let res = Err(TASK_TIMEOUT.into());
            self.finished = Some(res.clone());
            return Some(TaskStepAction::Finish(res));
        }
        self.cadence
            .record_background_actions(now, background_actions);
        if self.cadence.capture_due(now) {
            self.pending_capture_at = Some(now);
            return Some(TaskStepAction::CaptureFrame);
        }
        None
    }

    /// Notifies the state machine that the requested capture completed at `completed_at`.
    pub fn on_captured(&mut self, completed_at: Duration) {
        if let Some(at_trigger) = self.pending_capture_at.take() {
            self.cadence.record_capture(at_trigger, completed_at);
        }
    }
}

/// Consent gate invoked before the first frame of a real (non-`--fake`) run.
pub trait RunnerConsentGate {
    /// Returns `Ok(())` once every recipient in `recipients` has been accepted
    /// (now or on a prior run), emitting status lines to `output` and calling
    /// `idle` while waiting for an interactive answer so brain keepalive pings
    /// stay answered.
    fn check(
        &mut self,
        recipients: &[String],
        output: &mut dyn FnMut(String),
        idle: &mut dyn FnMut(),
    ) -> Result<(), String>;
}

/// Prompt callback used by [`ConsentGate`]: displays `question`, invokes `idle`
/// periodically while awaiting user input, and returns `None` when no terminal
/// can answer.
pub type ConsentAsk = Box<dyn FnMut(&str, &mut dyn FnMut()) -> Option<String>>;

/// Pure in-memory consent gate implementing Freefall's exact recipient-set
/// disclosure & approval rules without requiring filesystem or JSON crates.
pub struct ConsentGate {
    accepted: Option<BTreeSet<String>>,
    yes: bool,
    ask: ConsentAsk,
    sharing: Option<String>,
}

impl ConsentGate {
    /// Creates a new [`ConsentGate`] starting with no remembered recipients.
    pub fn new(yes: bool, ask: ConsentAsk) -> Self {
        Self {
            accepted: None,
            yes,
            ask,
            sharing: None,
        }
    }

    /// Creates a [`ConsentGate`] pre-seeded with previously accepted recipients.
    pub fn with_accepted(accepted: Option<BTreeSet<String>>, yes: bool, ask: ConsentAsk) -> Self {
        Self {
            accepted,
            yes,
            ask,
            sharing: None,
        }
    }

    /// Optional sharing reminder printed immediately after consent is granted.
    pub fn with_sharing(mut self, line: String) -> Self {
        self.sharing = Some(line);
        self
    }

    /// Returns the set of accepted recipients recorded so far.
    pub fn accepted(&self) -> Option<&BTreeSet<String>> {
        self.accepted.as_ref()
    }
}

impl RunnerConsentGate for ConsentGate {
    fn check(
        &mut self,
        recipients: &[String],
        output: &mut dyn FnMut(String),
        idle: &mut dyn FnMut(),
    ) -> Result<(), String> {
        let had_accepted = self.accepted.is_some();
        let new: Vec<&str> = match &self.accepted {
            Some(accepted) => recipients
                .iter()
                .filter(|r| !accepted.contains(r.as_str()))
                .map(String::as_str)
                .collect(),
            None => Vec::new(),
        };
        if had_accepted && new.is_empty() {
            output("consent: accepted on an earlier run for these recipients".into());
            if let Some(line) = &self.sharing {
                output(line.clone());
            }
            return Ok(());
        }
        let whom_buf;
        let whom = if recipients.is_empty() {
            "the brain on this computer; it names no hosted service"
        } else {
            whom_buf = recipients.join(", ");
            whom_buf.as_str()
        };
        if self.yes {
            output(format!("consent: accepted with --yes for {whom}"));
        } else {
            let changed = if had_accepted {
                format!(
                    " The recipients changed since you last accepted: {} is new.",
                    new.join(", ")
                )
            } else {
                String::new()
            };
            let question = format!(
                "Freefall sends your screen, the text you type and the text of the app you use to {whom}, \
                 while this run lasts.{changed} No screen is sent before you accept. \
                 Press Enter to accept, or type n and Enter to stop: "
            );
            let answer = (self.ask)(&question, idle);
            let yes = answer.as_deref().is_some_and(|a| {
                let a = a.trim();
                a.is_empty() || a.eq_ignore_ascii_case("y") || a.eq_ignore_ascii_case("yes")
            });
            if !yes {
                return Err(match answer {
                    None => "no screen sent: Freefall needs your yes before the first frame, and no one could \
                             answer (no terminal). Run it in a terminal, or add --yes to accept the recipients \
                             it names."
                        .into(),
                    Some(_) => "no screen sent: you did not accept".into(),
                });
            }
            output(format!("consent: accepted for {whom}"));
        }
        self.accepted
            .get_or_insert_default()
            .extend(recipients.iter().cloned());
        if let Some(line) = &self.sharing {
            output(line.clone());
        }
        Ok(())
    }
}

/// Hooks supplied by a platform binary or test harness to [`run_with_output`].
pub struct RunHooks {
    /// The app instance `--private NAME` binds to.
    pub target: TargetBinding,
    /// Consent gate invoked before the first frame (`None` for `--fake` runs).
    pub consent: Option<Box<dyn RunnerConsentGate>>,
    /// Owner token of a brain started by this launch (`None` falls back to env).
    pub owner_token: Option<String>,
}

impl RunHooks {
    /// Hooks for a `--fake` run: [`FAKE_TARGET`], no consent prompt, no owner token.
    pub fn fake() -> Self {
        Self {
            target: FAKE_TARGET,
            consent: None,
            owner_token: None,
        }
    }
}

/// Abstract session interface driven by the step runner.
///
/// Implemented by live WebSocket/OS sessions and deterministic in-memory test
/// sessions alike.
pub trait RunnerSession {
    /// Current displays available for Private-mode startup selection.
    fn displays(&self) -> Vec<RunnerDisplayInfo>;

    /// Current top-level windows (topmost first) for Private-mode startup selection.
    fn windows(&self) -> Vec<RunnerWindowInfo>;

    /// Connects (if not already connected) and completes `session.create` /
    /// `session.created` within `timeout`.
    fn start(
        &mut self,
        cfg: &RunnerConfig,
        brain_url: &str,
        timeout: Duration,
    ) -> Result<SessionCreatedMeta, String>;

    /// Reads the brain socket briefly while awaiting user consent so WebSocket
    /// pings are answered without acting on any queued brain events.
    fn keep_alive(&mut self, timeout: Duration);

    /// Captures and sends one frame (and element table if applicable).
    /// Returns `Ok(true)` when a frame was sent, `Ok(false)` when capture was
    /// refused (e.g. hidden Private-mode target).
    fn capture_once(&mut self) -> Result<bool, String>;

    /// Submits the user's `--text` request to the brain.
    fn send_text(&mut self, text: &str) -> Result<(), String>;

    /// Drains local user-input monitor events (double-Esc stop, takeover).
    fn poll_user(&mut self) -> Result<(), String>;

    /// Returns `true` when the user triggered the double-Esc kill switch.
    fn stopped(&self) -> bool;

    /// Pumps the session for at most `timeout`, executing queued commands and
    /// returning the next brain event relevant to task completion.
    fn pump(&mut self, timeout: Duration) -> Result<Option<RunnerBrainEvent>, String>;

    /// Takes and resets the count of successful background actions since the
    /// last call.
    fn take_background_actions(&mut self) -> u8;

    /// Releases any keys or mouse buttons still held by the agent and returns
    /// their names for exit reporting.
    fn release_input(&mut self) -> Vec<String>;

    /// Command outcomes recorded during the session.
    fn results(&self) -> &[CommandOutcome];

    /// Spoken / printed `say` lines emitted by the brain.
    fn said(&self) -> &[String];

    /// Actionable refusal hints collected during Background-mode runs.
    fn refusal_hints(&self) -> Vec<String>;

    /// Drains accumulated session log lines.
    fn drain_log(&mut self) -> Vec<String>;
}

/// Runs a session with default [`RunHooks::fake()`], collecting all output lines.
pub fn run<S: RunnerSession>(
    client_name: &str,
    a: &Args,
    session: &mut S,
) -> Result<Vec<String>, String> {
    run_with(client_name, a, session, RunHooks::fake())
}

/// Runs a session with custom [`RunHooks`], collecting all output lines.
pub fn run_with<S: RunnerSession>(
    client_name: &str,
    a: &Args,
    session: &mut S,
    hooks: RunHooks,
) -> Result<Vec<String>, String> {
    let mut lines = Vec::new();
    run_with_output(client_name, a, session, hooks, |line| lines.push(line))?;
    Ok(lines)
}

/// Runs a full client lifecycle, streaming each line to `output` as it arrives
/// so command results and diagnostics remain visible even on error.
pub fn run_with_output<S: RunnerSession>(
    client_name: &str,
    a: &Args,
    session: &mut S,
    hooks: RunHooks,
    output: impl FnMut(String),
) -> Result<(), String> {
    let start = Instant::now();
    run_with_clock(
        client_name,
        a,
        session,
        hooks,
        output,
        || start.elapsed(),
        owner_token_from_env,
    )
}

/// Fully deterministic variant of [`run_with_output`] with injectable clock
/// and owner-token environment lookup.
pub fn run_with_clock<S: RunnerSession>(
    client_name: &str,
    a: &Args,
    session: &mut S,
    mut hooks: RunHooks,
    mut output: impl FnMut(String),
    mut elapsed: impl FnMut() -> Duration,
    env_owner_token: impl Fn(&str) -> Option<String>,
) -> Result<(), String> {
    // Don't submit a task the client would abandon immediately.
    if a.text.is_some() && a.seconds == 0 {
        return Err(TASK_TIMEOUT.into());
    }
    let mut cfg = RunnerConfig::new(client_name);
    cfg.owner_token = hooks
        .owner_token
        .take()
        .or_else(|| env_owner_token(&a.brain));
    let verified = cfg.owner_token.is_some();
    cfg.mode = a.mode;
    cfg.hide_password_managers = !a.show_password_managers;
    cfg.scope = resolve_capture_scope(
        cfg.platform.as_deref(),
        a.private.as_deref(),
        hooks.target,
        &session.displays(),
        &session.windows(),
    )?;

    let windows_probe = a.fake && a.text.is_none() && cfg.platform.as_deref() == Some("windows");
    let created = session.start(&cfg, &a.brain, START_TIMEOUT)?;

    // Windows Start menu probe prints only the missing-key hint (if any) and
    // sends no frame.
    if windows_probe {
        if let Some(env) = created.missing_key_env.as_deref() {
            output(missing_key_fix(env, cfg.platform.as_deref()));
        }
        return Ok(());
    }

    output(format!(
        "session {} with {}",
        created.session, created.brain
    ));
    if verified {
        output(BRAIN_VERIFIED.into());
    } else {
        output(format!("{NOT_VERIFIED} at {}", a.brain));
    }
    if let Some(disclosure) = created.disclosure_line {
        output(disclosure);
    }

    // Bare launch without --text checks connectivity only and sends no frame.
    let Some(text) = &a.text else {
        output(NO_SCREEN_SENT.into());
        return Ok(());
    };

    // Report a missing model key before the consent prompt and first capture,
    // while letting the run continue so key-free instant commands still work.
    if let Some(env) = created.missing_key_env.as_deref() {
        output(missing_key_fix(env, cfg.platform.as_deref()));
    }

    // Real runs require explicit recipient consent before the first frame.
    if let Some(gate) = hooks.consent.as_deref_mut() {
        let mut recipients = created.recipients;
        if let Some(remote_brain) = brain_recipient(&a.brain)
            && !recipients.contains(&remote_brain)
        {
            recipients.push(remote_brain);
        }
        gate.check(&recipients, &mut output, &mut || {
            session.keep_alive(KEEP_ALIVE_READ)
        })?;
    }

    let sent = session.capture_once()?;
    for line in log_lines("capture", session.drain_log()) {
        output(line);
    }
    if !sent {
        output("first capture sent no frame".into());
    }

    session.send_text(text)?;
    let outcome = wait_for_task(session, Duration::from_secs(a.seconds), &mut elapsed);

    // Always release held input and emit all accumulated output, even on error.
    let released = session.release_input();
    for r in session.results() {
        output(result_line(r));
    }
    for s in session.said() {
        output(format!("say: {s}"));
    }
    if session.stopped() {
        output("stopped: Esc pressed twice".into());
    }
    if !released.is_empty() {
        output(format!("released: {}", released.join(", ")));
    }
    for hint in session.refusal_hints() {
        output(hint);
    }
    for line in log_lines("log", session.drain_log()) {
        output(line);
    }
    outcome
}

/// Drives a session until the task finishes, the user presses Esc twice, the
/// brain refuses/stops the task, or `budget` elapses.
pub fn wait_for_task<S: RunnerSession>(
    session: &mut S,
    budget: Duration,
    mut elapsed: impl FnMut() -> Duration,
) -> Result<(), String> {
    let mut machine = TaskWaitMachine::new(budget);
    loop {
        let now = elapsed();
        if budget.saturating_sub(now).is_zero() {
            return Err(TASK_TIMEOUT.into());
        }
        session.poll_user()?;
        match machine.poll_step(now, session.stopped()) {
            TaskStepAction::Finish(outcome) => return outcome,
            TaskStepAction::Pump(timeout) => {
                let event = session.pump(timeout)?;
                let post_pump_now = elapsed();
                let actions = if session.stopped() || post_pump_now >= budget {
                    0
                } else {
                    session.take_background_actions()
                };
                if let Some(next) =
                    machine.on_pumped(post_pump_now, session.stopped(), event, actions)
                {
                    match next {
                        TaskStepAction::Finish(outcome) => return outcome,
                        TaskStepAction::CaptureFrame => {
                            session.poll_user()?;
                            if session.stopped() {
                                return Ok(());
                            }
                            session.capture_once()?;
                            machine.on_captured(elapsed());
                        }
                        TaskStepAction::Pump(_) => {}
                    }
                }
            }
            TaskStepAction::CaptureFrame => {
                session.poll_user()?;
                if session.stopped() {
                    return Ok(());
                }
                session.capture_once()?;
                machine.on_captured(elapsed());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::rc::Rc;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_string()).collect()
    }

    struct ScriptedEvent {
        at: Duration,
        event: RunnerBrainEvent,
        background_actions: u8,
        stop_after: bool,
    }

    struct MockSession {
        displays: Vec<RunnerDisplayInfo>,
        windows: Vec<RunnerWindowInfo>,
        created: SessionCreatedMeta,
        started_cfg: Option<RunnerConfig>,
        started_url: Option<String>,
        keep_alive_calls: usize,
        held_events_before_yes: Vec<String>,
        sent_texts: Vec<String>,
        capture_returns: VecDeque<bool>,
        capture_times_ms: Vec<u128>,
        clock: Rc<Cell<Duration>>,
        events: VecDeque<ScriptedEvent>,
        pending_bg_actions: u8,
        stopped: bool,
        stop_on_poll_count: Option<usize>,
        poll_calls: usize,
        released: Vec<String>,
        results: Vec<CommandOutcome>,
        said: Vec<String>,
        refusal_hints: Vec<String>,
        log: Vec<String>,
    }

    impl MockSession {
        fn new(clock: Rc<Cell<Duration>>) -> Self {
            Self {
                displays: vec![RunnerDisplayInfo {
                    id: 1,
                    width_pt: 1280.0,
                    height_pt: 800.0,
                    scale: 1.0,
                    origin: [0.0, 0.0],
                }],
                windows: vec![RunnerWindowInfo {
                    owner: FAKE_TARGET,
                    rect: [100.0, 100.0, 400.0, 300.0],
                    on_screen: true,
                }],
                created: SessionCreatedMeta {
                    session: "s_1".into(),
                    brain: "freefall/0.2".into(),
                    missing_key_env: None,
                    disclosure_line: Some("disclosure: Anthropic (planner)".into()),
                    recipients: vec!["Anthropic".into()],
                },
                started_cfg: None,
                started_url: None,
                keep_alive_calls: 0,
                held_events_before_yes: Vec::new(),
                sent_texts: Vec::new(),
                capture_returns: VecDeque::new(),
                capture_times_ms: Vec::new(),
                clock,
                events: VecDeque::new(),
                pending_bg_actions: 0,
                stopped: false,
                stop_on_poll_count: None,
                poll_calls: 0,
                released: Vec::new(),
                results: Vec::new(),
                said: Vec::new(),
                refusal_hints: Vec::new(),
                log: Vec::new(),
            }
        }

        fn push_done(&mut self, at_ms: u64) {
            self.events.push_back(ScriptedEvent {
                at: Duration::from_millis(at_ms),
                event: RunnerBrainEvent::TaskUpdated {
                    task_id: 1,
                    state: "done".into(),
                    title: "test".into(),
                },
                background_actions: 0,
                stop_after: false,
            });
        }
    }

    impl RunnerSession for MockSession {
        fn displays(&self) -> Vec<RunnerDisplayInfo> {
            self.displays.clone()
        }

        fn windows(&self) -> Vec<RunnerWindowInfo> {
            self.windows.clone()
        }

        fn start(
            &mut self,
            cfg: &RunnerConfig,
            brain_url: &str,
            _timeout: Duration,
        ) -> Result<SessionCreatedMeta, String> {
            self.started_cfg = Some(cfg.clone());
            self.started_url = Some(brain_url.to_string());
            Ok(self.created.clone())
        }

        fn keep_alive(&mut self, _timeout: Duration) {
            self.keep_alive_calls += 1;
            self.held_events_before_yes.push("ping".into());
        }

        fn capture_once(&mut self) -> Result<bool, String> {
            let ok = self.capture_returns.pop_front().unwrap_or(true);
            if ok {
                self.capture_times_ms.push(self.clock.get().as_millis());
            }
            Ok(ok)
        }

        fn send_text(&mut self, text: &str) -> Result<(), String> {
            self.sent_texts.push(text.to_string());
            Ok(())
        }

        fn poll_user(&mut self) -> Result<(), String> {
            self.poll_calls += 1;
            if self.stop_on_poll_count == Some(self.poll_calls) {
                self.stopped = true;
            }
            Ok(())
        }

        fn stopped(&self) -> bool {
            self.stopped
        }

        fn pump(&mut self, timeout: Duration) -> Result<Option<RunnerBrainEvent>, String> {
            let until = self.clock.get().saturating_add(timeout);
            if let Some(ev) = self.events.pop_front_if(|e| e.at <= until) {
                self.clock.set(ev.at);
                self.pending_bg_actions = self
                    .pending_bg_actions
                    .saturating_add(ev.background_actions);
                if ev.stop_after {
                    self.stopped = true;
                }
                return Ok(Some(ev.event));
            }
            self.clock.set(until);
            Ok(None)
        }

        fn take_background_actions(&mut self) -> u8 {
            std::mem::take(&mut self.pending_bg_actions)
        }

        fn release_input(&mut self) -> Vec<String> {
            self.released.clone()
        }

        fn results(&self) -> &[CommandOutcome] {
            &self.results
        }

        fn said(&self) -> &[String] {
            &self.said
        }

        fn refusal_hints(&self) -> Vec<String> {
            self.refusal_hints.clone()
        }

        fn drain_log(&mut self) -> Vec<String> {
            std::mem::take(&mut self.log)
        }
    }

    #[test]
    fn log_lines_prefix_each_line_and_count_repeats() {
        let log = [
            "no frame: NoTargetWindow",
            "no frame: NoTargetWindow",
            "brain error x: y",
            "no frame: NoTargetWindow",
        ];
        assert_eq!(
            log_lines("log", log.map(String::from)),
            [
                "log: no frame: NoTargetWindow (x2)",
                "log: brain error x: y",
                "log: no frame: NoTargetWindow",
            ]
        );
        assert!(log_lines("capture", Vec::new()).is_empty());
    }

    #[test]
    fn a_brain_that_serves_another_freefall_is_named_plainly() {
        let mut errs = Vec::new();
        assert_eq!(
            exit_code_with_stderr(Err(ANOTHER_FREEFALL.into()), &mut |e| errs.push(e)),
            ANOTHER_FREEFALL_EXIT
        );
        assert_eq!(
            exit_code_with_stderr(Err("cannot reach the brain: refused".into()), &mut |e| {
                errs.push(e)
            }),
            1
        );
        assert_eq!(exit_code_with_stderr(Ok(()), &mut |e| errs.push(e)), 0);
        assert_eq!(errs.len(), 2);
        assert!(errs[0].starts_with("error: another Freefall is running"));
    }

    #[test]
    fn a_bare_launch_connects_and_sends_no_frame() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        let a = parse_args(&s(&["--brain", DEFAULT_BRAIN_URL])).unwrap();
        let asked = Rc::new(RefCell::new(Vec::<String>::new()));
        let asked_log = asked.clone();
        let gate = ConsentGate::new(
            false,
            Box::new(move |q, _idle| {
                asked_log.borrow_mut().push(q.to_string());
                None
            }),
        );
        let hooks = RunHooks {
            consent: Some(Box::new(gate)),
            ..RunHooks::fake()
        };
        let mut out = Vec::new();
        run_with_clock(
            "test",
            &a,
            &mut session,
            hooks,
            |l| out.push(l),
            || clock.get(),
            |_| None,
        )
        .unwrap();
        assert!(session.capture_times_ms.is_empty(), "{out:?}");
        assert!(session.sent_texts.is_empty());
        assert_eq!(session.started_url.as_deref(), Some(DEFAULT_BRAIN_URL));
        assert!(
            out.iter().any(|l| l == NO_SCREEN_SENT),
            "expected NO_SCREEN_SENT in {out:?}"
        );
        assert!(asked.borrow().is_empty(), "bare launch never asks consent");
    }

    #[test]
    fn windows_fake_probe_emits_only_missing_key_fix() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        session.created.missing_key_env = Some("OPENAI_API_KEY".into());
        let a = parse_args(&s(&["--fake"])).unwrap();
        let mut out = Vec::new();
        run_with_clock(
            "freefall-windows/0.2",
            &a,
            &mut session,
            RunHooks::fake(),
            |l| out.push(l),
            || clock.get(),
            |_| None,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].contains("OPENAI_API_KEY"));
        assert!(out[0].contains("user environment variables"));
        assert!(session.capture_times_ms.is_empty());
    }

    #[test]
    fn a_real_run_names_the_recipients_and_waits_for_a_yes_before_the_first_frame() {
        let args = parse_args(&s(&["--text", "hi", "--seconds", "5"])).unwrap();

        // 1. No terminal answer: no frame, no request.
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        session.push_done(100);
        let asked = Rc::new(RefCell::new(Vec::<String>::new()));
        let asked_log = asked.clone();
        let gate = ConsentGate::new(
            false,
            Box::new(move |q, _idle| {
                asked_log.borrow_mut().push(q.to_string());
                None
            }),
        );
        let err = run_with_clock(
            "test",
            &args,
            &mut session,
            RunHooks {
                consent: Some(Box::new(gate)),
                ..RunHooks::fake()
            },
            |_| {},
            || clock.get(),
            |_| None,
        )
        .unwrap_err();
        assert!(err.starts_with("no screen sent"), "{err}");
        assert!(session.capture_times_ms.is_empty());
        assert!(session.sent_texts.is_empty());
        assert!(asked.borrow()[0].contains("to Anthropic"));

        // 2. Enter accepts: frame and request go out, recipients remembered.
        let remembered = Rc::new(RefCell::new(None::<BTreeSet<String>>));
        let mut session = MockSession::new(clock.clone());
        session.push_done(100);
        let mut gate = ConsentGate::new(false, Box::new(|_q, _idle| Some("\n".into())));
        let mut out = Vec::new();
        {
            let mut recipients = session.created.recipients.clone();
            recipients.extend(brain_recipient(&args.brain));
            gate.check(&recipients, &mut |l| out.push(l), &mut || {})
                .unwrap();
        }
        assert!(out.contains(&"consent: accepted for Anthropic".to_string()));
        *remembered.borrow_mut() = gate.accepted().cloned();

        // 3. Same recipients on the next run: no prompt asked.
        let asked_again = Rc::new(RefCell::new(Vec::<String>::new()));
        let asked_log = asked_again.clone();
        let gate = ConsentGate::with_accepted(
            remembered.borrow().clone(),
            false,
            Box::new(move |q, _idle| {
                asked_log.borrow_mut().push(q.to_string());
                None
            }),
        );
        let mut session = MockSession::new(clock.clone());
        session.push_done(100);
        run_with_clock(
            "test",
            &args,
            &mut session,
            RunHooks {
                consent: Some(Box::new(gate)),
                ..RunHooks::fake()
            },
            |_| {},
            || clock.get(),
            |_| None,
        )
        .unwrap();
        assert_eq!(session.capture_times_ms.len(), 1);
        assert!(asked_again.borrow().is_empty());

        // 4. Adding a new recipient (OpenAI) prompts again; `n` blocks capture.
        let asked_new = Rc::new(RefCell::new(Vec::<String>::new()));
        let asked_log = asked_new.clone();
        let gate = ConsentGate::with_accepted(
            remembered.borrow().clone(),
            false,
            Box::new(move |q, _idle| {
                asked_log.borrow_mut().push(q.to_string());
                Some("n\n".into())
            }),
        );
        let mut session = MockSession::new(clock.clone());
        session.created.recipients = vec!["Anthropic".into(), "OpenAI".into()];
        let err = run_with_clock(
            "test",
            &args,
            &mut session,
            RunHooks {
                consent: Some(Box::new(gate)),
                ..RunHooks::fake()
            },
            |_| {},
            || clock.get(),
            |_| None,
        )
        .unwrap_err();
        assert_eq!(err, "no screen sent: you did not accept");
        assert!(session.capture_times_ms.is_empty());
        assert!(asked_new.borrow()[0].contains("OpenAI is new"));
    }

    #[test]
    fn keepalive_runs_during_a_long_consent_question_without_capturing_before_yes() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        let args = parse_args(&s(&["--text", "hi", "--seconds", "5"])).unwrap();
        let gate = ConsentGate::new(
            false,
            Box::new(|_q, idle| {
                for _ in 0..5 {
                    idle();
                }
                Some("n\n".into())
            }),
        );
        let err = run_with_clock(
            "freefall-windows/0.2",
            &args,
            &mut session,
            RunHooks {
                consent: Some(Box::new(gate)),
                ..RunHooks::fake()
            },
            |_| {},
            || clock.get(),
            |_| None,
        )
        .unwrap_err();
        assert_eq!(err, "no screen sent: you did not accept");
        assert_eq!(session.keep_alive_calls, 5);
        assert_eq!(session.held_events_before_yes.len(), 5);
        assert!(session.capture_times_ms.is_empty());
        assert!(session.sent_texts.is_empty());
    }

    #[test]
    fn a_missing_model_key_is_named_before_the_consent_question_and_the_run_goes_on() {
        for (client, fix) in [
            (
                "freefall-windows/0.2",
                "Missing model key. Set OPENROUTER_API_KEY in your user environment variables",
            ),
            (
                "freefall-linux/0.2",
                "Missing model key. Run export OPENROUTER_API_KEY=<your key>",
            ),
        ] {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let mut session = MockSession::new(clock.clone());
            session.created.missing_key_env = Some("OPENROUTER_API_KEY".into());
            session.push_done(100);
            let a = parse_args(&s(&["--text", "hi", "--seconds", "5"])).unwrap();
            let seen = Rc::new(RefCell::new(Vec::<String>::new()));
            let asked = seen.clone();
            let gate = ConsentGate::new(
                false,
                Box::new(move |_q, _idle| {
                    asked.borrow_mut().push("QUESTION".into());
                    Some("\n".into())
                }),
            );
            let printed = seen.clone();
            run_with_clock(
                client,
                &a,
                &mut session,
                RunHooks {
                    consent: Some(Box::new(gate)),
                    ..RunHooks::fake()
                },
                |l| printed.borrow_mut().push(l),
                || clock.get(),
                |_| None,
            )
            .unwrap();
            let seen = seen.borrow();
            let at = |want: &str| seen.iter().position(|l| l.starts_with(want));
            let fixed = at(fix).unwrap_or_else(|| panic!("{client}: no key fix in {seen:?}"));
            assert!(fixed < at("QUESTION").unwrap(), "{client}: {seen:?}");
            assert_eq!(
                seen.iter()
                    .filter(|l| l.starts_with("Missing model key"))
                    .count(),
                1
            );
            assert_eq!(session.capture_times_ms.len(), 1);
            assert_eq!(session.sent_texts, ["hi"]);
        }
        assert!(!missing_key_fix("A B; rm", Some("linux")).contains("rm"));
        assert!(missing_key_fix("", Some("windows")).contains("the model API key"));
    }

    #[test]
    fn a_dry_run_result_says_nothing_reached_the_app() {
        let mk = |ok: bool, via: Option<&str>, error: Option<&str>| CommandOutcome {
            cmd_id: "c_1".into(),
            ok,
            at: 1.0,
            error: error.map(String::from),
            via: via.map(String::from),
        };
        assert_eq!(
            result_line(&mk(true, Some("dry-run"), None)),
            format!("c_1 ok=true {DRY_RUN_NOTE}")
        );
        assert!(DRY_RUN_NOTE.starts_with("dry run: nothing was typed"));
        assert_eq!(
            result_line(&mk(true, Some("hid-events"), None)),
            "c_1 ok=true "
        );
        assert_eq!(result_line(&mk(true, Some("noop"), None)), "c_1 ok=true ");
        assert_eq!(
            result_line(&mk(false, None, Some("no_frame_mapping"))),
            "c_1 ok=false no_frame_mapping"
        );
    }

    #[test]
    fn yes_and_show_password_managers_are_flags() {
        let a = parse_args(&s(&["--yes", "--show-password-managers"])).unwrap();
        assert!(a.yes);
        assert!(a.show_password_managers);
        let d = parse_args(&s(&[])).unwrap();
        assert!(!d.yes);
        assert!(!d.show_password_managers);
    }

    #[test]
    fn a_refused_request_ends_at_once_with_the_brains_words() {
        let cases = [
            (
                "missing_key",
                "No key for OpenRouter. Run setx OPENROUTER_API_KEY <your key>.",
            ),
            ("dry_run_only", "The demo model only runs in dry run."),
            (
                "bad_config",
                "provider spec 'gemini' needs a model, e.g. gemini:<model>",
            ),
        ];
        for (code, message) in cases {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let mut session = MockSession::new(clock.clone());
            session.events.push_back(ScriptedEvent {
                at: Duration::ZERO,
                event: RunnerBrainEvent::Error {
                    code: code.into(),
                    message: message.into(),
                },
                background_actions: 0,
                stop_after: false,
            });
            let outcome = wait_for_task(&mut session, Duration::from_secs(30), || clock.get());
            assert_eq!(outcome, Err(message.to_string()), "{code}");
        }
    }

    #[test]
    fn refresh_only_while_the_task_is_pending() {
        let check = |states: &[&str], seconds: u64, expected: Result<(), String>, frames: usize| {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let mut session = MockSession::new(clock.clone());
            session.capture_once().unwrap();
            for state in states {
                session.events.push_back(ScriptedEvent {
                    at: Duration::ZERO,
                    event: RunnerBrainEvent::TaskUpdated {
                        task_id: 1,
                        state: (*state).into(),
                        title: "test".into(),
                    },
                    background_actions: 0,
                    stop_after: false,
                });
            }
            let budget = Duration::from_secs(seconds);
            let mut ticks = [0, 1, 1, 1].into_iter().map(Duration::from_secs);
            let outcome = wait_for_task(&mut session, budget, || {
                let t = ticks.next().unwrap_or(budget);
                clock.set(t);
                t
            });
            assert_eq!(outcome, expected);
            assert_eq!(session.capture_times_ms.len(), frames);
        };
        check(&["done"], u64::MAX, Ok(()), 1);
        check(&["stopped"], 2, Err("task stopped".into()), 1);
        check(&["active"], 1, Err(TASK_TIMEOUT.into()), 1);
        check(&["active", "done"], 2, Ok(()), 2);
    }

    fn simulate_frame_times(batches: &[(u64, u8)], done_ms: u64) -> Vec<u128> {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        for &(ms, bg_actions) in batches {
            session.events.push_back(ScriptedEvent {
                at: Duration::from_millis(ms),
                event: RunnerBrainEvent::Other,
                background_actions: bg_actions,
                stop_after: false,
            });
        }
        session.push_done(done_ms);
        session.capture_once().unwrap();
        wait_for_task(&mut session, Duration::from_secs(2), || clock.get()).unwrap();
        session.capture_times_ms
    }

    #[test]
    fn background_refresh_follows_the_last_action_and_keeps_the_regular_check() {
        assert_eq!(simulate_frame_times(&[(50, 1)], 1150), [0, 300, 1000]);
        assert_eq!(
            simulate_frame_times(&[(0, 1), (50, 1)], 1150),
            [0, 550, 1000]
        );
        assert_eq!(simulate_frame_times(&[(50, 2)], 1150), [0, 550, 1000]);
        assert_eq!(simulate_frame_times(&[(850, 1)], 1150), [0, 1100]);
        // Sustained burst cannot starve the regular check, and its final post
        // still gets a repaint if the regular check fires a millisecond later.
        let burst = &[(990, 1), (1190, 1), (1249, 1)];
        assert_eq!(simulate_frame_times(burst, 1800), [0, 1250, 1749]);
    }

    #[test]
    fn no_extra_frame_for_finished_or_zero_action_batches() {
        assert_eq!(simulate_frame_times(&[(0, 1)], 250), [0]);
        assert_eq!(simulate_frame_times(&[(0, 0)], 1100), [0, 1000]);
    }

    #[test]
    fn linux_and_windows_start_private_mode_on_the_apps_display() {
        assert!(picks_private_display(platform_of("freefall-linux/0.2.0")));
        assert!(picks_private_display(platform_of("freefall-windows/0.2.0")));
        assert!(picks_private_display(platform_of(
            "skystrike-windows/0.4.0"
        )));
        assert!(!picks_private_display(platform_of("freefall-macos/0.2.0")));
        assert!(!picks_private_display(None));
    }

    #[test]
    fn linux_private_mode_starts_on_display_one_while_no_window_is_painted() {
        let app = TargetBinding {
            pid: 4242,
            start_time: 7,
        };
        let display = |id, x| RunnerDisplayInfo {
            id,
            width_pt: 1280.0,
            height_pt: 800.0,
            scale: 1.0,
            origin: [x, 0.0],
        };
        let displays = [display(1, 0.0), display(2, 1280.0)];
        let on_second = [1400.0, 50.0, 400.0, 300.0];
        let unpainted = [RunnerWindowInfo {
            owner: app,
            rect: on_second,
            on_screen: false,
        }];
        assert_eq!(
            startup_private_display(Some("linux"), app, &displays, &unpainted),
            Some(1)
        );
        assert_eq!(
            startup_private_display(Some("linux"), app, &displays, &[]),
            Some(1)
        );
        assert_eq!(
            startup_private_display(Some("windows"), app, &displays, &unpainted),
            None
        );
        let painted = [RunnerWindowInfo {
            owner: app,
            rect: on_second,
            on_screen: true,
        }];
        assert_eq!(
            startup_private_display(Some("linux"), app, &displays, &painted),
            Some(2)
        );
        assert_eq!(
            startup_private_display(Some("windows"), app, &displays, &painted),
            Some(2)
        );
    }

    #[test]
    fn a_repeated_text_or_private_is_refused_not_dropped() {
        let err = parse_args(&s(&["--text", "Open Notepad", "--text", "Type hello"])).unwrap_err();
        assert_eq!(err, REPEATED_TEXT);
        assert!(err.contains("numbered list"));
        assert_eq!(
            parse_args(&s(&["--text", "a", "--text"])).unwrap_err(),
            REPEATED_TEXT
        );
        let err = parse_args(&s(&[
            "--private",
            "notepad",
            "--mode",
            "background",
            "--private",
            "calc",
        ]))
        .unwrap_err();
        assert_eq!(err, REPEATED_PRIVATE);
        let a = parse_args(&s(&["--text", "Open Notepad", "--private", "notepad"])).unwrap();
        assert_eq!(
            (a.text.as_deref(), a.private.as_deref()),
            (Some("Open Notepad"), Some("notepad"))
        );
    }

    #[test]
    fn dry_run_is_the_default_and_drive_is_refused() {
        let a = parse_args(&s(&["--fake", "--text", "hi"])).unwrap();
        assert_eq!(
            (a.mode, a.fake, a.brain.as_str()),
            (AgentMode::DryRun, true, DEFAULT_BRAIN_URL)
        );
        assert!(parse_args(&s(&["--text", "  "])).is_err());
        assert!(parse_args(&s(&["--mode", "drive"])).is_err());
        let bg_err = parse_args(&s(&["--mode", "background"])).unwrap_err();
        assert!(bg_err.contains("--private"));
        for mode in ["dry-run", "guide"] {
            assert!(parse_args(&s(&["--mode", mode])).is_ok());
        }
        assert!(parse_args(&s(&["--mode"])).is_err());
        assert!(parse_args(&s(&["--bogus"])).is_err());
        assert_eq!(
            parse_args(&s(&["--mode", "background", "--private", "FixtureApp"]))
                .unwrap()
                .private
                .as_deref(),
            Some("FixtureApp")
        );
    }

    #[test]
    fn zero_seconds_with_text_fails_before_starting_session() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        let a = parse_args(&s(&["--text", "hi", "--seconds", "0"])).unwrap();
        let err = run_with_clock(
            "test",
            &a,
            &mut session,
            RunHooks::fake(),
            |_| {},
            || clock.get(),
            |_| None,
        )
        .unwrap_err();
        assert_eq!(err, TASK_TIMEOUT);
        assert!(session.started_cfg.is_none());
    }

    #[test]
    fn esc_twice_stops_cleanly_and_teardown_reports_everything() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        session.stop_on_poll_count = Some(1);
        session.released = vec!["ctrl".into(), "shift".into()];
        session.said = vec!["Checking Notepad".into()];
        session.results = vec![CommandOutcome {
            cmd_id: "c_1".into(),
            ok: true,
            at: 0.1,
            error: None,
            via: Some("dry-run".into()),
        }];
        session.refusal_hints = vec!["hint: unobstructed window required".into()];
        session.log = vec!["capture refused".into(), "capture refused".into()];
        session.capture_returns = VecDeque::from([false]);

        let a = parse_args(&s(&["--text", "hi", "--seconds", "5"])).unwrap();
        let mut out = Vec::new();
        run_with_clock(
            "test",
            &a,
            &mut session,
            RunHooks {
                owner_token: Some("k".repeat(64)),
                ..RunHooks::fake()
            },
            |l| out.push(l),
            || clock.get(),
            |_| None,
        )
        .unwrap();

        assert!(out.contains(&BRAIN_VERIFIED.to_string()));
        assert!(out.contains(&"capture: capture refused (x2)".to_string()));
        assert!(out.contains(&"first capture sent no frame".to_string()));
        assert!(out.contains(&format!("c_1 ok=true {DRY_RUN_NOTE}")));
        assert!(out.contains(&"say: Checking Notepad".to_string()));
        assert!(out.contains(&"stopped: Esc pressed twice".to_string()));
        assert!(out.contains(&"released: ctrl, shift".to_string()));
        assert!(out.contains(&"hint: unobstructed window required".to_string()));
    }

    #[test]
    fn esc_twice_mid_pump_batch_exits_ok_without_extra_capture() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut session = MockSession::new(clock.clone());
        session.events.push_back(ScriptedEvent {
            at: Duration::from_millis(50),
            event: RunnerBrainEvent::Other,
            background_actions: 2,
            stop_after: true,
        });
        session.capture_once().unwrap();
        let outcome = wait_for_task(&mut session, Duration::from_secs(5), || clock.get());
        assert_eq!(outcome, Ok(()));
        assert!(session.stopped());
        assert_eq!(session.capture_times_ms, [0]);
    }

    #[test]
    fn brain_recipient_and_owner_token_env_helpers() {
        assert_eq!(brain_recipient("ws://127.0.0.1:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://localhost:8765/v1/session"), None);
        assert_eq!(brain_recipient("ws://[::1]:8765/v1/session"), None);
        assert_eq!(
            brain_recipient("wss://brain.example.com:8765/v1/session"),
            Some("the brain at brain.example.com".into())
        );

        let token = "a".repeat(32);
        let env = |k: &str| match k {
            OWNER_TOKEN_ENV => Some(token.clone()),
            OWNER_BRAIN_ENV => Some(DEFAULT_BRAIN_URL.to_string()),
            _ => None,
        };
        assert_eq!(
            owner_token_from_env_with(DEFAULT_BRAIN_URL, env),
            Some(token.clone())
        );
        assert_eq!(
            owner_token_from_env_with("ws://127.0.0.1:9999/v1/session", env),
            None
        );
    }

    #[test]
    fn cli_args_from_prints_usage_with_code_zero_and_errors_with_code_two() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            cli_args_from(
                &s(&["--help"]),
                &mut |m| out.push(m.to_string()),
                &mut |m| err.push(m.to_string())
            ),
            Err(0)
        );
        assert_eq!(out, [USAGE]);
        assert!(err.is_empty());

        out.clear();
        assert_eq!(
            cli_args_from(
                &s(&["--bogus"]),
                &mut |m| out.push(m.to_string()),
                &mut |m| err.push(m.to_string())
            ),
            Err(2)
        );
        assert!(out.is_empty());
        assert_eq!(err.len(), 1);
        assert!(err[0].contains("unknown argument --bogus"));
    }

    #[test]
    fn step_by_step_task_wait_machine_transitions() {
        let mut m = TaskWaitMachine::new(Duration::from_secs(2));
        assert_eq!(
            m.poll_step(Duration::ZERO, false),
            TaskStepAction::Pump(MAX_PUMP_SLICE)
        );
        // Single action at 50 ms schedules a 250 ms repaint at 300 ms.
        assert_eq!(m.on_pumped(Duration::from_millis(50), false, None, 1), None);
        assert_eq!(m.cadence().due(), Duration::from_millis(300));
        assert_eq!(
            m.poll_step(Duration::from_millis(250), false),
            TaskStepAction::Pump(Duration::from_millis(50))
        );
        assert_eq!(
            m.on_pumped(Duration::from_millis(300), false, None, 0),
            Some(TaskStepAction::CaptureFrame)
        );
        m.on_captured(Duration::from_millis(300));
        assert_eq!(m.cadence().last_frame(), Duration::from_millis(300));
        assert_eq!(m.cadence().due(), Duration::from_secs(1));
        assert_eq!(
            m.on_pumped(
                Duration::from_millis(400),
                false,
                Some(RunnerBrainEvent::TaskUpdated {
                    task_id: 1,
                    state: "done".into(),
                    title: "ok".into(),
                }),
                0
            ),
            Some(TaskStepAction::Finish(Ok(())))
        );
    }
}
