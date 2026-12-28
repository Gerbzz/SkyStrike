//! Freefall-derived update lifecycle controller, install-gate evaluator, rollback state store,
//! and PWDS 2026 Dark-Studio / Light `egui` update UI components.
//!
//! Clean-room pure-Rust port of Freefall's `UpdateController.swift` (paired with the
//! `UpdateInstall` health/rollback state contract and [`skystrike_core::ff_update_check`]):
//! - Two-step user-confirmed update flow:
//!   1. Check (`Check for Updates…` or opt-in daily check, off by default), then
//!      `"{App} X is available (you have Y). Download?"`
//!   2. Download with live menu/banner progress, stage & verify signature/bundle, then
//!      `"Ready. Restart and install?"`
//! - Never restarts while a task is running, a microphone is open, a confirmation is on screen,
//!   typed input is pending, or a command batch / held key is unfinished.
//! - Tracks post-update launches and brain health in `<profile>/update-state.json`; one healthy
//!   brain confirms the update, while two consecutive brain failures offer a guarded rollback.
//! - Enforces `safe_default` keyboard protection on unsolicited `"Restart"` and `"Go back"`
//!   dialogs so a stray `Return` or `Space` always selects `"Later"` / `"Keep"`.
//!
//! All network, filesystem-install, process-relaunch, and URL-open side effects are emitted as
//! typed [`UpdateCommand`] values so the controller and `egui` widgets remain deterministic and
//! headlessly testable.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use egui::{
    Align, Align2, Color32, CornerRadius, Id, Key, Layout, Margin, Order, ProgressBar, RichText,
    Stroke, Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use skystrike_core::ff_update_check::{
    CheckTrigger, InstallGate, LAUNCH_CHECK_DELAY_SECS, NextAction, UNREADABLE_ANSWER, UpdateOffer,
    UpdateOutcome, install_gate, next_action, should_check,
};

use crate::ff_activity::ActivityBuddyState;
use crate::theme::{Palette, font_body, font_semibold, palette};

/// Default product name used in menu items, passive banners, and confirmation dialogs.
pub const DEFAULT_APP_NAME: &str = "SkyStrike";

/// Environment variable overriding the update profile folder (primary SkyStrike name).
pub const UPDATE_PROFILE_ENV: &str = "SKYSTRIKE_UPDATE_PROFILE";

/// Compatibility environment variable overriding the update profile folder (Freefall name).
pub const FREEFALL_UPDATE_PROFILE_ENV: &str = "FREEFALL_UPDATE_PROFILE";

/// Hourly interval (seconds) between background ticks that evaluate the 24-hour daily check.
pub const DAILY_TICK_INTERVAL_SECS: u64 = 3600;

/// Startup grace delay (seconds) before the first automatic daily check tick runs.
pub const STARTUP_TICK_DELAY_SECS: u64 = LAUNCH_CHECK_DELAY_SECS;

/// Consecutive brain start failures on a newly installed build before rollback is offered.
pub const FAILURES_BEFORE_ROLLBACK: u32 = 2;

/// Filename storing post-update version/health metadata inside the update profile directory.
pub const UPDATE_STATE_FILENAME: &str = "update-state.json";

/// Subdirectory inside the update profile where downloads and temporary staging live.
pub const UPDATES_SUBDIR: &str = "Updates";

/// Default error message shown when the update runner / brain executable cannot be located.
pub const DEFAULT_NOT_INSTALLED_MESSAGE: &str =
    "SkyStrike could not find its update helper. Reinstall from the releases page.";

/// Error message shown when macOS App Translocation prevents in-place replacement.
pub const APP_TRANSLOCATION_MESSAGE: &str = "The operating system is running SkyStrike from a \
    temporary translocated copy. Move SkyStrike to your Applications folder, open it from there, \
    then check again.";

/// Path marker identifying a macOS Gatekeeper App Translocation temporary mount.
const APP_TRANSLOCATION_MARKER_POSIX: &str = "/AppTranslocation/";
const APP_TRANSLOCATION_MARKER_WIN: &str = "\\AppTranslocation\\";

// ---------------------------------------------------------------------------
// Configuration & Profile Resolution
// ---------------------------------------------------------------------------

/// Static configuration for an [`UpdateController`] instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateUiConfig {
    /// Human-facing application name interpolated into menu titles and dialogs.
    pub app_name: String,
    /// Path to the currently running application binary or bundle.
    pub app_path: PathBuf,
    /// Current `MAJOR.MINOR.PATCH` version string of the running build.
    pub current_version: String,
    /// Whether the updater runner / helper is available on this installation.
    pub runner_available: bool,
    /// Plain-English message shown if the user clicks "Check for Updates…" while
    /// `runner_available` is `false`.
    pub not_installed_message: String,
}

impl Default for UpdateUiConfig {
    fn default() -> Self {
        Self {
            app_name: DEFAULT_APP_NAME.to_owned(),
            app_path: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("SkyStrike.exe")),
            current_version: env!("CARGO_PKG_VERSION").to_owned(),
            runner_available: true,
            not_installed_message: DEFAULT_NOT_INSTALLED_MESSAGE.to_owned(),
        }
    }
}

impl UpdateUiConfig {
    /// Creates a configuration for a specific app path and version using default SkyStrike copy.
    pub fn new(app_path: impl Into<PathBuf>, current_version: impl Into<String>) -> Self {
        Self {
            app_path: app_path.into(),
            current_version: current_version.into(),
            ..Self::default()
        }
    }

    /// Overrides the displayed application name (e.g. `"SkyStrike"` or `"Freefall"`).
    pub fn with_app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = name.into();
        self
    }

    /// Sets whether the background update runner is available.
    pub fn with_runner_available(mut self, available: bool) -> Self {
        self.runner_available = available;
        self
    }

    /// Overrides the message displayed when the update runner is unavailable.
    pub fn with_not_installed_message(mut self, message: impl Into<String>) -> Self {
        self.not_installed_message = message.into();
        self
    }
}

/// Resolves the update profile directory from the live process environment.
///
/// Honors [`UPDATE_PROFILE_ENV`] (`SKYSTRIKE_UPDATE_PROFILE`) and [`FREEFALL_UPDATE_PROFILE_ENV`]
/// (`FREEFALL_UPDATE_PROFILE`) when set to an absolute path so dev and test runs never touch the
/// user's real profile directory.
pub fn default_profile_dir() -> PathBuf {
    resolve_profile_dir_with(|key| std::env::var(key).ok())
}

/// Pure, testable resolver for the update profile directory accepting an environment lookup.
pub fn resolve_profile_dir_with<F>(env_var: F) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    for key in [UPDATE_PROFILE_ENV, FREEFALL_UPDATE_PROFILE_ENV] {
        if let Some(raw) = env_var(key) {
            let trimmed = raw.trim();
            if is_absolute_profile_path(trimmed) {
                return PathBuf::from(trimmed);
            }
        }
    }

    if let Some(local_app_data) = env_var("LOCALAPPDATA").filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(local_app_data).join(DEFAULT_APP_NAME);
    }
    if let Some(xdg) = env_var("XDG_DATA_HOME").filter(|s| !s.trim().is_empty()) {
        return PathBuf::from(xdg).join(DEFAULT_APP_NAME);
    }
    if let Some(home) = env_var("HOME")
        .or_else(|| env_var("USERPROFILE"))
        .filter(|s| !s.trim().is_empty())
    {
        #[cfg(target_os = "macos")]
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join(DEFAULT_APP_NAME);
        }
        #[cfg(not(target_os = "macos"))]
        {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join(DEFAULT_APP_NAME);
        }
    }

    std::env::temp_dir().join(DEFAULT_APP_NAME)
}

fn is_absolute_profile_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') {
        return false;
    }
    if path.starts_with('/') {
        return true;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    if let Some(rest) = path.strip_prefix(r"\\") {
        let mut parts = rest.split('\\');
        return parts.next().is_some_and(|s| !s.is_empty())
            && parts.next().is_some_and(|s| !s.is_empty());
    }
    false
}

// ---------------------------------------------------------------------------
// Staged Payload & Persistent Post-Install Health / Rollback Store
// ---------------------------------------------------------------------------

/// Verified staged update payload ready to swap in on restart.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedUpdate {
    /// Filesystem location of the staged application or installer payload.
    pub app_path: PathBuf,
    /// Verified `MAJOR.MINOR.PATCH` version of the staged payload.
    pub version: String,
    /// Optional extra notice appended to the `"Ready. Restart and install?"` dialog
    /// (for example, an ad-hoc / unsigned build permission reminder).
    pub note: Option<String>,
    /// Optional Apple Developer Team ID from the signed manifest.
    pub manifest_team_id: Option<String>,
    /// Optional Windows publisher name from the signed manifest.
    pub publisher: Option<String>,
}

/// Persisted post-install state saved in `<profile>/update-state.json`.
///
/// Mirrors Freefall's `UpdateInstall.State`: tracks which version replaced which, how many times
/// the new build launched, how many times its brain failed to start, and whether one healthy
/// start has confirmed the update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledUpdateState {
    pub from_version: String,
    pub to_version: String,
    pub app_path: PathBuf,
    pub previous_path: PathBuf,
    #[serde(default)]
    pub launches: u32,
    #[serde(default)]
    pub brain_failures: u32,
    #[serde(default)]
    pub healthy: bool,
}

impl InstalledUpdateState {
    /// Creates an initial unconfirmed post-install state record.
    pub fn new(
        from_version: impl Into<String>,
        to_version: impl Into<String>,
        app_path: impl Into<PathBuf>,
        previous_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            from_version: from_version.into(),
            to_version: to_version.into(),
            app_path: app_path.into(),
            previous_path: previous_path.into(),
            launches: 0,
            brain_failures: 0,
            healthy: false,
        }
    }
}

/// Outcome of recording a brain startup health signal after an update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrainHealthOutcome {
    /// No pending update matches the running version.
    NothingPending,
    /// The updated build has started a healthy brain and is confirmed.
    Confirmed,
    /// Still watching the updated build; `failures` consecutive brain failures recorded so far.
    Watching { failures: u32 },
    /// The updated build's brain failed at least [`FAILURES_BEFORE_ROLLBACK`] times and the
    /// previous version is still on disk: offer rollback to `to_version`.
    OfferRollback { to_version: String },
}

/// Filesystem store backing `<profile>/update-state.json`, `<profile>/Updates`, and rollback
/// health checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInstallStore {
    profile: PathBuf,
    previous_name: String,
}

impl UpdateInstallStore {
    /// Creates a store rooted at `profile`.
    pub fn new(profile: impl Into<PathBuf>) -> Self {
        Self {
            profile: profile.into(),
            previous_name: format!("{DEFAULT_APP_NAME}-previous"),
        }
    }

    /// Creates a store rooted at [`default_profile_dir`].
    pub fn for_default_profile() -> Self {
        Self::new(default_profile_dir())
    }

    /// Overrides the backup directory/file name stored in the profile folder.
    pub fn with_previous_name(mut self, name: impl Into<String>) -> Self {
        self.previous_name = name.into();
        self
    }

    /// Root update profile directory.
    pub fn profile(&self) -> &Path {
        &self.profile
    }

    /// Download and temporary mount/staging directory (`<profile>/Updates`).
    pub fn updates_dir(&self) -> PathBuf {
        self.profile.join(UPDATES_SUBDIR)
    }

    /// Path to `<profile>/update-state.json`.
    pub fn state_path(&self) -> PathBuf {
        self.profile.join(UPDATE_STATE_FILENAME)
    }

    /// Path where the previous application version is preserved for rollback.
    pub fn previous_app_path(&self) -> PathBuf {
        self.profile.join(&self.previous_name)
    }

    /// Ensures `<profile>/Updates` exists.
    pub fn prepare_profile(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.updates_dir())
    }

    /// Loads `<profile>/update-state.json` if present and valid JSON.
    pub fn load_state(&self) -> Option<InstalledUpdateState> {
        let data = std::fs::read(self.state_path()).ok()?;
        serde_json::from_slice(&data).ok()
    }

    /// Writes `state` atomically to `<profile>/update-state.json`.
    pub fn save_state(&self, state: &InstalledUpdateState) -> std::io::Result<()> {
        let target = self.state_path();
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec_pretty(state)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = self.profile.join(format!("{UPDATE_STATE_FILENAME}.tmp"));
        std::fs::write(&tmp, &json)?;
        // Replace target cleanly on both Windows and POSIX.
        if target.exists() {
            let _ = std::fs::remove_file(&target);
        }
        std::fs::rename(&tmp, &target)?;
        Ok(())
    }

    /// Removes `<profile>/update-state.json` if it exists.
    pub fn clear_state(&self) -> std::io::Result<()> {
        let path = self.state_path();
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Increments the launch counter if an unconfirmed update to `current_version` is recorded.
    ///
    /// Returns `true` when the state record was updated.
    pub fn record_launch(&self, current_version: &str) -> bool {
        let Some(mut state) = self.load_state() else {
            return false;
        };
        if state.to_version != current_version || state.healthy {
            return false;
        }
        state.launches = state.launches.saturating_add(1);
        self.save_state(&state).is_ok()
    }

    /// Records whether the brain started cleanly on `current_version`.
    ///
    /// Mirrors `UpdateInstaller.recordBrain(ok:version:)`:
    /// - Builds not installed by the updater (`to_version != current_version`) return
    ///   [`BrainHealthOutcome::NothingPending`].
    /// - Already-confirmed builds always stay [`BrainHealthOutcome::Confirmed`].
    /// - One healthy start confirms the update and clears `brain_failures`.
    /// - [`FAILURES_BEFORE_ROLLBACK`] consecutive failures while `previous_path` exists trigger
    ///   [`BrainHealthOutcome::OfferRollback`].
    pub fn record_brain(&self, ok: bool, current_version: &str) -> BrainHealthOutcome {
        let Some(mut state) = self.load_state() else {
            return BrainHealthOutcome::NothingPending;
        };
        if state.to_version != current_version {
            return BrainHealthOutcome::NothingPending;
        }
        if state.healthy {
            return BrainHealthOutcome::Confirmed;
        }
        if ok {
            state.healthy = true;
            state.brain_failures = 0;
            let _ = self.save_state(&state);
            return BrainHealthOutcome::Confirmed;
        }
        state.brain_failures = state.brain_failures.saturating_add(1);
        let _ = self.save_state(&state);
        if state.brain_failures >= FAILURES_BEFORE_ROLLBACK && state.previous_path.exists() {
            BrainHealthOutcome::OfferRollback {
                to_version: state.from_version,
            }
        } else {
            BrainHealthOutcome::Watching {
                failures: state.brain_failures,
            }
        }
    }

    /// Returns the previous version available for rollback when an unconfirmed update failed
    /// twice in a row and its backup is still present on disk.
    pub fn rollback_version(&self) -> Option<String> {
        let state = self.load_state()?;
        if state.healthy
            || state.brain_failures < FAILURES_BEFORE_ROLLBACK
            || !state.previous_path.exists()
        {
            return None;
        }
        Some(state.from_version)
    }

    /// Removes downloaded artifacts in `<profile>/Updates` and an optional staged payload path.
    pub fn clean_downloads(&self, staged_path: Option<&Path>) {
        let updates = self.updates_dir();
        if updates.exists() {
            let _ = std::fs::remove_dir_all(&updates);
        }
        if let Some(staged) = staged_path {
            if staged.is_dir() {
                let _ = std::fs::remove_dir_all(staged);
            } else if staged.exists() {
                let _ = std::fs::remove_file(staged);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Active-Task Install Gate Snapshot (UpdateController.taskRunning)
// ---------------------------------------------------------------------------

/// Minimal task history record inspected by [`UpdateGateSnapshot`] to determine whether the
/// current brain session has an active task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateTaskRecord {
    pub id: String,
    /// `"<brain_session>/<task_id>"` for tasks from a sessioned brain, or `None` for legacy records.
    pub run: Option<String>,
    /// `"active"`, `"queued"`, `"done"`, `"stopped"`, or `"interrupted"`.
    pub state: String,
}

impl UpdateTaskRecord {
    /// Constructs a task record for install-gate evaluation.
    pub fn new(
        id: impl Into<String>,
        run: Option<impl Into<String>>,
        state: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            run: run.map(Into::into),
            state: state.into(),
        }
    }
}

/// Returns `true` when `tasks` contains an `"active"` task belonging to `brain_session`.
///
/// Mirrors `TaskBook.activeIndex(session:in:)`: an unfinished `"active"` record left behind by an
/// earlier brain session (or a legacy record with `run == None`) never matches the current session.
pub fn has_active_session_task(brain_session: Option<&str>, tasks: &[UpdateTaskRecord]) -> bool {
    let Some(session) = brain_session.filter(|s| !s.is_empty()) else {
        return false;
    };
    tasks.iter().any(|task| {
        task.state == "active"
            && task
                .run
                .as_deref()
                .and_then(|r| r.strip_prefix(session))
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// Snapshot of live session, overlay, and input state checked before any restart (install or
/// rollback).
///
/// Mirrors `UpdateController.taskRunning` and `MenuBarActivity.isActive` in Freefall:
/// - Connected resting states (`Idle`, `Listening` with closed mic, `Paused`, `Done`, `Error`)
///   and disconnected states allow restart.
/// - Active tasks in the current brain session, `Thinking`/`Working`/`Waiting` while connected,
///   an open microphone (push-to-talk or live), an on-screen confirmation prompt, queued pending
///   typed text, or unfinished session input (queued/in-flight command batch or held key/button)
///   all block restart.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateGateSnapshot {
    /// `true` iff the client is currently connected to the brain.
    pub connected: bool,
    /// Current brain session identifier (used to ignore stale active tasks from earlier sessions).
    pub brain_session: Option<String>,
    /// Known task records from the current history book.
    pub tasks: Vec<UpdateTaskRecord>,
    /// Current companion activity label reported by the brain.
    pub buddy_state: ActivityBuddyState,
    /// `true` when push-to-talk listening or Live voice streaming currently has the mic open.
    pub microphone_open: bool,
    /// `true` when a safety confirmation prompt is currently displayed on screen.
    pub confirm_open: bool,
    /// `true` when typed user requests are buffered awaiting brain connection/delivery.
    pub has_pending_text: bool,
    /// `true` when a command batch is queued/in-flight or a key/mouse button is held down.
    pub input_unfinished: bool,
}

impl UpdateGateSnapshot {
    /// Returns `true` when the menu bar activity indicator considers the assistant busy.
    ///
    /// Matches `MenuBarActivity(label: status == .connected ? label : .idle, microphoneOpen: listening || live).isActive`.
    pub fn menu_bar_active(&self) -> bool {
        let effective = if self.connected {
            self.buddy_state
        } else {
            ActivityBuddyState::Idle
        };
        self.microphone_open
            || matches!(
                effective,
                ActivityBuddyState::Thinking
                    | ActivityBuddyState::Working
                    | ActivityBuddyState::Waiting
            )
    }

    /// Returns `true` when anything is currently under way that a restart would cut short.
    pub fn is_task_running(&self) -> bool {
        let active_task =
            self.connected && has_active_session_task(self.brain_session.as_deref(), &self.tasks);
        active_task
            || self.menu_bar_active()
            || self.confirm_open
            || self.has_pending_text
            || self.input_unfinished
    }

    /// Evaluates the core [`InstallGate`] for this snapshot.
    pub fn install_gate(&self) -> InstallGate {
        install_gate(self.is_task_running())
    }
}

// ---------------------------------------------------------------------------
// Update Phase, Dialogs & Commands
// ---------------------------------------------------------------------------

/// Lifecycle phase of the update UI state machine (1:1 port of `UpdateController.Phase`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpdatePhase {
    #[default]
    Idle,
    Checking,
    Available(UpdateOffer),
    Downloading {
        offer: UpdateOffer,
        percent: u8,
    },
    Ready {
        offer: UpdateOffer,
        staged: StagedUpdate,
    },
    Installing,
}

impl UpdatePhase {
    /// Menu item label reflecting the current update phase.
    pub fn menu_title(&self, app_name: &str) -> String {
        match self {
            Self::Idle => "Check for Updates…".to_owned(),
            Self::Checking => "Checking for Updates…".to_owned(),
            Self::Available(offer) => format!("Download {app_name} {}…", offer.version),
            Self::Downloading { offer, percent } => {
                format!("Downloading {app_name} {}… {percent}%", offer.version)
            }
            Self::Ready { offer, .. } => {
                format!("Restart to Install {app_name} {}…", offer.version)
            }
            Self::Installing => "Installing…".to_owned(),
        }
    }

    /// Returns `true` when the menu item should accept clicks.
    pub const fn menu_enabled(&self) -> bool {
        !matches!(
            self,
            Self::Checking | Self::Downloading { .. } | Self::Installing
        )
    }

    /// Concise status pill label for compact HUD badges.
    pub const fn badge_label(&self) -> &'static str {
        match self {
            Self::Idle => "Up to date",
            Self::Checking => "Checking",
            Self::Available(_) => "Update available",
            Self::Downloading { .. } => "Downloading",
            Self::Ready { .. } => "Ready to restart",
            Self::Installing => "Installing",
        }
    }
}

/// Semantic kind of modal dialog presented by [`UpdateController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpdateDialogKind {
    AskToDownload(UpdateOffer),
    AskToRestart {
        offer: UpdateOffer,
        staged: StagedUpdate,
    },
    AskToRollback {
        from_version: String,
        current_version: String,
    },
    Info {
        releases_url: Option<String>,
    },
    Error {
        releases_url: Option<String>,
    },
}

/// Modal alert descriptor matching Freefall's `UpdateController.alert(_:_:buttons:safeDefault:)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateDialog {
    pub title: String,
    pub info: String,
    pub buttons: Vec<String>,
    /// Index of the button triggered by `Return` or `Space`.
    ///
    /// Unsolicited dialogs (`AskToRestart` and `AskToRollback`) set `safe_default = Some(1)`
    /// (`"Later"` / `"Keep"`) so stray keystrokes never restart or roll back the app.
    pub safe_default: Option<usize>,
    pub kind: UpdateDialogKind,
    pub is_error: bool,
}

impl UpdateDialog {
    /// Returns `true` when keyboard `Return`/`Space` must be routed exclusively to `safe_default`
    /// and button 0 requires an explicit pointer click.
    pub fn has_safe_default_guard(&self) -> bool {
        self.safe_default
            .is_some_and(|idx| idx < self.buttons.len())
    }
}

/// User interaction result returned from a rendered [`UpdateDialog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogResponse {
    /// The button at `index` in `dialog.buttons` was activated.
    Button(usize),
    /// The dialog was dismissed via close button or Escape.
    Dismissed,
}

/// Side-effect command emitted by [`UpdateController`] for the host application shell to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCommand {
    /// Run an update check (`update check --json`) on a background worker.
    StartCheck {
        trigger: CheckTrigger,
        current_version: String,
    },
    /// Download the offered update into `target_dir` while streaming byte progress back to
    /// [`UpdateController::on_download_progress`].
    StartDownload {
        offer: UpdateOffer,
        current_version: String,
        target_dir: PathBuf,
    },
    /// Stage and verify the downloaded artifact at `downloaded_path` next to `running_app`, then
    /// delete the temporary downloaded archive once staged.
    StageDownloaded {
        offer: UpdateOffer,
        downloaded_path: PathBuf,
        running_app: PathBuf,
    },
    /// Close the active client session and stop the local brain before replacing the binary.
    CloseSessionAndStopBrain,
    /// Reconnect the session after a failed install or rollback left the running app unchanged.
    ReconnectSession,
    /// Swap `staged` into `running_app`, preserving the previous build and saving state.
    InstallStaged {
        staged: StagedUpdate,
        running_app: PathBuf,
    },
    /// Restore the previous build recorded in `<profile>/update-state.json` into `running_app`.
    RollbackInstall { running_app: PathBuf },
    /// Remove downloaded archives and any leftover staged payload after an error or dismissal.
    CleanDownloads {
        running_app: PathBuf,
        staged_path: Option<PathBuf>,
    },
    /// Spawn a detached relauncher that waits for the current PID to exit, re-opens
    /// `running_app`, and terminates this process.
    RelaunchAndTerminate { running_app: PathBuf },
    /// Open an external HTTPS release or release-notes URL in the user's browser.
    OpenUrl(String),
    /// Persist the Unix timestamp (seconds) of the completed check in user preferences.
    PersistLastCheck(u64),
    /// Refresh the application/tray menu item title, enabled flag, and rollback entry.
    MenuChanged,
}

/// Platform-specific detached relaunch process specification produced by [`relaunch_command_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelaunchCommand {
    pub program: String,
    pub args: Vec<String>,
}

/// Builds the detached relaunch command that waits for `pid` to exit before opening `app_path`.
///
/// Mirrors `UpdateController.relaunch()` so the new build never collides with the outgoing
/// process's brain, locks, or global hotkeys.
pub fn relaunch_command_plan(pid: u32, app_path: &Path) -> RelaunchCommand {
    let app_str = app_path.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        let escaped_path = app_str.replace('\'', "''");
        let script = format!(
            "while (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ \
             Start-Sleep -Milliseconds 200 }}; \
             Start-Process -FilePath '{escaped_path}'"
        );
        RelaunchCommand {
            program: "powershell.exe".to_owned(),
            args: vec![
                "-NoProfile".to_owned(),
                "-NonInteractive".to_owned(),
                "-WindowStyle".to_owned(),
                "Hidden".to_owned(),
                "-Command".to_owned(),
                script,
            ],
        }
    }
    #[cfg(not(windows))]
    {
        #[cfg(target_os = "macos")]
        let launch_cmd = "/usr/bin/open \"$2\"";
        #[cfg(not(target_os = "macos"))]
        let launch_cmd = "\"$2\" >/dev/null 2>&1 &";
        RelaunchCommand {
            program: "/bin/sh".to_owned(),
            args: vec![
                "-c".to_owned(),
                format!("while kill -0 \"$1\" 2>/dev/null; do sleep 0.2; done; {launch_cmd}"),
                "sh".to_owned(),
                pid.to_string(),
                app_str,
            ],
        }
    }
}

/// Formats a byte count using decimal file-size units (`B`, `KB`, `MB`, `GB`), matching
/// Apple's `ByteCountFormatter.string(fromByteCount:countStyle:.file)`.
pub fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1_000.0;
    const MB: f64 = 1_000_000.0;
    const GB: f64 = 1_000_000_000.0;

    let b = bytes as f64;
    if bytes < 1_000 {
        format!("{bytes} B")
    } else if bytes < 1_000_000 {
        let val = b / KB;
        if val >= 100.0 {
            format!("{val:.0} KB")
        } else {
            format!("{val:.1} KB")
        }
    } else if bytes < 1_000_000_000 {
        let val = b / MB;
        format!("{val:.1} MB")
    } else {
        let val = b / GB;
        format!("{val:.2} GB")
    }
}

/// Returns the current Unix epoch timestamp in seconds.
pub fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// UpdateController State Machine
// ---------------------------------------------------------------------------

/// Stateful update controller porting Freefall's `UpdateController.swift`.
///
/// Nothing runs on the network until the user explicitly clicks `"Check for Updates…"` or turns
/// on the daily check setting.
#[derive(Debug, Clone)]
pub struct UpdateController {
    config: UpdateUiConfig,
    store: UpdateInstallStore,
    phase: UpdatePhase,
    last_check_epoch_secs: Option<u64>,
    update_note: Option<String>,
    active_dialog: Option<UpdateDialog>,
    started: bool,
    startup_tick_at_epoch_secs: Option<u64>,
    startup_tick_done: bool,
    last_hourly_tick_epoch_secs: Option<u64>,
    pending_install_staged: Option<StagedUpdate>,
}

impl UpdateController {
    /// Creates a new [`UpdateController`] with `config` and `store`.
    pub fn new(config: UpdateUiConfig, store: UpdateInstallStore) -> Self {
        Self {
            config,
            store,
            phase: UpdatePhase::Idle,
            last_check_epoch_secs: None,
            update_note: None,
            active_dialog: None,
            started: false,
            startup_tick_at_epoch_secs: None,
            startup_tick_done: false,
            last_hourly_tick_epoch_secs: None,
            pending_install_staged: None,
        }
    }

    /// Creates an [`UpdateController`] backed by [`default_profile_dir`].
    pub fn with_default_profile(config: UpdateUiConfig) -> Self {
        Self::new(config, UpdateInstallStore::for_default_profile())
    }

    /// Restores a previously persisted `last_check` timestamp (Unix epoch seconds).
    pub fn with_last_check(mut self, last_check_epoch_secs: Option<u64>) -> Self {
        self.last_check_epoch_secs = last_check_epoch_secs;
        self
    }

    /// Active controller configuration.
    pub fn config(&self) -> &UpdateUiConfig {
        &self.config
    }

    /// Mutable access to controller configuration (e.g. toggling `runner_available`).
    pub fn config_mut(&mut self) -> &mut UpdateUiConfig {
        &mut self.config
    }

    /// Persistent profile/rollback store.
    pub fn store(&self) -> &UpdateInstallStore {
        &self.store
    }

    /// Current update phase.
    pub fn phase(&self) -> &UpdatePhase {
        &self.phase
    }

    /// Last completed update check timestamp (Unix epoch seconds), if any.
    pub const fn last_check_epoch_secs(&self) -> Option<u64> {
        self.last_check_epoch_secs
    }

    /// Sets the persisted last-check timestamp directly (e.g. loaded from user settings).
    pub fn set_last_check_epoch_secs(&mut self, epoch_secs: Option<u64>) {
        self.last_check_epoch_secs = epoch_secs;
    }

    /// Passive banner text set when a daily check discovers a newer release.
    pub fn update_note(&self) -> Option<&str> {
        self.update_note.as_deref()
    }

    /// Clears the passive update banner without discarding the available offer in the menu.
    pub fn clear_update_note(&mut self) {
        self.update_note = None;
    }

    /// Currently active modal dialog, if any.
    pub fn active_dialog(&self) -> Option<&UpdateDialog> {
        self.active_dialog.as_ref()
    }

    /// Returns `true` once [`Self::start`] has been called.
    pub const fn is_started(&self) -> bool {
        self.started
    }

    /// Current menu item title for the application/tray menu.
    pub fn menu_title(&self) -> String {
        self.phase.menu_title(&self.config.app_name)
    }

    /// Whether the update menu item is currently clickable.
    pub const fn menu_enabled(&self) -> bool {
        self.phase.menu_enabled()
    }

    /// Previous version eligible for rollback, if any.
    pub fn rollback_version(&self) -> Option<String> {
        self.store.rollback_version()
    }

    /// Menu title for the rollback menu item when rollback is available.
    pub fn rollback_menu_title(&self) -> Option<String> {
        self.rollback_version()
            .map(|old| format!("Go back to {} {old}…", self.config.app_name))
    }

    /// On launch: counts the launch of a just-installed build and schedules the 30-second startup
    /// tick plus hourly daily-check ticks (which do nothing while `daily_opt_in` is `false`).
    pub fn start(&mut self, now_epoch_secs: u64) -> Vec<UpdateCommand> {
        self.store.record_launch(&self.config.current_version);
        self.started = true;
        self.startup_tick_at_epoch_secs =
            Some(now_epoch_secs.saturating_add(STARTUP_TICK_DELAY_SECS));
        self.startup_tick_done = false;
        self.last_hourly_tick_epoch_secs = Some(now_epoch_secs);
        Vec::new()
    }

    /// Evaluates the startup (30 s) and repeating hourly (3600 s) timers.
    ///
    /// Call periodically from the UI frame loop or a lightweight timer; returns commands only
    /// when a scheduled daily check should fire.
    pub fn poll_timers(&mut self, now_epoch_secs: u64, daily_opt_in: bool) -> Vec<UpdateCommand> {
        if !self.started {
            return Vec::new();
        }
        let mut due = false;
        if !self.startup_tick_done
            && let Some(target) = self.startup_tick_at_epoch_secs
            && now_epoch_secs >= target
        {
            self.startup_tick_done = true;
            due = true;
        }
        if let Some(last_tick) = self.last_hourly_tick_epoch_secs {
            if now_epoch_secs < last_tick
                || now_epoch_secs.saturating_sub(last_tick) >= DAILY_TICK_INTERVAL_SECS
            {
                self.last_hourly_tick_epoch_secs = Some(now_epoch_secs);
                due = true;
            }
        } else {
            self.last_hourly_tick_epoch_secs = Some(now_epoch_secs);
        }

        if due {
            self.daily_tick(now_epoch_secs, daily_opt_in)
        } else {
            Vec::new()
        }
    }

    /// Evaluates whether the opt-in daily check should run now.
    ///
    /// Mirrors `UpdateController.dailyTick()`: does nothing unless `phase == Idle`, `daily_opt_in`
    /// is `true`, and at least [`skystrike_core::ff_update_check::DAILY_CHECK_INTERVAL_SECS`] (24 h)
    /// have elapsed since the last check (or no check has run yet).
    pub fn daily_tick(&mut self, now_epoch_secs: u64, daily_opt_in: bool) -> Vec<UpdateCommand> {
        if self.phase != UpdatePhase::Idle {
            return Vec::new();
        }
        if !should_check(
            CheckTrigger::Daily,
            daily_opt_in,
            self.last_check_epoch_secs,
            now_epoch_secs,
        ) {
            return Vec::new();
        }
        self.check(CheckTrigger::Daily, now_epoch_secs, daily_opt_in)
    }

    /// Handles a click on the update menu item (or passive update banner).
    ///
    /// Mirrors `UpdateController.menuAction()`:
    /// - `Idle` -> starts a manual `User` update check.
    /// - `Available(offer)` -> opens `"Download?"` confirmation dialog.
    /// - `Ready { offer, staged }` -> opens `"Ready. Restart and install?"` confirmation dialog.
    /// - Busy phases (`Checking`, `Downloading`, `Installing`) -> no-op.
    pub fn menu_action(&mut self, now_epoch_secs: u64, daily_opt_in: bool) -> Vec<UpdateCommand> {
        match self.phase.clone() {
            UpdatePhase::Idle => self.check(CheckTrigger::User, now_epoch_secs, daily_opt_in),
            UpdatePhase::Available(offer) => {
                self.ask_to_download(offer);
                Vec::new()
            }
            UpdatePhase::Ready { offer, staged } => {
                self.ask_to_restart(offer, staged);
                Vec::new()
            }
            UpdatePhase::Checking | UpdatePhase::Downloading { .. } | UpdatePhase::Installing => {
                Vec::new()
            }
        }
    }

    /// Handles an explicit user click on the rollback menu item.
    pub fn rollback_action(&mut self) -> Vec<UpdateCommand> {
        self.ask_to_rollback();
        Vec::new()
    }

    /// Initiates a manual or daily update check when permitted by the current phase and schedule.
    pub fn check(
        &mut self,
        trigger: CheckTrigger,
        now_epoch_secs: u64,
        daily_opt_in: bool,
    ) -> Vec<UpdateCommand> {
        if self.phase != UpdatePhase::Idle {
            return Vec::new();
        }
        if !should_check(
            trigger,
            daily_opt_in,
            self.last_check_epoch_secs,
            now_epoch_secs,
        ) {
            return Vec::new();
        }
        if !self.config.runner_available {
            if trigger == CheckTrigger::User {
                let msg = self.config.not_installed_message.clone();
                self.fail(msg, None);
            }
            return Vec::new();
        }

        self.phase = UpdatePhase::Checking;
        vec![
            UpdateCommand::MenuChanged,
            UpdateCommand::StartCheck {
                trigger,
                current_version: self.config.current_version.clone(),
            },
        ]
    }

    /// Processes the completed update-check [`UpdateOutcome`].
    ///
    /// Mirrors `UpdateController.check`'s completion handler and `handle(_:trigger:)`:
    /// persists `last_check`, resets phase to `Idle`, routes via [`next_action`], and refreshes
    /// menu state.
    pub fn on_check_finished(
        &mut self,
        outcome: UpdateOutcome,
        trigger: CheckTrigger,
        now_epoch_secs: u64,
    ) -> Vec<UpdateCommand> {
        self.last_check_epoch_secs = Some(now_epoch_secs);
        self.phase = UpdatePhase::Idle;
        let mut cmds = vec![UpdateCommand::PersistLastCheck(now_epoch_secs)];

        match next_action(&outcome, trigger) {
            NextAction::AskToDownload => {
                if let UpdateOutcome::Available(offer) | UpdateOutcome::Downloaded(offer) = outcome
                {
                    self.phase = UpdatePhase::Available(offer.clone());
                    self.ask_to_download(offer);
                }
            }
            NextAction::NotifyOnly => {
                if let UpdateOutcome::Available(offer) = outcome {
                    self.update_note = Some(format!(
                        "{} {} is available (you have {}).",
                        self.config.app_name, offer.version, offer.current
                    ));
                    self.phase = UpdatePhase::Available(offer);
                }
            }
            NextAction::TellUser(words) => match outcome {
                UpdateOutcome::NoKey { releases_url, .. } => self.tell(words, releases_url),
                UpdateOutcome::Failed { releases_url, .. } => self.fail(words, releases_url),
                _ => self.tell(words, None),
            },
            NextAction::StayQuiet => {}
        }

        cmds.push(UpdateCommand::MenuChanged);
        cmds
    }

    /// Opens the first confirmation dialog (`"{App} X is available (you have Y). Download?"`).
    pub fn ask_to_download(&mut self, offer: UpdateOffer) {
        self.update_note = None;
        let app = &self.config.app_name;
        let title = format!(
            "{app} {} is available (you have {}). Download?",
            offer.version, offer.current
        );
        let size = format_file_size(offer.asset.size);
        let info =
            format!("{size} from GitHub. {app} checks its signature before anything is installed.");
        self.active_dialog = Some(UpdateDialog {
            title,
            info,
            buttons: vec![
                "Download".to_owned(),
                "Later".to_owned(),
                "Release notes".to_owned(),
            ],
            safe_default: None,
            kind: UpdateDialogKind::AskToDownload(offer),
            is_error: false,
        });
    }

    /// Begins downloading `offer` into `<profile>/Updates`.
    pub fn start_download(&mut self, offer: UpdateOffer) -> Vec<UpdateCommand> {
        if !self.config.runner_available {
            let msg = self.config.not_installed_message.clone();
            self.fail(msg, None);
            return Vec::new();
        }
        self.phase = UpdatePhase::Downloading {
            offer: offer.clone(),
            percent: 0,
        };
        vec![
            UpdateCommand::MenuChanged,
            UpdateCommand::StartDownload {
                offer,
                current_version: self.config.current_version.clone(),
                target_dir: self.store.updates_dir(),
            },
        ]
    }

    /// Updates menu/banner progress during an active download.
    ///
    /// Mirrors `Int(done * 100 / max(total, 1))` and only emits [`UpdateCommand::MenuChanged`]
    /// when the integer percentage actually changes.
    pub fn on_download_progress(&mut self, done: u64, total: u64) -> Vec<UpdateCommand> {
        let denom = u128::from(total.max(1));
        let pct = (u128::from(done).saturating_mul(100) / denom).min(100) as u8;
        if let UpdatePhase::Downloading { percent, .. } = &mut self.phase
            && *percent != pct
        {
            *percent = pct;
            return vec![UpdateCommand::MenuChanged];
        }
        Vec::new()
    }

    /// Handles the completion of the download subprocess/request.
    ///
    /// On a verified download with an on-disk path, emits [`UpdateCommand::StageDownloaded`].
    /// Otherwise resets to `Idle` and opens an error dialog with a GitHub releases link when known.
    pub fn on_download_finished(&mut self, outcome: UpdateOutcome) -> Vec<UpdateCommand> {
        let fallback_releases = match &self.phase {
            UpdatePhase::Downloading { offer, .. } | UpdatePhase::Available(offer) => {
                offer.releases_url.clone()
            }
            _ => None,
        };

        match outcome {
            UpdateOutcome::Downloaded(offer) if offer.path.is_some() => {
                let downloaded_path = PathBuf::from(offer.path.as_deref().unwrap_or_default());
                vec![UpdateCommand::StageDownloaded {
                    offer,
                    downloaded_path,
                    running_app: self.config.app_path.clone(),
                }]
            }
            UpdateOutcome::Failed {
                message,
                releases_url,
            } => {
                self.phase = UpdatePhase::Idle;
                self.fail(message, releases_url.or(fallback_releases));
                vec![UpdateCommand::MenuChanged]
            }
            _ => {
                self.phase = UpdatePhase::Idle;
                self.fail(UNREADABLE_ANSWER.to_owned(), fallback_releases);
                vec![UpdateCommand::MenuChanged]
            }
        }
    }

    /// Handles the result of staging and verifying the downloaded payload.
    ///
    /// On success, transitions to [`UpdatePhase::Ready`] and opens the `"Ready. Restart and
    /// install?"` dialog (`safe_default = Some(1)`). On error, resets to `Idle` and shows the
    /// failure dialog.
    pub fn on_stage_finished(
        &mut self,
        offer: UpdateOffer,
        result: Result<StagedUpdate, String>,
    ) -> Vec<UpdateCommand> {
        match result {
            Ok(staged) => {
                self.phase = UpdatePhase::Ready {
                    offer: offer.clone(),
                    staged: staged.clone(),
                };
                self.ask_to_restart(offer, staged);
                vec![UpdateCommand::MenuChanged]
            }
            Err(message) => {
                self.phase = UpdatePhase::Idle;
                self.fail(message, offer.releases_url);
                vec![UpdateCommand::MenuChanged]
            }
        }
    }

    /// Opens the second confirmation dialog (`"Ready. Restart and install?"`) with `safe_default`
    /// pinned to `"Later"` (button index 1).
    pub fn ask_to_restart(&mut self, offer: UpdateOffer, staged: StagedUpdate) {
        let app = &self.config.app_name;
        let mut info = format!(
            "{app} {} is downloaded and verified. {app} quits and opens again.",
            offer.version
        );
        if let Some(note) = staged.note.as_deref().filter(|n| !n.trim().is_empty()) {
            info.push_str("\n\n");
            info.push_str(note);
        }
        self.active_dialog = Some(UpdateDialog {
            title: "Ready. Restart and install?".to_owned(),
            info,
            buttons: vec!["Restart".to_owned(), "Later".to_owned()],
            safe_default: Some(1),
            kind: UpdateDialogKind::AskToRestart { offer, staged },
            is_error: false,
        });
    }

    /// Starts installing `staged` after verifying the active-task gate and App Translocation guard.
    pub fn begin_install(
        &mut self,
        staged: StagedUpdate,
        gate: &UpdateGateSnapshot,
    ) -> Vec<UpdateCommand> {
        if let InstallGate::WaitForTask(why) = gate.install_gate() {
            self.tell(why, None);
            return Vec::new();
        }
        if is_app_translocated(&self.config.app_path) {
            self.fail(APP_TRANSLOCATION_MESSAGE.to_owned(), None);
            return Vec::new();
        }

        self.phase = UpdatePhase::Installing;
        self.pending_install_staged = Some(staged.clone());
        vec![
            UpdateCommand::MenuChanged,
            UpdateCommand::CloseSessionAndStopBrain,
            UpdateCommand::InstallStaged {
                staged,
                running_app: self.config.app_path.clone(),
            },
        ]
    }

    /// Processes the outcome of [`UpdateCommand::InstallStaged`].
    ///
    /// On success, instructs the host to relaunch and terminate. On error, resets to `Idle`,
    /// cleans downloads, reconnects the session (nothing on disk changed), and shows the error.
    pub fn on_install_finished(&mut self, result: Result<(), String>) -> Vec<UpdateCommand> {
        let staged_path = self.pending_install_staged.take().map(|s| s.app_path);
        match result {
            Ok(()) => vec![UpdateCommand::RelaunchAndTerminate {
                running_app: self.config.app_path.clone(),
            }],
            Err(message) => {
                self.phase = UpdatePhase::Idle;
                self.fail(message, None);
                vec![
                    UpdateCommand::MenuChanged,
                    UpdateCommand::CleanDownloads {
                        running_app: self.config.app_path.clone(),
                        staged_path,
                    },
                    UpdateCommand::ReconnectSession,
                ]
            }
        }
    }

    /// Records a brain startup health result for the currently running build.
    ///
    /// If the newly installed build's brain failed twice in a row and a previous version backup
    /// exists, emits [`UpdateCommand::MenuChanged`] and opens the rollback prompt.
    pub fn on_brain_health(&mut self, ok: bool) -> Vec<UpdateCommand> {
        if let BrainHealthOutcome::OfferRollback { to_version } =
            self.store.record_brain(ok, &self.config.current_version)
        {
            self.open_rollback_dialog(to_version);
            return vec![UpdateCommand::MenuChanged];
        }
        Vec::new()
    }

    /// Opens the guarded rollback confirmation dialog if a rollback version is available.
    pub fn ask_to_rollback(&mut self) {
        if let Some(old) = self.store.rollback_version() {
            self.open_rollback_dialog(old);
        }
    }

    fn open_rollback_dialog(&mut self, old: String) {
        let app = &self.config.app_name;
        let current = self.config.current_version.clone();
        self.active_dialog = Some(UpdateDialog {
            title: format!("Go back to {app} {old}?"),
            info: format!(
                "{app} {current}'s brain did not start twice in a row. Going back restores the \
                 version you had before the update."
            ),
            buttons: vec![format!("Go back to {old}"), format!("Keep {current}")],
            safe_default: Some(1),
            kind: UpdateDialogKind::AskToRollback {
                from_version: old,
                current_version: current,
            },
            is_error: false,
        });
    }

    /// Starts rolling back to the previous version after checking the active-task install gate.
    pub fn begin_rollback(&mut self, gate: &UpdateGateSnapshot) -> Vec<UpdateCommand> {
        if self.store.rollback_version().is_none() {
            return Vec::new();
        }
        if let InstallGate::WaitForTask(why) = gate.install_gate() {
            self.tell(why, None);
            return Vec::new();
        }
        vec![
            UpdateCommand::CloseSessionAndStopBrain,
            UpdateCommand::RollbackInstall {
                running_app: self.config.app_path.clone(),
            },
        ]
    }

    /// Processes the outcome of [`UpdateCommand::RollbackInstall`].
    pub fn on_rollback_finished(&mut self, result: Result<(), String>) -> Vec<UpdateCommand> {
        match result {
            Ok(()) => vec![UpdateCommand::RelaunchAndTerminate {
                running_app: self.config.app_path.clone(),
            }],
            Err(message) => {
                self.fail(message, None);
                vec![UpdateCommand::ReconnectSession]
            }
        }
    }

    /// Routes the user's click/dismissal on the currently open [`UpdateDialog`].
    pub fn handle_dialog_response(
        &mut self,
        response: DialogResponse,
        gate: &UpdateGateSnapshot,
    ) -> Vec<UpdateCommand> {
        let Some(dialog) = self.active_dialog.take() else {
            return Vec::new();
        };
        let DialogResponse::Button(idx) = response else {
            return Vec::new();
        };

        match dialog.kind {
            UpdateDialogKind::AskToDownload(offer) => match idx {
                0 => self.start_download(offer),
                2 => offer
                    .notes_url
                    .map(UpdateCommand::OpenUrl)
                    .into_iter()
                    .collect(),
                _ => Vec::new(), // "Later": keeps phase as Available(offer)
            },
            UpdateDialogKind::AskToRestart { staged, .. } => match idx {
                0 => self.begin_install(staged, gate),
                _ => Vec::new(), // "Later": keeps phase as Ready
            },
            UpdateDialogKind::AskToRollback { .. } => match idx {
                0 => self.begin_rollback(gate),
                _ => Vec::new(), // "Keep": no change
            },
            UpdateDialogKind::Info { releases_url } | UpdateDialogKind::Error { releases_url } => {
                if idx == 1 {
                    releases_url
                        .map(UpdateCommand::OpenUrl)
                        .into_iter()
                        .collect()
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Opens an error alert (`"{App} could not update"`), optionally with `"View releases"`.
    pub fn fail(&mut self, words: String, releases_url: Option<String>) {
        let buttons = if releases_url.is_some() {
            vec!["OK".to_owned(), "View releases".to_owned()]
        } else {
            vec!["OK".to_owned()]
        };
        self.active_dialog = Some(UpdateDialog {
            title: format!("{} could not update", self.config.app_name),
            info: words,
            buttons,
            safe_default: None,
            kind: UpdateDialogKind::Error { releases_url },
            is_error: true,
        });
    }

    /// Opens an informational alert, optionally with `"View releases"`.
    pub fn tell(&mut self, words: String, releases_url: Option<String>) {
        let buttons = if releases_url.is_some() {
            vec!["OK".to_owned(), "View releases".to_owned()]
        } else {
            vec!["OK".to_owned()]
        };
        self.active_dialog = Some(UpdateDialog {
            title: words,
            info: String::new(),
            buttons,
            safe_default: None,
            kind: UpdateDialogKind::Info { releases_url },
            is_error: false,
        });
    }
}

/// Returns `true` when `app_path` resides inside a macOS App Translocation mount.
pub fn is_app_translocated(app_path: &Path) -> bool {
    let text = app_path.to_string_lossy();
    text.contains(APP_TRANSLOCATION_MARKER_POSIX) || text.contains(APP_TRANSLOCATION_MARKER_WIN)
}

// ---------------------------------------------------------------------------
// PWDS 2026 Dark-Studio & Light `egui` UI Renderers
// ---------------------------------------------------------------------------

/// Renders the `"Check for Updates…"` menu row (and optional rollback row) using the active
/// `egui` theme palette.
pub fn render_update_menu_items(
    ui: &mut Ui,
    controller: &mut UpdateController,
    now_epoch_secs: u64,
    daily_opt_in: bool,
) -> Vec<UpdateCommand> {
    let p = palette::for_dark(ui.visuals().dark_mode);
    render_update_menu_items_with_palette(ui, controller, now_epoch_secs, daily_opt_in, p)
}

/// Renders the update menu row (and optional rollback row) with an explicit [`Palette`].
pub fn render_update_menu_items_with_palette(
    ui: &mut Ui,
    controller: &mut UpdateController,
    now_epoch_secs: u64,
    daily_opt_in: bool,
    p: &Palette,
) -> Vec<UpdateCommand> {
    let mut cmds = Vec::new();
    let title = controller.menu_title();
    let enabled = controller.menu_enabled();

    let button_color = if enabled { p.text } else { p.weak_text };
    let button = egui::Button::new(
        RichText::new(title)
            .font(font_body(13.5))
            .color(button_color),
    )
    .fill(Color32::TRANSPARENT)
    .stroke(Stroke::NONE);

    if ui.add_enabled(enabled, button).clicked() {
        cmds.extend(controller.menu_action(now_epoch_secs, daily_opt_in));
    }

    if let Some(rollback_title) = controller.rollback_menu_title() {
        let rb_btn = egui::Button::new(
            RichText::new(rollback_title)
                .font(font_body(13.5))
                .color(p.warn_text),
        )
        .fill(Color32::TRANSPARENT)
        .stroke(Stroke::NONE);
        if ui.add(rb_btn).clicked() {
            cmds.extend(controller.rollback_action());
        }
    }

    cmds
}

/// Renders a non-intrusive inline update banner when a daily update note is active, a download is
/// progressing, or a staged update is ready to install.
pub fn render_update_banner(
    ui: &mut Ui,
    controller: &mut UpdateController,
    now_epoch_secs: u64,
    daily_opt_in: bool,
) -> Vec<UpdateCommand> {
    let p = palette::for_dark(ui.visuals().dark_mode);
    render_update_banner_with_palette(ui, controller, now_epoch_secs, daily_opt_in, p)
}

/// Renders the inline update banner with an explicit [`Palette`].
pub fn render_update_banner_with_palette(
    ui: &mut Ui,
    controller: &mut UpdateController,
    now_epoch_secs: u64,
    daily_opt_in: bool,
    p: &Palette,
) -> Vec<UpdateCommand> {
    let mut clear_note = false;
    let mut trigger_menu_action = false;

    match controller.phase() {
        UpdatePhase::Available(_) => {
            if let Some(note) = controller.update_note() {
                egui::Frame::new()
                    .fill(p.surface)
                    .stroke(Stroke::new(1.0, p.accent))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(note).font(font_body(13.0)).color(p.text));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Dismiss")
                                                .font(font_body(12.5))
                                                .color(p.text_secondary),
                                        )
                                        .fill(p.control),
                                    )
                                    .clicked()
                                {
                                    clear_note = true;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Download…")
                                                .font(font_semibold(12.5))
                                                .color(p.accent_ink),
                                        )
                                        .fill(p.accent),
                                    )
                                    .clicked()
                                {
                                    trigger_menu_action = true;
                                }
                            });
                        });
                    });
            }
        }
        UpdatePhase::Downloading { offer, percent } => {
            let percent = *percent;
            egui::Frame::new()
                .fill(p.surface)
                .stroke(Stroke::new(1.0, p.sky_accent))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Downloading {} {}…",
                                    controller.config().app_name,
                                    offer.version
                                ))
                                .font(font_semibold(13.0))
                                .color(p.text),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{percent}%"))
                                        .font(font_semibold(12.5))
                                        .color(p.sky_accent),
                                );
                            });
                        });
                        ui.add_space(4.0);
                        ui.add(
                            ProgressBar::new(f32::from(percent) / 100.0)
                                .desired_height(6.0)
                                .fill(p.sky_accent),
                        );
                    });
                });
        }
        UpdatePhase::Ready { offer, .. } => {
            egui::Frame::new()
                .fill(p.surface)
                .stroke(Stroke::new(1.0, p.ok_dot))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} {} is ready to install.",
                                controller.config().app_name,
                                offer.version
                            ))
                            .font(font_semibold(13.0))
                            .color(p.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Restart…")
                                            .font(font_semibold(12.5))
                                            .color(p.accent_ink),
                                    )
                                    .fill(p.accent),
                                )
                                .clicked()
                            {
                                trigger_menu_action = true;
                            }
                        });
                    });
                });
        }
        _ => {}
    }

    if clear_note {
        controller.clear_update_note();
    }
    if trigger_menu_action {
        controller.menu_action(now_epoch_secs, daily_opt_in)
    } else {
        Vec::new()
    }
}

/// Renders the active modal [`UpdateDialog`] (if any) using the active `egui` theme palette,
/// enforcing `safe_default` keyboard protection on unsolicited restart/rollback dialogs.
pub fn render_update_dialog(
    ctx: &egui::Context,
    controller: &mut UpdateController,
    gate: &UpdateGateSnapshot,
) -> Vec<UpdateCommand> {
    let p = palette::for_dark(ctx.global_style().visuals.dark_mode);
    render_update_dialog_with_palette(ctx, controller, gate, p)
}

/// Renders the active modal [`UpdateDialog`] with an explicit [`Palette`].
pub fn render_update_dialog_with_palette(
    ctx: &egui::Context,
    controller: &mut UpdateController,
    gate: &UpdateGateSnapshot,
    p: &Palette,
) -> Vec<UpdateCommand> {
    let Some(dialog) = controller.active_dialog() else {
        return Vec::new();
    };

    let mut response: Option<DialogResponse> = None;

    // Keyboard routing honors `safe_default`: when present (Restart / Rollback), Return, Space,
    // and Escape all activate the safe non-destructive button (Later / Keep), never button 0.
    ctx.input(|i| {
        if i.key_pressed(Key::Escape) {
            response = Some(match dialog.safe_default {
                Some(safe_idx) if safe_idx < dialog.buttons.len() => {
                    DialogResponse::Button(safe_idx)
                }
                _ => DialogResponse::Dismissed,
            });
        } else if let Some(safe_idx) = dialog.safe_default {
            if safe_idx < dialog.buttons.len()
                && (i.key_pressed(Key::Enter) || i.key_pressed(Key::Space))
            {
                response = Some(DialogResponse::Button(safe_idx));
            }
        } else if i.key_pressed(Key::Enter) && !dialog.buttons.is_empty() {
            response = Some(DialogResponse::Button(0));
        }
    });

    // Subtle modal scrim behind the confirmation card.
    let screen = ctx.content_rect();
    egui::Area::new(Id::new("skystrike-ff-update-dialog-scrim"))
        .fixed_pos(screen.min)
        .order(Order::Foreground)
        .interactable(true)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
            let scrim = if ui.visuals().dark_mode {
                Color32::from_rgba_unmultiplied(6, 8, 13, 168)
            } else {
                Color32::from_rgba_unmultiplied(15, 23, 42, 92)
            };
            ui.painter().rect_filled(rect, 0.0, scrim);
        });

    let card_width = 420.0_f32.min((screen.width() - 32.0).max(260.0));
    let border_color = if dialog.is_error {
        p.error_text
    } else if dialog.safe_default.is_some() {
        p.warn_text
    } else {
        p.border
    };

    egui::Area::new(Id::new("skystrike-ff-update-dialog-card"))
        .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
        .order(Order::Tooltip)
        .movable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(p.surface)
                .stroke(Stroke::new(1.0, border_color))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.set_width(card_width);
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 10.0);

                    let title_color = if dialog.is_error {
                        p.error_text
                    } else {
                        p.text
                    };
                    ui.label(
                        RichText::new(&dialog.title)
                            .font(font_semibold(16.0))
                            .color(title_color),
                    );

                    if !dialog.info.is_empty() {
                        ui.label(
                            RichText::new(&dialog.info)
                                .font(font_body(13.5))
                                .color(p.text_secondary),
                        );
                    }

                    ui.add_space(6.0);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Render buttons right-to-left with button 0 on the right edge as primary
                        // unless `safe_default` highlights the safe option.
                        for (idx, label) in dialog.buttons.iter().enumerate() {
                            let is_safe_default = dialog.safe_default == Some(idx);
                            let is_primary =
                                (dialog.safe_default.is_none() && idx == 0) || is_safe_default;

                            let (fill, fg, stroke) = if is_primary {
                                (p.accent, p.accent_ink, Stroke::NONE)
                            } else {
                                (p.control, p.text, Stroke::new(1.0, p.border))
                            };

                            let btn = egui::Button::new(
                                RichText::new(label)
                                    .font(if is_primary {
                                        font_semibold(13.0)
                                    } else {
                                        font_body(13.0)
                                    })
                                    .color(fg),
                            )
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(8));

                            let btn_resp = ui.add(btn);
                            if btn_resp.clicked() && response.is_none() {
                                response = Some(DialogResponse::Button(idx));
                            }
                        }
                    });
                });
        });

    if let Some(resp) = response {
        controller.handle_dialog_response(resp, gate)
    } else {
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::apply_studio_visuals;
    use egui::{Event, Modifiers, Pos2, RawInput, Rect};
    use skystrike_core::ff_update_check::{
        DAILY_CHECK_INTERVAL_SECS, STOP_TASK_FIRST, UpdateAsset,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

    fn temp_profile(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-ff-update-ui-test-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp profile dir");
        dir
    }

    fn sample_offer(current: &str, version: &str) -> UpdateOffer {
        UpdateOffer {
            current: current.to_owned(),
            version: version.to_owned(),
            tag: format!("v{version}"),
            notes_url: Some(format!(
                "https://github.com/Gerbzz/SkyStrike/releases/tag/v{version}"
            )),
            releases_url: Some("https://github.com/Gerbzz/SkyStrike/releases".to_owned()),
            asset: UpdateAsset {
                name: format!("SkyStrike-{version}-win-x64-Setup.exe"),
                size: 42_500_000,
                sha256: "a".repeat(64),
                team_id: None,
                publisher: Some("SkyStrike".to_owned()),
                download_url: None,
            },
            path: None,
            automatic: true,
        }
    }

    fn sample_staged(version: &str, note: Option<&str>) -> StagedUpdate {
        StagedUpdate {
            app_path: PathBuf::from("/Applications/.SkyStrike-update.app"),
            version: version.to_owned(),
            note: note.map(ToOwned::to_owned),
            manifest_team_id: None,
            publisher: Some("SkyStrike".to_owned()),
        }
    }

    fn make_controller(profile: &Path, current: &str) -> UpdateController {
        let cfg = UpdateUiConfig::new(PathBuf::from("/nonexistent/SkyStrike.exe"), current);
        UpdateController::new(cfg, UpdateInstallStore::new(profile))
    }

    #[test]
    fn daily_check_is_off_by_default_and_waits_24h_when_enabled() {
        let dir = temp_profile("daily");
        let mut ctrl = make_controller(&dir, "0.2.0");

        // Off by default: tick does nothing and records no check.
        assert!(ctrl.daily_tick(10_000, false).is_empty());
        assert_eq!(ctrl.phase(), &UpdatePhase::Idle);
        assert_eq!(ctrl.last_check_epoch_secs(), None);

        // Enabled with no prior check: starts a daily check.
        let cmds = ctrl.daily_tick(10_000, true);
        assert_eq!(ctrl.phase(), &UpdatePhase::Checking);
        assert!(cmds.contains(&UpdateCommand::StartCheck {
            trigger: CheckTrigger::Daily,
            current_version: "0.2.0".to_owned(),
        }));

        // Complete the check as up-to-date: daily stays quiet and persists timestamp.
        let done_cmds = ctrl.on_check_finished(
            UpdateOutcome::UpToDate("SkyStrike is up to date.".to_owned()),
            CheckTrigger::Daily,
            10_005,
        );
        assert!(done_cmds.contains(&UpdateCommand::PersistLastCheck(10_005)));
        assert_eq!(ctrl.phase(), &UpdatePhase::Idle);
        assert!(ctrl.active_dialog().is_none());
        assert_eq!(ctrl.last_check_epoch_secs(), Some(10_005));

        // Checked within the last 24h: tick waits.
        assert!(
            ctrl.daily_tick(10_005 + DAILY_CHECK_INTERVAL_SECS - 1, true)
                .is_empty()
        );
        assert_eq!(ctrl.phase(), &UpdatePhase::Idle);

        // At >= 24h: tick fires again.
        let cmds2 = ctrl.daily_tick(10_005 + DAILY_CHECK_INTERVAL_SECS, true);
        assert_eq!(ctrl.phase(), &UpdatePhase::Checking);
        assert!(cmds2.contains(&UpdateCommand::StartCheck {
            trigger: CheckTrigger::Daily,
            current_version: "0.2.0".to_owned(),
        }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn startup_and_hourly_timer_polling() {
        let dir = temp_profile("timers");
        let mut ctrl = make_controller(&dir, "0.2.0");

        // Before start(), poll_timers does nothing.
        assert!(ctrl.poll_timers(1_000, true).is_empty());

        ctrl.start(1_000);
        assert!(ctrl.is_started());
        // Before 30s startup delay: nothing fires.
        assert!(
            ctrl.poll_timers(1_000 + STARTUP_TICK_DELAY_SECS - 1, true)
                .is_empty()
        );
        // At 30s startup delay: fires daily check when opted in.
        let cmds = ctrl.poll_timers(1_000 + STARTUP_TICK_DELAY_SECS, true);
        assert_eq!(ctrl.phase(), &UpdatePhase::Checking);
        assert!(matches!(
            cmds.last(),
            Some(UpdateCommand::StartCheck {
                trigger: CheckTrigger::Daily,
                ..
            })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn menu_title_and_enabled_follow_every_phase() {
        let offer = sample_offer("0.2.0", "0.3.0");
        let staged = sample_staged("0.3.0", None);

        assert_eq!(
            UpdatePhase::Idle.menu_title("SkyStrike"),
            "Check for Updates…"
        );
        assert!(UpdatePhase::Idle.menu_enabled());

        assert_eq!(
            UpdatePhase::Checking.menu_title("SkyStrike"),
            "Checking for Updates…"
        );
        assert!(!UpdatePhase::Checking.menu_enabled());

        let avail = UpdatePhase::Available(offer.clone());
        assert_eq!(avail.menu_title("SkyStrike"), "Download SkyStrike 0.3.0…");
        assert!(avail.menu_enabled());

        let dl = UpdatePhase::Downloading {
            offer: offer.clone(),
            percent: 42,
        };
        assert_eq!(
            dl.menu_title("SkyStrike"),
            "Downloading SkyStrike 0.3.0… 42%"
        );
        assert!(!dl.menu_enabled());

        let ready = UpdatePhase::Ready { offer, staged };
        assert_eq!(
            ready.menu_title("SkyStrike"),
            "Restart to Install SkyStrike 0.3.0…"
        );
        assert!(ready.menu_enabled());

        assert_eq!(
            UpdatePhase::Installing.menu_title("SkyStrike"),
            "Installing…"
        );
        assert!(!UpdatePhase::Installing.menu_enabled());
    }

    #[test]
    fn install_gate_allows_resting_paused_and_disconnected_sessions() {
        let mut gate = UpdateGateSnapshot {
            connected: true,
            ..Default::default()
        };

        for resting in [
            ActivityBuddyState::Idle,
            ActivityBuddyState::Listening,
            ActivityBuddyState::Paused,
            ActivityBuddyState::Done,
            ActivityBuddyState::Error,
        ] {
            gate.buddy_state = resting;
            assert!(!gate.is_task_running(), "resting state {resting:?} blocked");
            assert_eq!(gate.install_gate(), InstallGate::Ready);
        }

        // Disconnected after a brain failure (e.g. rollback): stale Working label must not block.
        gate.connected = false;
        gate.buddy_state = ActivityBuddyState::Working;
        assert!(!gate.is_task_running());
        assert_eq!(gate.install_gate(), InstallGate::Ready);
    }

    #[test]
    fn install_gate_blocks_active_states_mic_confirm_pending_and_unfinished_input() {
        let resting_states = [
            (true, ActivityBuddyState::Listening),
            (true, ActivityBuddyState::Paused),
            (false, ActivityBuddyState::Working),
        ];

        // Thinking, Working, Waiting while connected block restart.
        for busy in [
            ActivityBuddyState::Thinking,
            ActivityBuddyState::Working,
            ActivityBuddyState::Waiting,
        ] {
            let gate = UpdateGateSnapshot {
                connected: true,
                buddy_state: busy,
                ..Default::default()
            };
            assert!(gate.is_task_running());
            assert_eq!(
                gate.install_gate(),
                InstallGate::WaitForTask(STOP_TASK_FIRST.to_owned())
            );
        }

        // Open microphone blocks restart even while Listening.
        let gate_mic = UpdateGateSnapshot {
            connected: true,
            buddy_state: ActivityBuddyState::Listening,
            microphone_open: true,
            ..Default::default()
        };
        assert!(gate_mic.is_task_running());

        // Stale active tasks from earlier brain sessions (or nil run) are ignored.
        let mut gate_tasks = UpdateGateSnapshot {
            connected: true,
            brain_session: Some("s_now".to_owned()),
            buddy_state: ActivityBuddyState::Listening,
            tasks: vec![
                UpdateTaskRecord::new("old", Some("s_before/3"), "active"),
                UpdateTaskRecord::new("older", None::<String>, "active"),
            ],
            ..Default::default()
        };
        assert!(!gate_tasks.is_task_running());

        // Active task belonging to this session blocks while connected.
        gate_tasks
            .tasks
            .push(UpdateTaskRecord::new("t1", Some("s_now/1"), "active"));
        assert!(gate_tasks.is_task_running());

        // When brain disconnects, even a current-session active task does not block rollback.
        gate_tasks.connected = false;
        gate_tasks.buddy_state = ActivityBuddyState::Working;
        assert!(!gate_tasks.is_task_running());

        // Confirmation on screen, pending text, and unfinished input block in ALL resting states.
        for (connected, buddy_state) in resting_states {
            let confirm_gate = UpdateGateSnapshot {
                connected,
                buddy_state,
                confirm_open: true,
                ..Default::default()
            };
            assert!(confirm_gate.is_task_running());

            let pending_gate = UpdateGateSnapshot {
                connected,
                buddy_state,
                has_pending_text: true,
                ..Default::default()
            };
            assert!(pending_gate.is_task_running());

            let input_gate = UpdateGateSnapshot {
                connected,
                buddy_state,
                input_unfinished: true,
                ..Default::default()
            };
            assert!(input_gate.is_task_running());
        }
    }

    #[test]
    fn full_two_confirmation_update_flow_and_task_gate_retry() {
        let dir = temp_profile("full-flow");
        let mut ctrl = make_controller(&dir, "0.2.0");
        let resting_gate = UpdateGateSnapshot::default();

        // 1. User clicks "Check for Updates…".
        let check_cmds = ctrl.menu_action(100, false);
        assert_eq!(ctrl.phase(), &UpdatePhase::Checking);
        assert!(check_cmds.contains(&UpdateCommand::StartCheck {
            trigger: CheckTrigger::User,
            current_version: "0.2.0".to_owned(),
        }));

        // 2. Newer version found -> opens AskToDownload dialog.
        let offer = sample_offer("0.2.0", "0.3.0");
        ctrl.on_check_finished(
            UpdateOutcome::Available(offer.clone()),
            CheckTrigger::User,
            102,
        );
        assert_eq!(ctrl.phase(), &UpdatePhase::Available(offer.clone()));
        let dlg = ctrl.active_dialog().expect("AskToDownload dialog");
        assert!(dlg.title.contains("0.3.0 is available (you have 0.2.0)"));
        assert!(dlg.info.contains("42.5 MB from GitHub"));
        assert_eq!(dlg.buttons, vec!["Download", "Later", "Release notes"]);
        assert_eq!(dlg.safe_default, None);

        // User clicks "Release notes" -> opens notes URL and stays Available in menu.
        let notes_cmds = ctrl.handle_dialog_response(DialogResponse::Button(2), &resting_gate);
        assert_eq!(
            notes_cmds,
            vec![UpdateCommand::OpenUrl(
                "https://github.com/Gerbzz/SkyStrike/releases/tag/v0.3.0".to_owned()
            )]
        );
        assert_eq!(ctrl.phase(), &UpdatePhase::Available(offer.clone()));

        // Re-open from menu and click "Download".
        ctrl.menu_action(105, false);
        let dl_cmds = ctrl.handle_dialog_response(DialogResponse::Button(0), &resting_gate);
        assert_eq!(
            ctrl.phase(),
            &UpdatePhase::Downloading {
                offer: offer.clone(),
                percent: 0
            }
        );
        assert!(dl_cmds.iter().any(|c| matches!(
            c,
            UpdateCommand::StartDownload {
                current_version,
                ..
            } if current_version == "0.2.0"
        )));

        // Progress updates coalesce duplicate integer percentages.
        assert!(ctrl.on_download_progress(0, 1000).is_empty());
        assert_eq!(
            ctrl.on_download_progress(500, 1000),
            vec![UpdateCommand::MenuChanged]
        );
        assert!(ctrl.on_download_progress(504, 1000).is_empty());
        assert_eq!(ctrl.menu_title(), "Downloading SkyStrike 0.3.0… 50%");

        // Download finishes -> emits StageDownloaded.
        let mut downloaded = offer.clone();
        downloaded.path = Some("/tmp/SkyStrike-0.3.0.exe".to_owned());
        let stage_cmds = ctrl.on_download_finished(UpdateOutcome::Downloaded(downloaded.clone()));
        assert_eq!(
            stage_cmds,
            vec![UpdateCommand::StageDownloaded {
                offer: downloaded.clone(),
                downloaded_path: PathBuf::from("/tmp/SkyStrike-0.3.0.exe"),
                running_app: PathBuf::from("/nonexistent/SkyStrike.exe"),
            }]
        );

        // Staging succeeds -> transitions to Ready and opens guarded AskToRestart dialog.
        let staged = sample_staged("0.3.0", Some("Unsigned preview build."));
        ctrl.on_stage_finished(downloaded, Ok(staged.clone()));
        assert!(matches!(ctrl.phase(), UpdatePhase::Ready { .. }));
        let restart_dlg = ctrl.active_dialog().expect("AskToRestart dialog");
        assert_eq!(restart_dlg.title, "Ready. Restart and install?");
        assert!(restart_dlg.info.contains("Unsigned preview build."));
        assert_eq!(restart_dlg.buttons, vec!["Restart", "Later"]);
        assert_eq!(restart_dlg.safe_default, Some(1));

        // Clicking Restart while a task runs shows STOP_TASK_FIRST and keeps phase Ready.
        let busy_gate = UpdateGateSnapshot {
            connected: true,
            buddy_state: ActivityBuddyState::Working,
            ..Default::default()
        };
        let blocked_cmds = ctrl.handle_dialog_response(DialogResponse::Button(0), &busy_gate);
        assert!(blocked_cmds.is_empty());
        assert!(matches!(ctrl.phase(), UpdatePhase::Ready { .. }));
        assert_eq!(
            ctrl.active_dialog().expect("tell dialog").title,
            STOP_TASK_FIRST
        );
        ctrl.handle_dialog_response(DialogResponse::Button(0), &resting_gate);

        // Re-open from menu when idle and click Restart -> stops brain and installs.
        ctrl.menu_action(120, false);
        let install_cmds = ctrl.handle_dialog_response(DialogResponse::Button(0), &resting_gate);
        assert_eq!(ctrl.phase(), &UpdatePhase::Installing);
        assert_eq!(
            install_cmds,
            vec![
                UpdateCommand::MenuChanged,
                UpdateCommand::CloseSessionAndStopBrain,
                UpdateCommand::InstallStaged {
                    staged,
                    running_app: PathBuf::from("/nonexistent/SkyStrike.exe"),
                },
            ]
        );

        // Install succeeds -> RelaunchAndTerminate.
        let relaunch_cmds = ctrl.on_install_finished(Ok(()));
        assert_eq!(
            relaunch_cmds,
            vec![UpdateCommand::RelaunchAndTerminate {
                running_app: PathBuf::from("/nonexistent/SkyStrike.exe"),
            }]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn daily_check_available_sets_passive_note_without_modal_dialog() {
        let dir = temp_profile("daily-note");
        let mut ctrl = make_controller(&dir, "0.2.0");
        let offer = sample_offer("0.2.0", "0.4.0");

        ctrl.on_check_finished(
            UpdateOutcome::Available(offer.clone()),
            CheckTrigger::Daily,
            500,
        );
        assert_eq!(ctrl.phase(), &UpdatePhase::Available(offer));
        assert!(ctrl.active_dialog().is_none());
        assert_eq!(
            ctrl.update_note(),
            Some("SkyStrike 0.4.0 is available (you have 0.2.0).")
        );

        // Clicking menu clears update_note and opens AskToDownload.
        ctrl.menu_action(510, true);
        assert_eq!(ctrl.update_note(), None);
        assert!(matches!(
            ctrl.active_dialog().map(|d| &d.kind),
            Some(UpdateDialogKind::AskToDownload(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_failure_cleans_downloads_reconnects_and_reports_error() {
        let dir = temp_profile("install-fail");
        let mut ctrl = make_controller(&dir, "0.2.0");
        let staged = sample_staged("0.3.0", None);
        let gate = UpdateGateSnapshot::default();

        let _ = ctrl.begin_install(staged.clone(), &gate);
        assert_eq!(ctrl.phase(), &UpdatePhase::Installing);

        let cmds = ctrl.on_install_finished(Err("permission denied".to_owned()));
        assert_eq!(ctrl.phase(), &UpdatePhase::Idle);
        assert_eq!(
            cmds,
            vec![
                UpdateCommand::MenuChanged,
                UpdateCommand::CleanDownloads {
                    running_app: PathBuf::from("/nonexistent/SkyStrike.exe"),
                    staged_path: Some(staged.app_path),
                },
                UpdateCommand::ReconnectSession,
            ]
        );
        let err = ctrl.active_dialog().expect("error dialog");
        assert!(err.is_error);
        assert_eq!(err.info, "permission denied");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_translocation_and_missing_runner_guards() {
        let dir = temp_profile("guards");

        // Missing runner: daily stays quiet, user gets not_installed_message.
        let mut no_runner = UpdateController::new(
            UpdateUiConfig::new(PathBuf::from("/Apps/SkyStrike.exe"), "0.2.0")
                .with_runner_available(false),
            UpdateInstallStore::new(&dir),
        );
        assert!(no_runner.daily_tick(100, true).is_empty());
        assert!(no_runner.active_dialog().is_none());

        assert!(no_runner.menu_action(100, false).is_empty());
        assert_eq!(
            no_runner
                .active_dialog()
                .expect("missing runner alert")
                .info,
            DEFAULT_NOT_INSTALLED_MESSAGE
        );

        // AppTranslocation blocks in-place install.
        let mut translocated = UpdateController::new(
            UpdateUiConfig::new(
                PathBuf::from("/private/var/folders/xx/AppTranslocation/ABC/d/SkyStrike.app"),
                "0.2.0",
            ),
            UpdateInstallStore::new(&dir),
        );
        let cmds = translocated.begin_install(sample_staged("0.3.0", None), &Default::default());
        assert!(cmds.is_empty());
        assert_eq!(translocated.phase(), &UpdatePhase::Idle);
        assert_eq!(
            translocated
                .active_dialog()
                .expect("translocation err")
                .info,
            APP_TRANSLOCATION_MESSAGE
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brain_health_tracking_confirms_or_offers_guarded_rollback() {
        let dir = temp_profile("rollback");
        let store = UpdateInstallStore::new(&dir);
        let previous_backup = store.previous_app_path();
        std::fs::create_dir_all(&previous_backup).expect("create previous backup");

        let state = InstalledUpdateState::new(
            "0.2.0",
            "0.3.0",
            PathBuf::from("/Apps/SkyStrike.exe"),
            previous_backup,
        );
        store.save_state(&state).expect("save state");

        let mut ctrl = make_controller(&dir, "0.3.0");
        ctrl.start(100);
        assert_eq!(store.load_state().unwrap().launches, 1);

        // 1st brain failure: still watching, no rollback yet.
        assert!(ctrl.on_brain_health(false).is_empty());
        assert_eq!(ctrl.rollback_version(), None);
        assert!(ctrl.active_dialog().is_none());

        // 2nd consecutive failure: offers guarded rollback with safe_default = Some(1) ("Keep").
        let cmds = ctrl.on_brain_health(false);
        assert_eq!(cmds, vec![UpdateCommand::MenuChanged]);
        assert_eq!(ctrl.rollback_version().as_deref(), Some("0.2.0"));
        assert_eq!(
            ctrl.rollback_menu_title().as_deref(),
            Some("Go back to SkyStrike 0.2.0…")
        );
        let rb_dlg = ctrl.active_dialog().expect("rollback dialog");
        assert_eq!(rb_dlg.title, "Go back to SkyStrike 0.2.0?");
        assert_eq!(rb_dlg.buttons, vec!["Go back to 0.2.0", "Keep 0.3.0"]);
        assert_eq!(rb_dlg.safe_default, Some(1));

        // Choosing "Go back to 0.2.0" stops brain and emits RollbackInstall.
        let rb_cmds =
            ctrl.handle_dialog_response(DialogResponse::Button(0), &UpdateGateSnapshot::default());
        assert_eq!(
            rb_cmds,
            vec![
                UpdateCommand::CloseSessionAndStopBrain,
                UpdateCommand::RollbackInstall {
                    running_app: PathBuf::from("/nonexistent/SkyStrike.exe"),
                },
            ]
        );

        // If rollback fails, reconnects session and shows error dialog.
        let fail_cmds = ctrl.on_rollback_finished(Err("disk full".to_owned()));
        assert_eq!(fail_cmds, vec![UpdateCommand::ReconnectSession]);
        assert!(ctrl.active_dialog().expect("rollback fail").is_error);

        // A healthy brain confirms and prevents any future rollback offer.
        let mut confirm_state = store.load_state().unwrap();
        confirm_state.brain_failures = 1;
        store.save_state(&confirm_state).unwrap();
        assert_eq!(
            store.record_brain(true, "0.3.0"),
            BrainHealthOutcome::Confirmed
        );
        assert_eq!(
            store.record_brain(false, "0.3.0"),
            BrainHealthOutcome::Confirmed
        );
        assert_eq!(store.rollback_version(), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_env_resolution_and_file_size_and_relaunch_plan() {
        let custom = resolve_profile_dir_with(|k| {
            if k == UPDATE_PROFILE_ENV {
                Some("C:\\TestProfile\\SkyStrike".to_owned())
            } else {
                None
            }
        });
        assert_eq!(custom, PathBuf::from("C:\\TestProfile\\SkyStrike"));

        // Relative paths in profile override are ignored for safety.
        let fallback = resolve_profile_dir_with(|k| match k {
            UPDATE_PROFILE_ENV => Some("relative/unsafe".to_owned()),
            "LOCALAPPDATA" => Some("C:\\Users\\Test\\AppData\\Local".to_owned()),
            _ => None,
        });
        assert_eq!(
            fallback,
            PathBuf::from("C:\\Users\\Test\\AppData\\Local").join(DEFAULT_APP_NAME)
        );

        assert_eq!(format_file_size(512), "512 B");
        assert_eq!(format_file_size(45_200), "45.2 KB");
        assert_eq!(format_file_size(42_500_000), "42.5 MB");
        assert_eq!(format_file_size(1_250_000_000), "1.25 GB");

        let plan = relaunch_command_plan(4242, Path::new("C:\\Program Files\\SkyStrike\\app.exe"));
        assert!(!plan.program.is_empty());
        assert!(plan.args.iter().any(|a| a.contains("4242")));
    }

    #[test]
    fn egui_safe_default_routes_stray_return_to_later_not_restart() {
        let dir = temp_profile("egui-safe-default");
        let mut ctrl = make_controller(&dir, "0.2.0");
        let offer = sample_offer("0.2.0", "0.3.0");
        let staged = sample_staged("0.3.0", None);
        ctrl.on_stage_finished(offer, Ok(staged));
        assert!(ctrl.active_dialog().is_some());

        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let gate = UpdateGateSnapshot::default();
        let mut emitted = Vec::new();

        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 720.0))),
            events: vec![Event::Key {
                key: Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };

        let mut out = ctx.run_ui(input, |ui| {
            emitted = render_update_dialog(ui.ctx(), &mut ctrl, &gate);
        });
        out.textures_delta.clear();

        // Pressing Enter hit "Later" (safe_default = Some(1)): dialog closed, NO install started!
        assert!(emitted.is_empty());
        assert!(ctrl.active_dialog().is_none());
        assert!(matches!(ctrl.phase(), UpdatePhase::Ready { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn egui_renders_menu_banners_and_dialogs_in_both_themes() {
        let dir = temp_profile("egui-render");
        let mut ctrl = make_controller(&dir, "0.2.0");
        let offer = sample_offer("0.2.0", "0.3.0");
        ctrl.on_check_finished(
            UpdateOutcome::Available(offer.clone()),
            CheckTrigger::Daily,
            200,
        );

        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);
        let gate = UpdateGateSnapshot::default();

        for dark in [true, false] {
            let p = palette::for_dark(dark);
            let mut out = ctx.run_ui(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 720.0))),
                    ..Default::default()
                },
                |ui| {
                    let _ = render_update_menu_items_with_palette(ui, &mut ctrl, 210, true, p);
                    let _ = render_update_banner_with_palette(ui, &mut ctrl, 210, true, p);
                    let _ = render_update_dialog_with_palette(ui.ctx(), &mut ctrl, &gate, p);
                },
            );
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty());
        }

        // Also render Downloading progress banner and AskToDownload dialog.
        ctrl.ask_to_download(offer.clone());
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 720.0))),
                ..Default::default()
            },
            |ui| {
                let _ = render_update_dialog(ui.ctx(), &mut ctrl, &gate);
            },
        );
        out.textures_delta.clear();
        assert!(!out.shapes.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
