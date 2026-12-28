//! On-device speech model manager, Settings > Voice recognition panel, and
//! Onboarding Step 3 (Voice) panel in pure Rust `egui`.
//!
//! Clean-room port of Freefall's `SpeechModel.swift` and `OnboardingVoiceStep.swift`
//! (along with the supporting `LocalSpeechModel`, `SpeechModelState`, and `SpeechInstall`
//! state machine from `FreefallCore/Protocol.swift` and `FreefallCore/SpeechInstall.swift`).
//!
//! # Architecture
//! - [`LocalSpeechModel`], [`SpeechModelState`], and [`SpeechInstall`] form a pure,
//!   deterministic state machine driven by line output from `speech-model` (`status`,
//!   `install`, `remove`). Nothing downloads until the user explicitly picks a model;
//!   progress never moves backwards; a download that exits before `ready` becomes a
//!   failure; cancelling returns the model to `Missing`.
//! - [`SpeechModelsController`] manages one operation at a time (either via a real
//!   background child process with generation-guarded stdout line streaming or via
//!   direct deterministic event feeding for headless tests and async callers).
//! - [`render_speech_recognition_section`] renders the Settings > Voice section
//!   (cloud vs on-device picker + per-model Download/Cancel/Remove/In-use rows).
//! - [`render_onboarding_voice_step`] renders Onboarding Step 3: talk shortcut keycaps,
//!   the grouped speech-to-text card (local models + Cloud row), thin capsule download
//!   progress bar ([`render_speech_progress_bar`]), optional spoken-reply controls gated
//!   by [`VOICE_OUTPUT_ENABLED`], and recorded accessibility metadata ([`SpeechA11yLog`]).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{
    Align, Color32, CornerRadius, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2,
};
use serde::{Deserialize, Serialize};

use crate::theme::{Palette, font_body, font_mono, font_semibold};

/// Recommended default on-device speech model ID (`local_speech.DEFAULT` in the brain).
pub const DEFAULT_SPEECH_MODEL_ID: &str = "parakeet:v3";

/// Mirrors `Freefall.voiceOutput`: spoken replies are disabled in this version so no
/// no-op output-voice switches are shown unless explicitly enabled by config.
pub const VOICE_OUTPUT_ENABLED: bool = false;

/// Height in logical points of the thin capsule progress bar (`OBProgressBar`).
pub const PROGRESS_BAR_HEIGHT: f32 = 6.0;

/// Width in logical points of the Settings > Voice download progress bar.
pub const SETTINGS_PROGRESS_BAR_WIDTH: f32 = 110.0;

/// Width in logical points of the Onboarding Step 3 download progress bar.
pub const ONBOARDING_PROGRESS_BAR_WIDTH: f32 = 180.0;

/// Error shown when `speech-model status` exits non-zero while local speech is available.
pub const STATUS_CHECK_FAILED_MSG: &str = "The brain could not check models on this device.";

/// Fallback error when `speech-model install` emits `error` without details.
pub const DEFAULT_INSTALL_ERROR_MSG: &str = "The speech model could not be installed.";

/// Fallback error when `speech-model remove` fails without an `error <reason>` line.
pub const DEFAULT_REMOVAL_ERROR_MSG: &str = "The speech model could not be removed.";

/// Error shown when an install process ends before reporting `ready` or `error`.
pub const DOWNLOAD_STOPPED_MSG: &str = "The download stopped. Try again.";

// ============================================================================
// Core Catalog & Pure State Machine (Protocol.swift + SpeechInstall.swift)
// ============================================================================

/// Descriptor of an on-device speech-to-text model supported by the brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalSpeechModel {
    /// Wire/CLI `--stt` specification (e.g. `"parakeet:v3"`).
    pub id: &'static str,
    /// Human-readable display name.
    pub name: &'static str,
    /// Approximate download footprint displayed beside the name.
    pub size: &'static str,
    /// One-line description of accuracy, speed, languages, and memory usage.
    pub note: &'static str,
}

impl LocalSpeechModel {
    /// Complete ordered catalog of supported on-device speech models.
    pub const ALL: &'static [LocalSpeechModel] = &[
        LocalSpeechModel {
            id: "parakeet:v3",
            name: "Parakeet v3",
            size: "670 MB",
            note: "Recommended. Accurate and quick, 25 European languages.",
        },
        LocalSpeechModel {
            id: "canary:180m-flash",
            name: "Canary 180M Flash",
            size: "580 MB",
            note: "Fastest, but misses more words. English, French, German or Spanish. Uses your system language by default.",
        },
        LocalSpeechModel {
            id: "whisper:small",
            name: "Whisper Small",
            size: "250 MB",
            note: "Smallest, 99 languages. Fast on CPU; weak on single words.",
        },
        LocalSpeechModel {
            id: "whisper:turbo",
            name: "Whisper Turbo",
            size: "1.1 GB",
            note: "Accurate, 99 languages. Slower on older hardware; uses up to 4 GB of memory.",
        },
    ];

    /// Returns `true` when this entry is the recommended onboarding default.
    pub const fn is_default(&self) -> bool {
        const_str_eq(self.id, DEFAULT_SPEECH_MODEL_ID)
    }

    /// Looks up a catalog model by `--stt` ID (`None` means Cloud or unknown).
    pub fn named(id: &str) -> Option<&'static LocalSpeechModel> {
        Self::ALL.iter().find(|m| m.id == id)
    }

    /// Parses one `speech-model status` output line (`"<spec> ready"` or `"<spec> missing"`).
    pub fn parse_status_line(line: &str) -> Option<(&'static str, SpeechModelState)> {
        let trimmed = trim_line_endings(line);
        let mut parts = trimmed.split(' ').filter(|s| !s.is_empty());
        let id = parts.next()?;
        let state_token = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let model = Self::named(id)?;
        let state = SpeechModelState::parse_line(state_token)?;
        Some((model.id, state))
    }

    /// Formats the size badge shown on Onboarding Step 3 (`"Recommended · 670 MB"` vs `"250 MB"`).
    pub fn onboarding_size_label(&self) -> String {
        if self.is_default() {
            format!("Recommended · {}", self.size)
        } else {
            self.size.to_owned()
        }
    }
}

const fn const_str_eq(a: &str, b: &str) -> bool {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    if a_bytes.len() != b_bytes.len() {
        return false;
    }
    let mut i = 0;
    while i < a_bytes.len() {
        if a_bytes[i] != b_bytes[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn trim_line_endings(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

/// Lifecycle state of one on-device speech model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum SpeechModelState {
    Checking,
    Unavailable,
    Missing,
    Ready,
    Downloading(f64),
    Failed(String),
}

impl SpeechModelState {
    /// Parses one line of `speech-model install` (or the state token of `status`) output.
    pub fn parse_line(line: &str) -> Option<Self> {
        let trimmed = trim_line_endings(line);
        if trimmed.is_empty() {
            return None;
        }
        let (head, rest) = match trimmed.split_once(' ') {
            Some((h, r)) => (h, Some(r)),
            None => (trimmed, None),
        };
        match head {
            "unavailable" => Some(Self::Unavailable),
            "missing" => Some(Self::Missing),
            "ready" => Some(Self::Ready),
            "progress" => {
                let raw = rest?;
                let parsed: f64 = raw.trim().parse().ok()?;
                if !parsed.is_finite() {
                    return None;
                }
                Some(Self::Downloading(parsed.clamp(0.0, 1.0)))
            }
            "error" => {
                let reason = rest.unwrap_or(DEFAULT_INSTALL_ERROR_MSG);
                Some(Self::Failed(reason.to_owned()))
            }
            _ => None,
        }
    }

    /// Explains why `speech-model remove` failed, or returns `None` when removal succeeded.
    ///
    /// When the tool exits non-zero, the last `error <reason>` line wins; otherwise a
    /// generic removal error is returned.
    pub fn removal_error(succeeded: bool, output: &[String]) -> Option<String> {
        if succeeded {
            return None;
        }
        for line in output.iter().rev() {
            let trimmed = trim_line_endings(line);
            if trimmed.starts_with("error ")
                && let Some(Self::Failed(why)) = Self::parse_line(trimmed)
                && !why.is_empty()
            {
                return Some(why);
            }
        }
        Some(DEFAULT_REMOVAL_ERROR_MSG.to_owned())
    }

    /// Returns `true` when the model is verified and ready on disk.
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Returns download progress in `0.0..=1.0` while downloading.
    pub fn download_progress(&self) -> Option<f64> {
        match self {
            Self::Downloading(p) => Some(*p),
            _ => None,
        }
    }

    /// Converts a `0.0..=1.0` progress ratio to an integer percentage `0..=100`.
    pub fn percent_u32(progress: f64) -> u32 {
        if !progress.is_finite() {
            return 0;
        }
        (progress.clamp(0.0, 1.0) * 100.0) as u32
    }
}

/// Pure state machine for the on-device speech model installer (`SpeechInstall.swift`).
///
/// Downloads at most one model at a time, fed by output lines from `speech-model status`
/// and `speech-model install`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeechInstall {
    states: BTreeMap<String, SpeechModelState>,
    working: Option<String>,
}

impl SpeechInstall {
    /// Creates an empty installer state machine (every model starts in `Checking`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an installer preview where every catalog model is reported as `Missing`.
    pub fn with_all_missing() -> Self {
        let mut install = Self::new();
        for model in LocalSpeechModel::ALL {
            install
                .states
                .insert(model.id.to_owned(), SpeechModelState::Missing);
        }
        install
    }

    /// Current state of `id`, defaulting to [`SpeechModelState::Checking`].
    pub fn state(&self, id: &str) -> SpeechModelState {
        self.states
            .get(id)
            .cloned()
            .unwrap_or(SpeechModelState::Checking)
    }

    /// Map of all known model states.
    pub fn states(&self) -> &BTreeMap<String, SpeechModelState> {
        &self.states
    }

    /// The model ID currently downloading, or `None` when idle.
    pub fn working(&self) -> Option<&str> {
        self.working.as_deref()
    }

    /// Catalog IDs currently in [`SpeechModelState::Ready`], in catalog order.
    pub fn installed(&self) -> Vec<&'static str> {
        LocalSpeechModel::ALL
            .iter()
            .filter(|m| self.states.get(m.id) == Some(&SpeechModelState::Ready))
            .map(|m| m.id)
            .collect()
    }

    /// Applies one `speech-model status` line (`"<spec> ready"` or `"<spec> missing"`).
    ///
    /// A model currently downloading keeps its download progress instead of being
    /// overwritten by a status refresh.
    pub fn apply_status_line(&mut self, line: &str) -> bool {
        let Some((id, state)) = LocalSpeechModel::parse_status_line(line) else {
            return false;
        };
        if self.working.as_deref() == Some(id) {
            return false;
        }
        self.states.insert(id.to_owned(), state);
        true
    }

    /// Begins downloading `id`.
    ///
    /// Refused while another model is downloading, for an unknown ID, or when the model
    /// is already [`SpeechModelState::Ready`].
    pub fn begin(&mut self, id: &str) -> bool {
        if self.working.is_some() {
            return false;
        }
        if LocalSpeechModel::named(id).is_none() {
            return false;
        }
        if self.states.get(id) == Some(&SpeechModelState::Ready) {
            return false;
        }
        self.working = Some(id.to_owned());
        self.states
            .insert(id.to_owned(), SpeechModelState::Downloading(0.0));
        true
    }

    /// Applies one `speech-model install` output line for the active download.
    ///
    /// Download progress is strictly monotonic: a smaller ratio than the current one
    /// is ignored.
    pub fn apply_install_line(&mut self, line: &str) -> bool {
        let Some(id) = self.working.as_deref() else {
            return false;
        };
        let Some(next_state) = SpeechModelState::parse_line(line) else {
            return false;
        };
        if let Some(existing) = self.states.get_mut(id) {
            if let (SpeechModelState::Downloading(p), SpeechModelState::Downloading(before)) =
                (&next_state, &*existing)
                && *p < *before
            {
                return false;
            }
            *existing = next_state;
        } else {
            self.states.insert(id.to_owned(), next_state);
        }
        true
    }

    /// Marks the active install tool as finished.
    ///
    /// Returns `Some(id)` when the model reached `Ready`; returns `None` when it failed
    /// (converting any non-terminal state into [`DOWNLOAD_STOPPED_MSG`]).
    pub fn ended(&mut self) -> Option<String> {
        let id = self.working.take()?;
        match self.states.get(&id) {
            Some(SpeechModelState::Ready) => Some(id),
            Some(SpeechModelState::Failed(_)) => None,
            _ => {
                self.states.insert(
                    id,
                    SpeechModelState::Failed(DOWNLOAD_STOPPED_MSG.to_owned()),
                );
                None
            }
        }
    }

    /// Cancels the active download and returns that model to [`SpeechModelState::Missing`].
    pub fn cancel(&mut self) {
        let Some(id) = self.working.take() else {
            return;
        };
        self.states.insert(id, SpeechModelState::Missing);
    }

    /// Marks `id` as removed from disk (ignored if `id` is currently downloading).
    pub fn removed(&mut self, id: &str) {
        if self.working.as_deref() == Some(id) {
            return;
        }
        self.states.insert(id.to_owned(), SpeechModelState::Missing);
    }

    /// Returns `0.0..=1.0` progress if `id` is currently downloading.
    pub fn progress(&self, id: &str) -> Option<f64> {
        self.states.get(id)?.download_progress()
    }
}

// ============================================================================
// Controller & Subprocess Runner (SpeechModel.swift -> SpeechModels)
// ============================================================================

/// Command specification resolved by a [`ToolResolver`] for `speech-model ...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechToolCommand {
    pub executable: String,
    pub arguments: Vec<String>,
}

impl SpeechToolCommand {
    pub fn new(executable: impl Into<String>, arguments: Vec<String>) -> Self {
        Self {
            executable: executable.into(),
            arguments,
        }
    }
}

/// Pluggable factory mapping CLI subcommand args (e.g. `["speech-model", "status"]`)
/// to an executable + arguments.
pub type ToolResolver = Box<dyn Fn(&[String]) -> Result<SpeechToolCommand, String> + Send + Sync>;

/// Operation currently running inside [`SpeechModelsController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechModelOperation {
    Status,
    Install(String),
    Remove(String),
}

/// Completion event emitted when a `speech-model` operation finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechModelCompletion {
    RefreshFinished { ok: bool },
    InstallFinished { id: String, ready: bool },
    RemoveFinished { id: String, removed: bool },
}

#[derive(Debug)]
enum WorkerMessage {
    Line { generation: u64, text: String },
    StdoutClosed { generation: u64 },
}

struct ActiveOperation {
    generation: u64,
    kind: SpeechModelOperation,
    output: Vec<String>,
    stdout_closed: bool,
}

/// Coordinates on-device speech model checks, downloads, and removals one at a time
/// (`SpeechModel.swift` `SpeechModels`).
pub struct SpeechModelsController {
    flow: SpeechInstall,
    available: bool,
    needs_runtime: bool,
    removing: Option<String>,
    removal_errors: BTreeMap<String, String>,
    status_error: Option<String>,
    has_refreshed: bool,
    generation: u64,
    active: Option<ActiveOperation>,
    child: Option<Child>,
    rx: Option<Receiver<WorkerMessage>>,
    tool: Option<ToolResolver>,
}

impl Default for SpeechModelsController {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for SpeechModelsController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeechModelsController")
            .field("flow", &self.flow)
            .field("available", &self.available)
            .field("needs_runtime", &self.needs_runtime)
            .field("removing", &self.removing)
            .field("removal_errors", &self.removal_errors)
            .field("status_error", &self.status_error)
            .field("has_refreshed", &self.has_refreshed)
            .field("generation", &self.generation)
            .field("active", &self.active.as_ref().map(|op| &op.kind))
            .field("has_tool", &self.tool.is_some())
            .finish()
    }
}

impl Drop for SpeechModelsController {
    fn drop(&mut self) {
        self.terminate_child();
    }
}

impl SpeechModelsController {
    /// Creates an idle controller with no tool resolver attached yet.
    pub fn new() -> Self {
        Self {
            flow: SpeechInstall::new(),
            available: true,
            needs_runtime: false,
            removing: None,
            removal_errors: BTreeMap::new(),
            status_error: None,
            has_refreshed: false,
            generation: 0,
            active: None,
            child: None,
            rx: None,
            tool: None,
        }
    }

    /// Creates a controller pre-seeded with a preview [`SpeechInstall`] snapshot.
    pub fn with_preview(preview: SpeechInstall) -> Self {
        let mut controller = Self::new();
        controller.flow = preview;
        controller
    }

    /// Creates a controller with a custom tool resolver.
    pub fn with_tool(tool: ToolResolver) -> Self {
        let mut controller = Self::new();
        controller.tool = Some(tool);
        controller
    }

    /// Replaces the tool resolver used by [`refresh`], [`install`], and [`remove`].
    pub fn set_tool(&mut self, tool: ToolResolver) {
        self.tool = Some(tool);
    }

    /// Underlying pure installer state machine.
    pub fn flow(&self) -> &SpeechInstall {
        &self.flow
    }

    /// Current state of `id`.
    pub fn state(&self, id: &str) -> SpeechModelState {
        self.flow.state(id)
    }

    /// The model currently downloading or being removed, if any.
    pub fn working(&self) -> Option<&str> {
        self.flow.working().or(self.removing.as_deref())
    }

    /// Whether any `speech-model` operation is currently running.
    pub fn is_busy(&self) -> bool {
        self.active.is_some()
    }

    /// Whether the brain environment supports on-device speech models.
    pub fn available(&self) -> bool {
        self.available
    }

    /// Overrides the availability flag (useful for previews and external runners).
    pub fn set_available(&mut self, available: bool) {
        self.available = available;
    }

    /// Whether the brain lacks the optional local-STT runtime extra.
    pub fn needs_runtime(&self) -> bool {
        self.needs_runtime
    }

    /// Overrides the `needs_runtime` flag.
    pub fn set_needs_runtime(&mut self, needs_runtime: bool) {
        self.needs_runtime = needs_runtime;
    }

    /// The model currently being removed, if any.
    pub fn removing(&self) -> Option<&str> {
        self.removing.as_deref()
    }

    /// Error from the last failed removal of `id`, if any.
    pub fn removal_error(&self, id: &str) -> Option<&str> {
        self.removal_errors.get(id).map(String::as_str)
    }

    /// All per-model removal errors.
    pub fn removal_errors(&self) -> &BTreeMap<String, String> {
        &self.removal_errors
    }

    /// Error from the last failed status check, if any.
    pub fn status_error(&self) -> Option<&str> {
        self.status_error.as_deref()
    }

    /// Active operation metadata, if any.
    pub fn active_operation(&self) -> Option<&SpeechModelOperation> {
        self.active.as_ref().map(|op| &op.kind)
    }

    /// Monotonic generation counter incremented whenever an operation starts or cancels.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether an initial refresh has been triggered (prevents repeated on-appear loops).
    pub fn has_refreshed(&self) -> bool {
        self.has_refreshed
    }

    /// Marks the initial on-appear refresh flag.
    pub fn mark_refreshed(&mut self) {
        self.has_refreshed = true;
    }

    // ------------------------------------------------------------------------
    // Pure deterministic event-driven API
    // ------------------------------------------------------------------------

    /// Starts a logical `status` check without spawning a subprocess.
    ///
    /// Returns the active generation token for subsequent [`feed_line`] / [`finish_op`]
    /// calls, or `None` if an operation is already running.
    pub fn begin_refresh_op(&mut self) -> Option<u64> {
        if self.active.is_some() {
            return None;
        }
        self.has_refreshed = true;
        self.status_error = None;
        self.needs_runtime = false;
        Some(self.start_active(SpeechModelOperation::Status))
    }

    /// Starts a logical `install <id>` operation without spawning a subprocess.
    pub fn begin_install_op(&mut self, id: &str) -> Option<u64> {
        if self.active.is_some() || !self.flow.begin(id) {
            return None;
        }
        self.removal_errors.remove(id);
        Some(self.start_active(SpeechModelOperation::Install(id.to_owned())))
    }

    /// Starts a logical `remove <id>` operation without spawning a subprocess.
    pub fn begin_remove_op(&mut self, id: &str) -> Option<u64> {
        if self.active.is_some() || self.working().is_some() {
            return None;
        }
        self.removing = Some(id.to_owned());
        self.removal_errors.remove(id);
        Some(self.start_active(SpeechModelOperation::Remove(id.to_owned())))
    }

    /// Feeds one stdout line from an active operation. Lines from stale/cancelled
    /// generations are ignored.
    pub fn feed_line(&mut self, generation: u64, line: &str) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        if active.generation != generation {
            return;
        }
        let cleaned = trim_line_endings(line);
        match &active.kind {
            SpeechModelOperation::Status => {
                if cleaned == "unavailable" {
                    self.available = false;
                } else if cleaned == "needs-runtime" {
                    self.needs_runtime = true;
                } else if let Some((id, state)) = LocalSpeechModel::parse_status_line(cleaned) {
                    self.available = true;
                    if self.flow.working.as_deref() != Some(id) {
                        self.flow.states.insert(id.to_owned(), state);
                    }
                }
            }
            SpeechModelOperation::Install(_) => {
                self.flow.apply_install_line(cleaned);
            }
            SpeechModelOperation::Remove(_) => {
                active.output.push(cleaned.to_owned());
            }
        }
    }

    /// Completes the active operation for `generation` with exit flag `ok`.
    ///
    /// Stale/cancelled generations return `None` without mutating state.
    pub fn finish_op(&mut self, generation: u64, ok: bool) -> Option<SpeechModelCompletion> {
        if self.active.as_ref().map(|op| op.generation) != Some(generation) {
            return None;
        }
        let op = self.active.take()?;
        self.child = None;
        self.rx = None;

        match op.kind {
            SpeechModelOperation::Status => {
                // Explicit `unavailable` response carries its own guidance; only surface
                // `status_error` when local speech is believed available.
                if !ok && self.available {
                    self.status_error = Some(STATUS_CHECK_FAILED_MSG.to_owned());
                }
                Some(SpeechModelCompletion::RefreshFinished { ok })
            }
            SpeechModelOperation::Install(id) => {
                let ready = self.flow.ended().as_deref() == Some(id.as_str());
                Some(SpeechModelCompletion::InstallFinished { id, ready })
            }
            SpeechModelOperation::Remove(id) => {
                self.removing = None;
                if let Some(why) = SpeechModelState::removal_error(ok, &op.output) {
                    // Files may remain: show why and re-read what is really on disk.
                    self.removal_errors.insert(id.clone(), why);
                    Some(SpeechModelCompletion::RemoveFinished { id, removed: false })
                } else {
                    self.flow.removed(&id);
                    Some(SpeechModelCompletion::RemoveFinished { id, removed: true })
                }
            }
        }
    }

    /// Handles a tool-resolution failure identically to `SpeechModels.run`: marks
    /// `available = false` and finishes the active operation with `ok = false`.
    pub fn fail_tool_launch(&mut self) -> Option<SpeechModelCompletion> {
        let generation = self.active.as_ref()?.generation;
        self.available = false;
        self.finish_op(generation, false)
    }

    // ------------------------------------------------------------------------
    // Subprocess execution API (std::process::Command + non-blocking poll)
    // ------------------------------------------------------------------------

    /// Launches `speech-model status` using the configured [`ToolResolver`].
    ///
    /// Returns `true` when the subprocess started (or `false` if busy or unavailable).
    pub fn refresh(&mut self) -> bool {
        let Some(generation) = self.begin_refresh_op() else {
            return false;
        };
        self.spawn_for_active(generation, &["status"])
    }

    /// Launches `speech-model install <id>` using the configured [`ToolResolver`].
    pub fn install(&mut self, id: &str) -> bool {
        let Some(generation) = self.begin_install_op(id) else {
            return false;
        };
        self.spawn_for_active(generation, &["install", id])
    }

    /// Launches `speech-model remove <id>` using the configured [`ToolResolver`].
    ///
    /// If another operation is already in progress, returns an immediate
    /// `Some(SpeechModelCompletion::RemoveFinished { id, removed: false })` so callers
    /// can keep the model selected (public #594).
    pub fn remove(&mut self, id: &str) -> Option<SpeechModelCompletion> {
        let Some(generation) = self.begin_remove_op(id) else {
            return Some(SpeechModelCompletion::RemoveFinished {
                id: id.to_owned(),
                removed: false,
            });
        };
        if !self.spawn_for_active(generation, &["remove", id]) {
            return Some(SpeechModelCompletion::RemoveFinished {
                id: id.to_owned(),
                removed: false,
            });
        }
        None
    }

    /// Drains all currently available stdout lines and exit notifications from the
    /// running subprocess without blocking the UI thread.
    ///
    /// When a removal fails and a tool resolver is configured, this automatically kicks
    /// off a follow-up [`refresh`] so on-disk model state stays accurate.
    pub fn poll(&mut self) -> Vec<SpeechModelCompletion> {
        let mut messages = Vec::new();
        if let Some(rx) = self.rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                messages.push(msg);
            }
        }

        let mut completions = Vec::new();
        for msg in messages {
            match msg {
                WorkerMessage::Line { generation, text } => {
                    self.feed_line(generation, &text);
                }
                WorkerMessage::StdoutClosed { generation } => {
                    if let Some(active) = self.active.as_mut()
                        && active.generation == generation
                    {
                        active.stdout_closed = true;
                    }
                }
            }
        }

        let ready_to_reap = self
            .active
            .as_ref()
            .filter(|op| op.stdout_closed)
            .map(|op| op.generation);
        if let Some(generation) = ready_to_reap {
            let exit_outcome = match self.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => Some(status.success()),
                    Ok(None) => None,
                    Err(_) => Some(false),
                },
                None => Some(false),
            };
            if let Some(ok) = exit_outcome {
                self.child = None;
                if let Some(done) = self.finish_op(generation, ok) {
                    let needs_follow_up_refresh = matches!(
                        done,
                        SpeechModelCompletion::RemoveFinished { removed: false, .. }
                    ) && self.tool.is_some();
                    completions.push(done);
                    if needs_follow_up_refresh {
                        let _ = self.refresh();
                    }
                }
            }
        }
        completions
    }

    /// Cancels the active operation, terminates any running child process, ignores any
    /// late buffered output from it, and resets an active download to `Missing`.
    pub fn cancel(&mut self) {
        self.terminate_child();
        self.generation = self.generation.wrapping_add(1);
        self.active = None;
        self.rx = None;
        self.removing = None;
        self.flow.cancel();
    }

    /// Applies a [`SpeechModelCompletion`] to the persisted `selected_speech_model` ID.
    ///
    /// - When a download finishes `ready`, selects that model automatically.
    /// - When a removal succeeds (`removed == true`) for the selected model, reverts to
    ///   Cloud (`""`).
    /// - When a removal fails (`removed == false`), preserves the current selection
    ///   (public #594).
    ///
    /// Returns `true` if `selected_speech_model` changed.
    pub fn apply_completion_to_selection(
        completion: &SpeechModelCompletion,
        selected_speech_model: &mut String,
    ) -> bool {
        match completion {
            SpeechModelCompletion::InstallFinished { id, ready: true } => {
                if selected_speech_model != id {
                    *selected_speech_model = id.clone();
                    return true;
                }
                false
            }
            SpeechModelCompletion::RemoveFinished { id, removed: true } => {
                if selected_speech_model == id {
                    selected_speech_model.clear();
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn start_active(&mut self, kind: SpeechModelOperation) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        let generation = self.generation;
        self.active = Some(ActiveOperation {
            generation,
            kind,
            output: Vec::new(),
            stdout_closed: false,
        });
        generation
    }

    fn spawn_for_active(&mut self, generation: u64, action: &[&str]) -> bool {
        let mut full_args = Vec::with_capacity(1 + action.len());
        full_args.push("speech-model".to_owned());
        for arg in action {
            full_args.push((*arg).to_owned());
        }

        let Some(resolver) = self.tool.as_ref() else {
            let _ = self.fail_tool_launch();
            return false;
        };
        let Ok(cmd) = resolver(&full_args) else {
            let _ = self.fail_tool_launch();
            return false;
        };

        let mut command = Command::new(&cmd.executable);
        command
            .args(&cmd.arguments)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let Ok(mut child) = command.spawn() else {
            let _ = self.finish_op(generation, false);
            return false;
        };

        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = self.finish_op(generation, false);
            return false;
        };

        let (tx, rx) = mpsc::channel();
        self.child = Some(child);
        self.rx = Some(rx);

        // Background thread streams stdout lines until EOF; `self.child` stays owned
        // here so `cancel()` or `Drop` can kill it immediately even if stdout is silent.
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let cleaned = trim_line_endings(&line).to_owned();
                        if tx
                            .send(WorkerMessage::Line {
                                generation,
                                text: cleaned,
                            })
                            .is_err()
                        {
                            return;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = tx.send(WorkerMessage::StdoutClosed { generation });
        });

        true
    }

    fn terminate_child(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

// ============================================================================
// Accessibility Log (OnboardingVoiceStep.swift + OnboardingAccessibilityTests)
// ============================================================================

/// One recorded accessibility element (heading, status label, progress value, or control).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechA11yEntry {
    pub label: String,
    pub hint: Option<String>,
    pub value: Option<String>,
    pub is_control: bool,
}

/// Deterministic accessibility ledger recorded while rendering Voice widgets so headless
/// tests can verify screen-reader labels, hints, and values without a live platform client.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeechA11yLog {
    entries: Vec<SpeechA11yEntry>,
}

impl SpeechA11yLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn entries(&self) -> &[SpeechA11yEntry] {
        &self.entries
    }

    pub fn record_label(&mut self, label: impl Into<String>) {
        self.entries.push(SpeechA11yEntry {
            label: label.into(),
            hint: None,
            value: None,
            is_control: false,
        });
    }

    pub fn record_value(&mut self, label: impl Into<String>, value: impl Into<String>) {
        self.entries.push(SpeechA11yEntry {
            label: label.into(),
            hint: None,
            value: Some(value.into()),
            is_control: false,
        });
    }

    pub fn record_control(
        &mut self,
        label: impl Into<String>,
        hint: impl Into<String>,
        value: Option<String>,
    ) {
        self.entries.push(SpeechA11yEntry {
            label: label.into(),
            hint: Some(hint.into()),
            value,
            is_control: true,
        });
    }

    pub fn contains_label_substr(&self, needle: &str) -> bool {
        self.entries.iter().any(|e| e.label.contains(needle))
    }

    pub fn all_controls_have_hints(&self) -> bool {
        self.entries.iter().all(|e| {
            !e.label.is_empty()
                && (!e.is_control || e.hint.as_deref().is_some_and(|h| !h.is_empty()))
        })
    }
}

// ============================================================================
// Settings > Voice Section (SpeechModel.swift -> SpeechRecognitionSection)
// ============================================================================

/// Typed user actions emitted by [`render_speech_recognition_section`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeechPanelAction {
    /// User picked `"Cloud"` (`""`) or a ready on-device model ID in the picker.
    SelectSpeechModel(String),
    /// Initial on-appear refresh or user clicked `"Retry model check"`.
    Refresh,
    /// User clicked `"Download"` for `id`.
    Install(String),
    /// User clicked `"Cancel"` during an active download.
    Cancel,
    /// User clicked `"Remove"` for a ready model `id`.
    Remove(String),
}

/// Explanatory callout under the `"Understand speech with"` picker (`SpeechRecognitionSection.note`).
pub fn settings_speech_note(selected_speech_model: &str) -> &'static str {
    if selected_speech_model.is_empty() {
        "Your voice goes to a cloud service. Download a model below (from Hugging Face) to transcribe on this device instead, with no key."
    } else {
        "Used for the talk keys. Your voice stays on this device; the text of what you say still goes to your model. Live mode stays off while a model here is in use, because it streams your voice to its model."
    }
}

/// Returns the on-device models offered in the `"Understand speech with"` picker:
/// every model that is `Ready` plus the currently selected model (if any).
pub fn picker_models(
    models: &SpeechModelsController,
    selected_speech_model: &str,
) -> Vec<&'static LocalSpeechModel> {
    LocalSpeechModel::ALL
        .iter()
        .filter(|m| {
            models
                .flow
                .states
                .get(m.id)
                .is_some_and(SpeechModelState::is_ready)
                || m.id == selected_speech_model
        })
        .collect()
}

/// Applies a [`SpeechPanelAction`] directly against a [`SpeechModelsController`] and
/// selected model ID.
pub fn apply_speech_panel_action(
    action: &SpeechPanelAction,
    models: &mut SpeechModelsController,
    selected_speech_model: &mut String,
) -> Option<SpeechModelCompletion> {
    match action {
        SpeechPanelAction::SelectSpeechModel(id) => {
            *selected_speech_model = id.clone();
            None
        }
        SpeechPanelAction::Refresh => {
            let _ = models.refresh();
            None
        }
        SpeechPanelAction::Install(id) => {
            let _ = models.install(id);
            None
        }
        SpeechPanelAction::Cancel => {
            models.cancel();
            None
        }
        SpeechPanelAction::Remove(id) => models.remove(id),
    }
}

/// Renders the Settings > Voice speech recognition & local model management sections
/// (`SpeechModel.swift` `SpeechRecognitionSection`).
pub fn render_speech_recognition_section(
    ui: &mut Ui,
    palette: &Palette,
    models: &mut SpeechModelsController,
    selected_speech_model: &mut String,
    is_static: bool,
) -> Vec<SpeechPanelAction> {
    let mut actions = Vec::new();

    if !is_static && !models.has_refreshed() && !models.is_busy() {
        models.mark_refreshed();
        actions.push(SpeechPanelAction::Refresh);
    }

    // Section 1: Speech recognition
    render_section_header(ui, palette, "Speech recognition");
    render_card(ui, palette, |ui| {
        let selected_label = if selected_speech_model.is_empty() {
            "Cloud".to_owned()
        } else {
            LocalSpeechModel::named(selected_speech_model)
                .map(|m| format!("{} (on this device)", m.name))
                .unwrap_or_else(|| selected_speech_model.clone())
        };

        let choices = picker_models(models, selected_speech_model);
        let mut selection_changed = false;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Understand speech with")
                    .font(font_body(13.5))
                    .color(palette.text),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                egui::ComboBox::from_id_salt("ff-speech-panel-recognition-picker")
                    .selected_text(selected_label)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        selection_changed |= ui
                            .selectable_value(selected_speech_model, String::new(), "Cloud")
                            .changed();
                        for m in &choices {
                            selection_changed |= ui
                                .selectable_value(
                                    selected_speech_model,
                                    m.id.to_owned(),
                                    format!("{} (on this device)", m.name),
                                )
                                .changed();
                        }
                    });
            });
        });
        if selection_changed {
            actions.push(SpeechPanelAction::SelectSpeechModel(
                selected_speech_model.clone(),
            ));
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new(settings_speech_note(selected_speech_model))
                .font(font_body(12.5))
                .color(palette.text_secondary),
        );
    });

    ui.add_space(12.0);

    // Section 2: Models on this device
    render_section_header(ui, palette, "Models on this device");
    render_card(ui, palette, |ui| {
        if models.available() {
            if models.needs_runtime() {
                ui.label(
                    RichText::new(
                        "On-device speech is not part of this brain. The release package includes it; for a source install, enable the local-stt runtime.",
                    )
                    .font(font_body(12.5))
                    .color(palette.text_secondary),
                );
                ui.add_space(6.0);
            }
            if let Some(err) = models.status_error() {
                ui.label(
                    RichText::new(err)
                        .font(font_body(12.5))
                        .color(palette.error_text),
                );
                ui.add_space(4.0);
                if render_secondary_button(ui, palette, "Retry model check", true).clicked() {
                    actions.push(SpeechPanelAction::Refresh);
                }
                ui.add_space(6.0);
            }
            for (idx, model) in LocalSpeechModel::ALL.iter().enumerate() {
                if idx > 0 {
                    paint_hairline(ui, palette.border);
                    ui.add_space(6.0);
                }
                render_settings_model_row(
                    ui,
                    palette,
                    models,
                    selected_speech_model,
                    model,
                    &mut actions,
                );
                if idx + 1 < LocalSpeechModel::ALL.len() {
                    ui.add_space(6.0);
                }
            }
        } else {
            ui.label(
                RichText::new(
                    "On-device speech requires a compatible local speech runtime in the brain. Install the local speech runtime or continue using cloud speech recognition.",
                )
                .font(font_body(12.5))
                .color(palette.text_secondary),
            );
        }
    });

    actions
}

fn render_settings_model_row(
    ui: &mut Ui,
    palette: &Palette,
    models: &SpeechModelsController,
    selected_speech_model: &str,
    model: &LocalSpeechModel,
    actions: &mut Vec<SpeechPanelAction>,
) {
    let state = models
        .flow
        .states
        .get(model.id)
        .unwrap_or(&SpeechModelState::Checking);
    let busy = models.working().is_some();

    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(model.name)
                    .font(font_semibold(13.5))
                    .color(palette.text),
            );
            ui.label(
                RichText::new(model.size)
                    .font(font_mono(11.5))
                    .color(palette.weak_text),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| match state {
                SpeechModelState::Checking | SpeechModelState::Unavailable => {
                    if models.status_error().is_none() {
                        ui.add(egui::Spinner::new().size(14.0));
                    }
                }
                SpeechModelState::Missing | SpeechModelState::Failed(_) => {
                    let enabled = !busy && !models.needs_runtime();
                    if render_secondary_button(ui, palette, "Download", enabled).clicked() {
                        actions.push(SpeechPanelAction::Install(model.id.to_owned()));
                    }
                }
                SpeechModelState::Downloading(progress) => {
                    if render_secondary_button(ui, palette, "Cancel", true).clicked() {
                        actions.push(SpeechPanelAction::Cancel);
                    }
                    ui.label(
                        RichText::new(format!("{} %", SpeechModelState::percent_u32(*progress)))
                            .font(font_mono(12.0))
                            .color(palette.text_secondary),
                    );
                    render_speech_progress_bar(
                        ui,
                        palette.border,
                        palette.accent,
                        *progress,
                        SETTINGS_PROGRESS_BAR_WIDTH,
                        None,
                    );
                }
                SpeechModelState::Ready => {
                    if render_secondary_button(ui, palette, "Remove", !busy).clicked() {
                        actions.push(SpeechPanelAction::Remove(model.id.to_owned()));
                    }
                    if selected_speech_model == model.id {
                        ui.label(
                            RichText::new("In use")
                                .font(font_semibold(12.0))
                                .color(palette.ok_dot),
                        );
                    }
                }
            });
        });

        ui.label(
            RichText::new(model.note)
                .font(font_body(12.5))
                .color(palette.text_secondary),
        );
        if let SpeechModelState::Failed(why) = state {
            ui.label(
                RichText::new(why)
                    .font(font_body(12.5))
                    .color(palette.error_text),
            );
        }
        if let Some(why) = models.removal_error(model.id) {
            ui.label(
                RichText::new(why)
                    .font(font_body(12.5))
                    .color(palette.error_text),
            );
        }
    });
}

// ============================================================================
// Onboarding Step 3: Voice (OnboardingVoiceStep.swift)
// ============================================================================

/// Spoken-reply engine choice (`SpeechSettings.Engine`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplyVoiceEngine {
    /// On-device OS speech synthesis (default).
    #[default]
    System,
    /// Optional OpenAI streaming TTS.
    OpenAi,
}

impl ReplyVoiceEngine {
    pub const fn label(self) -> &'static str {
        match self {
            Self::System => "On this device",
            Self::OpenAi => "OpenAI",
        }
    }
}

/// Display & accessibility representation of the global push-to-talk shortcut.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TalkShortcutDisplay {
    /// When `true`, renders the split two-keycap default (`<modifier> + <key>`).
    pub is_default: bool,
    pub default_modifier_cap: String,
    pub default_key_cap: String,
    /// Single-keycap display text used when `is_default == false`.
    pub display: String,
    /// Spoken words for screen readers (e.g. `"Control Space"`).
    pub words: String,
}

impl Default for TalkShortcutDisplay {
    fn default() -> Self {
        Self::default_ctrl_space()
    }
}

impl TalkShortcutDisplay {
    /// Default Windows/cross-platform `Ctrl + space` push-to-talk display.
    pub fn default_ctrl_space() -> Self {
        Self {
            is_default: true,
            default_modifier_cap: "Ctrl".to_owned(),
            default_key_cap: "space".to_owned(),
            display: "Ctrl+Space".to_owned(),
            words: "Control Space".to_owned(),
        }
    }

    /// Original Freefall macOS `⌃ control + space` push-to-talk display.
    pub fn default_freefall() -> Self {
        Self {
            is_default: true,
            default_modifier_cap: "⌃ control".to_owned(),
            default_key_cap: "space".to_owned(),
            display: "⌃Space".to_owned(),
            words: "Control Space".to_owned(),
        }
    }

    /// Custom user-configured push-to-talk shortcut rendered as a single keycap.
    pub fn custom(display: impl Into<String>, words: impl Into<String>) -> Self {
        Self {
            is_default: false,
            default_modifier_cap: String::new(),
            default_key_cap: String::new(),
            display: display.into(),
            words: words.into(),
        }
    }
}

/// Complete view state for Onboarding Step 3 (Voice).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnboardingVoiceState {
    pub talk_shortcut: TalkShortcutDisplay,
    /// Empty string = Cloud speech-to-text; otherwise a [`LocalSpeechModel::id`].
    pub selected_speech_model: String,
    /// Gates spoken-reply controls (defaults to [`VOICE_OUTPUT_ENABLED`] = `false`).
    pub voice_output_enabled: bool,
    pub voice_on: bool,
    pub voice_engine: ReplyVoiceEngine,
    pub voice_name: String,
    pub openai_key_saved: bool,
    /// When `true` (static screenshot/test rendering), skips spinners and auto-refresh.
    pub is_static: bool,
}

impl Default for OnboardingVoiceState {
    fn default() -> Self {
        Self {
            talk_shortcut: TalkShortcutDisplay::default(),
            selected_speech_model: String::new(),
            voice_output_enabled: VOICE_OUTPUT_ENABLED,
            voice_on: false,
            voice_engine: ReplyVoiceEngine::System,
            voice_name: String::new(),
            openai_key_saved: false,
            is_static: false,
        }
    }
}

impl OnboardingVoiceState {
    /// Footnote displayed below the speech-to-text model card (`OnboardingVoiceStep.speechNote`).
    pub fn speech_note(&self) -> &'static str {
        if self.selected_speech_model.is_empty() {
            "Nothing downloads until you pick a model. You can continue without one and pick it later in Settings > Voice."
        } else {
            "Your voice stays on this device, so Live mode stays off. The text of what you say still goes to your model."
        }
    }

    /// Footnote displayed below spoken-reply controls (`OnboardingVoiceStep.voiceNote`).
    pub fn voice_note(&self) -> &'static str {
        match self.voice_engine {
            ReplyVoiceEngine::System => "Spoken on this device. Nothing leaves it.",
            ReplyVoiceEngine::OpenAi => {
                if self.openai_key_saved {
                    "Each reply's text goes to OpenAI."
                } else {
                    "Needs an OpenAI key. Until then it speaks on this device."
                }
            }
        }
    }

    /// Whether the `"Also speak replies"` switch is visible.
    pub fn shows_spoken_replies_toggle(&self) -> bool {
        self.voice_output_enabled
    }

    /// Whether the reply-voice engine picker and test button are visible.
    pub fn shows_reply_voice_controls(&self) -> bool {
        self.voice_output_enabled && self.voice_on
    }
}

/// Typed user actions emitted by [`render_onboarding_voice_step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceStepAction {
    RefreshModels,
    InstallModel(String),
    CancelDownload,
    SelectSpeechModel(String),
    SetVoiceOn(bool),
    SetReplyEngine(ReplyVoiceEngine),
    PlayTestReply,
}

/// Applies a [`VoiceStepAction`] to [`SpeechModelsController`] and [`OnboardingVoiceState`].
pub fn apply_voice_step_action(
    action: &VoiceStepAction,
    models: &mut SpeechModelsController,
    state: &mut OnboardingVoiceState,
) {
    match action {
        VoiceStepAction::RefreshModels => {
            let _ = models.refresh();
        }
        VoiceStepAction::InstallModel(id) => {
            let _ = models.install(id);
        }
        VoiceStepAction::CancelDownload => {
            models.cancel();
        }
        VoiceStepAction::SelectSpeechModel(id) => {
            state.selected_speech_model = id.clone();
        }
        VoiceStepAction::SetVoiceOn(on) => {
            state.voice_on = *on;
        }
        VoiceStepAction::SetReplyEngine(engine) => {
            state.voice_engine = *engine;
            state.voice_name.clear();
        }
        VoiceStepAction::PlayTestReply => {}
    }
}

/// Renders Onboarding Step 3 (Voice): talk shortcut, speech-to-text model list + Cloud row,
/// and optional spoken-reply controls (`OnboardingVoiceStep.swift`).
pub fn render_onboarding_voice_step(
    ui: &mut Ui,
    palette: &Palette,
    models: &mut SpeechModelsController,
    state: &mut OnboardingVoiceState,
    a11y: &mut SpeechA11yLog,
) -> Vec<VoiceStepAction> {
    let mut actions = Vec::new();

    if !state.is_static && !models.has_refreshed() && !models.is_busy() {
        models.mark_refreshed();
        actions.push(VoiceStepAction::RefreshModels);
    }

    // 1. Talk shortcut header
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        ui.label(
            RichText::new("Hold")
                .font(font_semibold(16.0))
                .color(palette.text),
        );
        if state.talk_shortcut.is_default {
            render_keycap(ui, palette, &state.talk_shortcut.default_modifier_cap);
            ui.label(
                RichText::new("+")
                    .font(font_body(16.0))
                    .color(palette.text_secondary),
            );
            render_keycap(ui, palette, &state.talk_shortcut.default_key_cap);
        } else {
            render_keycap(ui, palette, &state.talk_shortcut.display);
        }
        ui.label(
            RichText::new("to talk, in any app.")
                .font(font_semibold(16.0))
                .color(palette.text),
        );
    });
    a11y.record_label(format!(
        "Hold {} to talk, in any app. Change it in Settings > Shortcuts.",
        state.talk_shortcut.words
    ));

    ui.add_space(14.0);

    // 2. Speech to text list + Cloud row
    render_speech_model_list(ui, palette, models, state, a11y, &mut actions);

    // 3. Optional spoken replies (disabled by default via VOICE_OUTPUT_ENABLED = false)
    if state.shows_spoken_replies_toggle() {
        ui.add_space(14.0);
        let mut voice_on = state.voice_on;
        let toggled = render_toggle_row(
            ui,
            palette,
            "Also speak replies",
            "Off by default. Answers are always written on screen; this reads them out loud too.",
            &mut voice_on,
            "Turns spoken replies on or off. Answers stay written on screen either way.",
            a11y,
        );
        if toggled {
            state.voice_on = voice_on;
            actions.push(VoiceStepAction::SetVoiceOn(voice_on));
        }
    }

    if state.shows_reply_voice_controls() {
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            let mut engine = state.voice_engine;
            let options = [
                (ReplyVoiceEngine::System, ReplyVoiceEngine::System.label()),
                (ReplyVoiceEngine::OpenAi, ReplyVoiceEngine::OpenAi.label()),
            ];
            if render_engine_segments(ui, palette, "Reply voice", &options, &mut engine, a11y) {
                state.voice_engine = engine;
                state.voice_name.clear();
                actions.push(VoiceStepAction::SetReplyEngine(engine));
            }

            let test_hint = "Speaks one sample line in the chosen voice. No microphone needed.";
            a11y.record_control("Play a test reply", test_hint, None);
            if render_secondary_button(ui, palette, "Play a test reply", true)
                .on_hover_text(test_hint)
                .clicked()
            {
                actions.push(VoiceStepAction::PlayTestReply);
            }
        });

        ui.add_space(4.0);
        ui.label(
            RichText::new(state.voice_note())
                .font(font_body(12.5))
                .color(palette.text_secondary),
        );
    }

    actions
}

fn render_speech_model_list(
    ui: &mut Ui,
    palette: &Palette,
    models: &SpeechModelsController,
    state: &mut OnboardingVoiceState,
    a11y: &mut SpeechA11yLog,
    actions: &mut Vec<VoiceStepAction>,
) {
    ui.label(
        RichText::new("Speech to text")
            .font(font_semibold(15.0))
            .color(palette.text),
    );
    a11y.record_label("Speech to text");
    ui.add_space(6.0);

    if !models.available() {
        ui.label(
            RichText::new(
                "On-device speech runtime is unavailable in this brain. You can still use the cloud, or set it up later in Settings > Voice.",
            )
            .font(font_body(12.5))
            .color(palette.text_secondary),
        );
        ui.add_space(6.0);
    } else if models.needs_runtime() {
        ui.label(
            RichText::new(
                "On-device speech is not part of this brain. The release package includes it. You can still use the cloud.",
            )
            .font(font_body(12.5))
            .color(palette.text_secondary),
        );
        ui.add_space(6.0);
    }

    egui::Frame::new()
        .fill(palette.surface)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(0, 4))
        .show(ui, |ui| {
            for (idx, model) in LocalSpeechModel::ALL.iter().enumerate() {
                if idx > 0 {
                    paint_indented_hairline(ui, palette.border, 14.0);
                }
                render_onboarding_model_row(ui, palette, models, state, model, a11y, actions);
            }
            paint_indented_hairline(ui, palette.border, 14.0);
            render_cloud_row(ui, palette, state, a11y, actions);
        });

    ui.add_space(6.0);
    ui.label(
        RichText::new(state.speech_note())
            .font(font_body(12.5))
            .color(palette.text_secondary),
    );
}

fn render_onboarding_model_row(
    ui: &mut Ui,
    palette: &Palette,
    models: &SpeechModelsController,
    state: &mut OnboardingVoiceState,
    model: &LocalSpeechModel,
    a11y: &mut SpeechA11yLog,
    actions: &mut Vec<VoiceStepAction>,
) {
    let model_state = models
        .flow
        .states
        .get(model.id)
        .unwrap_or(&SpeechModelState::Checking);
    let in_use = state.selected_speech_model == model.id && model_state.is_ready();

    egui::Frame::new()
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;

                // Leading status icon
                let (glyph, icon_color) = if in_use {
                    ("✓", palette.accent_text)
                } else {
                    ("〰", palette.text_secondary)
                };
                ui.add_sized(
                    Vec2::new(22.0, 20.0),
                    egui::Label::new(
                        RichText::new(glyph)
                            .font(font_semibold(15.0))
                            .color(icon_color),
                    ),
                );

                // Middle info column
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(
                            RichText::new(model.name)
                                .font(font_semibold(14.0))
                                .color(palette.text),
                        );
                        ui.label(
                            RichText::new(model.onboarding_size_label())
                                .font(font_body(12.5))
                                .color(palette.text_secondary),
                        );
                    });

                    match model_state {
                        SpeechModelState::Downloading(progress) => {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                render_speech_progress_bar(
                                    ui,
                                    palette.border,
                                    palette.accent,
                                    *progress,
                                    ONBOARDING_PROGRESS_BAR_WIDTH,
                                    Some(a11y),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Downloading {}%",
                                        SpeechModelState::percent_u32(*progress)
                                    ))
                                    .font(font_mono(12.5))
                                    .color(palette.text_secondary),
                                );
                            });
                        }
                        SpeechModelState::Failed(why) => {
                            ui.label(RichText::new(why).font(font_body(12.5)).color(palette.text));
                        }
                        _ => {
                            ui.label(
                                RichText::new(model.note)
                                    .font(font_body(12.5))
                                    .color(palette.text_secondary),
                            );
                        }
                    }
                });

                // Trailing action control
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    render_onboarding_model_action(
                        ui,
                        palette,
                        models,
                        state,
                        model,
                        model_state,
                        in_use,
                        a11y,
                        actions,
                    );
                });
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_onboarding_model_action(
    ui: &mut Ui,
    palette: &Palette,
    models: &SpeechModelsController,
    state: &mut OnboardingVoiceState,
    model: &LocalSpeechModel,
    model_state: &SpeechModelState,
    in_use: bool,
    a11y: &mut SpeechA11yLog,
    actions: &mut Vec<VoiceStepAction>,
) {
    match model_state {
        SpeechModelState::Checking | SpeechModelState::Unavailable => {
            if models.available() && !models.needs_runtime() && !state.is_static {
                ui.add(egui::Spinner::new().size(14.0));
            }
        }
        SpeechModelState::Missing | SpeechModelState::Failed(_) => {
            let button_text = if matches!(model_state, SpeechModelState::Missing) {
                "Download"
            } else {
                "Try again"
            };
            let enabled =
                models.working().is_none() && !models.needs_runtime() && models.available();
            let a11y_label = format!("Download {}", model.name);
            let a11y_hint = format!(
                "Downloads {} once from Hugging Face, checks every file, then keeps your voice on this device",
                model.size
            );
            a11y.record_control(a11y_label, a11y_hint.clone(), None);
            if render_secondary_button(ui, palette, button_text, enabled)
                .on_hover_text(a11y_hint)
                .clicked()
            {
                actions.push(VoiceStepAction::InstallModel(model.id.to_owned()));
            }
        }
        SpeechModelState::Downloading(_) => {
            let hint = format!(
                "Stops the {} download. Nothing half-downloaded is kept.",
                model.name
            );
            a11y.record_control("Cancel download", hint.clone(), None);
            if render_secondary_button(ui, palette, "Cancel", true)
                .on_hover_text(hint)
                .clicked()
            {
                actions.push(VoiceStepAction::CancelDownload);
            }
        }
        SpeechModelState::Ready => {
            if in_use {
                render_status_tag(ui, palette, "In use");
                a11y.record_label(format!("{}: in use", model.name));
            } else {
                let label = format!("Use {}", model.name);
                let hint = "Already on this device. Turns your speech into text here.";
                a11y.record_control(label, hint, None);
                if render_secondary_button(ui, palette, "Use", true)
                    .on_hover_text(hint)
                    .clicked()
                {
                    state.selected_speech_model = model.id.to_owned();
                    actions.push(VoiceStepAction::SelectSpeechModel(model.id.to_owned()));
                }
            }
        }
    }
}

fn render_cloud_row(
    ui: &mut Ui,
    palette: &Palette,
    state: &mut OnboardingVoiceState,
    a11y: &mut SpeechA11yLog,
    actions: &mut Vec<VoiceStepAction>,
) {
    let on = state.selected_speech_model.is_empty();

    egui::Frame::new()
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;

                let (glyph, icon_color) = if on {
                    ("✓", palette.accent_text)
                } else {
                    ("☁", palette.text_secondary)
                };
                ui.add_sized(
                    Vec2::new(22.0, 20.0),
                    egui::Label::new(
                        RichText::new(glyph)
                            .font(font_semibold(15.0))
                            .color(icon_color),
                    ),
                );

                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Cloud")
                            .font(font_semibold(14.0))
                            .color(palette.text),
                    );
                    ui.label(
                        RichText::new(
                            "No download. Your voice goes with your request, to the companies you agreed to.",
                        )
                        .font(font_body(12.5))
                        .color(palette.text_secondary),
                    );
                });

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if on {
                        render_status_tag(ui, palette, "In use");
                        a11y.record_label("Cloud speech to text: in use");
                    } else {
                        let hint = "Sends your voice with your request instead of keeping it on this device";
                        a11y.record_control("Use cloud speech to text", hint, None);
                        if render_secondary_button(ui, palette, "Use", true)
                            .on_hover_text(hint)
                            .clicked()
                        {
                            state.selected_speech_model.clear();
                            actions.push(VoiceStepAction::SelectSpeechModel(String::new()));
                        }
                    }
                });
            });
        });
}

// ============================================================================
// Thin Capsule Progress Bar (`OBProgressBar`) & Shared UI Primitives
// ============================================================================

/// Renders a thin 6 pt capsule download progress bar (`OnboardingVoiceStep.swift` `OBProgressBar`).
pub fn render_speech_progress_bar(
    ui: &mut Ui,
    track_color: Color32,
    fill_color: Color32,
    value: f64,
    width: f32,
    a11y: Option<&mut SpeechA11yLog>,
) {
    let clamped = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bar_width = width.max(16.0);
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(bar_width, PROGRESS_BAR_HEIGHT), Sense::hover());
    let radius = CornerRadius::same((PROGRESS_BAR_HEIGHT * 0.5) as u8);
    let painter = ui.painter();
    painter.rect_filled(rect, radius, track_color);
    if clamped > 0.0 {
        let fill_rect = Rect::from_min_size(
            rect.min,
            Vec2::new(rect.width() * clamped as f32, rect.height()),
        );
        painter.rect_filled(fill_rect, radius, fill_color);
    }
    if let Some(log) = a11y {
        log.record_value(
            "Download progress",
            format!("{} percent", SpeechModelState::percent_u32(clamped)),
        );
    }
}

fn render_section_header(ui: &mut Ui, palette: &Palette, title: &str) {
    ui.label(
        RichText::new(title)
            .font(font_semibold(13.5))
            .color(palette.text_secondary),
    );
    ui.add_space(4.0);
}

fn render_card(ui: &mut Ui, palette: &Palette, add_contents: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .fill(palette.surface)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(12))
        .show(ui, add_contents);
}

fn render_secondary_button(
    ui: &mut Ui,
    palette: &Palette,
    label: &str,
    enabled: bool,
) -> egui::Response {
    let text = RichText::new(label)
        .font(font_semibold(12.5))
        .color(if enabled {
            palette.text
        } else {
            palette.weak_text
        });
    ui.add_enabled(
        enabled,
        egui::Button::new(text)
            .fill(palette.control)
            .stroke(Stroke::new(1.0, palette.border))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}

fn render_status_tag(ui: &mut Ui, palette: &Palette, text: &str) {
    egui::Frame::new()
        .fill(palette.panel)
        .stroke(Stroke::new(1.0, palette.ok_dot))
        .corner_radius(CornerRadius::same(13))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!("✓ {text}"))
                    .font(font_semibold(12.0))
                    .color(palette.ok_dot),
            );
        });
}

fn render_keycap(ui: &mut Ui, palette: &Palette, text: &str) {
    let resp = egui::Frame::new()
        .fill(palette.surface)
        .stroke(Stroke::new(1.0, palette.border))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(12, 7))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .font(font_semibold(14.0))
                    .color(palette.text),
            );
        })
        .response;
    let shadow_rect = Rect::from_min_max(
        Pos2::new(resp.rect.left() + 3.0, resp.rect.bottom()),
        Pos2::new(resp.rect.right() - 3.0, resp.rect.bottom() + 2.0),
    );
    ui.painter().rect_filled(
        shadow_rect,
        CornerRadius::same(1),
        Color32::from_black_alpha(24),
    );
}

fn render_toggle_row(
    ui: &mut Ui,
    palette: &Palette,
    title: &str,
    detail: &str,
    is_on: &mut bool,
    hint: &str,
    a11y: &mut SpeechA11yLog,
) -> bool {
    a11y.record_control(
        title,
        hint,
        Some(if *is_on { "On" } else { "Off" }.to_owned()),
    );
    let mut toggled = false;
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new(title)
                    .font(font_semibold(14.0))
                    .color(palette.text),
            );
            ui.label(
                RichText::new(detail)
                    .font(font_body(12.5))
                    .color(palette.text_secondary),
            );
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (track_rect, track_resp) =
                ui.allocate_exact_size(Vec2::new(38.0, 22.0), Sense::click());
            let painter = ui.painter();
            painter.rect_filled(
                track_rect,
                CornerRadius::same(11),
                if *is_on {
                    palette.accent
                } else {
                    palette.border
                },
            );
            let thumb_x = if *is_on {
                track_rect.right() - 11.0
            } else {
                track_rect.left() + 11.0
            };
            painter.circle_filled(
                Pos2::new(thumb_x, track_rect.center().y),
                9.0,
                Color32::WHITE,
            );
            if track_resp.on_hover_text(hint).clicked() {
                *is_on = !*is_on;
                toggled = true;
            }
            ui.add_space(6.0);
            ui.label(
                RichText::new(if *is_on { "On" } else { "Off" })
                    .font(font_semibold(12.5))
                    .color(palette.text_secondary),
            );
        });
    });
    toggled
}

fn render_engine_segments(
    ui: &mut Ui,
    palette: &Palette,
    label: &str,
    options: &[(ReplyVoiceEngine, &str)],
    selection: &mut ReplyVoiceEngine,
    a11y: &mut SpeechA11yLog,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        for &(val, title) in options {
            let on = val == *selection;
            a11y.record_control(
                format!("{label}: {title}"),
                format!("Choose {title} for {}", label.to_ascii_lowercase()),
                Some(if on { "Selected" } else { "Not selected" }.to_owned()),
            );
            let display = if on {
                format!("✓ {title}")
            } else {
                title.to_owned()
            };
            let fill = if on { palette.accent } else { palette.surface };
            let fg = if on { palette.accent_ink } else { palette.text };
            let stroke = if on {
                Stroke::NONE
            } else {
                Stroke::new(1.0, palette.border)
            };
            let rt = RichText::new(display)
                .font(if on {
                    font_semibold(13.0)
                } else {
                    font_body(13.0)
                })
                .color(fg);
            if ui
                .add(
                    egui::Button::new(rt)
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(15))
                        .min_size(Vec2::new(0.0, 30.0)),
                )
                .clicked()
                && !on
            {
                *selection = val;
                changed = true;
            }
        }
    });
    changed
}

fn paint_hairline(ui: &mut Ui, color: Color32) {
    let available_w = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(available_w, 1.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::ZERO, color);
}

fn paint_indented_hairline(ui: &mut Ui, color: Color32, indent: f32) {
    let available_w = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(available_w, 1.0), Sense::hover());
    let line_rect = Rect::from_min_max(
        Pos2::new((rect.left() + indent).min(rect.right()), rect.top()),
        rect.max,
    );
    ui.painter()
        .rect_filled(line_rect, CornerRadius::ZERO, color);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::theme::palette;

    // ------------------------------------------------------------------------
    // SpeechInstallTests (FreefallCoreTests/SpeechInstallTests.swift)
    // ------------------------------------------------------------------------

    #[test]
    fn nothing_downloads_until_picked_then_progress_then_ready() {
        let mut s = SpeechInstall::new();
        assert_eq!(s.working(), None);
        for m in LocalSpeechModel::ALL {
            assert!(s.apply_status_line(&format!("{} missing", m.id)));
        }
        assert!(s.installed().is_empty());
        assert_eq!(s.state("parakeet:v3"), SpeechModelState::Missing);

        assert!(s.begin("parakeet:v3"));
        assert_eq!(s.progress("parakeet:v3"), Some(0.0));
        // Only one download at a time.
        assert!(!s.begin("whisper:small"));

        assert!(s.apply_install_line("progress 0.25"));
        assert!(s.apply_install_line("progress 0.68"));
        // Progress never moves backwards.
        assert!(!s.apply_install_line("progress 0.5"));
        assert_eq!(s.progress("parakeet:v3"), Some(0.68));

        // A status refresh never resets an active download.
        assert!(!s.apply_status_line("parakeet:v3 missing"));
        assert_eq!(s.progress("parakeet:v3"), Some(0.68));

        assert!(s.apply_install_line("ready"));
        assert_eq!(s.ended().as_deref(), Some("parakeet:v3"));
        assert_eq!(s.working(), None);
        assert_eq!(s.installed(), vec!["parakeet:v3"]);

        // Already installed: never downloaded again.
        assert!(!s.begin("parakeet:v3"));
    }

    #[test]
    fn hash_mismatch_fails_and_can_be_retried() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("whisper:small"));
        s.apply_install_line("progress 0.4");
        s.apply_install_line(
            "error The downloaded file encoder_model_quantized.onnx is not the expected one. Try again.",
        );
        assert_eq!(s.ended(), None);
        assert_eq!(
            s.state("whisper:small"),
            SpeechModelState::Failed(
                "The downloaded file encoder_model_quantized.onnx is not the expected one. Try again."
                    .to_owned()
            )
        );
        // Retry allowed after failure.
        assert!(s.begin("whisper:small"));
        assert_eq!(s.progress("whisper:small"), Some(0.0));
    }

    #[test]
    fn download_stopping_early_is_a_failure() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("canary:180m-flash"));
        s.apply_install_line("progress 0.1");
        assert_eq!(s.ended(), None);
        assert_eq!(
            s.state("canary:180m-flash"),
            SpeechModelState::Failed(DOWNLOAD_STOPPED_MSG.to_owned())
        );
    }

    #[test]
    fn cancel_leaves_model_missing_and_ignores_late_events() {
        let mut s = SpeechInstall::new();
        assert!(s.begin("whisper:turbo"));
        s.apply_install_line("progress 0.3");
        s.cancel();
        assert_eq!(s.working(), None);
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);

        // Late exit or late line after cancel changes nothing.
        assert_eq!(s.ended(), None);
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);
        assert!(!s.apply_install_line("ready"));
        assert_eq!(s.state("whisper:turbo"), SpeechModelState::Missing);
    }

    #[test]
    fn unknown_models_and_garbage_lines_are_ignored() {
        let mut s = SpeechInstall::new();
        assert!(!s.begin("whisper:huge"));
        assert!(!s.apply_status_line("whisper:huge ready"));
        assert!(!s.apply_status_line("garbage"));
        assert!(!s.apply_status_line("parakeet:v3 ready extra"));
        assert!(s.states().is_empty());
        assert_eq!(SpeechModelState::parse_line("progress NaN"), None);
        assert_eq!(SpeechModelState::parse_line("progress inf"), None);
        assert_eq!(
            SpeechModelState::parse_line("progress 1.5"),
            Some(SpeechModelState::Downloading(1.0))
        );
        assert_eq!(
            SpeechModelState::parse_line("progress -0.2"),
            Some(SpeechModelState::Downloading(0.0))
        );
        assert_eq!(
            SpeechModelState::parse_line("error"),
            Some(SpeechModelState::Failed(
                DEFAULT_INSTALL_ERROR_MSG.to_owned()
            ))
        );
    }

    #[test]
    fn default_model_is_unique_and_matches_brain_default() {
        let default_model = LocalSpeechModel::named(DEFAULT_SPEECH_MODEL_ID);
        assert!(default_model.is_some());
        assert!(default_model.unwrap().is_default());
        assert_eq!(
            LocalSpeechModel::ALL
                .iter()
                .filter(|m| m.is_default())
                .count(),
            1
        );
        assert_eq!(
            default_model.unwrap().onboarding_size_label(),
            "Recommended · 670 MB"
        );
        assert_eq!(
            LocalSpeechModel::named("whisper:small")
                .unwrap()
                .onboarding_size_label(),
            "250 MB"
        );
    }

    #[test]
    fn removal_error_extracts_last_error_line_or_fallback() {
        assert_eq!(SpeechModelState::removal_error(true, &[]), None);
        assert_eq!(
            SpeechModelState::removal_error(false, &[]),
            Some(DEFAULT_REMOVAL_ERROR_MSG.to_owned())
        );
        let output = vec![
            "error First failure".to_owned(),
            "info something".to_owned(),
            "error Directory busy\r\n".to_owned(),
        ];
        assert_eq!(
            SpeechModelState::removal_error(false, &output),
            Some("Directory busy".to_owned())
        );
    }

    // ------------------------------------------------------------------------
    // SpeechModelsController tests (FreefallAppTests/SpeechModelSettingsTests)
    // ------------------------------------------------------------------------

    #[test]
    fn removal_reports_whether_model_was_removed_and_preserves_selection_on_failure() {
        for succeeds in [true, false] {
            let mut preview = SpeechInstall::new();
            preview.apply_status_line("whisper:small ready");
            let mut models = SpeechModelsController::with_preview(preview);
            let mut selected = "whisper:small".to_owned();

            let generation = models.begin_remove_op("whisper:small").unwrap();
            assert_eq!(models.working(), Some("whisper:small"));
            if !succeeds {
                models.feed_line(generation, "error File is locked");
            }
            let completion = models.finish_op(generation, succeeds).unwrap();
            assert_eq!(
                completion,
                SpeechModelCompletion::RemoveFinished {
                    id: "whisper:small".to_owned(),
                    removed: succeeds,
                }
            );
            SpeechModelsController::apply_completion_to_selection(&completion, &mut selected);

            if succeeds {
                assert_eq!(models.state("whisper:small"), SpeechModelState::Missing);
                assert_eq!(models.removal_error("whisper:small"), None);
                assert!(selected.is_empty());
            } else {
                assert_eq!(
                    models.removal_error("whisper:small"),
                    Some("File is locked")
                );
                assert_eq!(models.state("whisper:small"), SpeechModelState::Ready);
                // Public #594: keep selected when removal failed.
                assert_eq!(selected, "whisper:small");
            }
        }
    }

    #[test]
    fn failed_model_check_shows_error_and_keeps_last_states() {
        let mut preview = SpeechInstall::new();
        preview.apply_status_line("whisper:small ready");
        let mut models = SpeechModelsController::with_preview(preview);

        let generation = models.begin_refresh_op().unwrap();
        let done = models.finish_op(generation, false).unwrap();
        assert_eq!(done, SpeechModelCompletion::RefreshFinished { ok: false });
        assert_eq!(models.status_error(), Some(STATUS_CHECK_FAILED_MSG));
        assert!(models.available());
        assert_eq!(models.state("whisper:small"), SpeechModelState::Ready);
    }

    #[test]
    fn unavailable_and_needs_runtime_lines_update_controller_without_spurious_status_error() {
        let mut models = SpeechModelsController::new();
        let generation = models.begin_refresh_op().unwrap();
        models.feed_line(generation, "unavailable");
        let _ = models.finish_op(generation, false);
        assert!(!models.available());
        assert_eq!(models.status_error(), None);

        let generation2 = models.begin_refresh_op().unwrap();
        models.feed_line(generation2, "needs-runtime");
        models.feed_line(generation2, "parakeet:v3 missing");
        let _ = models.finish_op(generation2, true);
        assert!(models.available());
        assert!(models.needs_runtime());
        assert_eq!(models.state("parakeet:v3"), SpeechModelState::Missing);
    }

    #[test]
    fn cancel_ignores_stale_generation_lines_and_completion() {
        let mut models = SpeechModelsController::with_preview(SpeechInstall::with_all_missing());
        let generation = models.begin_install_op("parakeet:v3").unwrap();
        models.feed_line(generation, "progress 0.45");
        assert_eq!(models.flow().progress("parakeet:v3"), Some(0.45));

        models.cancel();
        assert_eq!(models.working(), None);
        assert_eq!(models.state("parakeet:v3"), SpeechModelState::Missing);

        // Stale output from cancelled run must be ignored.
        models.feed_line(generation, "ready");
        assert_eq!(models.finish_op(generation, true), None);
        assert_eq!(models.state("parakeet:v3"), SpeechModelState::Missing);
    }

    #[test]
    fn tool_resolution_failure_marks_unavailable() {
        let mut models =
            SpeechModelsController::with_tool(Box::new(|_| Err("brain not found".to_owned())));
        assert!(!models.refresh());
        assert!(!models.available());
        assert_eq!(models.status_error(), None);
    }

    #[test]
    fn real_subprocess_status_and_install_completion() {
        let tool: ToolResolver = Box::new(|args| {
            let subcmd = args.get(1).map(String::as_str).unwrap_or("");
            #[cfg(windows)]
            {
                let script = match subcmd {
                    "status" => "echo parakeet:v3 missing&echo whisper:small ready",
                    "install" => "echo progress 0.5&echo ready",
                    _ => "exit /b 1",
                };
                Ok(SpeechToolCommand::new(
                    "cmd.exe",
                    vec!["/C".to_owned(), script.to_owned()],
                ))
            }
            #[cfg(not(windows))]
            {
                let script = match subcmd {
                    "status" => "printf 'parakeet:v3 missing\\nwhisper:small ready\\n'",
                    "install" => "printf 'progress 0.5\\nready\\n'",
                    _ => "exit 1",
                };
                Ok(SpeechToolCommand::new(
                    "/bin/sh",
                    vec!["-c".to_owned(), script.to_owned()],
                ))
            }
        });

        let mut models = SpeechModelsController::with_tool(tool);
        assert!(models.refresh());
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut completions = Vec::new();
        while completions.is_empty() && Instant::now() < deadline {
            completions.extend(models.poll());
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            completions,
            vec![SpeechModelCompletion::RefreshFinished { ok: true }]
        );
        assert_eq!(models.state("parakeet:v3"), SpeechModelState::Missing);
        assert_eq!(models.state("whisper:small"), SpeechModelState::Ready);

        assert!(models.install("parakeet:v3"));
        let deadline = Instant::now() + Duration::from_secs(5);
        completions.clear();
        while completions.is_empty() && Instant::now() < deadline {
            completions.extend(models.poll());
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            completions,
            vec![SpeechModelCompletion::InstallFinished {
                id: "parakeet:v3".to_owned(),
                ready: true,
            }]
        );
        assert_eq!(models.state("parakeet:v3"), SpeechModelState::Ready);
    }

    // ------------------------------------------------------------------------
    // Onboarding Voice Step & Accessibility Tests (OnboardingAccessibilityTests)
    // ------------------------------------------------------------------------

    fn run_voice_step_frame(
        models: &mut SpeechModelsController,
        state: &mut OnboardingVoiceState,
    ) -> (Vec<VoiceStepAction>, SpeechA11yLog) {
        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let p = palette::for_dark(true);
        let mut a11y = SpeechA11yLog::new();
        let mut actions = Vec::new();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 640.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            actions = render_onboarding_voice_step(ui, p, models, state, &mut a11y);
        });
        out.textures_delta.clear();
        (actions, a11y)
    }

    #[test]
    fn voice_step_offers_no_spoken_replies_by_default_even_if_voice_on() {
        let mut models = SpeechModelsController::with_preview(SpeechInstall::with_all_missing());
        let mut state = OnboardingVoiceState {
            voice_on: true,
            is_static: true,
            ..Default::default()
        };
        assert!(!state.voice_output_enabled);

        let (_actions, a11y) = run_voice_step_frame(&mut models, &mut state);
        for gone in ["Also speak replies", "Reply voice", "Play a test reply"] {
            assert!(
                !a11y.contains_label_substr(gone),
                "voice step must not label {gone:?} when voice_output_enabled is false"
            );
        }
    }

    #[test]
    fn voice_step_renders_spoken_replies_and_notes_when_enabled() {
        let mut models = SpeechModelsController::with_preview(SpeechInstall::with_all_missing());
        let mut state = OnboardingVoiceState {
            voice_output_enabled: true,
            voice_on: true,
            voice_engine: ReplyVoiceEngine::System,
            openai_key_saved: false,
            is_static: true,
            ..Default::default()
        };
        assert_eq!(
            state.voice_note(),
            "Spoken on this device. Nothing leaves it."
        );

        let (_actions, a11y) = run_voice_step_frame(&mut models, &mut state);
        assert!(a11y.contains_label_substr("Also speak replies"));
        assert!(a11y.contains_label_substr("Reply voice: On this device"));
        assert!(a11y.contains_label_substr("Reply voice: OpenAI"));
        assert!(a11y.contains_label_substr("Play a test reply"));
        assert!(a11y.all_controls_have_hints());

        state.voice_engine = ReplyVoiceEngine::OpenAi;
        assert_eq!(
            state.voice_note(),
            "Needs an OpenAI key. Until then it speaks on this device."
        );
        state.openai_key_saved = true;
        assert_eq!(state.voice_note(), "Each reply's text goes to OpenAI.");
    }

    #[test]
    fn voice_step_accessibility_labels_and_hints_match_contract() {
        let mut models = SpeechModelsController::with_preview(SpeechInstall::with_all_missing());
        let mut state = OnboardingVoiceState {
            is_static: true,
            ..Default::default()
        };

        let (actions, a11y) = run_voice_step_frame(&mut models, &mut state);
        assert!(actions.is_empty());
        for expected in [
            "to talk, in any app",
            "Speech to text",
            "Download Parakeet v3",
            "Cloud speech to text",
        ] {
            assert!(
                a11y.contains_label_substr(expected),
                "missing expected accessibility label {expected:?}"
            );
        }
        assert!(a11y.all_controls_have_hints());
    }

    #[test]
    fn voice_step_downloading_and_ready_states_record_progress_and_in_use_labels() {
        let mut preview = SpeechInstall::with_all_missing();
        preview.apply_status_line("whisper:small ready");
        assert!(preview.begin("parakeet:v3"));
        preview.apply_install_line("progress 0.62");

        let mut models = SpeechModelsController::with_preview(preview);
        let mut state = OnboardingVoiceState {
            talk_shortcut: TalkShortcutDisplay::custom("Alt+Space", "Alt Space"),
            selected_speech_model: "whisper:small".to_owned(),
            is_static: true,
            ..Default::default()
        };

        let (_actions, a11y) = run_voice_step_frame(&mut models, &mut state);
        assert!(a11y.contains_label_substr("Hold Alt Space to talk, in any app."));
        assert!(a11y.contains_label_substr("Cancel download"));
        assert!(a11y.contains_label_substr("Whisper Small: in use"));
        assert!(a11y.contains_label_substr("Use cloud speech to text"));
        assert!(
            a11y.entries()
                .iter()
                .any(|e| e.label == "Download progress" && e.value.as_deref() == Some("62 percent"))
        );
        assert!(a11y.all_controls_have_hints());
    }

    #[test]
    fn settings_speech_recognition_section_renders_all_states_and_filters_picker() {
        let mut preview = SpeechInstall::with_all_missing();
        preview.apply_status_line("parakeet:v3 ready");
        assert!(preview.begin("canary:180m-flash"));
        preview.apply_install_line("progress 0.35");

        let mut models = SpeechModelsController::with_preview(preview);
        let mut selected = "whisper:small".to_owned(); // selected even though missing -> kept in picker

        let choices: Vec<&str> = picker_models(&models, &selected)
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(choices, vec!["parakeet:v3", "whisper:small"]);

        let ctx = egui::Context::default();
        crate::theme::apply_studio_visuals(&ctx);
        let p = palette::for_dark(false);
        let mut actions = Vec::new();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(620.0, 520.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            actions = render_speech_recognition_section(ui, p, &mut models, &mut selected, false);
        });
        out.textures_delta.clear();

        // First non-static render requests a refresh once (unless already busy).
        // Here `models` is not busy (`active == None`), so Refresh is emitted once.
        assert_eq!(actions, vec![SpeechPanelAction::Refresh]);

        // Second render does not re-emit Refresh.
        let mut second_actions = Vec::new();
        let mut out2 = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(620.0, 520.0))),
                ..Default::default()
            },
            |ui| {
                second_actions =
                    render_speech_recognition_section(ui, p, &mut models, &mut selected, false);
            },
        );
        out2.textures_delta.clear();
        assert!(second_actions.is_empty());
    }

    #[test]
    fn settings_and_onboarding_notes_switch_between_cloud_and_local() {
        assert!(settings_speech_note("").contains("cloud service"));
        assert!(settings_speech_note("parakeet:v3").contains("Live mode stays off"));

        let mut state = OnboardingVoiceState::default();
        assert!(state.speech_note().contains("Nothing downloads"));
        state.selected_speech_model = "parakeet:v3".to_owned();
        assert!(state.speech_note().contains("Live mode stays off"));
    }

    #[test]
    fn set_reply_engine_clears_voice_name() {
        let mut models = SpeechModelsController::new();
        let mut state = OnboardingVoiceState {
            voice_engine: ReplyVoiceEngine::System,
            voice_name: "en-US-Aria".to_owned(),
            ..Default::default()
        };
        apply_voice_step_action(
            &VoiceStepAction::SetReplyEngine(ReplyVoiceEngine::OpenAi),
            &mut models,
            &mut state,
        );
        assert_eq!(state.voice_engine, ReplyVoiceEngine::OpenAi);
        assert!(state.voice_name.is_empty());
    }
}
