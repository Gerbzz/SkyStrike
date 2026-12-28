//! Duplicate-command guard and pre-input readiness verifier.
//!
//! Pure-Rust clean-room rewrite of Freefall's `SeenCommands.swift` and
//! `InputReadiness.swift` (including the `ControlPermission` macOS settings-page
//! defaults referenced by `InputReadiness`).
//!
//! - [`SeenCommands`] tracks command IDs already taken during the current
//!   session with bounded FIFO eviction (oldest IDs forgotten first), so a
//!   resent envelope after a reconnect or a repeated batch never runs twice.
//! - [`InputReadiness`] verifies desktop permissions before a typed or spoken
//!   request is sent, constructs user-facing [`ReadinessProblem`] guidance
//!   cards, and serializes/writes [`ReadinessStatus`] snapshots for diagnostics.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Default maximum number of command IDs retained by [`SeenCommands`].
pub const DEFAULT_SEEN_CAPACITY: usize = 512;

/// How recent a captured screen frame must be (in seconds) to count as proof
/// that Screen Recording is working even when the OS preflight returns `false`.
pub const FRAMES_SEEN_WINDOW_SECS: f64 = 5.0;

/// Duration form of [`FRAMES_SEEN_WINDOW_SECS`].
pub const FRAMES_SEEN_WINDOW: Duration = Duration::from_secs(5);

/// Maximum character length for [`ReadinessProblem::short`] companion text.
pub const MAX_PROBLEM_SHORT_LEN: usize = 40;

/// Schema version written into [`ReadinessStatus`].
pub const READINESS_STATUS_VERSION: u32 = 1;

/// macOS Settings navigation prefix embedded in readiness remediation prose.
pub const SETTINGS_PREFIX: &str = "System Settings > Privacy & Security";

/// Reason a Drive session reports when its listen-only input tap cannot start.
pub const DRIVE_NEEDS_INPUT_MONITORING: &str = "Drive requires Input Monitoring";

/// Default Accessibility permission label on macOS prior to 27.3.
pub const DEFAULT_CONTROL_NAME: &str = "Accessibility";

/// Settings permission label on macOS 27.3+.
pub const OVERRIDE_CONTROL_NAME: &str = "System & App Protection Override";

/// Settings page holding the Accessibility switch on macOS 27.0 through 27.2.
pub const DEVICE_CONTROL_PAGE: &str = "Device Control and Data Access";

static WRITE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// SeenCommands (SeenCommands.swift)
// ---------------------------------------------------------------------------

/// The command IDs this client has taken in the current session, so a command
/// delivered again (a resent envelope after a reconnect, or the same batch
/// twice) never runs a second time.
///
/// Command IDs restart with each session (`c_000000000001` again), so call
/// [`Self::reset`] when a new session starts. Memory is bounded: once
/// [`Self::capacity`] is exceeded, the oldest ID is evicted first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeenCommands {
    capacity: usize,
    ids: HashSet<String>,
    order: VecDeque<String>,
    repeats: usize,
}

impl Default for SeenCommands {
    fn default() -> Self {
        Self::new()
    }
}

impl SeenCommands {
    /// Creates a duplicate-command guard with [`DEFAULT_SEEN_CAPACITY`] (`512`).
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_SEEN_CAPACITY)
    }

    /// Creates a duplicate-command guard retaining at most `capacity.max(1)`
    /// most-recently-seen command IDs.
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            ids: HashSet::new(),
            order: VecDeque::new(),
            repeats: 0,
        }
    }

    /// Maximum number of command IDs retained before oldest-first eviction.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Cumulative number of duplicate command IDs rejected by [`Self::take`].
    pub const fn repeats(&self) -> usize {
        self.repeats
    }

    /// Number of distinct command IDs currently tracked in the active window.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` when no command IDs are currently tracked.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns `true` if `id` is currently in the active deduplication window.
    pub fn contains(&self, id: &str) -> bool {
        self.ids.contains(id)
    }

    /// Records `id` and returns `true` the first time it is seen in the active
    /// window, or increments [`Self::repeats`] and returns `false` for a repeat.
    pub fn take(&mut self, id: impl AsRef<str>) -> bool {
        let id_str = id.as_ref();
        if self.ids.contains(id_str) {
            self.repeats += 1;
            return false;
        }
        let owned = id_str.to_owned();
        self.ids.insert(owned.clone());
        self.order.push_back(owned);
        if self.order.len() > self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.ids.remove(&oldest);
        }
        true
    }

    /// Clears all tracked command IDs for a new session while preserving the
    /// cumulative [`Self::repeats`] counter (matching Swift `SeenCommands.reset`).
    pub fn reset(&mut self) {
        self.ids.clear();
        self.order.clear();
    }

    /// Clears all tracked command IDs and resets [`Self::repeats`] to zero.
    pub fn reset_with_repeats(&mut self) {
        self.reset();
        self.repeats = 0;
    }
}

// ---------------------------------------------------------------------------
// ControlPermission helpers (ControlPermission.swift)
// ---------------------------------------------------------------------------

/// Operating system `(major, minor, patch)` version tuple used to resolve
/// version-dependent macOS System Settings labels and pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OsVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl OsVersion {
    /// Creates an [`OsVersion`] with the given `major`, `minor`, and `patch`.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }
}

/// Resolves the macOS Accessibility / Protection Override naming and System
/// Settings page across macOS releases (clean-room port of `ControlPermission.swift`).
pub struct ControlPermission;

impl ControlPermission {
    /// Permission name on macOS 27.3+.
    pub const OVERRIDE_NAME: &'static str = OVERRIDE_CONTROL_NAME;

    /// Settings page name on macOS 27.0 through 27.2.
    pub const DEVICE_CONTROL_NAME: &'static str = DEVICE_CONTROL_PAGE;

    /// Returns `true` on macOS 27.3 and later, where Accessibility moved to
    /// `"System & App Protection Override"`.
    pub const fn moves_to_override(v: OsVersion) -> bool {
        v.major > 27 || (v.major == 27 && v.minor >= 3)
    }

    /// Returns `true` on macOS 27.0 through 27.2, where the Accessibility link
    /// opens `"Device Control and Data Access"`.
    pub const fn opens_device_control(v: OsVersion) -> bool {
        v.major == 27 && v.minor < 3
    }

    /// Name System Settings displays for the control permission on macOS `v`.
    pub const fn name(v: OsVersion) -> &'static str {
        if Self::moves_to_override(v) {
            Self::OVERRIDE_NAME
        } else {
            DEFAULT_CONTROL_NAME
        }
    }

    /// Page under Privacy & Security holding the switch on macOS `v`.
    pub const fn page(v: OsVersion) -> &'static str {
        if Self::opens_device_control(v) {
            Self::DEVICE_CONTROL_NAME
        } else {
            Self::name(v)
        }
    }

    /// Optional explanatory line shown under the permission row.
    pub fn note(v: OsVersion) -> Option<String> {
        if Self::opens_device_control(v) {
            return Some(format!(
                "On this macOS, System Settings shows this permission under {}. Turn on Freefall there.",
                Self::DEVICE_CONTROL_NAME
            ));
        }
        if !Self::moves_to_override(v) {
            return None;
        }
        Some(format!(
            "On this macOS, Accessibility for apps like Freefall is called {}. \
             You can choose only the apps Freefall may control (Ask First or At Any Time) \
             instead of Bypass System Protections.",
            Self::OVERRIDE_NAME
        ))
    }

    /// VoiceOver hint for the button that opens System Settings for this grant.
    pub fn settings_hint(v: OsVersion) -> String {
        let page = if Self::opens_device_control(v) {
            Self::DEVICE_CONTROL_NAME.to_owned()
        } else {
            format!("Privacy & Security > {}", Self::name(v))
        };
        format!("Opens {page}. Turn on Freefall there.")
    }
}

// ---------------------------------------------------------------------------
// InputReadiness (InputReadiness.swift)
// ---------------------------------------------------------------------------

/// How the user submitted a request (`typed` text vs `spoken` voice).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReadinessInput {
    Typed,
    Spoken,
}

/// App microphone authorization state, read without prompting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MicrophoneState {
    Allowed,
    NotAsked,
    Denied,
    Restricted,
}

impl MicrophoneState {
    /// Wire string representation matching `InputReadiness.Microphone.rawValue`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::NotAsked => "not-asked",
            Self::Denied => "denied",
            Self::Restricted => "restricted",
        }
    }
}

impl fmt::Display for MicrophoneState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const fn default_true() -> bool {
    true
}

/// Snapshot of the app's own OS permission grants, read without prompting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Permissions {
    /// OS screen capture preflight result (may report `false` right after a
    /// grant or update while capture works; see [`Self::screen_frames_seen`]).
    pub screen_recording: bool,
    /// Accessibility / control grant allowing reading and interacting with apps.
    pub accessibility: bool,
    /// Microphone authorization state.
    pub microphone: MicrophoneState,
    /// True when a real screen frame arrived from the capture stream within
    /// [`FRAMES_SEEN_WINDOW`], proving screen capture works despite a false preflight.
    #[serde(default)]
    pub screen_frames_seen: bool,
    /// Input Monitoring grant required only for Drive and Live sessions.
    #[serde(default = "default_true")]
    pub input_monitoring: bool,
}

impl Permissions {
    /// Creates a [`Permissions`] snapshot with Swift's defaults
    /// (`screen_frames_seen = false`, `input_monitoring = true`).
    pub const fn new(
        screen_recording: bool,
        accessibility: bool,
        microphone: MicrophoneState,
    ) -> Self {
        Self {
            screen_recording,
            accessibility,
            microphone,
            screen_frames_seen: false,
            input_monitoring: true,
        }
    }

    /// Sets [`Self::screen_frames_seen`].
    pub const fn with_screen_frames_seen(mut self, screen_frames_seen: bool) -> Self {
        self.screen_frames_seen = screen_frames_seen;
        self
    }

    /// Sets [`Self::input_monitoring`].
    pub const fn with_input_monitoring(mut self, input_monitoring: bool) -> Self {
        self.input_monitoring = input_monitoring;
        self
    }

    /// Screen Recording works: the OS says so, or a live captured frame just proved it.
    pub const fn screen_recording_works(&self) -> bool {
        self.screen_recording || self.screen_frames_seen
    }
}

/// A missing permission or readiness blocker reported to the UI and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReadinessProblem {
    /// Stable identifier written to the status file `doctor` reads.
    pub id: String,
    /// Compact summary for the companion UI (40 characters at most).
    pub short: String,
    /// Detailed explanation of what is missing and how to fix it.
    pub full: String,
}

/// Diagnostics snapshot written so an external CLI (`doctor`, running under a
/// terminal with different OS grants) can inspect what the GUI app is missing.
/// Contains no API keys, no user text, and no paths other than the app's own.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessStatus {
    pub version: u32,
    pub checked_at: String,
    pub app_path: String,
    /// Raw OS screen-capture preflight result.
    pub screen_recording: bool,
    /// True when a captured frame arrived within [`FRAMES_SEEN_WINDOW`].
    /// `true` alongside `screen_recording == false` means preflight gave a false negative.
    pub screen_frames_seen: bool,
    pub accessibility: bool,
    pub microphone: MicrophoneState,
    /// `"saved"`, `"missing"`, or `"not-needed"` for the selected model.
    pub model_key: String,
    pub provider: String,
    /// `None` when the talk shortcut works.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub talk_shortcut_problem: Option<String>,
    /// Ordered list of active problem IDs.
    pub problems: Vec<String>,
}

impl ReadinessStatus {
    /// Builds a [`ReadinessStatus`] from a [`SystemTime`] timestamp and permission snapshot.
    pub fn new(
        checked_at: SystemTime,
        app_path: impl Into<String>,
        permissions: Permissions,
        provider: impl Into<String>,
        model_key: impl Into<String>,
        talk_shortcut_problem: Option<String>,
    ) -> Self {
        Self::with_checked_at_iso(
            format_iso8601_utc(checked_at),
            app_path,
            permissions,
            provider,
            model_key,
            talk_shortcut_problem,
        )
    }

    /// Builds a [`ReadinessStatus`] with a preformatted ISO-8601 UTC timestamp.
    pub fn with_checked_at_iso(
        checked_at: impl Into<String>,
        app_path: impl Into<String>,
        permissions: Permissions,
        provider: impl Into<String>,
        model_key: impl Into<String>,
        talk_shortcut_problem: Option<String>,
    ) -> Self {
        let model_key = model_key.into();
        let mut ids: Vec<String> =
            InputReadiness::problems(&permissions, ReadinessInput::Spoken, false)
                .into_iter()
                .map(|p| p.id)
                .collect();
        if model_key == "missing" {
            ids.push("model-key".to_owned());
        }
        if talk_shortcut_problem.is_some() {
            ids.push("talk-shortcut".to_owned());
        }

        Self {
            version: READINESS_STATUS_VERSION,
            checked_at: checked_at.into(),
            app_path: app_path.into(),
            screen_recording: permissions.screen_recording,
            screen_frames_seen: permissions.screen_frames_seen,
            accessibility: permissions.accessibility,
            microphone: permissions.microphone,
            model_key,
            provider: provider.into(),
            talk_shortcut_problem,
            problems: ids,
        }
    }

    /// Serializes this status as pretty-printed, sorted-key RFC 8259 JSON
    /// (matching Swift's `JSONEncoder` with `[.prettyPrinted, .sortedKeys]`).
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\n");
        push_json_bool(&mut out, "accessibility", self.accessibility, true);
        push_json_str(&mut out, "app_path", &self.app_path, true);
        push_json_str(&mut out, "checked_at", &self.checked_at, true);
        push_json_str(&mut out, "microphone", self.microphone.as_str(), true);
        push_json_str(&mut out, "model_key", &self.model_key, true);
        push_json_str_array(&mut out, "problems", &self.problems, true);
        push_json_str(&mut out, "provider", &self.provider, true);
        push_json_bool(
            &mut out,
            "screen_frames_seen",
            self.screen_frames_seen,
            true,
        );
        push_json_bool(&mut out, "screen_recording", self.screen_recording, true);
        if let Some(ref talk_problem) = self.talk_shortcut_problem {
            push_json_str(&mut out, "talk_shortcut_problem", talk_problem, true);
        }
        push_json_u32(&mut out, "version", self.version, false);
        out.push('}');
        out
    }
}

/// Pre-input readiness verifier checking OS grants before a typed or spoken
/// request is dispatched.
pub struct InputReadiness;

impl InputReadiness {
    /// Returns `true` when `last_frame` is within [`FRAMES_SEEN_WINDOW`]
    /// (`5` seconds) at or before `now`.
    pub fn frames_seen(last_frame: Option<SystemTime>, now: SystemTime) -> bool {
        let Some(last_frame) = last_frame else {
            return false;
        };
        match now.duration_since(last_frame) {
            Ok(age) => age <= FRAMES_SEEN_WINDOW,
            Err(_) => false,
        }
    }

    /// Returns `true` when `last_frame` is within [`FRAMES_SEEN_WINDOW`]
    /// before [`SystemTime::now`].
    pub fn frames_seen_now(last_frame: Option<SystemTime>) -> bool {
        Self::frames_seen(last_frame, SystemTime::now())
    }

    /// Floating-point second variant of [`Self::frames_seen`], matching Swift's
    /// `TimeInterval` check (`age >= 0 && age <= framesSeenWindow`).
    pub fn frames_seen_secs(last_frame_secs: Option<f64>, now_secs: f64) -> bool {
        let Some(last_frame_secs) = last_frame_secs else {
            return false;
        };
        let age = now_secs - last_frame_secs;
        age.is_finite() && (0.0..=FRAMES_SEEN_WINDOW_SECS).contains(&age)
    }

    /// Missing Screen Recording permission problem.
    pub fn screen_recording() -> ReadinessProblem {
        ReadinessProblem {
            id: "screen-recording".to_owned(),
            short: "Allow Screen Recording for Freefall".to_owned(),
            full: format!(
                "Freefall cannot see the screen: Screen Recording is off for Freefall. Open \
                 {SETTINGS_PREFIX} > Screen & System Audio Recording, turn on Freefall \
                 (not your terminal), then quit and reopen Freefall. If it is already on, \
                 remove Freefall with - and add this copy with +."
            ),
        }
    }

    /// Settings note for a switch that appears enabled in System Settings but
    /// still belongs to an older build signature. Returns `None` when both
    /// Screen Recording and Accessibility are working.
    pub fn stale_grant_note(p: &Permissions, page: &str) -> Option<String> {
        let mut off: Vec<&str> = Vec::new();
        if !p.screen_recording_works() {
            off.push("Screen Recording");
        }
        if !p.accessibility {
            off.push(page);
        }
        if off.is_empty() {
            return None;
        }
        Some(format!(
            "Already on for Freefall in System Settings? macOS can keep the entry of an older \
             copy after an update or a rebuild. In {}, select Freefall, remove it with -, \
             add this copy with +, then quit and reopen Freefall.",
            off.join(" and ")
        ))
    }

    /// Convenience wrapper around [`Self::stale_grant_note`] using [`DEFAULT_CONTROL_NAME`].
    pub fn stale_grant_note_default(p: &Permissions) -> Option<String> {
        Self::stale_grant_note(p, DEFAULT_CONTROL_NAME)
    }

    /// Missing Accessibility / Protection Override permission problem.
    pub fn accessibility(control_name: &str, page: &str) -> ReadinessProblem {
        let short = if control_name == DEFAULT_CONTROL_NAME {
            "Allow Accessibility for Freefall"
        } else {
            "Allow Freefall in Protection Override"
        };
        ReadinessProblem {
            id: "accessibility".to_owned(),
            short: short.to_owned(),
            full: format!(
                "Freefall cannot read or use other apps: {control_name} is off for Freefall, \
                 so no screen is sent and nothing is clicked or typed. Open {SETTINGS_PREFIX} > \
                 {page}, turn on Freefall (not your terminal). If it is already on, turn it off \
                 and on again, or remove Freefall with - and add this copy with +."
            ),
        }
    }

    /// Convenience wrapper around [`Self::accessibility`] using [`DEFAULT_CONTROL_NAME`].
    pub fn accessibility_default() -> ReadinessProblem {
        Self::accessibility(DEFAULT_CONTROL_NAME, DEFAULT_CONTROL_NAME)
    }

    /// Microphone readiness problem for `state`. Returns `None` for
    /// [`MicrophoneState::Allowed`] and [`MicrophoneState::NotAsked`]
    /// (starting the mic triggers the OS prompt on first use).
    pub fn microphone(state: MicrophoneState) -> Option<ReadinessProblem> {
        match state {
            MicrophoneState::Allowed | MicrophoneState::NotAsked => None,
            MicrophoneState::Denied => Some(ReadinessProblem {
                id: "microphone".to_owned(),
                short: "Allow the microphone for Freefall".to_owned(),
                full: format!(
                    "Freefall cannot hear you: the microphone is off for Freefall. Open \
                     {SETTINGS_PREFIX} > Microphone and turn on Freefall, or type your request \
                     instead."
                ),
            }),
            MicrophoneState::Restricted => Some(ReadinessProblem {
                id: "microphone".to_owned(),
                short: "The microphone is blocked here".to_owned(),
                full: "Freefall cannot hear you: the microphone is restricted on this Mac \
                       (by a profile or Screen Time). Type your request instead."
                    .to_owned(),
            }),
        }
    }

    /// Missing Input Monitoring problem (required for Drive and Live sessions so
    /// the listen-only input tap stops immediately on user mouse/keyboard input).
    pub fn input_monitoring() -> ReadinessProblem {
        ReadinessProblem {
            id: "input-monitoring".to_owned(),
            short: "Allow Input Monitoring for Drive".to_owned(),
            full: format!(
                "{DRIVE_NEEDS_INPUT_MONITORING}: Freefall must notice when you touch the mouse \
                 or keyboard, to stop at once. Open {SETTINGS_PREFIX} > Input Monitoring, turn \
                 on Freefall (not your terminal), then quit and reopen Freefall. Background \
                 mode works without it."
            ),
        }
    }

    /// Returns every readiness problem blocking `input`, ordered most basic first:
    /// microphone (for spoken input), Screen Recording, Accessibility, and
    /// Input Monitoring (only when `drive_or_live` is `true`).
    pub fn problems(
        p: &Permissions,
        input: ReadinessInput,
        drive_or_live: bool,
    ) -> Vec<ReadinessProblem> {
        Self::problems_with_control(
            p,
            input,
            drive_or_live,
            DEFAULT_CONTROL_NAME,
            DEFAULT_CONTROL_NAME,
        )
    }

    /// Variant of [`Self::problems`] accepting explicit OS-version-specific
    /// `control_name` and `page` labels from [`ControlPermission`].
    pub fn problems_with_control(
        p: &Permissions,
        input: ReadinessInput,
        drive_or_live: bool,
        control_name: &str,
        page: &str,
    ) -> Vec<ReadinessProblem> {
        let mut out = Vec::new();
        if input == ReadinessInput::Spoken
            && let Some(mic) = Self::microphone(p.microphone)
        {
            out.push(mic);
        }
        if !p.screen_recording_works() {
            out.push(Self::screen_recording());
        }
        if !p.accessibility {
            out.push(Self::accessibility(control_name, page));
        }
        if drive_or_live && !p.input_monitoring {
            out.push(Self::input_monitoring());
        }
        out
    }

    /// Returns the first problem stopping this request, or `None` when it may proceed.
    pub fn blocking(
        p: &Permissions,
        input: ReadinessInput,
        drive_or_live: bool,
    ) -> Option<ReadinessProblem> {
        Self::problems(p, input, drive_or_live).into_iter().next()
    }

    /// Variant of [`Self::blocking`] accepting explicit `control_name` and `page`.
    pub fn blocking_with_control(
        p: &Permissions,
        input: ReadinessInput,
        drive_or_live: bool,
        control_name: &str,
        page: &str,
    ) -> Option<ReadinessProblem> {
        Self::problems_with_control(p, input, drive_or_live, control_name, page)
            .into_iter()
            .next()
    }

    /// Canonical Freefall diagnostics path relative to `home`:
    /// `<home>/Library/Application Support/Freefall/readiness.json`.
    pub fn status_path(home: impl AsRef<Path>) -> PathBuf {
        home.as_ref()
            .join("Library")
            .join("Application Support")
            .join("Freefall")
            .join("readiness.json")
    }

    /// Atomically writes `status` as pretty-printed, sorted-key JSON readable
    /// only by the current user on Unix (`0o700` dir, `0o600` file).
    ///
    /// Never panics or propagates I/O errors (returns `true` on success, `false`
    /// on failure), matching Swift's `InputReadiness.write(_:to:)`.
    pub fn write(status: &ReadinessStatus, path: &Path) -> bool {
        write_status_file(status, path)
    }
}

/// Formats `time` as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`),
/// matching Swift's default `ISO8601DateFormatter`.
pub fn format_iso8601_utc(time: SystemTime) -> String {
    let total_secs: i64 = match time.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(e) => {
            let d = e.duration();
            let secs = d.as_secs() as i64;
            if d.subsec_nanos() > 0 {
                -(secs + 1)
            } else {
                -secs
            }
        }
    };
    format_unix_secs_iso8601_utc(total_secs)
}

/// Formats a signed Unix timestamp (seconds since `1970-01-01T00:00:00Z`) as
/// an ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_unix_secs_iso8601_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's proleptic Gregorian `civil_from_days` algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn write_status_file(status: &ReadinessStatus, path: &Path) -> bool {
    let json = status.to_json_pretty();
    let Some(dir) = path.parent() else {
        return false;
    };
    if !dir.as_os_str().is_empty() {
        if fs::create_dir_all(dir).is_err() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
        }
    }

    let seq = WRITE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("readiness.json");
    let tmp_path = dir.join(format!(".{file_name}.{pid}.{seq}.tmp"));

    if fs::write(&tmp_path, json.as_bytes()).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return false;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }

    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return false;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }

    true
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_str(out: &mut String, key: &str, value: &str, comma: bool) {
    out.push_str("  \"");
    out.push_str(key);
    out.push_str("\": ");
    push_json_escaped(out, value);
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn push_json_bool(out: &mut String, key: &str, value: bool, comma: bool) {
    out.push_str("  \"");
    out.push_str(key);
    out.push_str("\": ");
    out.push_str(if value { "true" } else { "false" });
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn push_json_u32(out: &mut String, key: &str, value: u32, comma: bool) {
    use std::fmt::Write as _;
    let _ = write!(out, "  \"{key}\": {value}");
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn push_json_str_array(out: &mut String, key: &str, values: &[String], comma: bool) {
    out.push_str("  \"");
    out.push_str(key);
    out.push_str("\": ");
    if values.is_empty() {
        out.push_str("[]");
    } else {
        out.push_str("[\n");
        for (idx, item) in values.iter().enumerate() {
            out.push_str("    ");
            push_json_escaped(out, item);
            if idx + 1 < values.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("  ]");
    }
    if comma {
        out.push(',');
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_types_are_send_and_sync() {
        assert_send_sync::<SeenCommands>();
        assert_send_sync::<OsVersion>();
        assert_send_sync::<ReadinessInput>();
        assert_send_sync::<MicrophoneState>();
        assert_send_sync::<Permissions>();
        assert_send_sync::<ReadinessProblem>();
        assert_send_sync::<ReadinessStatus>();
    }

    // --- SeenCommands tests (mirroring SeenCommandsTests.swift) ---

    #[test]
    fn a_command_delivered_again_is_not_taken_twice() {
        let mut seen = SeenCommands::new();
        assert_eq!(seen.capacity(), DEFAULT_SEEN_CAPACITY);
        assert!(seen.is_empty());

        let taken: Vec<bool> = [
            "c_000000000001",
            "c_000000000002",
            "c_000000000001",
            "c_000000000002",
        ]
        .into_iter()
        .map(|id| seen.take(id))
        .collect();

        assert_eq!(taken, vec![true, true, false, false]);
        assert_eq!(seen.repeats(), 2);
        assert_eq!(seen.len(), 2);
        assert!(seen.contains("c_000000000001"));
        assert!(seen.contains("c_000000000002"));
        assert!(!seen.contains("c_000000000003"));
    }

    #[test]
    fn a_new_session_numbers_from_one_again() {
        let mut seen = SeenCommands::new();
        let first = seen.take("c_000000000001");
        let dup = seen.take("c_000000000001");
        assert!(first);
        assert!(!dup);
        assert_eq!(seen.repeats(), 1);

        seen.reset();
        assert!(seen.is_empty());
        // Swift's `reset()` preserves `repeats`.
        assert_eq!(seen.repeats(), 1);

        let again = seen.take(String::from("c_000000000001"));
        assert!(again);
        assert_eq!(seen.len(), 1);

        seen.reset_with_repeats();
        assert!(seen.is_empty());
        assert_eq!(seen.repeats(), 0);
    }

    #[test]
    fn memory_is_bounded_oldest_first() {
        let mut seen = SeenCommands::with_capacity(2);
        let taken: Vec<bool> = ["a", "b", "c", "c", "b", "a"]
            .into_iter()
            .map(|id| seen.take(id))
            .collect();

        // "a" was forgotten when "c" came in: the oldest ID left the window.
        assert_eq!(taken, vec![true, true, true, false, false, true]);
        assert_eq!(seen.repeats(), 2);
        assert_eq!(seen.len(), 2);
        assert!(seen.contains("c"));
        assert!(seen.contains("a"));
        assert!(!seen.contains("b"));
    }

    #[test]
    fn zero_capacity_is_clamped_to_one() {
        let mut seen = SeenCommands::with_capacity(0);
        assert_eq!(seen.capacity(), 1);
        assert!(seen.take("x"));
        assert!(!seen.take("x"));
        assert_eq!(seen.repeats(), 1);
        assert!(seen.take("y"));
        assert!(!seen.contains("x"));
        assert!(seen.contains("y"));
        assert!(seen.take("x"));
        assert_eq!(seen.len(), 1);
    }

    // --- ControlPermission tests (mirroring ControlPermissionTests.swift) ---

    #[test]
    fn older_macos_keeps_accessibility_and_no_note() {
        for v in [OsVersion::new(14, 0, 0), OsVersion::new(26, 6, 0)] {
            assert_eq!(ControlPermission::name(v), "Accessibility");
            assert_eq!(ControlPermission::page(v), "Accessibility");
            assert_eq!(ControlPermission::note(v), None);
            assert_eq!(
                ControlPermission::settings_hint(v),
                "Opens Privacy & Security > Accessibility. Turn on Freefall there."
            );
        }
    }

    #[test]
    fn macos_27_before_point_3_opens_device_control() {
        for v in [OsVersion::new(27, 0, 0), OsVersion::new(27, 2, 1)] {
            assert_eq!(ControlPermission::name(v), "Accessibility");
            assert_eq!(ControlPermission::page(v), "Device Control and Data Access");
            let note = ControlPermission::note(v).expect("expected note on 27.0..27.2");
            assert!(note.contains("under Device Control and Data Access"));
            assert_eq!(
                ControlPermission::settings_hint(v),
                "Opens Device Control and Data Access. Turn on Freefall there."
            );
        }
    }

    #[test]
    fn macos_27_point_3_and_later_name_override_page() {
        for v in [
            OsVersion::new(27, 3, 0),
            OsVersion::new(27, 4, 0),
            OsVersion::new(28, 0, 0),
        ] {
            assert_eq!(
                ControlPermission::name(v),
                "System & App Protection Override"
            );
            assert_eq!(
                ControlPermission::page(v),
                "System & App Protection Override"
            );
            let note = ControlPermission::note(v).expect("expected note on 27.3+");
            assert!(note.contains("System & App Protection Override"));
            assert!(note.contains("choose only the apps Freefall may control"));
            assert!(note.contains("instead of Bypass System Protections"));
            assert_eq!(
                ControlPermission::settings_hint(v),
                "Opens Privacy & Security > System & App Protection Override. Turn on Freefall there."
            );
        }
    }

    // --- InputReadiness tests ---

    #[test]
    fn microphone_wire_names_match_swift() {
        assert_eq!(MicrophoneState::Allowed.as_str(), "allowed");
        assert_eq!(MicrophoneState::NotAsked.as_str(), "not-asked");
        assert_eq!(MicrophoneState::Denied.as_str(), "denied");
        assert_eq!(MicrophoneState::Restricted.as_str(), "restricted");
        assert_eq!(format!("{}", MicrophoneState::NotAsked), "not-asked");
    }

    #[test]
    fn frames_seen_window_boundaries() {
        let now = UNIX_EPOCH + Duration::from_secs(1_000);
        assert!(!InputReadiness::frames_seen(None, now));
        assert!(InputReadiness::frames_seen(Some(now), now));
        assert!(InputReadiness::frames_seen(
            Some(now - Duration::from_secs(5)),
            now
        ));
        assert!(!InputReadiness::frames_seen(
            Some(now - Duration::from_millis(5_001)),
            now
        ));
        assert!(!InputReadiness::frames_seen(
            Some(now - Duration::from_secs(60)),
            now
        ));
        // Future timestamp (negative age) does not count as proof.
        assert!(!InputReadiness::frames_seen(
            Some(now + Duration::from_millis(1)),
            now
        ));

        // Floating-point seconds helper checks edge cases too.
        assert!(!InputReadiness::frames_seen_secs(None, 100.0));
        assert!(InputReadiness::frames_seen_secs(Some(95.0), 100.0));
        assert!(!InputReadiness::frames_seen_secs(Some(94.999), 100.0));
        assert!(!InputReadiness::frames_seen_secs(Some(100.001), 100.0));
        assert!(!InputReadiness::frames_seen_secs(Some(f64::NAN), 100.0));
        assert!(!InputReadiness::frames_seen_secs(
            Some(f64::INFINITY),
            100.0
        ));
    }

    #[test]
    fn all_problem_short_labels_fit_companion_40_char_limit() {
        let all = [
            InputReadiness::screen_recording(),
            InputReadiness::accessibility_default(),
            InputReadiness::accessibility(OVERRIDE_CONTROL_NAME, OVERRIDE_CONTROL_NAME),
            InputReadiness::microphone(MicrophoneState::Denied).unwrap(),
            InputReadiness::microphone(MicrophoneState::Restricted).unwrap(),
            InputReadiness::input_monitoring(),
        ];
        for p in &all {
            assert!(
                p.short.chars().count() <= MAX_PROBLEM_SHORT_LEN,
                "problem {:?} short {:?} exceeded {MAX_PROBLEM_SHORT_LEN} chars",
                p.id,
                p.short
            );
            assert!(!p.full.is_empty());
        }
    }

    #[test]
    fn typed_request_without_screen_recording_is_blocked() {
        let p = Permissions::new(false, true, MicrophoneState::Allowed);
        let blocking = InputReadiness::blocking(&p, ReadinessInput::Typed, false)
            .expect("expected screen-recording blocker");
        assert_eq!(blocking.id, "screen-recording");
        let expected_msg = "Screen Recording is off for Freefall";
        assert!(blocking.full.contains(expected_msg));
    }

    #[test]
    fn preflight_false_negative_passes_when_screen_frames_seen() {
        let p =
            Permissions::new(false, true, MicrophoneState::Allowed).with_screen_frames_seen(true);
        assert!(p.screen_recording_works());
        assert_eq!(
            InputReadiness::blocking(&p, ReadinessInput::Typed, false),
            None
        );
        assert_eq!(InputReadiness::stale_grant_note_default(&p), None);
    }

    #[test]
    fn typed_works_with_denied_mic_while_spoken_blocks_on_mic_first() {
        let p = Permissions::new(true, true, MicrophoneState::Denied);
        assert_eq!(
            InputReadiness::blocking(&p, ReadinessInput::Typed, false),
            None
        );

        let spoken = InputReadiness::blocking(&p, ReadinessInput::Spoken, false)
            .expect("spoken must block on denied mic");
        assert_eq!(spoken.id, "microphone");
        assert!(spoken.full.contains("the microphone is off for Freefall"));

        let not_asked = Permissions::new(true, true, MicrophoneState::NotAsked);
        assert_eq!(
            InputReadiness::blocking(&not_asked, ReadinessInput::Spoken, false),
            None
        );

        let restricted = Permissions::new(true, true, MicrophoneState::Restricted);
        let restricted_prob = InputReadiness::blocking(&restricted, ReadinessInput::Spoken, false)
            .expect("spoken must block on restricted mic");
        assert_eq!(restricted_prob.id, "microphone");
        assert_eq!(restricted_prob.short, "The microphone is blocked here");
        assert!(restricted_prob.full.contains("Screen Time"));
    }

    #[test]
    fn problems_order_and_drive_or_live_input_monitoring() {
        let p =
            Permissions::new(false, false, MicrophoneState::Denied).with_input_monitoring(false);

        let typed_bg: Vec<String> = InputReadiness::problems(&p, ReadinessInput::Typed, false)
            .into_iter()
            .map(|x| x.id)
            .collect();
        assert_eq!(typed_bg, vec!["screen-recording", "accessibility"]);

        let spoken_drive: Vec<String> = InputReadiness::problems(&p, ReadinessInput::Spoken, true)
            .into_iter()
            .map(|x| x.id)
            .collect();
        assert_eq!(
            spoken_drive,
            vec![
                "microphone",
                "screen-recording",
                "accessibility",
                "input-monitoring",
            ]
        );

        let im = InputReadiness::input_monitoring();
        assert!(im.full.starts_with(DRIVE_NEEDS_INPUT_MONITORING));
        assert!(im.full.contains("Background mode works without it."));
    }

    #[test]
    fn accessibility_control_name_and_stale_grant_note() {
        let override_prob =
            InputReadiness::accessibility(OVERRIDE_CONTROL_NAME, OVERRIDE_CONTROL_NAME);
        assert_eq!(override_prob.short, "Allow Freefall in Protection Override");
        assert!(override_prob.full.contains(OVERRIDE_CONTROL_NAME));

        let device_ctrl = InputReadiness::accessibility(DEFAULT_CONTROL_NAME, DEVICE_CONTROL_PAGE);
        assert_eq!(device_ctrl.short, "Allow Accessibility for Freefall");
        assert!(device_ctrl.full.contains(DEVICE_CONTROL_PAGE));

        let both_off = Permissions::new(false, false, MicrophoneState::Allowed);
        let note = InputReadiness::stale_grant_note(&both_off, DEVICE_CONTROL_PAGE)
            .expect("expected stale grant note");
        assert!(note.contains("In Screen Recording and Device Control and Data Access,"));

        let only_ax = Permissions::new(true, false, MicrophoneState::Allowed);
        let note_ax = InputReadiness::stale_grant_note_default(&only_ax).expect("expected ax note");
        assert!(note_ax.contains("In Accessibility, select Freefall"));

        let all_ok = Permissions::new(true, true, MicrophoneState::Denied);
        assert_eq!(InputReadiness::stale_grant_note_default(&all_ok), None);
    }

    #[test]
    fn iso8601_utc_formatting_handles_epoch_leap_days_and_pre_epoch() {
        assert_eq!(format_unix_secs_iso8601_utc(0), "1970-01-01T00:00:00Z");
        // 2024-02-29T23:59:59Z (leap day)
        assert_eq!(
            format_unix_secs_iso8601_utc(1_709_251_199),
            "2024-02-29T23:59:59Z"
        );
        // 2024-03-01T00:00:00Z
        assert_eq!(
            format_unix_secs_iso8601_utc(1_709_251_200),
            "2024-03-01T00:00:00Z"
        );
        // 1969-12-31T23:59:59Z
        assert_eq!(format_unix_secs_iso8601_utc(-1), "1969-12-31T23:59:59Z");
        assert_eq!(
            format_iso8601_utc(UNIX_EPOCH + Duration::from_secs(1_709_251_200)),
            "2024-03-01T00:00:00Z"
        );
    }

    #[test]
    fn status_problems_and_json_match_freefall_doctor_contract() {
        let p = Permissions::new(false, true, MicrophoneState::Allowed);
        let status = ReadinessStatus::new(
            UNIX_EPOCH + Duration::from_secs(1_709_251_200),
            "/Applications/Freefall.app",
            p,
            "OpenAI",
            "missing",
            None,
        );
        assert_eq!(status.version, 1);
        assert_eq!(status.checked_at, "2024-03-01T00:00:00Z");
        assert_eq!(status.problems, vec!["screen-recording", "model-key"]);

        let json = status.to_json_pretty();
        assert!(json.contains("\"accessibility\": true,"));
        assert!(json.contains("\"app_path\": \"/Applications/Freefall.app\","));
        assert!(json.contains("\"checked_at\": \"2024-03-01T00:00:00Z\","));
        assert!(json.contains("\"microphone\": \"allowed\","));
        assert!(json.contains("\"model_key\": \"missing\","));
        assert!(json.contains("\"provider\": \"OpenAI\","));
        assert!(json.contains("\"screen_frames_seen\": false,"));
        assert!(json.contains("\"screen_recording\": false,"));
        assert!(json.contains("\"version\": 1\n}"));
        assert!(!json.contains("talk_shortcut_problem"));

        // Verify false-negative preflight with frames seen clears screen-recording.
        let with_frames = p.with_screen_frames_seen(true);
        let status_frames = ReadinessStatus::new(
            UNIX_EPOCH + Duration::from_secs(1_709_251_200),
            "C:\\Program Files\\SkyStrike\\skystrike.exe",
            with_frames,
            "OpenAI",
            "missing",
            Some("hotkey \"ctrl+space\" taken".to_owned()),
        );
        assert!(!status_frames.screen_recording);
        assert!(status_frames.screen_frames_seen);
        assert_eq!(status_frames.problems, vec!["model-key", "talk-shortcut"]);

        let json2 = status_frames.to_json_pretty();
        assert!(
            json2.contains("\"app_path\": \"C:\\\\Program Files\\\\SkyStrike\\\\skystrike.exe\",")
        );
        assert!(json2.contains("\"talk_shortcut_problem\": \"hotkey \\\"ctrl+space\\\" taken\","));
    }

    #[test]
    fn status_path_and_atomic_write_roundtrip() {
        let base = std::env::temp_dir().join(format!(
            "skystrike_ff_seen_cmds_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        let path = InputReadiness::status_path(&base);
        let expected_suffix = Path::new("Library")
            .join("Application Support")
            .join("Freefall")
            .join("readiness.json");
        assert!(path.ends_with(&expected_suffix));

        let perms = Permissions::new(true, true, MicrophoneState::Allowed);
        let status = ReadinessStatus::new(
            UNIX_EPOCH,
            "/Applications/Freefall.app",
            perms,
            "Anthropic",
            "saved",
            None,
        );
        assert!(status.problems.is_empty());
        assert!(InputReadiness::write(&status, &path));

        let content = fs::read_to_string(&path).expect("status file written");
        assert_eq!(content, status.to_json_pretty());
        assert!(content.contains("\"problems\": [],"));

        // Overwriting existing file succeeds atomically.
        let status2 = ReadinessStatus::new(
            UNIX_EPOCH + Duration::from_secs(60),
            "/Applications/Freefall.app",
            perms,
            "OpenAI",
            "missing",
            None,
        );
        assert!(InputReadiness::write(&status2, &path));
        let content2 = fs::read_to_string(&path).expect("status file overwritten");
        assert_eq!(content2, status2.to_json_pretty());

        // Writing to a directory path fails gracefully without panicking.
        assert!(!InputReadiness::write(&status2, &base));

        let _ = fs::remove_dir_all(&base);
    }
}
