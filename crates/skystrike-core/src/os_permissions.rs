//! Cross-platform OS permission evaluation and Windows mic/capture/accessibility
//! permission tracking, ported from OpenSky's `app/permissions.js` into pure Rust.
//!
//! Covers:
//! - Platform-aware permission status evaluation for Windows, macOS, GNOME, Hyprland, and X11.
//! - PATH executable probing (`is_executable_in_path`).
//! - macOS microphone permission request flow (`request_microphone`).
//! - Stale macOS TCC entry cleanup (`OldAccess`, once per permission kind per process).
//! - Stateful runtime `PermissionTracker` for verifying Windows `Test`-state screen/mic
//!   probes and tracking UIPI elevated-window restrictions.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default timeout for `/usr/bin/tccutil` invocations (matches OpenSky's 5000 ms limit).
const TCCUTIL_TIMEOUT: Duration = Duration::from_secs(5);

/// Target operating system family for permission evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsPlatform {
    Windows,
    MacOs,
    Linux,
}

impl OsPlatform {
    /// Returns the compile-time host platform.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Linux
        }
    }

    /// Maps a Node.js `process.platform` string (`"win32"`, `"darwin"`, `"linux"`, …)
    /// into [`OsPlatform`].
    #[must_use]
    pub fn from_node_platform(platform: &str) -> Self {
        match platform {
            "win32" => Self::Windows,
            "darwin" => Self::MacOs,
            _ => Self::Linux,
        }
    }
}

/// Logical OS permission categories tracked by SkyStrike.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionKind {
    /// Accessibility / input injection permission.
    Input,
    /// Screen / display capture permission.
    Screen,
    /// Microphone audio capture permission.
    Mic,
}

impl PermissionKind {
    /// Returns the macOS TCC service name used by `tccutil reset <service> <bundle_id>`.
    #[must_use]
    pub const fn tcc_service(self) -> &'static str {
        match self {
            Self::Input => "Accessibility",
            Self::Screen => "ScreenCapture",
            Self::Mic => "Microphone",
        }
    }
}

/// Evaluated UI/action state for an individual permission category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionState {
    /// Permission is granted or does not require an upfront OS prompt.
    Ready,
    /// User can grant permission via a native OS prompt.
    Allow,
    /// Previously denied; user must enable it in OS privacy settings.
    Settings,
    /// Blocked by system/MDM policy and cannot be toggled by the user.
    Restricted,
    /// Requires a live capture/probe test to verify access at runtime.
    Test,
    /// Missing required OS tooling or unsupported desktop session.
    Help,
}

impl PermissionState {
    /// Returns `true` when the capability is ready to use without further action.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Returns `true` when the user must intervene (allow, open settings, or fix tooling).
    #[must_use]
    pub const fn needs_user_action(self) -> bool {
        matches!(
            self,
            Self::Allow | Self::Settings | Self::Restricted | Self::Help
        )
    }
}

/// Media device kind queried via [`SystemPermissionProbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Microphone,
    Screen,
}

/// Raw OS media access status reported by the host platform (e.g. macOS AVFoundation/TCC).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaAccessStatus {
    Granted,
    Denied,
    Restricted,
    #[default]
    NotDetermined,
}

impl MediaAccessStatus {
    /// Parses an Electron/macOS status string (`"granted"`, `"denied"`, `"restricted"`, …).
    #[must_use]
    pub fn from_status_str(status: &str) -> Self {
        match status {
            "granted" => Self::Granted,
            "denied" => Self::Denied,
            "restricted" => Self::Restricted,
            _ => Self::NotDetermined,
        }
    }
}

/// Snapshot of evaluated OS permissions across input, screen capture, and microphone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionSnapshot {
    pub input: PermissionState,
    pub screen: PermissionState,
    pub mic: PermissionState,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_detail: Option<String>,
}

impl PermissionSnapshot {
    /// Returns the state for a specific [`PermissionKind`].
    #[must_use]
    pub const fn state_for(&self, kind: PermissionKind) -> PermissionState {
        match kind {
            PermissionKind::Input => self.input,
            PermissionKind::Screen => self.screen,
            PermissionKind::Mic => self.mic,
        }
    }

    /// Returns `true` if input, screen, and microphone are all [`PermissionState::Ready`].
    #[must_use]
    pub const fn all_ready(&self) -> bool {
        self.input.is_ready() && self.screen.is_ready() && self.mic.is_ready()
    }
}

/// Linux desktop session metadata used to evaluate X11, Hyprland, and GNOME permissions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxDesktopEnv {
    pub hyprland: bool,
    pub gnome: bool,
    pub wayland_display: Option<String>,
}

impl LinuxDesktopEnv {
    /// Captures Linux session indicators from the current process environment.
    #[must_use]
    pub fn from_env() -> Self {
        let hyprland =
            std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some_and(|v| !v.is_empty());
        let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
        let gnome = desktop
            .split(':')
            .any(|part| part.eq_ignore_ascii_case("gnome"));
        let wayland_display = std::env::var("WAYLAND_DISPLAY")
            .ok()
            .filter(|v| !v.is_empty());
        Self {
            hyprland,
            gnome,
            wayland_display,
        }
    }

    /// Returns `true` when `WAYLAND_DISPLAY` is set and non-empty.
    #[must_use]
    pub fn has_wayland_display(&self) -> bool {
        self.wayland_display
            .as_deref()
            .is_some_and(|v| !v.is_empty())
    }
}

/// Errors produced by OS permission requests.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PermissionError {
    #[error("Microphone access is restricted by system policy.")]
    MicrophoneRestricted,
    #[error(
        "Turn on SkyStrike in System Settings -> Privacy & Security -> Microphone. Then quit and reopen SkyStrike."
    )]
    MicrophoneDenied,
    #[error("Failed to open OS privacy settings: {0}")]
    OpenSettingsFailed(String),
}

/// Abstraction over host OS media and accessibility permission APIs.
pub trait SystemPermissionProbe {
    /// Returns the current media access status for `kind`.
    fn media_access_status(&self, kind: MediaKind) -> MediaAccessStatus;

    /// Returns whether the process is a trusted accessibility client.
    fn is_trusted_accessibility_client(&self, prompt: bool) -> bool;

    /// Prompts the user for media access and returns `true` if granted.
    fn ask_for_media_access(&self, kind: MediaKind) -> bool;
}

/// Default no-op [`SystemPermissionProbe`] suitable for Windows/Linux or headless tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultSystemProbe;

impl SystemPermissionProbe for DefaultSystemProbe {
    fn media_access_status(&self, _kind: MediaKind) -> MediaAccessStatus {
        MediaAccessStatus::NotDetermined
    }

    fn is_trusted_accessibility_client(&self, _prompt: bool) -> bool {
        false
    }

    fn ask_for_media_access(&self, _kind: MediaKind) -> bool {
        false
    }
}

/// Checks whether `binary` is executable on the current process `PATH`.
#[must_use]
pub fn is_executable_in_path(binary: &str) -> bool {
    match std::env::var_os("PATH") {
        Some(path_var) => is_executable_in_path_list(binary, &path_var),
        None => false,
    }
}

/// Checks whether `binary` exists as an executable file in any directory listed in `path_var`.
#[must_use]
pub fn is_executable_in_path_list(binary: &str, path_var: &OsStr) -> bool {
    if binary.is_empty() {
        return false;
    }
    for dir in std::env::split_paths(path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return true;
        }
        #[cfg(windows)]
        {
            if candidate.extension().is_none() {
                for ext in windows_pathext_candidates() {
                    let with_ext = dir.join(format!("{binary}{ext}"));
                    if is_executable_file(&with_ext) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    meta.is_file()
}

#[cfg(windows)]
fn windows_pathext_candidates() -> Vec<String> {
    match std::env::var("PATHEXT") {
        Ok(val) if !val.is_empty() => val
            .split(';')
            .filter(|ext| !ext.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        _ => vec![
            ".EXE".to_owned(),
            ".CMD".to_owned(),
            ".BAT".to_owned(),
            ".COM".to_owned(),
        ],
    }
}

/// Evaluates OS permissions for the specified platform, system probe, Linux desktop environment,
/// and binary availability checker.
///
/// Mirrors OpenSky's `permissions(platform, system, hypr, env, has, gnome)` logic.
pub fn evaluate_permissions<P, F>(
    platform: OsPlatform,
    system: &P,
    linux: &LinuxDesktopEnv,
    mut has_binary: F,
) -> PermissionSnapshot
where
    P: SystemPermissionProbe + ?Sized,
    F: FnMut(&str) -> bool,
{
    match platform {
        OsPlatform::MacOs => {
            let mic_status = system.media_access_status(MediaKind::Microphone);
            let input = if system.is_trusted_accessibility_client(false) {
                PermissionState::Ready
            } else {
                PermissionState::Allow
            };
            let screen =
                if system.media_access_status(MediaKind::Screen) == MediaAccessStatus::Granted {
                    PermissionState::Ready
                } else {
                    PermissionState::Allow
                };
            let mic = match mic_status {
                MediaAccessStatus::Granted => PermissionState::Ready,
                MediaAccessStatus::Denied => PermissionState::Settings,
                MediaAccessStatus::Restricted => PermissionState::Restricted,
                MediaAccessStatus::NotDetermined => PermissionState::Allow,
            };
            PermissionSnapshot {
                input,
                screen,
                mic,
                detail: "Allow Accessibility to click and type.".to_owned(),
                screen_detail: None,
            }
        }
        OsPlatform::Windows => PermissionSnapshot {
            input: PermissionState::Ready,
            screen: PermissionState::Test,
            mic: PermissionState::Test,
            detail: "Standard apps only. Windows protects elevated windows.".to_owned(),
            screen_detail: None,
        },
        OsPlatform::Linux => {
            if linux.gnome {
                let python = has_binary("python3");
                let state = if python {
                    PermissionState::Test
                } else {
                    PermissionState::Help
                };
                let detail = if python {
                    "Choose a display and turn on \"Allow Remote Interaction\"."
                } else {
                    "Install python3 and recheck."
                };
                return PermissionSnapshot {
                    input: state,
                    screen: state,
                    mic: PermissionState::Test,
                    detail: detail.to_owned(),
                    screen_detail: Some(
                        "Uses the same GNOME permission as desktop control.".to_owned(),
                    ),
                };
            }

            let required_bins: &[&str] = if linux.hyprland {
                &["hyprctl", "wtype", "wlrctl"]
            } else {
                &["xdotool"]
            };
            let missing: Vec<&str> = required_bins
                .iter()
                .copied()
                .filter(|bin| !has_binary(bin))
                .collect();
            let unsupported = linux.has_wayland_display() && !linux.hyprland;
            let has_grim = !linux.hyprland || has_binary("grim");

            let input = if unsupported || !missing.is_empty() {
                PermissionState::Help
            } else {
                PermissionState::Ready
            };
            let screen = if linux.hyprland && !has_grim {
                PermissionState::Help
            } else {
                PermissionState::Test
            };
            let detail = if unsupported {
                "Use GNOME, Hyprland or an X11 session.".to_owned()
            } else if !missing.is_empty() {
                format!("Install {} and recheck.", missing.join(", "))
            } else if linux.hyprland {
                "Hyprland tools found. Use one display.".to_owned()
            } else {
                "X11 input via xdotool.".to_owned()
            };
            let screen_detail = if linux.hyprland && !has_grim {
                Some("Install grim to capture your display.".to_owned())
            } else {
                None
            };

            PermissionSnapshot {
                input,
                screen,
                mic: PermissionState::Test,
                detail,
                screen_detail,
            }
        }
    }
}

/// Convenience wrapper evaluating permissions for the current host OS and environment.
#[must_use]
pub fn evaluate_current_permissions<P>(system: &P) -> PermissionSnapshot
where
    P: SystemPermissionProbe + ?Sized,
{
    let linux = LinuxDesktopEnv::from_env();
    evaluate_permissions(OsPlatform::current(), system, &linux, is_executable_in_path)
}

/// Requests microphone access following macOS/OpenSky semantics:
/// - Returns `Ok(())` immediately if already granted.
/// - Returns [`PermissionError::MicrophoneRestricted`] if blocked by system policy.
/// - Prompts the OS when status is [`MediaAccessStatus::NotDetermined`].
/// - Invokes `open_settings` (when provided) if previously denied, then returns
///   [`PermissionError::MicrophoneDenied`].
pub fn request_microphone<P, F>(system: &P, open_settings: Option<F>) -> Result<(), PermissionError>
where
    P: SystemPermissionProbe + ?Sized,
    F: FnOnce() -> Result<(), String>,
{
    let status = system.media_access_status(MediaKind::Microphone);
    match status {
        MediaAccessStatus::Granted => Ok(()),
        MediaAccessStatus::Restricted => Err(PermissionError::MicrophoneRestricted),
        MediaAccessStatus::NotDetermined => {
            if system.ask_for_media_access(MediaKind::Microphone) {
                Ok(())
            } else {
                Err(PermissionError::MicrophoneDenied)
            }
        }
        MediaAccessStatus::Denied => {
            if let Some(open) = open_settings {
                open().map_err(PermissionError::OpenSettingsFailed)?;
            }
            Err(PermissionError::MicrophoneDenied)
        }
    }
}

/// Extracts `<key>CFBundleIdentifier</key><string>...</string>` from an Apple Info.plist XML body.
///
/// Only accepts bundle identifiers consisting of `[A-Za-z0-9_.-]+` (matching OpenSky's regex).
#[must_use]
pub fn extract_bundle_identifier(plist_xml: &str) -> Option<String> {
    const KEY_TAG: &str = "<key>CFBundleIdentifier</key>";
    const STR_OPEN: &str = "<string>";
    const STR_CLOSE: &str = "</string>";

    let mut rest = plist_xml;
    while let Some(key_idx) = rest.find(KEY_TAG) {
        let after_key = &rest[key_idx + KEY_TAG.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_open) = trimmed.strip_prefix(STR_OPEN)
            && let Some(close_idx) = after_open.find(STR_CLOSE)
        {
            let candidate = &after_open[..close_idx];
            if !candidate.is_empty()
                && candidate
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
            {
                return Some(candidate.to_owned());
            }
        }
        rest = after_key;
    }
    None
}

/// Clears stale macOS TCC permission entries for a bundle ID at most once per
/// [`PermissionKind`] per process lifetime.
///
/// Mirrors OpenSky's `OldAccess` class: if a previous build with the same bundle ID
/// was granted access, macOS may show the app enabled while refusing the new signature.
/// Clearing is guarded to run at most once per kind so a fresh grant is never wiped.
#[derive(Debug, Clone)]
pub struct OldAccess {
    plist_path: PathBuf,
    cleared: HashSet<PermissionKind>,
}

impl OldAccess {
    /// Creates a new tracker pointing at the bundle's `Info.plist`.
    #[must_use]
    pub fn new(plist_path: impl Into<PathBuf>) -> Self {
        Self {
            plist_path: plist_path.into(),
            cleared: HashSet::new(),
        }
    }

    /// Returns the configured `Info.plist` path.
    #[must_use]
    pub fn plist_path(&self) -> &Path {
        &self.plist_path
    }

    /// Returns `true` if `clear` has already been attempted for `kind`.
    #[must_use]
    pub fn was_attempted(&self, kind: PermissionKind) -> bool {
        self.cleared.contains(&kind)
    }

    /// Attempts to reset the stale TCC entry for `kind` using `std::fs::read_to_string`
    /// and `/usr/bin/tccutil` with a 5-second timeout.
    pub fn clear(&mut self, kind: PermissionKind) -> bool {
        self.clear_with(
            kind,
            |path| std::fs::read_to_string(path).ok(),
            run_tccutil_with_timeout,
        )
    }

    /// Dependency-injected variant of [`Self::clear`] for deterministic testing.
    pub fn clear_with<R, E>(&mut self, kind: PermissionKind, read_plist: R, run_tccutil: E) -> bool
    where
        R: FnOnce(&Path) -> Option<String>,
        E: FnOnce(&str, &str) -> bool,
    {
        if !self.cleared.insert(kind) {
            return false;
        }
        let Some(plist_xml) = read_plist(&self.plist_path) else {
            return false;
        };
        let Some(bundle_id) = extract_bundle_identifier(&plist_xml) else {
            return false;
        };
        // Without a dotted reverse-DNS ID, tccutil could reset every app on macOS.
        if !bundle_id.contains('.') {
            return false;
        }
        run_tccutil(kind.tcc_service(), &bundle_id)
    }
}

fn run_tccutil_with_timeout(service: &str, bundle_id: &str) -> bool {
    let Ok(mut child) = Command::new("/usr/bin/tccutil")
        .args(["reset", service, bundle_id])
        .spawn()
    else {
        return false;
    };
    let deadline = Instant::now() + TCCUTIL_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Stateful runtime permission tracker for SkyStrike's Windows mic, screen capture,
/// and accessibility/input capabilities (with full cross-platform snapshot support).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionTracker {
    platform: OsPlatform,
    snapshot: PermissionSnapshot,
    uipi_blocked: bool,
}

impl PermissionTracker {
    /// Creates a tracker initialized with an explicit platform and permission snapshot.
    #[must_use]
    pub fn new(platform: OsPlatform, snapshot: PermissionSnapshot) -> Self {
        Self {
            platform,
            snapshot,
            uipi_blocked: false,
        }
    }

    /// Creates a Windows permission tracker initialized to OpenSky's baseline Windows state
    /// (`input: Ready`, `screen: Test`, `mic: Test`).
    #[must_use]
    pub fn for_windows() -> Self {
        let snapshot = evaluate_permissions(
            OsPlatform::Windows,
            &DefaultSystemProbe,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        Self::new(OsPlatform::Windows, snapshot)
    }

    /// Returns the tracked platform.
    #[must_use]
    pub const fn platform(&self) -> OsPlatform {
        self.platform
    }

    /// Returns the current [`PermissionSnapshot`].
    #[must_use]
    pub const fn snapshot(&self) -> &PermissionSnapshot {
        &self.snapshot
    }

    /// Returns `true` if Windows UIPI (elevated window protection) was observed blocking input.
    #[must_use]
    pub const fn uipi_blocked(&self) -> bool {
        self.uipi_blocked
    }

    /// Records the outcome of a live runtime probe (e.g. Windows WGC/DXGI screen capture
    /// or WASAPI/cpal microphone capture) and updates the tracked state accordingly.
    pub fn record_probe_result(&mut self, kind: PermissionKind, succeeded: bool) {
        let next = if succeeded {
            PermissionState::Ready
        } else {
            match self.platform {
                OsPlatform::Windows | OsPlatform::MacOs => PermissionState::Settings,
                OsPlatform::Linux => PermissionState::Help,
            }
        };
        match kind {
            PermissionKind::Input => self.snapshot.input = next,
            PermissionKind::Screen => self.snapshot.screen = next,
            PermissionKind::Mic => self.snapshot.mic = next,
        }
    }

    /// Records whether Windows User Interface Privilege Isolation (UIPI) blocked input
    /// against an elevated target window, updating the detail banner on Windows.
    pub fn record_uipi_blocked(&mut self, blocked: bool) {
        self.uipi_blocked = blocked;
        if self.platform == OsPlatform::Windows {
            self.snapshot.detail = if blocked {
                "Elevated target window detected. Windows UIPI blocks input from standard apps."
                    .to_owned()
            } else {
                "Standard apps only. Windows protects elevated windows.".to_owned()
            };
        }
    }

    /// Re-evaluates the underlying snapshot from probes, preserving `uipi_blocked` only
    /// when still on Windows.
    pub fn refresh<P, F>(&mut self, system: &P, linux: &LinuxDesktopEnv, has_binary: F)
    where
        P: SystemPermissionProbe + ?Sized,
        F: FnMut(&str) -> bool,
    {
        self.snapshot = evaluate_permissions(self.platform, system, linux, has_binary);
        if self.platform != OsPlatform::Windows {
            self.uipi_blocked = false;
        } else if self.uipi_blocked {
            self.record_uipi_blocked(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::ffi::OsString;

    struct FakeSystemProbe {
        accessibility: bool,
        screen: MediaAccessStatus,
        mic: MediaAccessStatus,
        ask_result: bool,
        ask_called: Cell<usize>,
    }

    impl FakeSystemProbe {
        fn new(
            accessibility: bool,
            screen: MediaAccessStatus,
            mic: MediaAccessStatus,
            ask_result: bool,
        ) -> Self {
            Self {
                accessibility,
                screen,
                mic,
                ask_result,
                ask_called: Cell::new(0),
            }
        }
    }

    impl SystemPermissionProbe for FakeSystemProbe {
        fn media_access_status(&self, kind: MediaKind) -> MediaAccessStatus {
            match kind {
                MediaKind::Microphone => self.mic,
                MediaKind::Screen => self.screen,
            }
        }

        fn is_trusted_accessibility_client(&self, _prompt: bool) -> bool {
            self.accessibility
        }

        fn ask_for_media_access(&self, _kind: MediaKind) -> bool {
            self.ask_called.set(self.ask_called.get() + 1);
            self.ask_result
        }
    }

    #[test]
    fn windows_baseline_matches_opensky() {
        let snap = evaluate_permissions(
            OsPlatform::Windows,
            &DefaultSystemProbe,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        assert_eq!(snap.input, PermissionState::Ready);
        assert_eq!(snap.screen, PermissionState::Test);
        assert_eq!(snap.mic, PermissionState::Test);
        assert_eq!(
            snap.detail,
            "Standard apps only. Windows protects elevated windows."
        );
        assert_eq!(snap.screen_detail, None);
        assert!(!snap.all_ready());
    }

    #[test]
    fn macos_permissions_map_all_states() {
        let probe = FakeSystemProbe::new(
            true,
            MediaAccessStatus::Granted,
            MediaAccessStatus::Granted,
            false,
        );
        let snap = evaluate_permissions(
            OsPlatform::MacOs,
            &probe,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        assert!(snap.all_ready());
        assert_eq!(snap.detail, "Allow Accessibility to click and type.");

        let denied = FakeSystemProbe::new(
            false,
            MediaAccessStatus::Denied,
            MediaAccessStatus::Denied,
            false,
        );
        let snap = evaluate_permissions(
            OsPlatform::MacOs,
            &denied,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        assert_eq!(snap.input, PermissionState::Allow);
        assert_eq!(snap.screen, PermissionState::Allow);
        assert_eq!(snap.mic, PermissionState::Settings);

        let restricted = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::Restricted,
            false,
        );
        let snap = evaluate_permissions(
            OsPlatform::MacOs,
            &restricted,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        assert_eq!(snap.mic, PermissionState::Restricted);

        let undetermined = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::NotDetermined,
            false,
        );
        let snap = evaluate_permissions(
            OsPlatform::MacOs,
            &undetermined,
            &LinuxDesktopEnv::default(),
            |_| false,
        );
        assert_eq!(snap.mic, PermissionState::Allow);
    }

    #[test]
    fn linux_gnome_with_and_without_python3() {
        let env = LinuxDesktopEnv {
            gnome: true,
            ..Default::default()
        };
        let snap_ok = evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &env, |b| {
            b == "python3"
        });
        assert_eq!(snap_ok.input, PermissionState::Test);
        assert_eq!(snap_ok.screen, PermissionState::Test);
        assert_eq!(snap_ok.mic, PermissionState::Test);
        assert!(snap_ok.detail.contains("Allow Remote Interaction"));
        assert_eq!(
            snap_ok.screen_detail.as_deref(),
            Some("Uses the same GNOME permission as desktop control.")
        );

        let snap_missing =
            evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &env, |_| false);
        assert_eq!(snap_missing.input, PermissionState::Help);
        assert_eq!(snap_missing.screen, PermissionState::Help);
        assert_eq!(snap_missing.detail, "Install python3 and recheck.");
    }

    #[test]
    fn linux_hyprland_and_x11_branches() {
        let hypr = LinuxDesktopEnv {
            hyprland: true,
            gnome: false,
            wayland_display: Some("wayland-1".to_owned()),
        };
        let snap_all = evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &hypr, |b| {
            matches!(b, "hyprctl" | "wtype" | "wlrctl" | "grim")
        });
        assert_eq!(snap_all.input, PermissionState::Ready);
        assert_eq!(snap_all.screen, PermissionState::Test);
        assert_eq!(snap_all.detail, "Hyprland tools found. Use one display.");
        assert_eq!(snap_all.screen_detail, None);

        let snap_no_grim =
            evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &hypr, |b| {
                matches!(b, "hyprctl" | "wtype" | "wlrctl")
            });
        assert_eq!(snap_no_grim.input, PermissionState::Ready);
        assert_eq!(snap_no_grim.screen, PermissionState::Help);
        assert_eq!(
            snap_no_grim.screen_detail.as_deref(),
            Some("Install grim to capture your display.")
        );

        let unsupported_wayland = LinuxDesktopEnv {
            hyprland: false,
            gnome: false,
            wayland_display: Some("wayland-0".to_owned()),
        };
        let snap_unsupported = evaluate_permissions(
            OsPlatform::Linux,
            &DefaultSystemProbe,
            &unsupported_wayland,
            |b| b == "xdotool",
        );
        assert_eq!(snap_unsupported.input, PermissionState::Help);
        assert_eq!(
            snap_unsupported.detail,
            "Use GNOME, Hyprland or an X11 session."
        );

        let x11 = LinuxDesktopEnv::default();
        let snap_x11_missing =
            evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &x11, |_| false);
        assert_eq!(snap_x11_missing.input, PermissionState::Help);
        assert_eq!(snap_x11_missing.detail, "Install xdotool and recheck.");

        let snap_x11_ok = evaluate_permissions(OsPlatform::Linux, &DefaultSystemProbe, &x11, |b| {
            b == "xdotool"
        });
        assert_eq!(snap_x11_ok.input, PermissionState::Ready);
        assert_eq!(snap_x11_ok.detail, "X11 input via xdotool.");
    }

    #[test]
    fn request_microphone_handles_all_outcomes() {
        let granted = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::Granted,
            false,
        );
        assert_eq!(
            request_microphone(&granted, None::<fn() -> Result<(), String>>),
            Ok(())
        );
        assert_eq!(granted.ask_called.get(), 0);

        let restricted = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::Restricted,
            true,
        );
        assert_eq!(
            request_microphone(&restricted, None::<fn() -> Result<(), String>>),
            Err(PermissionError::MicrophoneRestricted)
        );
        assert_eq!(restricted.ask_called.get(), 0);

        let ask_ok = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::NotDetermined,
            true,
        );
        assert_eq!(
            request_microphone(&ask_ok, None::<fn() -> Result<(), String>>),
            Ok(())
        );
        assert_eq!(ask_ok.ask_called.get(), 1);

        let ask_no = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::NotDetermined,
            false,
        );
        let mut settings_opened = false;
        let res = request_microphone(
            &ask_no,
            Some(|| {
                settings_opened = true;
                Ok(())
            }),
        );
        assert_eq!(res, Err(PermissionError::MicrophoneDenied));
        assert!(!settings_opened);

        let denied = FakeSystemProbe::new(
            false,
            MediaAccessStatus::NotDetermined,
            MediaAccessStatus::Denied,
            true,
        );
        let mut opened = false;
        let res = request_microphone(
            &denied,
            Some(|| {
                opened = true;
                Ok(())
            }),
        );
        assert_eq!(res, Err(PermissionError::MicrophoneDenied));
        assert!(opened);
        assert_eq!(denied.ask_called.get(), 0);
    }

    #[test]
    fn extract_bundle_identifier_parses_plist_and_rejects_invalid() {
        let plist = r#"
            <plist version="1.0">
            <dict>
                <key>CFBundleIdentifier</key>
                <string>dev.skystrike.app-01</string>
            </dict>
            </plist>
        "#;
        assert_eq!(
            extract_bundle_identifier(plist).as_deref(),
            Some("dev.skystrike.app-01")
        );

        let invalid = "<key>CFBundleIdentifier</key><string>bad id!</string>";
        assert_eq!(extract_bundle_identifier(invalid), None);
    }

    #[test]
    fn old_access_clears_at_most_once_per_kind_and_requires_dot() {
        let mut old = OldAccess::new("/Applications/SkyStrike.app/Contents/Info.plist");
        let valid_plist = "<key>CFBundleIdentifier</key>\n<string>dev.skystrike.app</string>";
        let mut calls = Vec::new();

        assert!(old.clear_with(
            PermissionKind::Input,
            |_| Some(valid_plist.to_owned()),
            |service, id| {
                calls.push((service.to_owned(), id.to_owned()));
                true
            },
        ));
        assert!(old.was_attempted(PermissionKind::Input));
        // Second attempt for the same kind must not run again.
        assert!(!old.clear_with(
            PermissionKind::Input,
            |_| Some(valid_plist.to_owned()),
            |service, id| {
                calls.push((service.to_owned(), id.to_owned()));
                true
            },
        ));
        assert_eq!(
            calls,
            vec![("Accessibility".to_owned(), "dev.skystrike.app".to_owned())]
        );

        // Bundle ID without a dot must be refused so tccutil cannot reset every app.
        let nodot_plist = "<key>CFBundleIdentifier</key><string>skystrike</string>";
        assert!(!old.clear_with(
            PermissionKind::Screen,
            |_| Some(nodot_plist.to_owned()),
            |_, _| panic!("tccutil should not be invoked without dotted bundle ID"),
        ));
        assert!(old.was_attempted(PermissionKind::Screen));
    }

    #[test]
    fn windows_permission_tracker_transitions_and_uipi() {
        let mut tracker = PermissionTracker::for_windows();
        assert_eq!(tracker.platform(), OsPlatform::Windows);
        assert_eq!(tracker.snapshot().input, PermissionState::Ready);
        assert_eq!(tracker.snapshot().screen, PermissionState::Test);
        assert_eq!(tracker.snapshot().mic, PermissionState::Test);
        assert!(!tracker.snapshot().all_ready());

        tracker.record_probe_result(PermissionKind::Screen, true);
        tracker.record_probe_result(PermissionKind::Mic, true);
        assert!(tracker.snapshot().all_ready());

        tracker.record_probe_result(PermissionKind::Mic, false);
        assert_eq!(tracker.snapshot().mic, PermissionState::Settings);
        assert!(tracker.snapshot().mic.needs_user_action());

        tracker.record_uipi_blocked(true);
        assert!(tracker.uipi_blocked());
        assert!(tracker.snapshot().detail.contains("UIPI"));

        tracker.refresh(&DefaultSystemProbe, &LinuxDesktopEnv::default(), |_| false);
        assert!(tracker.uipi_blocked());
        assert!(tracker.snapshot().detail.contains("UIPI"));
    }

    #[test]
    fn path_lookup_handles_empty_and_missing() {
        assert!(!is_executable_in_path_list("", OsStr::new("")));
        assert!(!is_executable_in_path_list(
            "definitely-not-a-real-binary-skystrike-9999",
            &OsString::from("")
        ));
    }

    #[test]
    fn node_platform_and_status_parsing() {
        assert_eq!(OsPlatform::from_node_platform("win32"), OsPlatform::Windows);
        assert_eq!(OsPlatform::from_node_platform("darwin"), OsPlatform::MacOs);
        assert_eq!(OsPlatform::from_node_platform("linux"), OsPlatform::Linux);
        assert_eq!(
            MediaAccessStatus::from_status_str("granted"),
            MediaAccessStatus::Granted
        );
        assert_eq!(
            MediaAccessStatus::from_status_str("denied"),
            MediaAccessStatus::Denied
        );
        assert_eq!(
            MediaAccessStatus::from_status_str("restricted"),
            MediaAccessStatus::Restricted
        );
        assert_eq!(
            MediaAccessStatus::from_status_str("not-determined"),
            MediaAccessStatus::NotDetermined
        );
        assert_eq!(PermissionKind::Mic.tcc_service(), "Microphone");
        assert_eq!(PermissionKind::Screen.tcc_service(), "ScreenCapture");
    }
}
