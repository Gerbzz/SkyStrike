//! Plain-English computer readiness & doctor diagnostic collector
//! (clean-room Rust port of `opensky/app/diagnostics.js`).
//!
//! Privacy invariant: raw probe errors, window identities, pointer coordinates,
//! and captured image bytes never appear in any [`DiagnosticRow`] returned by
//! [`computer_check`]. Cancellation is checked before and after every probe,
//! including when an OS call fails.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Host operating system category affecting platform-specific diagnostic advice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    #[default]
    Windows,
    MacOs,
    Linux,
    Other,
}

impl Platform {
    /// Returns the host platform for the current compilation target.
    pub const fn current() -> Self {
        if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }

    /// Parses Node/Electron `process.platform` identifiers (`"win32"`, `"darwin"`, `"linux"`, etc.).
    pub fn from_id(id: &str) -> Self {
        match id.trim().to_ascii_lowercase().as_str() {
            "win32" | "windows" => Self::Windows,
            "darwin" | "macos" => Self::MacOs,
            "linux" => Self::Linux,
            _ => Self::Other,
        }
    }
}

/// Spoken or typed computer-level command recognized by [`desktop_command`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesktopCommand {
    /// `"use this window"` — restrict automation to the active window.
    Window,
    /// `"check my computer"` — open Access / run readiness diagnostics.
    Check,
    /// Starts with a computer command phrase followed by extra words.
    Invalid,
}

impl DesktopCommand {
    /// Returns the canonical OpenSky wire identifier (`"window"`, `"check"`, `"invalid"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Check => "check",
            Self::Invalid => "invalid",
        }
    }
}

/// Permission state for an individual OS capability (`screen`, `input`, `mic`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionStatus {
    Ready,
    Test,
    Allow,
    Denied,
    #[default]
    Unknown,
}

impl PermissionStatus {
    /// Returns `true` when the capability is ready to probe (`"ready"` or `"test"`).
    pub const fn is_available(self) -> bool {
        matches!(self, Self::Ready | Self::Test)
    }

    /// Parses OpenSky permission strings (`"ready"`, `"test"`, `"allow"`, `"denied"`).
    pub fn from_id(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "ready" => Self::Ready,
            "test" => Self::Test,
            "allow" => Self::Allow,
            "denied" => Self::Denied,
            _ => Self::Unknown,
        }
    }
}

/// Aggregate permission snapshot supplied to [`computer_check`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Permissions {
    pub screen: PermissionStatus,
    pub input: PermissionStatus,
    pub mic: PermissionStatus,
}

/// Configured voice mode for the readiness check.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    #[default]
    Off,
    Local,
    Remote,
}

impl VoiceMode {
    /// Parses OpenSky voice mode strings (`"off"`, `"remote"`, `"local"`).
    pub fn from_id(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => Self::Off,
            "remote" => Self::Remote,
            _ => Self::Local,
        }
    }
}

/// Logical display rectangle reported by the OS display probe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Display geometry and DPI scale factor returned by the display probe.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayMeasurement {
    pub bounds: DisplayBounds,
    pub scale_factor: f64,
}

impl DisplayMeasurement {
    /// Returns `true` when all bounds and scale values are finite and dimensions/scale are positive.
    pub fn is_valid(&self) -> bool {
        let b = self.bounds;
        b.x.is_finite()
            && b.y.is_finite()
            && b.width.is_finite()
            && b.height.is_finite()
            && self.scale_factor.is_finite()
            && b.width > 0.0
            && b.height > 0.0
            && self.scale_factor > 0.0
    }

    /// Returns `true` when `point` has finite coordinates within `[x, x + width) × [y, y + height)`.
    pub fn contains_pointer(&self, point: PointerPosition) -> bool {
        if !self.is_valid() || !point.x.is_finite() || !point.y.is_finite() {
            return false;
        }
        let b = self.bounds;
        point.x >= b.x && point.x < b.x + b.width && point.y >= b.y && point.y < b.y + b.height
    }

    /// Formats the plain-English display summary (`"{width} × {height} · {scale}%"`).
    pub fn format_detail(&self) -> String {
        let pct = (self.scale_factor * 100.0).round() as u64;
        format!("{} × {} · {pct}%", self.bounds.width, self.bounds.height)
    }
}

/// Cursor coordinates returned by the pointer probe (never leaked into diagnostic rows).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointerPosition {
    pub x: f64,
    pub y: f64,
}

/// Thread-safe cooperative cancellation token checked before and after each probe.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// Creates an uncancelled token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to any in-flight [`computer_check`].
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Error returned when a diagnostic run cannot complete.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DiagnosticError {
    /// The diagnostic check was cancelled via [`CancelToken`].
    #[error("diagnostic check aborted")]
    Aborted,
}

/// Single plain-English readiness row returned by [`computer_check`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticRow {
    pub name: String,
    pub ok: bool,
    pub detail: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub skipped: bool,
}

impl DiagnosticRow {
    fn new(name: &str, ok: bool, detail: impl Into<String>, skipped: bool) -> Self {
        Self {
            name: name.to_string(),
            ok,
            detail: detail.into(),
            skipped,
        }
    }
}

/// Convenience wrapper around the five [`DiagnosticRow`] entries produced by [`computer_check`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticReport {
    pub rows: Vec<DiagnosticRow>,
}

impl DiagnosticReport {
    /// Returns `true` when every diagnostic row passed (`ok == true`).
    pub fn all_ok(&self) -> bool {
        self.rows.iter().all(|row| row.ok)
    }

    /// Returns `true` when every non-skipped row passed.
    pub fn all_active_ok(&self) -> bool {
        self.rows
            .iter()
            .filter(|row| !row.skipped)
            .all(|row| row.ok)
    }

    /// Iterates over rows that failed (`!ok`).
    pub fn failed_rows(&self) -> impl Iterator<Item = &DiagnosticRow> {
        self.rows.iter().filter(|row| !row.ok)
    }

    /// Iterates over rows that were skipped (`skipped == true`).
    pub fn skipped_rows(&self) -> impl Iterator<Item = &DiagnosticRow> {
        self.rows.iter().filter(|row| row.skipped)
    }
}

impl From<Vec<DiagnosticRow>> for DiagnosticReport {
    fn from(rows: Vec<DiagnosticRow>) -> Self {
        Self { rows }
    }
}

/// Configuration for a [`computer_check`] run.
#[derive(Debug, Clone)]
pub struct ComputerCheckConfig {
    pub platform: Platform,
    pub permissions: Permissions,
    pub restricted: bool,
    pub voice: VoiceMode,
    pub cancel: Option<CancelToken>,
}

impl Default for ComputerCheckConfig {
    fn default() -> Self {
        Self {
            platform: Platform::current(),
            permissions: Permissions::default(),
            restricted: false,
            voice: VoiceMode::Off,
            cancel: None,
        }
    }
}

/// Host OS probe callbacks supplied to [`computer_check`].
///
/// Probe errors, window identities, coordinates, and image bytes are never
/// forwarded into the returned [`DiagnosticRow`] entries.
pub trait DiagnosticProbes {
    /// Attempts a test screen capture and discards the image. Returns `Ok(true)` on success.
    fn probe_capture(&mut self) -> Result<bool, String>;

    /// Reads the selected display's bounds and scale factor.
    fn probe_display(&mut self) -> Result<Option<DisplayMeasurement>, String>;

    /// Returns `false` on compositors/desktops that cannot report keyboard focus at all.
    fn supports_focus(&self) -> bool {
        true
    }

    /// Checks whether an active focused window can be identified.
    /// Return `Ok(true)` if identified; window titles are never included in diagnostic rows.
    fn probe_focus(&mut self) -> Result<bool, String>;

    /// Reads the current pointer position without clicking.
    fn probe_pointer(&mut self) -> Result<Option<PointerPosition>, String>;

    /// Verifies local speech readiness.
    fn probe_speech(&mut self) -> Result<bool, String>;
}

struct PrefixRegexes {
    wake: Regex,
    polite_modal: Regex,
    please: Regex,
}

fn prefix_regexes() -> &'static PrefixRegexes {
    static REGEXES: OnceLock<PrefixRegexes> = OnceLock::new();
    REGEXES.get_or_init(|| PrefixRegexes {
        wake: Regex::new(r"(?i)\A(?:hey,?\s+)?open\s*sky[,.!]?\s+")
            .expect("valid wake prefix regex"),
        polite_modal: Regex::new(r"(?i)\A(?:please,?\s+)?(?:can|could)\s+you\s+")
            .expect("valid polite modal prefix regex"),
        please: Regex::new(r"(?i)\Aplease,?\s+").expect("valid please prefix regex"),
    })
}

fn strip_leading<'a>(re: &Regex, input: &'a str) -> &'a str {
    match re.find(input) {
        Some(m) => &input[m.end()..],
        None => input,
    }
}

/// Strips optional wake-word and polite prefixes (`"Hey OpenSky, "`, `"Can you "`, `"Please, "`)
/// from the start of a command string.
pub fn without_command_prefix(input: &str) -> &str {
    let re = prefix_regexes();
    let s = strip_leading(&re.wake, input);
    let s = strip_leading(&re.polite_modal, s);
    strip_leading(&re.please, s)
}

fn starts_with_word_boundary(line: &str, phrase: &str) -> bool {
    match line.strip_prefix(phrase) {
        Some(rest) => match rest.chars().next() {
            None => true,
            Some(ch) => !ch.is_ascii_alphanumeric() && ch != '_',
        },
        None => false,
    }
}

/// Recognizes complete computer-level commands (`"use this window"`, `"check my computer"`).
///
/// Trailing extra words after a command phrase return `Some(DesktopCommand::Invalid)` so
/// callers can reject ambiguous utterances rather than triggering an unintended action.
pub fn desktop_command(input: &str) -> Option<DesktopCommand> {
    let collapsed = input.split_whitespace().collect::<Vec<_>>().join(" ");
    let stripped = without_command_prefix(&collapsed);
    let line = stripped
        .trim_end_matches(['.', '!', '?'])
        .trim()
        .to_lowercase();

    if line == "use this window" {
        return Some(DesktopCommand::Window);
    }
    if line == "check my computer" {
        return Some(DesktopCommand::Check);
    }
    if starts_with_word_boundary(&line, "use this window")
        || starts_with_word_boundary(&line, "check my computer")
    {
        return Some(DesktopCommand::Invalid);
    }
    None
}

fn check_cancelled(cancel: Option<&CancelToken>) -> Result<(), DiagnosticError> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        Err(DiagnosticError::Aborted)
    } else {
        Ok(())
    }
}

fn run_probe<T>(
    cancel: Option<&CancelToken>,
    probe: impl FnOnce() -> Result<T, String>,
) -> Result<Option<T>, DiagnosticError> {
    check_cancelled(cancel)?;
    let result = probe().ok();
    check_cancelled(cancel)?;
    Ok(result)
}

/// Runs OpenSky's five-point plain-English computer readiness check:
/// 1. Screen capture
/// 2. Display
/// 3. Keyboard focus
/// 4. Pointer
/// 5. Voice
///
/// Raw probe errors, window identities, coordinates, and captured frames are
/// never leaked into the returned rows. Cooperative cancellation is checked
/// before and after every probe, including when a probe fails.
pub fn computer_check<P: DiagnosticProbes>(
    config: &ComputerCheckConfig,
    probes: &mut P,
) -> Result<Vec<DiagnosticRow>, DiagnosticError> {
    let cancel = config.cancel.as_ref();
    let mut rows = Vec::with_capacity(5);

    // 1. Screen capture
    let screen_ok = if !config.restricted && config.permissions.screen.is_available() {
        run_probe(cancel, || probes.probe_capture())?.unwrap_or(false)
    } else {
        false
    };
    let screen_fail_detail = if config.restricted {
        "One window only is on. Screen test skipped."
    } else if config.platform == Platform::Windows {
        "Opensky couldn’t see the screen. Check screen capture in Windows Settings."
    } else if config.platform == Platform::Linux && config.permissions.screen.is_available() {
        "Opensky couldn’t see the screen."
    } else {
        "Turn on screen access and reopen Opensky."
    };
    rows.push(DiagnosticRow::new(
        "Screen capture",
        screen_ok,
        if screen_ok {
            "The test picture was discarded."
        } else {
            screen_fail_detail
        },
        config.restricted,
    ));

    // 2. Display
    let monitor = run_probe(cancel, || probes.probe_display())?.flatten();
    let valid_display = monitor.as_ref().is_some_and(DisplayMeasurement::is_valid);
    let display_detail = match monitor {
        Some(m) if valid_display => m.format_detail(),
        _ => "Check your display selection in More.".to_string(),
    };
    rows.push(DiagnosticRow::new(
        "Display",
        valid_display,
        display_detail,
        false,
    ));

    // 3. Keyboard focus
    let input_available = config.permissions.input.is_available();
    let supports_focus = probes.supports_focus();
    let focus_ok = if input_available {
        if supports_focus {
            run_probe(cancel, || probes.probe_focus())?.unwrap_or(false)
        } else {
            check_cancelled(cancel)?;
            check_cancelled(cancel)?;
            false
        }
    } else {
        false
    };
    let focus_skipped = !supports_focus && input_available;
    let focus_detail = if focus_ok {
        "The active window was identified."
    } else if focus_skipped {
        "This desktop can’t report keyboard focus."
    } else {
        "Check input access and focus a window."
    };
    rows.push(DiagnosticRow::new(
        "Keyboard focus",
        focus_ok,
        focus_detail,
        focus_skipped,
    ));

    // 4. Pointer
    let point = run_probe(cancel, || probes.probe_pointer())?.flatten();
    let pointer_ok = match (monitor, point) {
        (Some(m), Some(p)) if valid_display => m.contains_pointer(p),
        _ => false,
    };
    rows.push(DiagnosticRow::new(
        "Pointer",
        pointer_ok,
        if pointer_ok {
            "Position checked without clicking."
        } else {
            "Move the pointer onto the selected display."
        },
        false,
    ));

    // 5. Voice
    let voice_row = match config.voice {
        VoiceMode::Off => DiagnosticRow::new("Voice", true, "Voice is off.", true),
        _ if !config.permissions.mic.is_available() => {
            DiagnosticRow::new("Voice", false, "Check microphone access.", false)
        }
        VoiceMode::Remote => {
            DiagnosticRow::new("Voice", true, "Online voice was not tested.", true)
        }
        VoiceMode::Local => {
            let speech_ok = run_probe(cancel, || probes.probe_speech())?.unwrap_or(false);
            DiagnosticRow::new(
                "Voice",
                speech_ok,
                if speech_ok {
                    "Local speech is ready."
                } else {
                    "Check local speech setup."
                },
                false,
            )
        }
    };
    rows.push(voice_row);

    Ok(rows)
}

/// Runs [`computer_check`] and wraps the result in a [`DiagnosticReport`].
pub fn computer_check_report<P: DiagnosticProbes>(
    config: &ComputerCheckConfig,
    probes: &mut P,
) -> Result<DiagnosticReport, DiagnosticError> {
    computer_check(config, probes).map(DiagnosticReport::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockProbes {
        capture: Box<dyn FnMut() -> Result<bool, String>>,
        display: Box<dyn FnMut() -> Result<Option<DisplayMeasurement>, String>>,
        supports_focus: bool,
        focus: Box<dyn FnMut() -> Result<bool, String>>,
        pointer: Box<dyn FnMut() -> Result<Option<PointerPosition>, String>>,
        speech: Box<dyn FnMut() -> Result<bool, String>>,
    }

    impl MockProbes {
        fn sample() -> Self {
            Self {
                capture: Box::new(|| Ok(true)),
                display: Box::new(|| {
                    Ok(Some(DisplayMeasurement {
                        bounds: DisplayBounds {
                            x: -800.0,
                            y: 20.0,
                            width: 800.0,
                            height: 500.0,
                        },
                        scale_factor: 1.5,
                    }))
                }),
                supports_focus: true,
                focus: Box::new(|| Ok(true)),
                pointer: Box::new(|| Ok(Some(PointerPosition { x: -100.0, y: 75.0 }))),
                speech: Box::new(|| Ok(true)),
            }
        }
    }

    impl DiagnosticProbes for MockProbes {
        fn probe_capture(&mut self) -> Result<bool, String> {
            (self.capture)()
        }

        fn probe_display(&mut self) -> Result<Option<DisplayMeasurement>, String> {
            (self.display)()
        }

        fn supports_focus(&self) -> bool {
            self.supports_focus
        }

        fn probe_focus(&mut self) -> Result<bool, String> {
            (self.focus)()
        }

        fn probe_pointer(&mut self) -> Result<Option<PointerPosition>, String> {
            (self.pointer)()
        }

        fn probe_speech(&mut self) -> Result<bool, String> {
            (self.speech)()
        }
    }

    fn sample_config() -> ComputerCheckConfig {
        ComputerCheckConfig {
            platform: Platform::Windows,
            permissions: Permissions {
                input: PermissionStatus::Ready,
                screen: PermissionStatus::Test,
                mic: PermissionStatus::Ready,
            },
            restricted: false,
            voice: VoiceMode::Local,
            cancel: None,
        }
    }

    #[test]
    fn computer_checks_return_only_fixed_labels_and_display_measurements() {
        let mut probes = MockProbes::sample();
        let rows = computer_check(&sample_config(), &mut probes).unwrap();

        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(|r| r.ok));
        assert!(rows.iter().all(|r| !r.skipped));
        assert_eq!(rows[0].name, "Screen capture");
        assert_eq!(rows[0].detail, "The test picture was discarded.");
        assert_eq!(rows[1].name, "Display");
        assert_eq!(rows[1].detail, "800 × 500 · 150%");
        assert_eq!(rows[2].name, "Keyboard focus");
        assert_eq!(rows[2].detail, "The active window was identified.");
        assert_eq!(rows[3].name, "Pointer");
        assert_eq!(rows[3].detail, "Position checked without clicking.");
        assert_eq!(rows[4].name, "Voice");
        assert_eq!(rows[4].detail, "Local speech is ready.");

        let serialized = format!("{rows:?}");
        assert!(!serialized.contains("-100"));
        assert!(!serialized.contains("75"));
        assert!(!serialized.contains("private"));
    }

    #[test]
    fn failed_probe_cannot_mask_another_result_or_leak_raw_error() {
        let mut probes = MockProbes::sample();
        probes.capture = Box::new(|| Err("private capture error".into()));
        probes.focus = Box::new(|| Err("private focus error".into()));
        probes.pointer = Box::new(|| Ok(Some(PointerPosition { x: 0.0, y: 21.0 })));
        probes.speech = Box::new(|| Err("private speech error".into()));

        let rows = computer_check(&sample_config(), &mut probes).unwrap();
        let oks: Vec<bool> = rows.iter().map(|r| r.ok).collect();
        assert_eq!(oks, vec![false, true, false, false, false]);

        let serialized = format!("{rows:?}");
        assert!(!serialized.contains("private"));
    }

    #[test]
    fn linux_capture_failures_do_not_report_missing_permission_when_check_ran() {
        let mut config = sample_config();
        config.platform = Platform::Linux;

        for capture_fn in [
            Box::new(|| Ok(false)) as Box<dyn FnMut() -> Result<bool, String>>,
            Box::new(|| Err("private capture error".into())),
        ] {
            let mut probes = MockProbes::sample();
            probes.capture = capture_fn;
            let rows = computer_check(&config, &mut probes).unwrap();
            assert_eq!(
                rows[0],
                DiagnosticRow {
                    name: "Screen capture".to_string(),
                    ok: false,
                    detail: "Opensky couldn’t see the screen.".to_string(),
                    skipped: false,
                }
            );
            assert!(rows[1].ok);
        }
    }

    #[test]
    fn macos_capture_failures_point_to_screen_access() {
        let mut config = sample_config();
        config.platform = Platform::MacOs;
        let mut probes = MockProbes::sample();
        probes.capture = Box::new(|| Ok(false));

        let rows = computer_check(&config, &mut probes).unwrap();
        assert!(!rows[0].ok);
        assert_eq!(rows[0].detail, "Turn on screen access and reopen Opensky.");
    }

    #[test]
    fn windows_capture_failures_point_to_windows_settings() {
        let mut config = sample_config();
        config.platform = Platform::Windows;
        let mut probes = MockProbes::sample();
        probes.capture = Box::new(|| Ok(false));

        let rows = computer_check(&config, &mut probes).unwrap();
        assert!(!rows[0].ok);
        let detail = &rows[0].detail;
        assert!(detail.contains("screen capture in Windows Settings"));
    }

    #[test]
    fn no_screen_focus_or_speech_probes_when_restricted_disabled_or_remote() {
        let probe_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        for voice in [VoiceMode::Off, VoiceMode::Remote, VoiceMode::Local] {
            let mut config = sample_config();
            config.permissions = Permissions {
                mic: PermissionStatus::Allow,
                screen: PermissionStatus::Allow,
                input: PermissionStatus::Allow,
            };
            config.voice = voice;

            let mut probes = MockProbes::sample();
            let c1 = Arc::clone(&probe_calls);
            probes.capture = Box::new(move || {
                c1.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            });
            let c2 = Arc::clone(&probe_calls);
            probes.focus = Box::new(move || {
                c2.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            });
            let c3 = Arc::clone(&probe_calls);
            probes.speech = Box::new(move || {
                c3.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            });

            let rows = computer_check(&config, &mut probes).unwrap();
            assert!(!rows[0].ok);
            assert!(!rows[2].ok);
            match voice {
                VoiceMode::Off => {
                    assert!(rows[4].ok);
                    assert!(rows[4].skipped);
                    assert_eq!(rows[4].detail, "Voice is off.");
                }
                VoiceMode::Remote | VoiceMode::Local => {
                    assert!(!rows[4].ok);
                    assert!(!rows[4].skipped);
                    assert_eq!(rows[4].detail, "Check microphone access.");
                }
            }
        }

        let mut config = sample_config();
        config.restricted = true;
        config.voice = VoiceMode::Remote;
        let mut probes = MockProbes::sample();
        let c1 = Arc::clone(&probe_calls);
        probes.capture = Box::new(move || {
            c1.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        });
        let c2 = Arc::clone(&probe_calls);
        probes.speech = Box::new(move || {
            c2.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        });

        let rows = computer_check(&config, &mut probes).unwrap();
        assert!(!rows[0].ok);
        assert!(rows[0].skipped);
        assert!(rows[0].detail.to_ascii_lowercase().contains("window"));
        assert!(rows[4].ok);
        assert!(rows[4].skipped);
        assert_eq!(rows[4].detail, "Online voice was not tested.");
        assert_eq!(probe_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn cancelling_computer_check_stops_remaining_probes() {
        let cancel = CancelToken::new();
        let mut config = sample_config();
        config.cancel = Some(cancel.clone());

        let mut probes = MockProbes::sample();
        let cancel_on_capture = cancel.clone();
        probes.capture = Box::new(move || {
            cancel_on_capture.cancel();
            Ok(false)
        });
        probes.speech = Box::new(|| panic!("speech probe must not run after abort"));

        let err = computer_check(&config, &mut probes).unwrap_err();
        assert_eq!(err, DiagnosticError::Aborted);
    }

    #[test]
    fn cancelling_during_failing_probe_still_aborts() {
        let cancel = CancelToken::new();
        let mut config = sample_config();
        config.cancel = Some(cancel.clone());

        let mut probes = MockProbes::sample();
        let cancel_on_capture = cancel.clone();
        probes.capture = Box::new(move || {
            cancel_on_capture.cancel();
            Err("os call failed".into())
        });
        probes.display = Box::new(|| panic!("display probe must not run after abort"));

        let err = computer_check(&config, &mut probes).unwrap_err();
        assert_eq!(err, DiagnosticError::Aborted);
    }

    #[test]
    fn compositor_without_focus_api_shows_skipped_check_not_false_success() {
        let mut probes = MockProbes::sample();
        probes.supports_focus = false;

        let rows = computer_check(&sample_config(), &mut probes).unwrap();
        assert!(!rows[2].ok);
        assert!(rows[2].skipped);
        assert_eq!(rows[2].detail, "This desktop can’t report keyboard focus.");
        assert!(rows[3].ok);
    }

    #[test]
    fn display_validation_rejects_non_finite_and_non_positive_values() {
        for bad in [
            DisplayMeasurement {
                bounds: DisplayBounds {
                    x: f64::NAN,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                scale_factor: 1.0,
            },
            DisplayMeasurement {
                bounds: DisplayBounds {
                    x: 0.0,
                    y: 0.0,
                    width: 0.0,
                    height: 1080.0,
                },
                scale_factor: 1.0,
            },
            DisplayMeasurement {
                bounds: DisplayBounds {
                    x: 0.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                scale_factor: 0.0,
            },
            DisplayMeasurement {
                bounds: DisplayBounds {
                    x: 0.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                scale_factor: f64::INFINITY,
            },
        ] {
            let mut probes = MockProbes::sample();
            probes.display = Box::new(move || Ok(Some(bad)));
            let rows = computer_check(&sample_config(), &mut probes).unwrap();
            assert!(!rows[1].ok);
            assert_eq!(rows[1].detail, "Check your display selection in More.");
            assert!(!rows[3].ok);
        }
    }

    #[test]
    fn only_complete_computer_commands_select_window_or_open_access() {
        assert_eq!(
            desktop_command("Hey Open Sky, please use this window!"),
            Some(DesktopCommand::Window)
        );
        assert_eq!(
            desktop_command("check my computer"),
            Some(DesktopCommand::Check)
        );
        assert_eq!(
            desktop_command("Hey, opensky. Please, could you check my computer???"),
            Some(DesktopCommand::Check)
        );
        assert_eq!(
            desktop_command("use this window first"),
            Some(DesktopCommand::Invalid)
        );
        assert_eq!(
            desktop_command("check my computer now"),
            Some(DesktopCommand::Invalid)
        );
        assert_eq!(desktop_command("use this windows"), None);
        assert_eq!(desktop_command("type use this window"), None);
    }

    #[test]
    fn report_helpers_summarize_active_and_skipped_rows() {
        let mut config = sample_config();
        config.voice = VoiceMode::Off;
        let mut probes = MockProbes::sample();

        let report = computer_check_report(&config, &mut probes).unwrap();
        assert!(report.all_ok());
        assert!(report.all_active_ok());
        assert_eq!(report.failed_rows().count(), 0);
        assert_eq!(report.skipped_rows().count(), 1);
    }
}
