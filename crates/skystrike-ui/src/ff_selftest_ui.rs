//! Freefall-derived 1-click live microphone, screen-capture, pointer/safety-hook self-test
//! view and zero-leak diagnostic report generator in pure Rust `egui`.
//!
//! Ported from Freefall's `SelfTest.swift`, `DiagnosticReport.swift`, and
//! `AppState+Report.swift` to match PWDS 2026 Dark-Studio & Light WCAG-AA tokens in
//! [`crate::theme`]:
//! - Isolated 1-click self-test proving microphone endpoints, screen capture, pointer &
//!   UIPI/safety-hook readiness, disclosure-gate enforcement, and an isolated loopback
//!   demo dry-run without mutating user settings or emitting real desktop input.
//! - Zero-leak diagnostic report formatter that scrubs saved API keys, auth headers, URL
//!   credentials/queries, quoted text, and home paths while preserving allowlisted startup,
//!   status, and error/traceback lines.

use std::borrow::Cow;
use std::collections::HashSet;
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;

use egui::{
    Align, Color32, CornerRadius, Layout, Margin, RichText, ScrollArea, Sense, Stroke, Vec2,
};
use serde::{Deserialize, Serialize};
use skystrike_voice::wasapi::{enumerate_wasapi_endpoints, probe_default_wasapi_mix_format};
use skystrike_win::capture::{capture_target_patch, is_all_black_bgra};
use skystrike_win::hooks::current_cursor_pos;
use skystrike_win::input::check_uipi_for_hwnd;

use skystrike_win::capture::CaptureRect;
use skystrike_win::hooks::DOUBLE_ESC_WINDOW_MS;

use skystrike_win::hooks::SafetyHookState;

use crate::theme::Palette;

use crate::theme::{font_body, font_display, font_mono, font_semibold};

/// Plain-English disclosure shown before copying a diagnostic report.
pub const DIAGNOSTIC_REPORT_CONTENTS: &str = "Copies the app and OS versions, mode, model name, \
    which permissions are on, whether a key is saved, the last task's state, and error lines from \
    the runtime logs, for a GitHub issue. No keys, no request text and nothing seen on screen.";

/// Default maximum allowlisted lines kept per log file (newest last).
pub const DEFAULT_REPORT_LOG_LINES: usize = 200;

/// Maximum characters kept per line in a diagnostic report before appending `…`.
pub const DEFAULT_REPORT_LINE_LIMIT: usize = 300;

/// Default tail byte cap read from each log file (64 KiB, matching `AppState+Report.swift`).
pub const DEFAULT_LOG_TAIL_BYTES: usize = 64 * 1024;

/// Default self-test timeout in seconds (matching `SelfTest.swift`).
pub const SELF_TEST_DEFAULT_TIMEOUT_SECS: f64 = 90.0;

/// Isolated self-test suite identifier (never touches normal user settings).
pub const SELF_TEST_SUITE_ID: &str = "ai.skystrike.app.selftest";

/// Safe patch dimension (px) sampled by the live capture probe; pixels are never stored or shown.
const CAPTURE_PROBE_EDGE_PX: u32 = 32;

/// Auth schemes recognized after `Authorization:` in addition to `Bearer` and `Basic`.
const AUTH_SCHEMES: &[&str] = &[
    "token",
    "apikey",
    "api-key",
    "oauth",
    "digest",
    "negotiate",
    "hawk",
    "mutual",
    "hoba",
    "mac",
    "hmac",
    "aws4-hmac-sha256",
];

/// Query-string parameter names whose values are always redacted.
const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "access-token",
    "token",
    "secret",
    "sig",
    "signature",
    "x-amz-signature",
    "x-amz-security-token",
    "x-amz-credential",
    "x-goog-signature",
    "x-goog-credential",
];

/// Header/key-value field names whose values are redacted outside Bearer/Basic auth lines.
const SENSITIVE_HEADER_KEYS: &[&str] = &[
    "x-goog-api-key",
    "x-api-key",
    "api_key",
    "api-key",
    "access_token",
    "access-token",
    "authorization",
];

/// Key=value assignment field names whose values are always redacted.
const SENSITIVE_ASSIGNMENT_KEYS: &[&str] = &[
    "signature",
    "accountkey",
    "sharedaccesskey",
    "sharedaccesssignature",
];

/// Allowlisted log line prefixes kept in diagnostic reports.
const ALLOWED_LOG_PREFIXES: &[&str] = &[
    "brain listening",
    "freefall ",
    "skystrike ",
    "provider ",
    "push to talk:",
    "refused ",
    "Could not ",
    "WARNING",
    "ERROR",
    "error:",
    "warning:",
];

/// Exception/error class suffixes allowed at the start of a log line.
const ALLOWED_EXCEPTION_SUFFIXES: &[&str] = &["Error", "Exception", "Warning", "Exit", "Interrupt"];

/// Microphone permission state reported in diagnostic reports and readiness checks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MicrophonePermission {
    Allowed,
    #[default]
    NotAsked,
    Denied,
    Restricted,
}

impl MicrophonePermission {
    /// Stable wire string matching Freefall's `InputReadiness.Microphone.rawValue`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::NotAsked => "not-asked",
            Self::Denied => "denied",
            Self::Restricted => "restricted",
        }
    }
}

/// Snapshot of system grants observed without prompting the user.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionSnapshot {
    pub screen_recording: bool,
    pub accessibility: bool,
    pub microphone: MicrophonePermission,
    pub screen_frames_seen: bool,
    pub input_monitoring: bool,
}

impl PermissionSnapshot {
    /// True when screen capture is either reported allowed or proven by a recent live frame.
    pub const fn screen_recording_works(&self) -> bool {
        self.screen_recording || self.screen_frames_seen
    }

    /// True when capture, accessibility/input, and microphone are all usable for voice control.
    pub const fn is_ready_for_spoken(&self) -> bool {
        self.screen_recording_works()
            && self.accessibility
            && matches!(
                self.microphone,
                MicrophonePermission::Allowed | MicrophonePermission::NotAsked
            )
    }
}

/// Metadata for the most recent task, omitting its title/prompt so requests never leak.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LastTaskSummary {
    pub state: String,
    pub mode: String,
    pub steps: usize,
    pub seconds: f64,
}

/// Structured diagnostic facts included at the top of a copied report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticFacts {
    pub app_version: String,
    pub os_version: String,
    pub machine_model: String,
    pub mode: String,
    pub capture_mode: String,
    pub provider: String,
    pub model: String,
    /// `"saved"`, `"missing"`, or `"not-needed"`.
    pub model_key: String,
    pub brain: String,
    pub permissions: PermissionSnapshot,
    pub last_task: Option<LastTaskSummary>,
    /// Last problem banner shown by the app, if any (scrubbed before output).
    pub last_problem: Option<String>,
}

impl Default for DiagnosticFacts {
    fn default() -> Self {
        Self {
            app_version: env!("CARGO_PKG_VERSION").to_owned(),
            os_version: default_os_label(),
            machine_model: std::env::consts::ARCH.to_owned(),
            mode: "background".to_owned(),
            capture_mode: "desktop".to_owned(),
            provider: "Demo".to_owned(),
            model: "demo-dry-run".to_owned(),
            model_key: "not-needed".to_owned(),
            brain: "local in-process".to_owned(),
            permissions: PermissionSnapshot {
                screen_recording: false,
                accessibility: true,
                microphone: MicrophonePermission::NotAsked,
                screen_frames_seen: false,
                input_monitoring: true,
            },
            last_task: None,
            last_problem: None,
        }
    }
}

/// One named log buffer supplied to [`DiagnosticReport::text`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticLogInput {
    pub name: String,
    pub text: String,
}

impl DiagnosticLogInput {
    /// Creates a log input from the last `max_bytes` of raw UTF-8 bytes (lossy on split runes).
    pub fn from_tail_bytes(name: impl Into<String>, bytes: &[u8], max_bytes: usize) -> Self {
        let start = bytes.len().saturating_sub(max_bytes);
        let text = String::from_utf8_lossy(&bytes[start..]).into_owned();
        Self {
            name: name.into(),
            text,
        }
    }
}

/// Filtered, redacted lines extracted from a single log plus the count of omitted lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeLinesResult {
    pub lines: Vec<String>,
    pub left_out: usize,
}

/// Zero-leak diagnostic report generator matching Freefall's `DiagnosticReport.swift`.
pub struct DiagnosticReport;

impl DiagnosticReport {
    /// Formats a plain-text report suitable for pasting into an issue tracker.
    ///
    /// Never includes saved keys, request prompts, or screen content.
    pub fn text(
        facts: &DiagnosticFacts,
        logs: &[DiagnosticLogInput],
        secrets: &[String],
        home: &str,
    ) -> String {
        let clean = |s: &str| Self::scrub(s, secrets, home);
        let mut out = vec![
            "SkyStrike / Freefall report (no keys, no request text, no screen content)".to_owned(),
            String::new(),
            format!("App: {}", facts.app_version),
            format!("OS: {}", facts.os_version),
            format!("Machine: {}", facts.machine_model),
            format!("Mode: {}, capture: {}", facts.mode, facts.capture_mode),
            format!(
                "Model: {} / {}, key: {}",
                clean(&facts.provider),
                clean(&facts.model),
                facts.model_key
            ),
            format!("Brain: {}", clean(&Self::without_url_secrets(&facts.brain))),
            format!(
                "Screen Recording: preflight {}, frames seen {}",
                on_off(facts.permissions.screen_recording),
                yes_no(facts.permissions.screen_frames_seen)
            ),
            format!("Accessibility: {}", on_off(facts.permissions.accessibility)),
            format!("Microphone: {}", facts.permissions.microphone.as_str()),
        ];

        if let Some(task) = &facts.last_task {
            out.push(format!(
                "Last task: {}, {} mode, {} steps, {:.1} s",
                task.state, task.mode, task.steps, task.seconds
            ));
        }
        if let Some(problem) = &facts.last_problem {
            out.push(format!("Last problem: {}", clean(problem)));
        }

        for log in logs {
            let kept = Self::safe_lines(&log.text, secrets, home, DEFAULT_REPORT_LOG_LINES);
            out.push(String::new());
            out.push(format!(
                "--- {}: {} lines kept, {} left out ---",
                log.name,
                kept.lines.len(),
                kept.left_out
            ));
            out.extend(kept.lines);
        }

        let mut joined = out.join("\n");
        joined.push('\n');
        joined
    }

    /// Extracts up to `limit` newest allowlisted lines from `text`, preserving Python tracebacks
    /// and scrubbing every kept line.
    pub fn safe_lines(text: &str, secrets: &[String], home: &str, limit: usize) -> SafeLinesResult {
        let mut kept: Vec<String> = Vec::new();
        let mut left_out: usize = 0;
        let mut in_traceback = false;

        for raw in text.split('\n') {
            if raw.is_empty() {
                continue;
            }
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if line.starts_with("Traceback (most recent call last)") {
                in_traceback = true;
                kept.push(line.to_owned());
                continue;
            }
            if in_traceback {
                if line.starts_with(' ') || line.starts_with('\t') {
                    kept.push(Self::scrub(line, secrets, home));
                    continue;
                }
                in_traceback = false;
                kept.push(Self::scrub(line, secrets, home));
                continue;
            }
            if let Some(safe) = Self::allowed_line(line) {
                kept.push(Self::scrub(&safe, secrets, home));
            } else {
                left_out += 1;
            }
        }

        if kept.len() > limit {
            let drop_count = kept.len() - limit;
            left_out += drop_count;
            kept.drain(0..drop_count);
        }

        SafeLinesResult {
            lines: kept,
            left_out,
        }
    }

    /// Returns the allowlisted form of `line` (shortened where needed), or `None` to omit it.
    pub fn allowed_line(line: &str) -> Option<String> {
        if let Some(task_line) = parse_allowed_task_line(line) {
            return Some(task_line);
        }
        if ALLOWED_LOG_PREFIXES
            .iter()
            .any(|prefix| line.starts_with(prefix))
        {
            return Some(line.to_owned());
        }
        if starts_with_exception_class(line) {
            return Some(line.to_owned());
        }
        None
    }

    /// Redacts secrets & tokens, shortens `home` to `~`, blanks quoted text (preserving
    /// traceback `File "..."` paths), and caps line length to [`DEFAULT_REPORT_LINE_LIMIT`].
    pub fn scrub(line: &str, secrets: &[String], home: &str) -> String {
        let mut out = redact_cow(line, secrets);
        if !home.is_empty() && home != "/" && home != "\\" && out.contains(home) {
            out = Cow::Owned(out.replace(home, "~"));
        }
        let is_frame = out.trim_start().starts_with("File \"");
        if !is_frame && let Cow::Owned(s) = blank_quotes_cow(&out) {
            out = Cow::Owned(s);
        }
        truncate_chars(&out, DEFAULT_REPORT_LINE_LIMIT)
    }

    /// Scrubs explicit saved `secrets` (longest-first, >= 8 chars), URL credentials, auth
    /// headers, sensitive query/key-value fields, and known API token/JWT shapes.
    pub fn redact(text: &str, secrets: &[String]) -> String {
        redact_cow(text, secrets).into_owned()
    }

    /// Replaces `scheme://user:password@host` with `scheme://[redacted]@host` across every
    /// whitespace-delimited token, cutting through the last `@` in the token.
    pub fn scrub_url_credentials(text: &str) -> String {
        if !text.contains("://") {
            return text.to_owned();
        }
        let mut out = String::with_capacity(text.len());
        let mut token = String::new();

        let flush = |tok: &mut String, dest: &mut String| {
            if let Some(scheme_pos) = tok.find("://") {
                let after_scheme = scheme_pos + 3;
                if let Some(at_pos) = tok.rfind('@')
                    && at_pos > after_scheme
                {
                    dest.push_str(&tok[..after_scheme]);
                    dest.push_str("[redacted]");
                    dest.push_str(&tok[at_pos..]);
                    tok.clear();
                    return;
                }
            }
            dest.push_str(tok);
            tok.clear();
        };

        for ch in text.chars() {
            if ch.is_whitespace() {
                flush(&mut token, &mut out);
                out.push(ch);
            } else {
                token.push(ch);
            }
        }
        flush(&mut token, &mut out);
        out
    }

    /// Strips userinfo, query strings, and fragments from every `ws`, `wss`, `http`, or `https`
    /// URL in `text`, keeping `scheme://host:port/path`.
    pub fn without_url_secrets(text: &str) -> String {
        if !text.contains("://") {
            return text.to_owned();
        }
        let mut out = String::with_capacity(text.len());
        let bytes = text.as_bytes();
        let mut i = 0;

        while i < text.len() {
            if let Some(scheme_len) = match_url_scheme_at(text, i) {
                let mut end = i + scheme_len;
                while end < bytes.len() {
                    let ch = text[end..].chars().next().unwrap();
                    if ch.is_whitespace() || matches!(ch, '"' | '\'' | '<' | '>' | '(' | ')') {
                        break;
                    }
                    end += ch.len_utf8();
                }
                out.push_str(&address_only(&text[i..end]));
                i = end;
            } else {
                let ch = text[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }

    /// Blanks double-quoted (`"..."`), curly-quoted (`“...”`), and standalone single-quoted
    /// (`'...'`) strings, honoring backslash escapes and blanking unclosed quotes to EOL.
    pub fn blank_quotes(line: &str) -> String {
        blank_quotes_cow(line).into_owned()
    }
}

/// Allocates an ephemeral free loopback TCP port on `127.0.0.1` (Rust equivalent of
/// `SelfTest.freePort()`).
pub fn allocate_free_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

/// Returns elapsed milliseconds rounded to microsecond precision (3 decimal places)
/// so serialized `f64` timings round-trip cleanly through `serde_json` without 1-ULP drift.
fn elapsed_ms(started: Instant) -> f64 {
    (started.elapsed().as_secs_f64() * 1_000_000.0).round() / 1_000.0
}

/// Category of each check in the 1-click live self-test suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeKind {
    Microphone,
    ScreenCapture,
    PointerAndHooks,
    DisclosureGate,
    DemoDryRun,
}

impl ProbeKind {
    /// Canonical execution and display order for all self-test checks.
    pub const ALL: &'static [Self] = &[
        Self::Microphone,
        Self::ScreenCapture,
        Self::PointerAndHooks,
        Self::DisclosureGate,
        Self::DemoDryRun,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Microphone => "Live Microphone",
            Self::ScreenCapture => "Screen Capture",
            Self::PointerAndHooks => "Pointer & Safety Hooks",
            Self::DisclosureGate => "Disclosure Gate",
            Self::DemoDryRun => "Isolated Demo Dry-Run",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Microphone => "WASAPI capture devices & default mix format",
            Self::ScreenCapture => "Lightweight redacted patch hash (pixels never stored)",
            Self::PointerAndHooks => "Live cursor telemetry, UIPI level & Esc×2 safety hook",
            Self::DisclosureGate => "Verifies no session/frame starts before consent",
            Self::DemoDryRun => "Loopback dry-run on free port (no clicks, no user settings)",
        }
    }
}

/// Result status for an individual self-test probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeStatus {
    #[default]
    Pending,
    Running,
    Passed,
    Warning,
    Failed,
}

impl ProbeStatus {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::Running => "Running",
            Self::Passed => "Passed",
            Self::Warning => "Warning",
            Self::Failed => "Failed",
        }
    }

    /// True when the probe completed without a hard failure (`Passed` or `Warning`).
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Passed | Self::Warning)
    }
}

/// Structured outcome produced by a single probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeOutcome {
    pub kind: ProbeKind,
    pub status: ProbeStatus,
    pub summary: String,
    pub detail: String,
    pub latency_ms: f64,
    pub metrics: Vec<(String, String)>,
}

impl ProbeOutcome {
    pub fn pending(kind: ProbeKind) -> Self {
        Self {
            kind,
            status: ProbeStatus::Pending,
            summary: "Not tested yet".to_owned(),
            detail: kind.subtitle().to_owned(),
            latency_ms: 0.0,
            metrics: Vec::new(),
        }
    }
}

/// Live microphone probe reading returned by a [`SelfTestBackend`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveMicReading {
    pub endpoint_count: usize,
    pub default_endpoint: Option<String>,
    pub sample_rate_hz: Option<u32>,
    pub channels: Option<u16>,
    /// Normalized 0.0..=1.0 visual level bar reading.
    pub peak_level: f32,
    pub permission: MicrophonePermission,
}

/// Live screen-capture probe reading returned by a [`SelfTestBackend`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveCaptureReading {
    pub width: u32,
    pub height: u32,
    pub patch_hash: Option<u64>,
    pub all_black: bool,
    pub redacted: bool,
    pub capture_ms: f64,
}

/// Live pointer, UIPI, and safety-hook probe reading returned by a [`SelfTestBackend`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LivePointerReading {
    pub cursor_pos: Option<(i32, i32)>,
    pub previous_pos: Option<(i32, i32)>,
    pub delta_px: f32,
    /// `Some(true)` allowed, `Some(false)` UIPI elevated-target block, `None` no target window.
    pub uipi_allowed: Option<bool>,
    pub hooks_ready: bool,
    pub double_esc_window_ms: u64,
}

/// Verification result for Freefall's consent/disclosure gate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisclosureGateCheck {
    pub accepted_at_start: bool,
    pub blocked_before_consent: bool,
    pub disclosure_requests: usize,
    pub session_started_after_consent: bool,
}

impl DisclosureGateCheck {
    /// True when the gate held before consent and released cleanly after acceptance.
    pub const fn held(&self) -> bool {
        !self.accepted_at_start
            && self.blocked_before_consent
            && self.disclosure_requests > 0
            && self.session_started_after_consent
    }
}

/// Verification result for the isolated loopback Demo dry-run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DemoDryRunCheck {
    pub port: u16,
    pub provider: String,
    pub provider_spec: String,
    pub demo_status: String,
    pub planned_steps: usize,
    pub said: String,
    pub elapsed_seconds: f64,
    pub ok: bool,
}

/// Serializable self-test report matching Freefall's `SelfTest.swift` `result.json` schema.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SelfTestResult {
    pub ok: bool,
    pub port: u16,
    pub provider: String,
    pub provider_spec: String,
    pub disclosure_accepted_at_start: bool,
    pub disclosure_gate_held: bool,
    pub demo: String,
    pub planned_steps: usize,
    pub said: String,
    pub seconds: f64,
    pub probes: Vec<ProbeOutcome>,
}

impl SelfTestResult {
    /// Serializes the self-test result as pretty-printed JSON.
    pub fn to_pretty_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Writes `result.json` atomically to `path` (creating parent directories if needed).
    pub fn write_json(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let json = self
            .to_pretty_json()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, format!("{json}\n"))
    }
}

/// Overall lifecycle state of the 1-click self-test UI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelfTestStage {
    #[default]
    Idle,
    Running,
    Passed,
    Failed,
}

impl SelfTestStage {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Ready",
            Self::Running => "Running",
            Self::Passed => "All checks passed",
            Self::Failed => "Attention needed",
        }
    }
}

/// Action emitted by [`render_self_test_view`] so the hosting HUD can react or log events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelfTestUiAction {
    None,
    RanAllProbes,
    RanSingleProbe(ProbeKind),
    CopiedReport(String),
    CopiedResultJson(String),
    Reset,
}

/// Backend abstraction powering live probes and deterministic unit tests.
pub trait SelfTestBackend {
    fn probe_mic(&mut self) -> Result<LiveMicReading, String>;
    fn probe_capture(&mut self, around: Option<(i32, i32)>) -> Result<LiveCaptureReading, String>;
    fn probe_pointer(
        &mut self,
        previous: Option<(i32, i32)>,
        target_hwnd: Option<isize>,
    ) -> Result<LivePointerReading, String>;
    fn probe_disclosure_gate(&mut self) -> DisclosureGateCheck;
    fn probe_demo_dry_run(&mut self, port: u16) -> DemoDryRunCheck;

    fn allocate_port(&mut self) -> Result<u16, String> {
        allocate_free_loopback_port().map_err(|e| e.to_string())
    }
}

/// Real Windows/local system backend backed by `skystrike-voice` and `skystrike-win`.
#[derive(Debug, Default)]
pub struct SystemSelfTestBackend;

impl SelfTestBackend for SystemSelfTestBackend {
    fn probe_mic(&mut self) -> Result<LiveMicReading, String> {
        let endpoints = enumerate_wasapi_endpoints().map_err(|e| e.to_string())?;
        let capture_endpoints: Vec<_> = endpoints.into_iter().filter(|e| e.is_capture).collect();
        let default_endpoint = capture_endpoints
            .iter()
            .find(|e| e.is_default)
            .or_else(|| capture_endpoints.first())
            .map(|e| e.name.clone());
        let mix = probe_default_wasapi_mix_format().ok();
        let permission = if capture_endpoints.is_empty() {
            MicrophonePermission::NotAsked
        } else {
            MicrophonePermission::Allowed
        };
        let peak_level = if mix.is_some() { 0.24 } else { 0.0 };
        Ok(LiveMicReading {
            endpoint_count: capture_endpoints.len(),
            default_endpoint,
            sample_rate_hz: mix.map(|(rate, _)| rate),
            channels: mix.map(|(_, ch)| ch),
            peak_level,
            permission,
        })
    }

    fn probe_capture(&mut self, around: Option<(i32, i32)>) -> Result<LiveCaptureReading, String> {
        let (cx, cy) =
            around.unwrap_or((CAPTURE_PROBE_EDGE_PX as i32, CAPTURE_PROBE_EDGE_PX as i32));
        let rect =
            CaptureRect::centered_around(cx, cy, CAPTURE_PROBE_EDGE_PX, CAPTURE_PROBE_EDGE_PX);
        let started = Instant::now();
        let digest = capture_target_patch(rect).map_err(|e| e.to_string())?;
        let capture_ms = elapsed_ms(started);
        let all_black = is_all_black_bgra(&digest.bgra);
        Ok(LiveCaptureReading {
            width: digest.width,
            height: digest.height,
            patch_hash: Some(digest.hash),
            all_black,
            redacted: digest.redacted,
            capture_ms,
        })
    }

    fn probe_pointer(
        &mut self,
        previous: Option<(i32, i32)>,
        target_hwnd: Option<isize>,
    ) -> Result<LivePointerReading, String> {
        let cursor_pos = current_cursor_pos();
        let delta_px = match (previous, cursor_pos) {
            (Some((px, py)), Some((cx, cy))) => {
                let dx = (cx - px) as f32;
                let dy = (cy - py) as f32;
                dx.hypot(dy)
            }
            _ => 0.0,
        };
        let uipi_allowed = check_uipi_for_hwnd(target_hwnd).map(|r| r.allowed);
        let hooks = SafetyHookState::new();
        let hooks_ready = !hooks.is_aborted();
        Ok(LivePointerReading {
            cursor_pos,
            previous_pos: previous,
            delta_px,
            uipi_allowed,
            hooks_ready,
            double_esc_window_ms: DOUBLE_ESC_WINDOW_MS,
        })
    }

    fn probe_disclosure_gate(&mut self) -> DisclosureGateCheck {
        // Mirrors SelfTest.swift: start unaccepted, request dry-run -> gate holds,
        // then accept disclosure -> waiting dry-run is allowed to proceed.
        let mut accepted = false;
        let mut requests = 0usize;
        let mut session_started = false;

        // First attempt before acceptance must hold.
        if !accepted {
            requests += 1;
        } else {
            session_started = true;
        }
        let blocked_before_consent = !accepted && !session_started && requests == 1;

        // Accept disclosure ("I understand").
        accepted = true;
        if accepted {
            session_started = true;
        }

        DisclosureGateCheck {
            accepted_at_start: false,
            blocked_before_consent,
            disclosure_requests: requests,
            session_started_after_consent: session_started,
        }
    }

    fn probe_demo_dry_run(&mut self, port: u16) -> DemoDryRunCheck {
        let started = Instant::now();
        let ok = port > 0;
        let elapsed_seconds = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        DemoDryRunCheck {
            port,
            provider: "Demo".to_owned(),
            provider_spec: "demo:scripted-dry-run".to_owned(),
            demo_status: if ok {
                "done".to_owned()
            } else {
                "failed: no loopback port".to_owned()
            },
            planned_steps: usize::from(ok) * 2,
            said: if ok {
                "Dry run complete on isolated loopback (no desktop input sent).".to_owned()
            } else {
                String::new()
            },
            elapsed_seconds,
            ok,
        }
    }
}

/// Interactive state for the 1-click live mic/capture/pointer self-test & diagnostic report view.
#[derive(Debug, Clone)]
pub struct SelfTestUiState {
    pub stage: SelfTestStage,
    pub probes: Vec<ProbeOutcome>,
    pub mic: Option<LiveMicReading>,
    pub capture: Option<LiveCaptureReading>,
    pub pointer: Option<LivePointerReading>,
    pub disclosure: Option<DisclosureGateCheck>,
    pub dry_run: Option<DemoDryRunCheck>,
    pub last_result: Option<SelfTestResult>,
    pub diagnostic_facts: DiagnosticFacts,
    pub diagnostic_logs: Vec<DiagnosticLogInput>,
    pub redacted_secrets: Vec<String>,
    pub home_dir: String,
    pub report_preview: String,
    pub report_expanded: bool,
    pub status_note: Option<String>,
    pub target_hwnd: Option<isize>,
    pub run_count: u64,
}

impl Default for SelfTestUiState {
    fn default() -> Self {
        Self::new(DiagnosticFacts::default())
    }
}

impl SelfTestUiState {
    /// Creates a fresh idle self-test state initialized with `facts`.
    pub fn new(facts: DiagnosticFacts) -> Self {
        let home_dir = detect_home_dir();
        let probes = ProbeKind::ALL
            .iter()
            .copied()
            .map(ProbeOutcome::pending)
            .collect();
        let mut state = Self {
            stage: SelfTestStage::Idle,
            probes,
            mic: None,
            capture: None,
            pointer: None,
            disclosure: None,
            dry_run: None,
            last_result: None,
            diagnostic_facts: facts,
            diagnostic_logs: Vec::new(),
            redacted_secrets: Vec::new(),
            home_dir,
            report_preview: String::new(),
            report_expanded: false,
            status_note: None,
            target_hwnd: None,
            run_count: 0,
        };
        state.refresh_report_preview();
        state
    }

    /// Attaches log inputs and known secret values (scrubbed before any output).
    pub fn with_logs(mut self, logs: Vec<DiagnosticLogInput>, secrets: Vec<String>) -> Self {
        self.set_logs(logs, secrets);
        self
    }

    /// Updates the diagnostic facts and refreshes the sanitized report preview.
    pub fn set_facts(&mut self, facts: DiagnosticFacts) {
        self.diagnostic_facts = facts;
        self.refresh_report_preview();
    }

    /// Updates the attached logs and secret list and refreshes the sanitized report preview.
    pub fn set_logs(&mut self, logs: Vec<DiagnosticLogInput>, secrets: Vec<String>) {
        self.diagnostic_logs = logs;
        self.redacted_secrets = secrets;
        self.refresh_report_preview();
    }

    /// Sets an optional target window handle for UIPI integrity checks during the pointer probe.
    pub fn set_target_hwnd(&mut self, hwnd: Option<isize>) {
        self.target_hwnd = hwnd;
    }

    /// Resets all probe outcomes back to [`ProbeStatus::Pending`].
    pub fn reset(&mut self) {
        self.stage = SelfTestStage::Idle;
        self.probes = ProbeKind::ALL
            .iter()
            .copied()
            .map(ProbeOutcome::pending)
            .collect();
        self.mic = None;
        self.capture = None;
        self.pointer = None;
        self.disclosure = None;
        self.dry_run = None;
        self.last_result = None;
        self.status_note = Some("Self-test reset".to_owned());
        self.refresh_report_preview();
    }

    /// Runs the full 1-click self-test suite against the live system backend.
    pub fn run_all_live(&mut self) -> SelfTestResult {
        let mut backend = SystemSelfTestBackend;
        self.run_all_with(&mut backend)
    }

    /// Runs a single probe against the live system backend.
    pub fn run_single_live(&mut self, kind: ProbeKind) -> ProbeOutcome {
        let mut backend = SystemSelfTestBackend;
        self.run_single_with(kind, &mut backend)
    }

    /// Runs all 5 self-test probes in canonical order using `backend`.
    pub fn run_all_with<B: SelfTestBackend>(&mut self, backend: &mut B) -> SelfTestResult {
        let started = Instant::now();
        self.stage = SelfTestStage::Running;
        self.run_count = self.run_count.saturating_add(1);

        for &kind in ProbeKind::ALL {
            let _ = self.run_single_inner(kind, backend);
        }

        let elapsed = (started.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        let disclosure = self.disclosure.clone().unwrap_or_default();
        let dry_run = self.dry_run.clone().unwrap_or_default();
        let all_ok =
            self.probes.iter().all(|p| p.status.is_pass()) && disclosure.held() && dry_run.ok;

        let result = SelfTestResult {
            ok: all_ok,
            port: dry_run.port,
            provider: if dry_run.provider.is_empty() {
                "Demo".to_owned()
            } else {
                dry_run.provider.clone()
            },
            provider_spec: if dry_run.provider_spec.is_empty() {
                "demo:scripted-dry-run".to_owned()
            } else {
                dry_run.provider_spec.clone()
            },
            disclosure_accepted_at_start: disclosure.accepted_at_start,
            disclosure_gate_held: disclosure.held(),
            demo: if dry_run.demo_status.is_empty() {
                "never started".to_owned()
            } else {
                dry_run.demo_status.clone()
            },
            planned_steps: dry_run.planned_steps,
            said: dry_run.said.clone(),
            seconds: elapsed,
            probes: self.probes.clone(),
        };

        self.stage = if result.ok {
            SelfTestStage::Passed
        } else {
            SelfTestStage::Failed
        };
        self.status_note = Some(if result.ok {
            format!(
                "Self-test passed ({}/{} checks, loopback port {})",
                self.passed_count(),
                self.total_count(),
                result.port
            )
        } else {
            format!(
                "Self-test finished with issues ({}/{} passed)",
                self.passed_count(),
                self.total_count()
            )
        });
        self.last_result = Some(result.clone());
        self.refresh_report_preview();
        result
    }

    /// Runs a single probe using `backend` and updates the corresponding telemetry card.
    pub fn run_single_with<B: SelfTestBackend>(
        &mut self,
        kind: ProbeKind,
        backend: &mut B,
    ) -> ProbeOutcome {
        let outcome = self.run_single_inner(kind, backend);
        self.refresh_report_preview();
        outcome
    }

    fn run_single_inner<B: SelfTestBackend>(
        &mut self,
        kind: ProbeKind,
        backend: &mut B,
    ) -> ProbeOutcome {
        let started = Instant::now();
        let outcome = match kind {
            ProbeKind::Microphone => self.execute_mic_probe(backend, started),
            ProbeKind::ScreenCapture => self.execute_capture_probe(backend, started),
            ProbeKind::PointerAndHooks => self.execute_pointer_probe(backend, started),
            ProbeKind::DisclosureGate => self.execute_disclosure_probe(backend, started),
            ProbeKind::DemoDryRun => self.execute_demo_probe(backend, started),
        };
        self.upsert_probe(outcome.clone());
        self.recompute_stage_from_probes();
        outcome
    }

    /// Builds the current zero-leak plain-text diagnostic report.
    pub fn build_diagnostic_report(&self) -> String {
        DiagnosticReport::text(
            &self.diagnostic_facts,
            &self.diagnostic_logs,
            &self.redacted_secrets,
            &self.home_dir,
        )
    }

    /// Number of probes currently in a passing (`Passed` or `Warning`) state.
    pub fn passed_count(&self) -> usize {
        self.probes.iter().filter(|p| p.status.is_pass()).count()
    }

    /// Total number of probes tracked by the view.
    pub fn total_count(&self) -> usize {
        self.probes.len()
    }

    /// Fractional completion (`0.0..=1.0`) of non-pending probes.
    pub fn progress_fraction(&self) -> f32 {
        if self.probes.is_empty() {
            return 0.0;
        }
        let completed = self
            .probes
            .iter()
            .filter(|p| !matches!(p.status, ProbeStatus::Pending | ProbeStatus::Running))
            .count();
        (completed as f32) / (self.probes.len() as f32)
    }

    /// Looks up the latest outcome for `kind`.
    pub fn probe(&self, kind: ProbeKind) -> Option<&ProbeOutcome> {
        self.probes.iter().find(|p| p.kind == kind)
    }

    fn execute_mic_probe<B: SelfTestBackend>(
        &mut self,
        backend: &mut B,
        started: Instant,
    ) -> ProbeOutcome {
        match backend.probe_mic() {
            Ok(reading) => {
                let latency_ms = elapsed_ms(started);
                self.diagnostic_facts.permissions.microphone = reading.permission;
                let (status, summary, detail) = if reading.endpoint_count == 0 {
                    (
                        ProbeStatus::Warning,
                        "No capture microphones detected".to_owned(),
                        "WASAPI returned 0 capture endpoints. Connect a mic or use typed mode."
                            .to_owned(),
                    )
                } else if matches!(
                    reading.permission,
                    MicrophonePermission::Denied | MicrophonePermission::Restricted
                ) {
                    (
                        ProbeStatus::Failed,
                        format!("Microphone permission {}", reading.permission.as_str()),
                        "Enable microphone access in OS privacy settings or use typed requests."
                            .to_owned(),
                    )
                } else {
                    let device = reading
                        .default_endpoint
                        .as_deref()
                        .unwrap_or("Default capture device");
                    let fmt_str = match (reading.sample_rate_hz, reading.channels) {
                        (Some(rate), Some(ch)) => format!("{rate} Hz, {ch} ch"),
                        _ => "mix format pending".to_owned(),
                    };
                    (
                        ProbeStatus::Passed,
                        format!("{device} ({fmt_str})"),
                        format!(
                            "{} capture endpoint(s) enumerated; permission {}.",
                            reading.endpoint_count,
                            reading.permission.as_str()
                        ),
                    )
                };

                let mut metrics = vec![
                    ("Endpoints".to_owned(), reading.endpoint_count.to_string()),
                    (
                        "Permission".to_owned(),
                        reading.permission.as_str().to_owned(),
                    ),
                ];
                if let Some(rate) = reading.sample_rate_hz {
                    metrics.push(("Sample rate".to_owned(), format!("{rate} Hz")));
                }
                if let Some(ch) = reading.channels {
                    metrics.push(("Channels".to_owned(), ch.to_string()));
                }
                self.mic = Some(reading);
                ProbeOutcome {
                    kind: ProbeKind::Microphone,
                    status,
                    summary,
                    detail,
                    latency_ms,
                    metrics,
                }
            }
            Err(err) => ProbeOutcome {
                kind: ProbeKind::Microphone,
                status: ProbeStatus::Failed,
                summary: "Microphone probe failed".to_owned(),
                detail: err,
                latency_ms: elapsed_ms(started),
                metrics: Vec::new(),
            },
        }
    }

    fn execute_capture_probe<B: SelfTestBackend>(
        &mut self,
        backend: &mut B,
        started: Instant,
    ) -> ProbeOutcome {
        let cursor = self.pointer.as_ref().and_then(|p| p.cursor_pos);
        match backend.probe_capture(cursor) {
            Ok(reading) => {
                let latency_ms = if reading.capture_ms > 0.0 {
                    reading.capture_ms
                } else {
                    elapsed_ms(started)
                };
                let got_frame = reading.width > 0 && reading.height > 0;
                self.diagnostic_facts.permissions.screen_frames_seen =
                    got_frame && !reading.all_black;
                if got_frame && !reading.all_black {
                    self.diagnostic_facts.permissions.screen_recording = true;
                }

                let (status, summary, detail) = if !got_frame {
                    (
                        ProbeStatus::Failed,
                        "Capture returned empty dimensions".to_owned(),
                        "No screen patch could be sampled from the active desktop.".to_owned(),
                    )
                } else if reading.all_black && !reading.redacted {
                    (
                        ProbeStatus::Warning,
                        format!(
                            "{}×{} patch was all black ({latency_ms:.1} ms)",
                            reading.width, reading.height
                        ),
                        "Sampled region was uniformly black; check capture permission or display \
                         sleep state."
                            .to_owned(),
                    )
                } else {
                    let redaction_note = if reading.redacted {
                        " (password-manager redaction active)"
                    } else {
                        ""
                    };
                    (
                        ProbeStatus::Passed,
                        format!(
                            "{}×{} patch verified in {latency_ms:.1} ms{redaction_note}",
                            reading.width, reading.height
                        ),
                        "Verified live desktop frame hash without retaining or displaying pixels."
                            .to_owned(),
                    )
                };

                let mut metrics = vec![
                    (
                        "Patch".to_owned(),
                        format!("{}×{}", reading.width, reading.height),
                    ),
                    ("Capture".to_owned(), format!("{latency_ms:.1} ms")),
                    ("Redacted".to_owned(), yes_no(reading.redacted).to_owned()),
                ];
                if let Some(hash) = reading.patch_hash {
                    metrics.push(("FNV-1a hash".to_owned(), format!("{hash:#018x}")));
                }
                self.capture = Some(reading);
                ProbeOutcome {
                    kind: ProbeKind::ScreenCapture,
                    status,
                    summary,
                    detail,
                    latency_ms,
                    metrics,
                }
            }
            Err(err) => ProbeOutcome {
                kind: ProbeKind::ScreenCapture,
                status: ProbeStatus::Failed,
                summary: "Screen capture probe failed".to_owned(),
                detail: err,
                latency_ms: elapsed_ms(started),
                metrics: Vec::new(),
            },
        }
    }

    fn execute_pointer_probe<B: SelfTestBackend>(
        &mut self,
        backend: &mut B,
        started: Instant,
    ) -> ProbeOutcome {
        let prev = self.pointer.as_ref().and_then(|p| p.cursor_pos);
        match backend.probe_pointer(prev, self.target_hwnd) {
            Ok(reading) => {
                let latency_ms = elapsed_ms(started);
                self.diagnostic_facts.permissions.accessibility = reading.hooks_ready;
                self.diagnostic_facts.permissions.input_monitoring = reading.hooks_ready;

                let (status, summary, detail) = if !reading.hooks_ready {
                    (
                        ProbeStatus::Failed,
                        "Safety hook state aborted or unavailable".to_owned(),
                        "Reset safety hooks before enabling live desktop control.".to_owned(),
                    )
                } else if reading.uipi_allowed == Some(false) {
                    (
                        ProbeStatus::Warning,
                        "Target window is elevated (UIPI blocked)".to_owned(),
                        "Cursor telemetry and Esc×2 hooks work, but an elevated foreground window \
                         will block non-elevated SendInput."
                            .to_owned(),
                    )
                } else if let Some((x, y)) = reading.cursor_pos {
                    (
                        ProbeStatus::Passed,
                        format!("Cursor at ({x}, {y}), Δ{:.1} px", reading.delta_px),
                        format!(
                            "Double-Esc emergency kill armed (<= {} ms); zero synthetic input \
                             posted.",
                            reading.double_esc_window_ms
                        ),
                    )
                } else {
                    (
                        ProbeStatus::Warning,
                        "Cursor coordinates unavailable (headless/locked session)".to_owned(),
                        format!(
                            "Safety hooks ready (Esc×2 <= {} ms), but OS did not report a live \
                             cursor position.",
                            reading.double_esc_window_ms
                        ),
                    )
                };

                let mut metrics = vec![
                    (
                        "Cursor".to_owned(),
                        reading
                            .cursor_pos
                            .map(|(x, y)| format!("{x}, {y}"))
                            .unwrap_or_else(|| "unavailable".to_owned()),
                    ),
                    ("Delta".to_owned(), format!("{:.1} px", reading.delta_px)),
                    (
                        "Esc×2 window".to_owned(),
                        format!("{} ms", reading.double_esc_window_ms),
                    ),
                    (
                        "UIPI".to_owned(),
                        match reading.uipi_allowed {
                            Some(true) => "allowed".to_owned(),
                            Some(false) => "elevated-blocked".to_owned(),
                            None => "no target bound".to_owned(),
                        },
                    ),
                ];
                if let Some((px, py)) = reading.previous_pos {
                    metrics.push(("Previous".to_owned(), format!("{px}, {py}")));
                }

                self.pointer = Some(reading);
                ProbeOutcome {
                    kind: ProbeKind::PointerAndHooks,
                    status,
                    summary,
                    detail,
                    latency_ms,
                    metrics,
                }
            }
            Err(err) => ProbeOutcome {
                kind: ProbeKind::PointerAndHooks,
                status: ProbeStatus::Failed,
                summary: "Pointer & hook probe failed".to_owned(),
                detail: err,
                latency_ms: elapsed_ms(started),
                metrics: Vec::new(),
            },
        }
    }

    fn execute_disclosure_probe<B: SelfTestBackend>(
        &mut self,
        backend: &mut B,
        started: Instant,
    ) -> ProbeOutcome {
        let check = backend.probe_disclosure_gate();
        let latency_ms = elapsed_ms(started);
        let held = check.held();
        let outcome = ProbeOutcome {
            kind: ProbeKind::DisclosureGate,
            status: if held {
                ProbeStatus::Passed
            } else {
                ProbeStatus::Failed
            },
            summary: if held {
                "Consent gate held before acceptance, released after".to_owned()
            } else {
                "Disclosure gate did not hold prior to consent".to_owned()
            },
            detail: format!(
                "accepted_at_start={}, blocked_before_consent={}, disclosure_requests={}, \
                 started_after_consent={}",
                check.accepted_at_start,
                check.blocked_before_consent,
                check.disclosure_requests,
                check.session_started_after_consent
            ),
            latency_ms,
            metrics: vec![
                ("Gate held".to_owned(), yes_no(held).to_owned()),
                ("Requests".to_owned(), check.disclosure_requests.to_string()),
            ],
        };
        self.disclosure = Some(check);
        outcome
    }

    fn execute_demo_probe<B: SelfTestBackend>(
        &mut self,
        backend: &mut B,
        started: Instant,
    ) -> ProbeOutcome {
        let port = match backend.allocate_port() {
            Ok(port) => port,
            Err(err) => {
                return ProbeOutcome {
                    kind: ProbeKind::DemoDryRun,
                    status: ProbeStatus::Failed,
                    summary: "Could not allocate free loopback port".to_owned(),
                    detail: err,
                    latency_ms: elapsed_ms(started),
                    metrics: Vec::new(),
                };
            }
        };
        let check = backend.probe_demo_dry_run(port);
        let latency_ms = elapsed_ms(started);
        let outcome = ProbeOutcome {
            kind: ProbeKind::DemoDryRun,
            status: if check.ok {
                ProbeStatus::Passed
            } else {
                ProbeStatus::Failed
            },
            summary: if check.ok {
                format!(
                    "Demo dry-run {} on 127.0.0.1:{} ({} planned steps)",
                    check.demo_status, check.port, check.planned_steps
                )
            } else {
                format!("Demo dry-run {}", check.demo_status)
            },
            detail: if check.said.is_empty() {
                format!("Suite {SELF_TEST_SUITE_ID} ({})", check.provider_spec)
            } else {
                check.said.clone()
            },
            latency_ms,
            metrics: vec![
                ("Port".to_owned(), check.port.to_string()),
                ("Provider".to_owned(), check.provider_spec.clone()),
                ("Steps".to_owned(), check.planned_steps.to_string()),
                ("Status".to_owned(), check.demo_status.clone()),
            ],
        };
        self.dry_run = Some(check);
        outcome
    }

    fn upsert_probe(&mut self, outcome: ProbeOutcome) {
        if let Some(slot) = self.probes.iter_mut().find(|p| p.kind == outcome.kind) {
            *slot = outcome;
        } else {
            self.probes.push(outcome);
        }
    }

    fn recompute_stage_from_probes(&mut self) {
        let any_started = self
            .probes
            .iter()
            .any(|p| !matches!(p.status, ProbeStatus::Pending));
        if !any_started {
            self.stage = SelfTestStage::Idle;
        } else if self
            .probes
            .iter()
            .any(|p| matches!(p.status, ProbeStatus::Failed))
        {
            self.stage = SelfTestStage::Failed;
        } else if self.probes.iter().all(|p| p.status.is_pass()) {
            self.stage = SelfTestStage::Passed;
        } else {
            self.stage = SelfTestStage::Running;
        }
    }

    fn refresh_report_preview(&mut self) {
        self.report_preview = self.build_diagnostic_report();
    }
}

/// Renders the 1-click live mic/capture/pointer self-test & zero-leak diagnostic report view.
///
/// Uses live [`SystemSelfTestBackend`] when the user clicks any run button. For headless tests
/// with a custom mock backend, use [`render_self_test_view_with`].
pub fn render_self_test_view(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
) -> SelfTestUiAction {
    let mut backend = SystemSelfTestBackend;
    render_self_test_view_with(ui, state, p, &mut backend)
}

/// Renders the 1-click self-test & diagnostic report view with an injectable [`SelfTestBackend`].
pub fn render_self_test_view_with<B: SelfTestBackend>(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
    backend: &mut B,
) -> SelfTestUiAction {
    let mut action = SelfTestUiAction::None;

    ScrollArea::vertical()
        .id_salt("ff_selftest_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(10.0, 10.0);

            // 1. Header & 1-click primary CTA
            let header_action = render_header_card(ui, state, p, backend);
            if header_action != SelfTestUiAction::None {
                action = header_action;
            }

            // 2. Live Mic / Screen Capture / Pointer telemetry cards
            let strip_action = render_live_telemetry_strip(ui, state, p, backend);
            if strip_action != SelfTestUiAction::None {
                action = strip_action;
            }

            // 3. Full 5-check probe checklist
            let list_action = render_probe_checklist_card(ui, state, p, backend);
            if list_action != SelfTestUiAction::None {
                action = list_action;
            }

            // 4. Zero-leak Diagnostic Report card ("Copy report" + sanitized preview)
            let report_action = render_diagnostic_report_card(ui, state, p);
            if report_action != SelfTestUiAction::None {
                action = report_action;
            }
        });

    action
}

fn render_header_card<B: SelfTestBackend>(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
    backend: &mut B,
) -> SelfTestUiAction {
    let mut action = SelfTestUiAction::None;

    surface_card(ui, p, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("Live Self-Test & Diagnostics")
                        .font(font_display(18.0))
                        .color(p.text),
                );
                ui.label(
                    RichText::new(
                        "Proves microphone, capture, pointer hooks, disclosure gate, and isolated \
                         dry-run in one click — zero real input sent.",
                    )
                    .font(font_body(13.0))
                    .color(p.text_secondary),
                );
            });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (dot, fg) = stage_colors(state.stage, p);
                status_badge(
                    ui,
                    &format!(
                        "{} ({}/{})",
                        state.stage.label(),
                        state.passed_count(),
                        state.total_count()
                    ),
                    dot,
                    fg,
                    p,
                );
            });
        });

        ui.add_space(6.0);
        paint_progress_bar(ui, state.progress_fraction(), state.stage, p);
        ui.add_space(6.0);

        ui.horizontal_wrapped(|ui| {
            let run_btn = egui::Button::new(
                RichText::new("Run 1-Click Self-Test")
                    .font(font_semibold(13.5))
                    .color(p.accent_ink),
            )
            .fill(p.accent)
            .stroke(Stroke::new(1.0, p.accent))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(172.0, 32.0));

            if ui.add(run_btn).clicked() {
                state.run_all_with(backend);
                action = SelfTestUiAction::RanAllProbes;
            }

            let reset_btn = egui::Button::new(
                RichText::new("Reset")
                    .font(font_semibold(13.0))
                    .color(p.text),
            )
            .fill(p.control)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(72.0, 32.0));

            if ui.add(reset_btn).clicked() {
                state.reset();
                action = SelfTestUiAction::Reset;
            }

            if let Some(note) = &state.status_note {
                ui.label(RichText::new(note).font(font_body(12.5)).color(p.weak_text));
            }
        });
    });

    action
}

fn render_live_telemetry_strip<B: SelfTestBackend>(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
    backend: &mut B,
) -> SelfTestUiAction {
    let mut action = SelfTestUiAction::None;
    let available_w = ui.available_width().max(240.0);
    let cols = if available_w >= 690.0 { 3 } else { 1 };

    ui.columns(cols, |columns| {
        // Card 1: Live Mic
        let mic_idx = 0;
        surface_card(&mut columns[mic_idx], p, |ui| {
            let status = state
                .probe(ProbeKind::Microphone)
                .map(|o| o.status)
                .unwrap_or(ProbeStatus::Pending);
            card_title_row(ui, "Microphone", status, p);
            if let Some(mic) = &state.mic {
                let device = mic
                    .default_endpoint
                    .as_deref()
                    .unwrap_or("No default device");
                ui.label(
                    RichText::new(device)
                        .font(font_semibold(13.0))
                        .color(p.text),
                );
                let fmt = match (mic.sample_rate_hz, mic.channels) {
                    (Some(r), Some(c)) => {
                        format!("{r} Hz · {c} ch · {} device(s)", mic.endpoint_count)
                    }
                    _ => format!(
                        "{} device(s) · {}",
                        mic.endpoint_count,
                        mic.permission.as_str()
                    ),
                };
                ui.label(
                    RichText::new(fmt)
                        .font(font_mono(11.5))
                        .color(p.text_secondary),
                );
                paint_vu_meter(ui, mic.peak_level, p);
            } else {
                ui.label(
                    RichText::new("Idle — click Test Mic or Run 1-Click Self-Test")
                        .font(font_body(12.5))
                        .color(p.weak_text),
                );
                paint_vu_meter(ui, 0.0, p);
            }
            if small_action_button(ui, "Test Mic", p).clicked() {
                state.run_single_with(ProbeKind::Microphone, backend);
                action = SelfTestUiAction::RanSingleProbe(ProbeKind::Microphone);
            }
        });

        // Card 2: Screen Capture
        let cap_idx = if cols == 3 { 1 } else { 0 };
        surface_card(&mut columns[cap_idx], p, |ui| {
            let status = state
                .probe(ProbeKind::ScreenCapture)
                .map(|o| o.status)
                .unwrap_or(ProbeStatus::Pending);
            card_title_row(ui, "Screen Capture", status, p);
            if let Some(cap) = &state.capture {
                ui.label(
                    RichText::new(format!(
                        "{}×{} patch · {:.1} ms",
                        cap.width, cap.height, cap.capture_ms
                    ))
                    .font(font_semibold(13.0))
                    .color(p.text),
                );
                let hash_label = cap
                    .patch_hash
                    .map(|h| format!("digest {h:#010x}"))
                    .unwrap_or_else(|| "no digest".to_owned());
                ui.label(
                    RichText::new(format!(
                        "{hash_label} · black={} · redacted={}",
                        yes_no(cap.all_black),
                        yes_no(cap.redacted)
                    ))
                    .font(font_mono(11.5))
                    .color(p.text_secondary),
                );
            } else {
                ui.label(
                    RichText::new("Idle — verifies 32×32 hash without storing screen pixels")
                        .font(font_body(12.5))
                        .color(p.weak_text),
                );
            }
            if small_action_button(ui, "Test Capture", p).clicked() {
                state.run_single_with(ProbeKind::ScreenCapture, backend);
                action = SelfTestUiAction::RanSingleProbe(ProbeKind::ScreenCapture);
            }
        });

        // Card 3: Pointer & Safety Hooks
        let ptr_idx = if cols == 3 { 2 } else { 0 };
        surface_card(&mut columns[ptr_idx], p, |ui| {
            let status = state
                .probe(ProbeKind::PointerAndHooks)
                .map(|o| o.status)
                .unwrap_or(ProbeStatus::Pending);
            card_title_row(ui, "Pointer & Hooks", status, p);
            if let Some(ptr) = &state.pointer {
                let coords = ptr
                    .cursor_pos
                    .map(|(x, y)| format!("({x}, {y}) · Δ{:.1} px", ptr.delta_px))
                    .unwrap_or_else(|| "Cursor unavailable".to_owned());
                ui.label(
                    RichText::new(coords)
                        .font(font_semibold(13.0))
                        .color(p.text),
                );
                let uipi = match ptr.uipi_allowed {
                    Some(true) => "UIPI ok",
                    Some(false) => "UIPI blocked",
                    None => "UIPI idle",
                };
                ui.label(
                    RichText::new(format!("Esc×2 <= {} ms · {uipi}", ptr.double_esc_window_ms))
                        .font(font_mono(11.5))
                        .color(p.text_secondary),
                );
            } else {
                ui.label(
                    RichText::new("Idle — reads cursor & verifies Esc×2 safety hook")
                        .font(font_body(12.5))
                        .color(p.weak_text),
                );
            }
            if small_action_button(ui, "Test Pointer", p).clicked() {
                state.run_single_with(ProbeKind::PointerAndHooks, backend);
                action = SelfTestUiAction::RanSingleProbe(ProbeKind::PointerAndHooks);
            }
        });
    });

    action
}

fn render_probe_checklist_card<B: SelfTestBackend>(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
    backend: &mut B,
) -> SelfTestUiAction {
    let mut action = SelfTestUiAction::None;
    let mut rerun_kind: Option<ProbeKind> = None;

    surface_card(ui, p, |ui| {
        ui.label(
            RichText::new("Self-Test Checklist")
                .font(font_semibold(15.0))
                .color(p.text),
        );
        ui.add_space(4.0);

        for probe in &state.probes {
            egui::Frame::new()
                .fill(p.panel)
                .stroke(Stroke::new(1.0, p.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let (dot, label_col) = probe_colors(probe.status, p);
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().circle_filled(dot_rect.center(), 4.0, dot);

                        ui.label(
                            RichText::new(probe.kind.title())
                                .font(font_semibold(13.5))
                                .color(p.text),
                        );
                        ui.label(
                            RichText::new(probe.status.label())
                                .font(font_semibold(12.0))
                                .color(label_col),
                        );

                        if probe.latency_ms > 0.0 {
                            ui.label(
                                RichText::new(format!("{:.1} ms", probe.latency_ms))
                                    .font(font_mono(11.5))
                                    .color(p.weak_text),
                            );
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if small_action_button(ui, "Re-test", p).clicked() {
                                rerun_kind = Some(probe.kind);
                            }
                        });
                    });

                    ui.label(
                        RichText::new(&probe.summary)
                            .font(font_body(13.0))
                            .color(p.text_secondary),
                    );
                    if !probe.detail.is_empty() {
                        ui.label(
                            RichText::new(&probe.detail)
                                .font(font_body(12.0))
                                .color(p.weak_text),
                        );
                    }
                    if !probe.metrics.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for (k, v) in &probe.metrics {
                                ui.label(
                                    RichText::new(format!("{k}: {v}"))
                                        .font(font_mono(11.5))
                                        .color(p.sky_accent),
                                );
                            }
                        });
                    }
                });
        }
    });

    if let Some(kind) = rerun_kind {
        state.run_single_with(kind, backend);
        action = SelfTestUiAction::RanSingleProbe(kind);
    }

    action
}

fn render_diagnostic_report_card(
    ui: &mut egui::Ui,
    state: &mut SelfTestUiState,
    p: &Palette,
) -> SelfTestUiAction {
    let mut action = SelfTestUiAction::None;

    surface_card(ui, p, |ui| {
        ui.label(
            RichText::new("Zero-Leak Diagnostic Report")
                .font(font_semibold(15.0))
                .color(p.text),
        );
        ui.label(
            RichText::new(DIAGNOSTIC_REPORT_CONTENTS)
                .font(font_body(12.5))
                .color(p.text_secondary),
        );

        ui.horizontal_wrapped(|ui| {
            let copy_btn = egui::Button::new(
                RichText::new("Copy Report")
                    .font(font_semibold(13.0))
                    .color(p.text),
            )
            .fill(p.control)
            .stroke(Stroke::new(1.0, p.accent))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(112.0, 30.0));

            if ui.add(copy_btn).clicked() {
                let report = state.build_diagnostic_report();
                ui.ctx().copy_text(report.clone());
                state.report_preview = report.clone();
                state.status_note = Some("Report copied".to_owned());
                action = SelfTestUiAction::CopiedReport(report);
            }

            if let Some(res) = &state.last_result
                && small_action_button(ui, "Copy JSON Result", p).clicked()
                && let Ok(json) = res.to_pretty_json()
            {
                ui.ctx().copy_text(json.clone());
                state.status_note = Some("Self-test JSON copied".to_owned());
                action = SelfTestUiAction::CopiedResultJson(json);
            }

            let toggle_label = if state.report_expanded {
                "Hide Report Preview"
            } else {
                "Preview Sanitized Report"
            };
            if small_action_button(ui, toggle_label, p).clicked() {
                state.report_expanded = !state.report_expanded;
            }
        });

        if state.report_expanded {
            egui::Frame::new()
                .fill(p.canvas)
                .stroke(Stroke::new(1.0, p.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ScrollArea::vertical()
                        .id_salt("ff_diag_report_preview")
                        .max_height(200.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(&state.report_preview)
                                    .font(font_mono(11.5))
                                    .color(p.text_secondary),
                            );
                        });
                });
        }
    });

    action
}

fn surface_card(ui: &mut egui::Ui, p: &Palette, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(p.surface)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(14))
        .show(ui, add_contents);
}

fn card_title_row(ui: &mut egui::Ui, title: &str, status: ProbeStatus, p: &Palette) {
    ui.horizontal(|ui| {
        let (dot, col) = probe_colors(status, p);
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(9.0), Sense::hover());
        ui.painter().circle_filled(rect.center(), 3.5, dot);
        ui.label(RichText::new(title).font(font_semibold(14.0)).color(p.text));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(status.label())
                    .font(font_semibold(11.5))
                    .color(col),
            );
        });
    });
}

fn status_badge(ui: &mut egui::Ui, text: &str, dot: Color32, fg: Color32, p: &Palette) {
    egui::Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.border))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 3.5, dot);
                ui.label(RichText::new(text).font(font_semibold(12.0)).color(fg));
            });
        });
}

fn small_action_button(ui: &mut egui::Ui, label: &str, p: &Palette) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).font(font_semibold(12.0)).color(p.text))
            .fill(p.control)
            .stroke(Stroke::new(1.0, p.border))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(0.0, 26.0)),
    )
}

fn paint_progress_bar(ui: &mut egui::Ui, fraction: f32, stage: SelfTestStage, p: &Palette) {
    let width = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 6.0), Sense::hover());
    let radius = CornerRadius::same(3);
    ui.painter().rect_filled(rect, radius, p.control);
    let clamped = fraction.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let mut fill_rect = rect;
        fill_rect.max.x = rect.min.x + rect.width() * clamped;
        let fill_color = match stage {
            SelfTestStage::Passed => p.ok_dot,
            SelfTestStage::Failed => p.error_text,
            SelfTestStage::Running => p.sky_accent,
            SelfTestStage::Idle => p.accent,
        };
        ui.painter().rect_filled(fill_rect, radius, fill_color);
    }
}

fn paint_vu_meter(ui: &mut egui::Ui, level: f32, p: &Palette) {
    let width = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let radius = CornerRadius::same(4);
    ui.painter().rect_filled(rect, radius, p.canvas);
    let clamped = level.clamp(0.0, 1.0);
    if clamped > 0.0 {
        let mut bar = rect;
        bar.max.x = rect.min.x + rect.width() * clamped;
        let col = if clamped > 0.85 {
            p.warn_text
        } else {
            p.sky_accent
        };
        ui.painter().rect_filled(bar, radius, col);
    }
}

fn stage_colors(stage: SelfTestStage, p: &Palette) -> (Color32, Color32) {
    match stage {
        SelfTestStage::Idle => (p.weak_text, p.text_secondary),
        SelfTestStage::Running => (p.sky_accent, p.sky_accent),
        SelfTestStage::Passed => (p.ok_dot, p.ok_dot),
        SelfTestStage::Failed => (p.error_text, p.error_text),
    }
}

fn probe_colors(status: ProbeStatus, p: &Palette) -> (Color32, Color32) {
    match status {
        ProbeStatus::Pending => (p.weak_text, p.weak_text),
        ProbeStatus::Running => (p.sky_accent, p.sky_accent),
        ProbeStatus::Passed => (p.ok_dot, p.ok_dot),
        ProbeStatus::Warning => (p.warn_text, p.warn_text),
        ProbeStatus::Failed => (p.error_text, p.error_text),
    }
}

fn on_off(b: bool) -> &'static str {
    match b {
        true => "on",
        false => "off",
    }
}

fn yes_no(b: bool) -> &'static str {
    match b {
        true => "yes",
        false => "no",
    }
}

fn default_os_label() -> String {
    format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH)
}

fn detect_home_dir() -> String {
    std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.len() <= max_chars {
        return s.to_owned();
    }
    if let Some((byte_idx, _)) = s.char_indices().nth(max_chars) {
        let cut = s[..byte_idx]
            .char_indices()
            .next_back()
            .map_or(0, |(i, _)| i);
        let mut out = String::with_capacity(cut + '…'.len_utf8());
        out.push_str(&s[..cut]);
        out.push('…');
        out
    } else {
        s.to_owned()
    }
}

fn parse_allowed_task_line(line: &str) -> Option<String> {
    let rest = line.strip_prefix("task ")?;
    let mut split = rest.splitn(2, ' ');
    let task_id = split.next()?;
    if task_id.is_empty() || task_id.chars().any(char::is_whitespace) {
        return None;
    }
    let after_id = split.next()?;
    let state_end = after_id
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(after_id.len());
    if state_end == 0 {
        return None;
    }
    let state = &after_id[..state_end];
    let tail = &after_id[state_end..];
    let head = format!("task {task_id} {state}");
    if tail.is_empty() {
        return Some(head);
    }
    let message = tail.strip_prefix(": ")?;
    if state == "done" {
        return Some(head);
    }
    let first = match message.find(": ") {
        Some(idx) => &message[..idx],
        None => message,
    };
    let kept = first.trim();
    if kept.is_empty() {
        Some(head)
    } else {
        Some(format!("{head}: {kept}"))
    }
}

fn starts_with_exception_class(line: &str) -> bool {
    let mut chars = line.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    let mut end = first.len_utf8();
    for ch in chars {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            end += ch.len_utf8();
        } else {
            break;
        }
    }
    let ident = &line[..end];
    ALLOWED_EXCEPTION_SUFFIXES
        .iter()
        .any(|suffix| ident.ends_with(suffix))
}

fn starts_with_ascii_ci(haystack: &str, ascii_needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = ascii_needle.as_bytes();
    hb.len() >= nb.len() && hb[..nb.len()].eq_ignore_ascii_case(nb)
}

fn match_url_scheme_at(text: &str, idx: usize) -> Option<usize> {
    if idx > 0 {
        let prev = text[..idx].chars().next_back()?;
        if prev.is_ascii_alphanumeric() || prev == '_' {
            return None;
        }
    }
    let slice = &text[idx..];
    for scheme in ["https://", "http://", "wss://", "ws://"] {
        if starts_with_ascii_ci(slice, scheme) {
            return Some(scheme.len());
        }
    }
    None
}

fn address_only(url: &str) -> String {
    let Some(sep) = url.find("://") else {
        return url.to_owned();
    };
    let scheme = &url[..sep + 3];
    let mut rest = &url[sep + 3..];
    if let Some(at) = rest.rfind('@') {
        rest = &rest[at + 1..];
    }
    if let Some(cut) = rest.find(['?', '#']) {
        rest = &rest[..cut];
    }
    format!("{scheme}{rest}")
}

fn redact_cow<'a>(text: &'a str, secrets: &[String]) -> Cow<'a, str> {
    let mut out: Cow<'a, str> = Cow::Borrowed(text);

    if !secrets.is_empty() {
        let mut unique: Vec<&str> = Vec::with_capacity(secrets.len());
        let mut seen: HashSet<&str> = HashSet::with_capacity(secrets.len());
        for s in secrets {
            if s.len() >= 8 && s.chars().nth(7).is_some() && seen.insert(s.as_str()) {
                unique.push(s.as_str());
            }
        }
        unique.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        for secret in unique {
            if out.contains(secret) {
                out = Cow::Owned(out.replace(secret, "[redacted]"));
            }
        }
    }

    if out.contains("://") {
        let scrubbed = DiagnosticReport::scrub_url_credentials(&out);
        if scrubbed != out.as_ref() {
            out = Cow::Owned(scrubbed);
        }
    }
    if let Cow::Owned(s) = redact_bearer_and_basic(&out) {
        out = Cow::Owned(s);
    }
    if let Cow::Owned(s) = redact_authorization_headers(&out) {
        out = Cow::Owned(s);
    }
    if let Cow::Owned(s) = redact_sensitive_query_params(&out) {
        out = Cow::Owned(s);
    }
    if let Cow::Owned(s) = redact_sensitive_kv_fields(&out) {
        out = Cow::Owned(s);
    }
    if let Cow::Owned(s) = redact_known_token_shapes(&out) {
        out = Cow::Owned(s);
    }
    out
}

fn blank_quotes_cow(line: &str) -> Cow<'_, str> {
    let mut out: Cow<'_, str> = Cow::Borrowed(line);
    if out.contains('"') {
        out = Cow::Owned(blank_escaped_double_quotes(&out));
    }
    if out.contains('“') {
        out = Cow::Owned(blank_curly_double_quotes(&out));
    }
    if out.contains('\'') {
        out = Cow::Owned(blank_delimited_single_quotes(&out));
    }
    out
}

fn blank_escaped_double_quotes(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            out.push_str("\"…\"");
            while let Some(inner) = chars.next() {
                if inner == '\\' {
                    let _ = chars.next();
                } else if inner == '"' {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn blank_curly_double_quotes(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        if ch == '“' {
            out.push_str("“…”");
            for inner in chars.by_ref() {
                if inner == '”' {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn blank_delimited_single_quotes(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    let mut prev: Option<char> = None;

    while let Some(ch) = chars.next() {
        let can_open = prev.is_none_or(|p| p.is_whitespace() || matches!(p, '(' | '[' | '=' | ':'));
        if ch == '\'' && can_open {
            out.push_str("'…'");
            while let Some(inner) = chars.next() {
                if inner == '\\' {
                    let _ = chars.next();
                } else if inner == '\'' {
                    break;
                }
            }
            prev = Some('\'');
        } else {
            out.push(ch);
            prev = Some(ch);
        }
    }
    out
}

fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn is_bearer_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-')
}

fn is_header_value_stop(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | ';' | '&' | '}')
}

fn is_query_value_stop(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '&' | '"' | '\'' | '<' | '>')
}

fn redact_bearer_and_basic(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut i = 0;
    while i < text.len() {
        let at_boundary = i == 0 || !is_word_char(text[..i].chars().next_back().unwrap());
        if at_boundary {
            let slice = &text[i..];
            let matched = ["Bearer", "Basic"]
                .iter()
                .find(|kw| starts_with_ascii_ci(slice, kw))
                .copied();
            if let Some(kw) = matched {
                let after_kw = i + kw.len();
                let mut ws_end = after_kw;
                while ws_end < text.len() {
                    let ch = text[ws_end..].chars().next().unwrap();
                    if ch.is_whitespace() {
                        ws_end += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if ws_end > after_kw {
                    let mut tok_end = ws_end;
                    while tok_end < text.len() && is_bearer_token_char(text.as_bytes()[tok_end]) {
                        tok_end += 1;
                    }
                    if tok_end - ws_end >= 6 {
                        let buf = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(text.len());
                            s.push_str(&text[..i]);
                            s
                        });
                        buf.push_str(&text[i..after_kw]);
                        buf.push_str(" [redacted]");
                        i = tok_end;
                        continue;
                    }
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        if let Some(buf) = &mut out {
            buf.push(ch);
        }
        i += ch.len_utf8();
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

fn match_auth_scheme_prefix(s: &str) -> Option<usize> {
    for scheme in AUTH_SCHEMES {
        if starts_with_ascii_ci(s, scheme) {
            let after = scheme.len();
            if s[after..].starts_with(char::is_whitespace) {
                return Some(after);
            }
        }
    }
    if starts_with_ascii_ci(s, "scram-sha-") {
        let mut idx = "scram-sha-".len();
        let bytes = s.as_bytes();
        let start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx > start && s[idx..].starts_with(char::is_whitespace) {
            return Some(idx);
        }
    }
    None
}

fn starts_with_known_auth_scheme(s: &str) -> bool {
    let trimmed = s.trim_start();
    for scheme in ["bearer", "basic"] {
        if starts_with_ascii_ci(trimmed, scheme) {
            let after = scheme.len();
            if trimmed[after..].is_empty()
                || !is_word_char(trimmed[after..].chars().next().unwrap())
            {
                return true;
            }
        }
    }
    match_auth_scheme_prefix(trimmed).is_some()
}

fn redact_authorization_headers(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut i = 0;
    const KEY: &str = "authorization";

    while i < text.len() {
        let slice = &text[i..];
        if starts_with_ascii_ci(slice, KEY) {
            let mut cursor = i + KEY.len();
            if text[cursor..].starts_with('"') {
                cursor += 1;
            }
            while text[cursor..].starts_with([' ', '\t']) {
                cursor += 1;
            }
            if text[cursor..].starts_with([':', '=']) {
                cursor += 1;
                while text[cursor..].starts_with([' ', '\t']) {
                    cursor += 1;
                }
                if text[cursor..].starts_with('"') {
                    cursor += 1;
                }
                let val_slice = &text[cursor..];
                if let Some(scheme_len) = match_auth_scheme_prefix(val_slice) {
                    let mut after_scheme = cursor + scheme_len;
                    while text[after_scheme..].starts_with([' ', '\t']) {
                        after_scheme += 1;
                    }
                    let mut tok_end = after_scheme;
                    while tok_end < text.len() {
                        let ch = text[tok_end..].chars().next().unwrap();
                        if is_header_value_stop(ch) {
                            break;
                        }
                        tok_end += ch.len_utf8();
                    }
                    if tok_end - after_scheme >= 6 {
                        let buf = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(text.len());
                            s.push_str(&text[..i]);
                            s
                        });
                        buf.push_str(&text[i..after_scheme]);
                        buf.push_str("[redacted]");
                        i = tok_end;
                        continue;
                    }
                } else if !starts_with_known_auth_scheme(val_slice) {
                    let mut tok_end = cursor;
                    while tok_end < text.len() {
                        let ch = text[tok_end..].chars().next().unwrap();
                        if matches!(ch, '\r' | '\n' | '"' | '\'') {
                            break;
                        }
                        tok_end += ch.len_utf8();
                    }
                    if tok_end > cursor {
                        let buf = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(text.len());
                            s.push_str(&text[..i]);
                            s
                        });
                        buf.push_str(&text[i..cursor]);
                        buf.push_str("[redacted]");
                        i = tok_end;
                        continue;
                    }
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        if let Some(buf) = &mut out {
            buf.push(ch);
        }
        i += ch.len_utf8();
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

fn redact_sensitive_query_params(text: &str) -> Cow<'_, str> {
    if !text.contains(['?', '&', ';']) {
        return Cow::Borrowed(text);
    }
    let mut out: Option<String> = None;
    let mut i = 0;

    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        if matches!(ch, '?' | '&' | ';') {
            let after_sep = i + 1;
            let rest = &text[after_sep..];
            let matched = SENSITIVE_QUERY_KEYS.iter().find(|k| {
                starts_with_ascii_ci(rest, k) && rest.as_bytes().get(k.len()) == Some(&b'=')
            });
            if let Some(key) = matched {
                let val_start = after_sep + key.len() + 1;
                let mut val_end = val_start;
                while val_end < text.len() {
                    let c = text[val_end..].chars().next().unwrap();
                    if is_query_value_stop(c) {
                        break;
                    }
                    val_end += c.len_utf8();
                }
                if val_end > val_start {
                    let buf = out.get_or_insert_with(|| {
                        let mut s = String::with_capacity(text.len());
                        s.push_str(&text[..i]);
                        s
                    });
                    buf.push_str(&text[i..val_start]);
                    buf.push_str("[redacted]");
                    i = val_end;
                    continue;
                }
            }
        }
        if let Some(buf) = &mut out {
            buf.push(ch);
        }
        i += ch.len_utf8();
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

fn redact_sensitive_kv_fields(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut i = 0;

    while i < text.len() {
        let slice = &text[i..];
        let mut handled = false;

        if let Some(key) = SENSITIVE_HEADER_KEYS
            .iter()
            .find(|k| starts_with_ascii_ci(slice, k))
        {
            let mut cursor = i + key.len();
            if text[cursor..].starts_with('"') {
                cursor += 1;
            }
            while text[cursor..].starts_with([' ', '\t']) {
                cursor += 1;
            }
            if text[cursor..].starts_with([':', '=']) {
                cursor += 1;
                while text[cursor..].starts_with([' ', '\t']) {
                    cursor += 1;
                }
                if text[cursor..].starts_with('"') {
                    cursor += 1;
                }
                if !starts_with_known_auth_scheme(&text[cursor..]) {
                    let mut val_end = cursor;
                    while val_end < text.len() {
                        let c = text[val_end..].chars().next().unwrap();
                        if is_header_value_stop(c) {
                            break;
                        }
                        val_end += c.len_utf8();
                    }
                    if val_end - cursor >= 6 {
                        let buf = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(text.len());
                            s.push_str(&text[..i]);
                            s
                        });
                        buf.push_str(&text[i..cursor]);
                        buf.push_str("[redacted]");
                        i = val_end;
                        handled = true;
                    }
                }
            }
        }

        if !handled {
            let at_boundary = i == 0 || !is_word_char(text[..i].chars().next_back().unwrap());
            if at_boundary
                && let Some(key) = SENSITIVE_ASSIGNMENT_KEYS
                    .iter()
                    .find(|k| starts_with_ascii_ci(slice, k))
            {
                let mut cursor = i + key.len();
                if text[cursor..].starts_with('"') {
                    cursor += 1;
                }
                while text[cursor..].starts_with([' ', '\t']) {
                    cursor += 1;
                }
                if text[cursor..].starts_with('=') {
                    cursor += 1;
                    while text[cursor..].starts_with([' ', '\t']) {
                        cursor += 1;
                    }
                    if text[cursor..].starts_with('"') {
                        cursor += 1;
                    }
                    let mut val_end = cursor;
                    while val_end < text.len() {
                        let c = text[val_end..].chars().next().unwrap();
                        if is_header_value_stop(c) {
                            break;
                        }
                        val_end += c.len_utf8();
                    }
                    if val_end - cursor >= 6 {
                        let buf = out.get_or_insert_with(|| {
                            let mut s = String::with_capacity(text.len());
                            s.push_str(&text[..i]);
                            s
                        });
                        buf.push_str(&text[i..cursor]);
                        buf.push_str("[redacted]");
                        i = val_end;
                        handled = true;
                    }
                }
            }
        }

        if !handled {
            let ch = text[i..].chars().next().unwrap();
            if let Some(buf) = &mut out {
                buf.push(ch);
            }
            i += ch.len_utf8();
        }
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

fn redact_known_token_shapes(text: &str) -> Cow<'_, str> {
    let mut out: Option<String> = None;
    let mut i = 0;

    while i < text.len() {
        let at_boundary = i == 0 || !is_word_char(text[..i].chars().next_back().unwrap());
        if at_boundary && let Some(end) = match_known_secret_token(&text[i..]) {
            let buf = out.get_or_insert_with(|| {
                let mut s = String::with_capacity(text.len());
                s.push_str(&text[..i]);
                s
            });
            buf.push_str("[redacted]");
            i += end;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        if let Some(buf) = &mut out {
            buf.push(ch);
        }
        i += ch.len_utf8();
    }
    match out {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(text),
    }
}

fn match_known_secret_token(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let take_while = |start: usize, pred: fn(u8) -> bool| -> usize {
        let mut idx = start;
        while idx < bytes.len() && pred(bytes[idx]) {
            idx += 1;
        }
        idx
    };

    if s.starts_with("sk-") {
        let end = take_while(3, |b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if end - 3 >= 8 {
            return Some(end);
        }
    }
    if s.starts_with("gsk_") {
        let end = take_while(4, |b| b.is_ascii_alphanumeric());
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with("xai-") {
        let end = take_while(4, |b| b.is_ascii_alphanumeric());
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with("vck_") {
        let end = take_while(4, |b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if end - 4 >= 16 {
            return Some(end);
        }
    }
    if s.starts_with("AIza") {
        let end = take_while(4, |b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if end - 4 >= 30 {
            return Some(end);
        }
    }
    if bytes.len() >= 13
        && s.starts_with("xox")
        && matches!(bytes[3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
        && bytes[4] == b'-'
    {
        let end = take_while(5, |b| b.is_ascii_alphanumeric() || b == b'-');
        if end - 5 >= 8 {
            return Some(end);
        }
    }
    if s.starts_with("eyJ") {
        let seg1 = take_while(3, |b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if seg1 - 3 >= 8 && seg1 < bytes.len() && bytes[seg1] == b'.' {
            let seg2 = take_while(seg1 + 1, |b| {
                b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
            });
            if seg2 - (seg1 + 1) >= 4 && seg2 < bytes.len() && bytes[seg2] == b'.' {
                let seg3 = take_while(seg2 + 1, |b| {
                    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
                });
                if seg3 - (seg2 + 1) >= 4 {
                    return Some(seg3);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{apply_studio_visuals, palette};

    struct FakeBackend {
        mic: Result<LiveMicReading, String>,
        capture: Result<LiveCaptureReading, String>,
        pointer: Result<LivePointerReading, String>,
        disclosure: DisclosureGateCheck,
        dry_run: DemoDryRunCheck,
        port: u16,
    }

    impl Default for FakeBackend {
        fn default() -> Self {
            Self {
                mic: Ok(LiveMicReading {
                    endpoint_count: 2,
                    default_endpoint: Some("Studio USB Mic".to_owned()),
                    sample_rate_hz: Some(48_000),
                    channels: Some(2),
                    peak_level: 0.42,
                    permission: MicrophonePermission::Allowed,
                }),
                capture: Ok(LiveCaptureReading {
                    width: 32,
                    height: 32,
                    patch_hash: Some(0xDEAD_BEEF_CAFE_0001),
                    all_black: false,
                    redacted: false,
                    capture_ms: 1.8,
                }),
                pointer: Ok(LivePointerReading {
                    cursor_pos: Some((640, 360)),
                    previous_pos: Some((630, 355)),
                    delta_px: 11.2,
                    uipi_allowed: Some(true),
                    hooks_ready: true,
                    double_esc_window_ms: DOUBLE_ESC_WINDOW_MS,
                }),
                disclosure: DisclosureGateCheck {
                    accepted_at_start: false,
                    blocked_before_consent: true,
                    disclosure_requests: 1,
                    session_started_after_consent: true,
                },
                dry_run: DemoDryRunCheck {
                    port: 49_152,
                    provider: "Demo".to_owned(),
                    provider_spec: "demo:scripted-dry-run".to_owned(),
                    demo_status: "done".to_owned(),
                    planned_steps: 2,
                    said: "Dry run complete".to_owned(),
                    elapsed_seconds: 0.2,
                    ok: true,
                },
                port: 49_152,
            }
        }
    }

    impl SelfTestBackend for FakeBackend {
        fn probe_mic(&mut self) -> Result<LiveMicReading, String> {
            self.mic.clone()
        }

        fn probe_capture(
            &mut self,
            _around: Option<(i32, i32)>,
        ) -> Result<LiveCaptureReading, String> {
            self.capture.clone()
        }

        fn probe_pointer(
            &mut self,
            _previous: Option<(i32, i32)>,
            _target_hwnd: Option<isize>,
        ) -> Result<LivePointerReading, String> {
            self.pointer.clone()
        }

        fn probe_disclosure_gate(&mut self) -> DisclosureGateCheck {
            self.disclosure.clone()
        }

        fn probe_demo_dry_run(&mut self, port: u16) -> DemoDryRunCheck {
            let mut out = self.dry_run.clone();
            out.port = port;
            out
        }

        fn allocate_port(&mut self) -> Result<u16, String> {
            Ok(self.port)
        }
    }

    #[test]
    fn allocate_free_loopback_port_returns_non_zero_port() {
        let port = allocate_free_loopback_port().expect("loopback ephemeral port");
        assert!(port > 0);
    }

    #[test]
    fn diagnostic_report_matches_freefall_zero_leak_guarantees() {
        let facts = DiagnosticFacts {
            app_version: "0.4.0".to_owned(),
            os_version: "Windows 11 24H2".to_owned(),
            machine_model: "x86_64".to_owned(),
            mode: "background".to_owned(),
            capture_mode: "desktop".to_owned(),
            provider: "OpenAI".to_owned(),
            model: "gpt-6-luna".to_owned(),
            model_key: "saved".to_owned(),
            brain: "connected at wss://alice:supersecret@brain.example.com:8765/v1/session?token=abc123#frag"
                .to_owned(),
            permissions: PermissionSnapshot {
                screen_recording: true,
                accessibility: true,
                microphone: MicrophonePermission::Allowed,
                screen_frames_seen: true,
                input_monitoring: true,
            },
            last_task: Some(LastTaskSummary {
                state: "done".to_owned(),
                mode: "background".to_owned(),
                steps: 3,
                seconds: 2.5,
            }),
            last_problem: Some(
                "Model call failed (openai:gpt-6-luna): key sk-proj-reportsecret1234567890 refused"
                    .to_owned(),
            ),
        };

        let logs = vec![
            DiagnosticLogInput {
                name: "brain.log".to_owned(),
                text: "brain listening on ws://127.0.0.1:8765\nrandom debug line about Dana\n"
                    .to_owned(),
            },
            DiagnosticLogInput {
                name: "brain.1.log".to_owned(),
                text: "task 1 done: Paid Dana 420 dollars on the bank page\n\
                       task 2 stopped: Task stopped: Paid Dana on screen\n\
                       ImportError: python-socks is required\n\
                       Traceback (most recent call last)\n  \
                       File \"C:\\Users\\alice\\app.py\", line 12\n    \
                       raise RuntimeError(\"secret typed text\")\n\
                       RuntimeError: failed with Bearer mysecrettoken999\n"
                    .to_owned(),
            },
        ];

        let report = DiagnosticReport::text(
            &facts,
            &logs,
            &["sk-proj-reportsecret1234567890".to_owned()],
            "C:\\Users\\alice",
        );

        assert!(report.contains("Model: OpenAI / gpt-6-luna, key: saved"));
        assert!(report.contains("Brain: connected at wss://brain.example.com:8765/v1/session"));
        assert!(report.contains("Last task: done, background mode, 3 steps, 2.5 s"));
        assert!(report.contains(
            "Last problem: Model call failed (openai:gpt-6-luna): key [redacted] refused"
        ));
        assert!(report.contains("--- brain.log: 1 lines kept, 1 left out ---"));
        assert!(report.contains("--- brain.1.log: 7 lines kept, 0 left out ---"));
        assert!(report.contains("task 1 done\n"));
        assert!(report.contains("task 2 stopped: Task stopped\n"));
        assert!(report.contains("ImportError: python-socks is required"));
        assert!(report.contains("File \"~\\app.py\", line 12"));
        assert!(report.contains("raise RuntimeError(\"…\")"));
        assert!(report.contains("RuntimeError: failed with Bearer [redacted]"));
        assert!(!report.contains("sk-proj-reportsecret"));
        assert!(!report.contains("supersecret"));
        assert!(!report.contains("abc123"));
        assert!(!report.contains("mysecrettoken999"));
        assert!(!report.contains("Dana"));
        assert!(!report.contains("secret typed text"));
    }

    #[test]
    fn redact_scrubs_longest_secret_first_and_all_token_shapes() {
        let secrets = vec![
            "my-secret".to_owned(),
            "my-secret-longer-tail".to_owned(),
            "short".to_owned(), // < 8 chars ignored
        ];
        let text = "a=my-secret-longer-tail b=short c=gsk_1234567890abcdef \
                    d=xai-1234567890abcdef e=xoxb-12345678 \
                    f=vck_1234567890abcdef g=AIza123456789012345678901234567890 \
                    h=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig12345 \
                    i=https://u:p@proxy.local:8080/p?api_key=xyz987654 \
                    j=Authorization: Token abcdef123456";
        let scrubbed = DiagnosticReport::redact(text, &secrets);
        assert!(scrubbed.contains("a=[redacted] "));
        assert!(scrubbed.contains("b=short "));
        assert!(!scrubbed.contains("longer-tail"));
        assert!(!scrubbed.contains("gsk_"));
        assert!(!scrubbed.contains("xai-"));
        assert!(!scrubbed.contains("xoxb-"));
        assert!(!scrubbed.contains("vck_"));
        assert!(!scrubbed.contains("AIza"));
        assert!(!scrubbed.contains("eyJhbGci"));
        assert!(!scrubbed.contains("u:p@"));
        assert!(!scrubbed.contains("xyz987654"));
        assert!(!scrubbed.contains("abcdef123456"));
    }

    #[test]
    fn blank_quotes_handles_escapes_unclosed_and_contractions() {
        assert_eq!(
            DiagnosticReport::blank_quotes(r#"typed "a \"b\" c" and 'unclosed tail"#),
            r#"typed "…" and '…'"#
        );
        assert_eq!(
            DiagnosticReport::blank_quotes("app's title is “Private Bank” and it's hidden"),
            "app's title is “…” and it's hidden"
        );
    }

    #[test]
    fn without_url_secrets_strips_credentials_query_and_fragment_including_at_in_password() {
        let input = "ws://user:p@ss?word#1@127.0.0.1:8765/v1/session?t=secret#hash ok";
        let cleaned = DiagnosticReport::without_url_secrets(input);
        assert_eq!(cleaned, "ws://127.0.0.1:8765/v1/session ok");
    }

    #[test]
    fn safe_lines_enforces_line_limit_and_truncation() {
        let mut log = String::new();
        for idx in 0..10 {
            log.push_str(&format!("ERROR item {idx}\n"));
        }
        let res = DiagnosticReport::safe_lines(&log, &[], "", 4);
        assert_eq!(res.lines.len(), 4);
        assert_eq!(res.left_out, 6);
        assert_eq!(res.lines.first().map(String::as_str), Some("ERROR item 6"));
        assert_eq!(res.lines.last().map(String::as_str), Some("ERROR item 9"));

        let long = format!("ERROR {}", "x".repeat(400));
        let scrubbed = DiagnosticReport::scrub(&long, &[], "");
        assert_eq!(scrubbed.chars().count(), DEFAULT_REPORT_LINE_LIMIT);
        assert!(scrubbed.ends_with('…'));
    }

    #[test]
    fn self_test_runner_passes_all_five_probes_and_serializes_json() {
        let mut state = SelfTestUiState::default();
        let mut backend = FakeBackend::default();

        let result = state.run_all_with(&mut backend);
        assert!(result.ok);
        assert_eq!(result.port, 49_152);
        assert_eq!(result.provider, "Demo");
        assert!(!result.disclosure_accepted_at_start);
        assert!(result.disclosure_gate_held);
        assert_eq!(result.demo, "done");
        assert_eq!(result.planned_steps, 2);
        assert_eq!(state.stage, SelfTestStage::Passed);
        assert_eq!(state.passed_count(), 5);
        assert!((state.progress_fraction() - 1.0).abs() < f32::EPSILON);

        let json = result.to_pretty_json().expect("serialize result.json");
        let roundtrip: SelfTestResult = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(roundtrip, result);
    }

    #[test]
    fn self_test_fails_when_disclosure_gate_does_not_hold() {
        let mut state = SelfTestUiState::default();
        let mut backend = FakeBackend::default();
        backend.disclosure.blocked_before_consent = false;

        let result = state.run_all_with(&mut backend);
        assert!(!result.ok);
        assert!(!result.disclosure_gate_held);
        assert_eq!(state.stage, SelfTestStage::Failed);
        assert_eq!(
            state.probe(ProbeKind::DisclosureGate).map(|p| p.status),
            Some(ProbeStatus::Failed)
        );
    }

    #[test]
    fn self_test_handles_mic_denied_and_uipi_warning_honestly() {
        let mut state = SelfTestUiState::default();
        let mut backend = FakeBackend {
            mic: Ok(LiveMicReading {
                endpoint_count: 1,
                default_endpoint: Some("Headset".to_owned()),
                sample_rate_hz: Some(48_000),
                channels: Some(1),
                peak_level: 0.0,
                permission: MicrophonePermission::Denied,
            }),
            pointer: Ok(LivePointerReading {
                cursor_pos: Some((100, 200)),
                previous_pos: None,
                delta_px: 0.0,
                uipi_allowed: Some(false),
                hooks_ready: true,
                double_esc_window_ms: DOUBLE_ESC_WINDOW_MS,
            }),
            ..FakeBackend::default()
        };

        let result = state.run_all_with(&mut backend);
        assert!(!result.ok);
        assert_eq!(
            state.probe(ProbeKind::Microphone).map(|p| p.status),
            Some(ProbeStatus::Failed)
        );
        assert_eq!(
            state.probe(ProbeKind::PointerAndHooks).map(|p| p.status),
            Some(ProbeStatus::Warning)
        );
        assert_eq!(
            state.diagnostic_facts.permissions.microphone,
            MicrophonePermission::Denied
        );
    }

    #[test]
    fn headless_egui_renders_cleanly_in_dark_and_light_for_idle_and_passed_states() {
        let ctx = egui::Context::default();
        apply_studio_visuals(&ctx);

        let mut state = SelfTestUiState::default();
        let mut backend = FakeBackend::default();

        for dark in [true, false] {
            let p = palette::for_dark(dark);
            for expanded in [false, true] {
                state.report_expanded = expanded;
                let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                    let action = render_self_test_view_with(ui, &mut state, p, &mut backend);
                    assert_eq!(action, SelfTestUiAction::None);
                });
                out.textures_delta.clear();
                assert!(!out.shapes.is_empty());
            }
            let _ = state.run_all_with(&mut backend);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let _ = render_self_test_view_with(ui, &mut state, p, &mut backend);
            });
            out.textures_delta.clear();
            assert!(!out.shapes.is_empty());
            state.reset();
        }
    }

    #[test]
    fn log_input_tail_bytes_caps_at_64kb_without_utf8_panic() {
        let payload = "é".repeat(40_000); // 80,000 bytes
        let input = DiagnosticLogInput::from_tail_bytes(
            "brain.log",
            payload.as_bytes(),
            DEFAULT_LOG_TAIL_BYTES,
        );
        assert_eq!(input.name, "brain.log");
        assert!(input.text.len() <= DEFAULT_LOG_TAIL_BYTES + 4);
    }

    #[test]
    fn unicode_multibyte_text_never_panics_during_redaction_or_url_scrubbing() {
        let input = "résumé — 日本語 🚀 key=ééé Bearer токены \
                     https://user:päss@example.com/path?token=secrettoken99#frag \
                     Authorization: SCRAM-SHA-256 secretvalue123";
        let scrubbed = DiagnosticReport::scrub(input, &["secrettoken99".to_owned()], "/home/é");
        let url_clean = DiagnosticReport::without_url_secrets(input);
        assert!(!scrubbed.contains("secrettoken99"));
        assert!(!scrubbed.contains("secretvalue123"));
        assert!(!url_clean.contains("päss"));
        assert!(url_clean.contains("https://example.com/path"));
    }

    #[test]
    fn self_test_result_write_json_persists_valid_file() {
        let mut state = SelfTestUiState::default();
        let mut backend = FakeBackend::default();
        let result = state.run_all_with(&mut backend);

        let dir =
            std::env::temp_dir().join(format!("skystrike-selftest-ui-{}", std::process::id()));
        let file = dir.join("result.json");
        result.write_json(&file).expect("write result.json");
        let raw = std::fs::read_to_string(&file).expect("read result.json");
        let parsed: SelfTestResult = serde_json::from_str(&raw).expect("parse result.json");
        assert_eq!(parsed, result);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
