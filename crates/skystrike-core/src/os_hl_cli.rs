//! Headless CLI, app/folder launcher, remote SSH guard, target binding, and action runner
//! (clean-room Rust 2024 port of `opensky/app/headless/{cli,open,remote,runner,target}.js`).
//!
//! # Modules covered
//! - **CLI (`cli.js`)**: Argument parsing ([`parse_args`]), usage text ([`usage`]),
//!   provider auto-detection & environment stripping ([`take_provider_environment`],
//!   [`select_provider`]), terminal-safe escaping ([`printable`]), NDJSON / human
//!   event reporting ([`Reporter`]), double-Ctrl+C interrupt tracking
//!   ([`InterruptTracker`]), and headless session orchestration ([`HeadlessSession`],
//!   [`run_cli`]).
//! - **Launcher (`open.js`)**: Shell-free allowlisted program and user-folder launcher
//!   ([`linux_folder`], [`folder_path`], [`HeadlessOpener`]).
//! - **Remote guard (`remote.js`)**: Linux SSH session and PTY/terminal detection
//!   ([`plain_ip`], [`parse_proc_stat`], [`answers_elsewhere`], [`shows_terminals`],
//!   [`safe_to_type`]).
//! - **Target binding (`target.js`)**: 0–1000 patch geometry ([`patch`]), screen/focus
//!   binding ([`bind_target`]), per-input verification ([`BoundTarget::verify`]), and
//!   post-approval restoration waiting ([`BoundTarget::wait_ready`]).
//! - **Action runner (`runner.js`)**: Screen coordinate projection ([`to_screen`]),
//!   batch validation ([`supported`]), pointer takeover tolerance ([`PointerMode`],
//!   [`moved_during_action`]), macOS/Windows text chunking ([`mac_text_chunks`]), and
//!   guarded step execution ([`Runner`]).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use regex_automata::meta::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Core shared types, cancellation, and error model
// ---------------------------------------------------------------------------

/// Host operating system category matching Node's `process.platform`.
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

    /// Parses Node/Electron `process.platform` identifiers (`"win32"`, `"darwin"`, `"linux"`).
    pub fn from_id(id: &str) -> Self {
        let s = id.trim();
        if s.eq_ignore_ascii_case("win32") || s.eq_ignore_ascii_case("windows") {
            Self::Windows
        } else if s.eq_ignore_ascii_case("darwin") || s.eq_ignore_ascii_case("macos") {
            Self::MacOs
        } else if s.eq_ignore_ascii_case("linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }
}

/// 2D point in screen/driver coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// Display bounds in screen/driver coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Bounds {
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Patch region in normalized `0..=1000` grid coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Cooperative cancellation token mirroring JS `AbortSignal`.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    aborted: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            aborted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.aborted.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    pub fn check(&self) -> Result<(), HeadlessError> {
        if self.is_cancelled() {
            Err(HeadlessError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Errors produced across the headless CLI, launcher, target binder, and runner.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HeadlessError {
    #[error("{message}")]
    Usage {
        message: String,
        exit_code: i32,
        unconfigured: bool,
    },

    #[error("Cancelled")]
    Cancelled,

    #[error("{0}")]
    Paused(String),

    #[error("{message}")]
    Retarget { step_index: usize, message: String },

    #[error("{0}")]
    UnsupportedAction(String),

    #[error("{0}")]
    Validation(String),

    #[error("{0}")]
    Open(String),

    #[error("Pointer outside the primary display.")]
    PointerOutsideDisplay,

    #[error("{0}")]
    Session(String),
}

impl HeadlessError {
    pub fn usage(message: impl Into<String>) -> Self {
        Self::Usage {
            message: message.into(),
            exit_code: 2,
            unconfigured: false,
        }
    }

    pub fn unconfigured(message: impl Into<String>) -> Self {
        Self::Usage {
            message: message.into(),
            exit_code: 2,
            unconfigured: true,
        }
    }

    pub fn exit_code(&self) -> Option<i32> {
        match self {
            Self::Usage { exit_code, .. } => Some(*exit_code),
            _ => None,
        }
    }

    pub fn is_unconfigured(&self) -> bool {
        matches!(
            self,
            Self::Usage {
                unconfigured: true,
                ..
            }
        )
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

/// Mouse button for click actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickButton {
    Left,
    Right,
}

/// A single automation step executed by [`Runner`] and bound by [`bind_target`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dy: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl Step {
    pub fn click(x: f64, y: f64) -> Self {
        Self {
            action: "click".into(),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn click_here() -> Self {
        Self {
            action: "click".into(),
            ..Self::default()
        }
    }

    pub fn double_click(x: f64, y: f64) -> Self {
        Self {
            action: "double_click".into(),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn right_click(x: f64, y: f64) -> Self {
        Self {
            action: "right_click".into(),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn move_to(x: f64, y: f64) -> Self {
        Self {
            action: "move".into(),
            x: Some(x),
            y: Some(y),
            ..Self::default()
        }
    }

    pub fn scroll(dy: i32, pos: Option<(f64, f64)>) -> Self {
        Self {
            action: "scroll".into(),
            x: pos.map(|(x, _)| x),
            y: pos.map(|(_, y)| y),
            dy: Some(dy),
            ..Self::default()
        }
    }

    pub fn press(chord: impl Into<String>) -> Self {
        Self {
            action: "press".into(),
            text: Some(chord.into()),
            ..Self::default()
        }
    }

    pub fn type_text(text: impl Into<String>) -> Self {
        Self {
            action: "type".into(),
            text: Some(text.into()),
            ..Self::default()
        }
    }

    pub fn open(name: impl Into<String>) -> Self {
        Self {
            action: "open".into(),
            text: Some(name.into()),
            ..Self::default()
        }
    }

    pub fn wait() -> Self {
        Self {
            action: "wait".into(),
            ..Self::default()
        }
    }

    pub fn mark(
        action: impl Into<String>,
        x: Option<f64>,
        y: Option<f64>,
        w: Option<f64>,
        h: Option<f64>,
        text: Option<String>,
    ) -> Self {
        Self {
            action: action.into(),
            x,
            y,
            w,
            h,
            dy: None,
            text,
        }
    }
}

/// Overlay mark emitted by the runner for `label`, `box`, and `line` actions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MarkPayload {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Returns `true` for pointer-targeted input actions (`*click*` and `scroll`).
pub fn is_pointer_action(action: &str) -> bool {
    action.contains("click") || action == "scroll"
}

/// Returns `true` for keyboard input actions (`type` and `press`), matching `target.js::keyboard`.
pub fn is_keyboard_action(action: &str) -> bool {
    action == "type" || action == "press"
}

/// Returns `true` for visual annotation actions (`label`, `box`, `line`).
pub fn is_mark_action(action: &str) -> bool {
    matches!(action, "label" | "box" | "line")
}

/// Safe navigation/tab chords that do not require interactive approval (`controls/guard.js`).
fn safe_key_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:tab|shift\+tab|escape|left|right|up|down|home|end|pageup|pagedown|primary\+[lfta=\-1-9]|ctrl\+(?:shift\+)?tab)$",
        )
        .expect("valid safe_key regex")
    })
}

/// Returns `true` if a step requires user review before execution (`controls/guard.js::needsReview`).
pub fn needs_review(step: &Step) -> bool {
    if step.action.contains("click") {
        return true;
    }
    if step.action == "press" {
        let text = step.text.as_deref().unwrap_or("");
        return !safe_key_regex().is_match(text);
    }
    matches!(step.action.as_str(), "record" | "copy_region" | "type")
}

// ---------------------------------------------------------------------------
// open.js — Shell-free allowlisted app & user-folder launcher
// ---------------------------------------------------------------------------

/// Allowlisted user folder names.
pub const FOLDERS: &[&str] = &["desktop", "downloads", "documents", "pictures", "videos"];

/// Allowlisted Windows installed/packaged app names (`windows-apps.js`).
pub const WINDOWS_APPS: &[&str] = &[
    "chrome", "edge", "word", "excel", "vscode", "whatsapp", "teams",
];

/// Allowlisted cross-platform program table: `(name, mac_target, windows_target)`.
pub const PROGRAMS: &[(&str, &str, Option<&str>)] = &[
    ("calendar", "Calendar", Some("outlookcal:")),
    ("mail", "Mail", Some("mailto:")),
    ("calculator", "Calculator", Some("calc.exe")),
    ("notes", "Notes", Some("notepad.exe")),
    ("files", "Finder", Some("explorer.exe")),
    ("browser", "Safari", Some("https://www.google.com")),
    ("settings", "System Settings", Some("ms-settings:")),
    ("music", "Music", Some("spotify:")),
    ("camera", "Photo Booth", Some("microsoft.windows.camera:")),
    ("spotify", "Spotify", Some("spotify:")),
    ("chrome", "Google Chrome", None),
    ("slack", "Slack", Some("slack:")),
    ("discord", "Discord", Some("discord:")),
    ("textedit", "TextEdit", Some("notepad.exe")),
    ("notepad", "TextEdit", Some("notepad.exe")),
];

fn folder_display_name(name: &str, platform: Platform) -> Option<&'static str> {
    match name {
        "desktop" => Some("Desktop"),
        "downloads" => Some("Downloads"),
        "documents" => Some("Documents"),
        "pictures" => Some("Pictures"),
        "videos" => Some(if platform == Platform::MacOs {
            "Movies"
        } else {
            "Videos"
        }),
        _ => None,
    }
}

fn platform_launcher(platform: Platform) -> &'static str {
    match platform {
        Platform::MacOs => "/usr/bin/open",
        Platform::Windows => "explorer.exe",
        Platform::Linux | Platform::Other => "xdg-open",
    }
}

/// Parses a Linux `user-dirs.dirs` file as data (never sourced in a shell) and returns
/// the configured path for `name` (e.g. `"downloads"` -> `XDG_DOWNLOAD_DIR`).
pub fn linux_folder(text: &str, name: &str, home: &str) -> Option<String> {
    let target_key = if name == "downloads" {
        "DOWNLOAD"
    } else {
        name
    };

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line).trim_start();
        let Some(rest) = line.strip_prefix("XDG_") else {
            continue;
        };
        let Some(dir_idx) = rest.find("_DIR") else {
            continue;
        };
        let key = &rest[..dir_idx];
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_uppercase()) {
            continue;
        }
        let after_key = rest[dir_idx + 4..].trim_start();
        let Some(after_eq) = after_key.strip_prefix('=') else {
            continue;
        };
        let after_eq = after_eq.trim_start();
        let Some(quoted) = after_eq.strip_prefix('"') else {
            continue;
        };

        // Parse double-quoted string with backslash escapes, rejecting NUL bytes.
        let mut raw_val = String::new();
        let mut chars = quoted.chars();
        let mut closed = false;
        let mut invalid = false;
        while let Some(c) = chars.next() {
            if c == '\0' {
                invalid = true;
                break;
            }
            if c == '\\' {
                match chars.next() {
                    Some(escaped) => {
                        if matches!(escaped, '"' | '\\' | '$' | '`') {
                            raw_val.push(escaped);
                        } else {
                            raw_val.push('\\');
                            raw_val.push(escaped);
                        }
                    }
                    None => {
                        invalid = true;
                        break;
                    }
                }
            } else if c == '"' {
                closed = true;
                break;
            } else {
                raw_val.push(c);
            }
        }
        if invalid || !closed {
            continue;
        }

        // Trailing content must be empty or a `#` comment.
        let trailing = chars.as_str().trim_start();
        if !trailing.is_empty() && !trailing.starts_with('#') {
            continue;
        }

        if !key.eq_ignore_ascii_case(target_key) {
            continue;
        }

        if let Some(rel) = raw_val.strip_prefix("$HOME/") {
            let trimmed_home = home.trim_end_matches('/');
            return Some(format!("{trimmed_home}/{rel}"));
        }
        if raw_val.starts_with('/') {
            return Some(raw_val);
        }
    }
    None
}

fn join_platform_path(base: &Path, child: &str, platform: Platform) -> PathBuf {
    let base_str = base.to_string_lossy();
    if base_str.is_empty() {
        return PathBuf::from(child);
    }
    match platform {
        Platform::Windows => {
            let trimmed = base_str.trim_end_matches(['\\', '/']);
            PathBuf::from(format!("{trimmed}\\{child}"))
        }
        Platform::MacOs | Platform::Linux | Platform::Other => {
            let trimmed = base_str.trim_end_matches('/');
            PathBuf::from(format!("{trimmed}/{child}"))
        }
    }
}

/// Resolves the path of an allowlisted user folder for `platform`.
pub fn folder_path(
    name: &str,
    platform: Platform,
    home: &Path,
    env: &BTreeMap<String, String>,
) -> Option<PathBuf> {
    let display = folder_display_name(name, platform)?;
    let fallback = join_platform_path(home, display, platform);
    if platform != Platform::Linux {
        return Some(fallback);
    }
    let config = match env.get("XDG_CONFIG_HOME") {
        Some(val) if !val.is_empty() && Path::new(val).is_absolute() => PathBuf::from(val),
        _ => home.join(".config"),
    };
    let file = config.join("user-dirs.dirs");
    let meta = match std::fs::metadata(&file) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Some(fallback),
        Err(_) => return None,
    };
    if !meta.is_file() {
        return None;
    }
    let content = std::fs::read_to_string(&file).ok()?;
    let home_str = home.to_string_lossy();
    match linux_folder(&content, name, &home_str) {
        Some(resolved) => Some(PathBuf::from(resolved)),
        None => Some(fallback),
    }
}

/// Backend operations used by [`HeadlessOpener`] so launching is testable without spawning processes.
pub trait ProcessLauncher {
    /// Runs a command and waits for it to finish (used for `/usr/bin/open` on macOS).
    fn exec(&mut self, program: &str, args: &[String]) -> Result<(), HeadlessError>;

    /// Spawns a detached process without waiting (used for `explorer.exe`, `xdg-open`, `.exe`).
    fn detach(&mut self, program: &str, args: &[String]) -> Result<(), HeadlessError>;

    /// Opens an allowlisted Windows application (`openWindowsApp`).
    fn open_windows_app(&mut self, name: &str) -> Result<(), HeadlessError>;

    /// Opens an allowlisted Linux application via the Linux driver (`driver.launch`).
    fn launch_linux(&mut self, name: &str) -> Result<(), HeadlessError>;

    /// Checks whether `path` is an existing directory.
    fn is_directory(&self, path: &Path) -> bool {
        std::fs::metadata(path).map(|m| m.is_dir()).unwrap_or(false)
    }
}

/// Formats the standard detached-spawn error matching `open.js::detach`.
pub fn detach_error(file: &str) -> HeadlessError {
    let base = Path::new(file)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(file);
    HeadlessError::Open(format!("Could not open {base}."))
}

/// Headless allowlisted app and folder opener (`open.js::createOpen`).
pub struct HeadlessOpener<L: ProcessLauncher> {
    pub platform: Platform,
    pub home: PathBuf,
    pub env: BTreeMap<String, String>,
    pub launcher: L,
}

impl<L: ProcessLauncher> HeadlessOpener<L> {
    pub fn new(
        platform: Platform,
        home: PathBuf,
        env: BTreeMap<String, String>,
        launcher: L,
    ) -> Self {
        Self {
            platform,
            home,
            env,
            launcher,
        }
    }

    /// Opens an allowlisted folder or application without invoking a shell.
    pub fn open(&mut self, name: &str) -> Result<(), HeadlessError> {
        let mac = self.platform == Platform::MacOs;
        let cmd = platform_launcher(self.platform);

        if FOLDERS.contains(&name) {
            let dir = folder_path(name, self.platform, &self.home, &self.env)
                .filter(|p| self.launcher.is_directory(p));
            let Some(dir) = dir else {
                return Err(HeadlessError::Open(format!(
                    "Could not open the {name} folder."
                )));
            };
            let arg = dir.to_string_lossy().into_owned();
            if mac {
                self.launcher.exec(cmd, &[arg])?;
            } else {
                self.launcher.detach(cmd, &[arg])?;
            }
            return Ok(());
        }

        if self.platform == Platform::Windows && WINDOWS_APPS.contains(&name) {
            return self.launcher.open_windows_app(name);
        }

        let Some(&(_, mac_target, win_target)) = PROGRAMS.iter().find(|(id, _, _)| *id == name)
        else {
            return Err(HeadlessError::Open("Unsupported app".into()));
        };

        if self.platform == Platform::Linux {
            return self.launcher.launch_linux(name);
        }

        if mac {
            self.launcher
                .exec(cmd, &["-a".to_string(), mac_target.to_string()])?;
        } else {
            let Some(target) = win_target else {
                return Err(HeadlessError::Open("Unsupported app".into()));
            };
            if target.ends_with(".exe") {
                self.launcher.detach(target, &[])?;
            } else {
                self.launcher.detach(cmd, &[target.to_string()])?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// remote.js — Remote SSH terminal & PTY detection
// ---------------------------------------------------------------------------

fn plain_ip_str(address: &str) -> &str {
    let without_zone = address.split('%').next().unwrap_or("");
    if without_zone.len() > 7
        && without_zone[..7].eq_ignore_ascii_case("::ffff:")
        && without_zone[7..]
            .split('.')
            .next()
            .is_some_and(|first| !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit()))
        && without_zone[7..].contains('.')
    {
        &without_zone[7..]
    } else {
        without_zone
    }
}

/// Strips IPv4-mapped IPv6 prefix (`::ffff:`) and zone suffix (`%...`) from an IP string.
pub fn plain_ip(address: &str) -> String {
    plain_ip_str(address).to_string()
}

/// Parsed fields from Linux `/proc/<pid>/stat`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessStat {
    pub name: String,
    pub parent: i32,
    pub session: i32,
    pub terminal: i32,
}

/// Parses Linux `/proc/<pid>/stat`, tolerating spaces and parentheses inside the process name.
pub fn parse_proc_stat(text: &str) -> Option<ProcessStat> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    if close <= open || close + 2 > text.len() {
        return None;
    }
    let name = text[open + 1..close].to_string();
    let mut fields = text[close + 2..].split(' ');
    let _state = fields.next()?;
    let parent = fields.next()?.parse::<i32>().ok()?;
    let _pgrp = fields.next()?;
    let session = fields.next()?.parse::<i32>().ok()?;
    let terminal = fields.next()?.parse::<i32>().ok()?;
    Some(ProcessStat {
        name,
        parent,
        session,
        terminal,
    })
}

/// Returns `true` if `name` is a known SSH server process (`sshd`, `sshd-session`, `dropbear`).
pub fn is_ssh_server_name(name: &str) -> bool {
    matches!(name, "sshd" | "sshd-session" | "dropbear")
}

/// Precompiled terminal process regex from `controls/cost.js::terminals`.
fn terminals_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)terminal|iterm|warp|ghostty|kitty|alacritty|wezterm|hyper|tabby|rio\b|^(?:cmd|powershell|pwsh|conhost|wsl|bash|putty|mintty|openconsole)(?:\.exe)?$|vscode|^code(?: - insiders)?(?:\.exe)?$|cursor|todesktop|windsurf|vscodium|zed|jetbrains|idea64|pycharm|webstorm",
        )
        .expect("valid terminals regex")
    })
}

/// Returns `true` if `name` matches a known terminal emulator or IDE process name.
pub fn is_terminal_process_name(name: &str) -> bool {
    terminals_regex().is_match(name)
}

/// Returns `true` if `target` is `/dev/ptmx` or `/dev/pts/ptmx`.
pub fn is_ptmx_target(target: &str) -> bool {
    target == "/dev/ptmx" || target == "/dev/pts/ptmx"
}

fn display_local_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:unix)?:\d").expect("valid display regex"))
}

/// Abstraction over Linux `/proc` inspection for unit testing.
pub trait ProcReader {
    fn read_stat(&self, pid: u32) -> io::Result<String>;
    fn read_fd_targets(&self, pid: u32) -> io::Result<Vec<io::Result<String>>>;
}

/// Real filesystem `/proc` reader.
#[derive(Debug, Clone)]
pub struct FsProcReader {
    pub root: PathBuf,
}

impl Default for FsProcReader {
    fn default() -> Self {
        Self {
            root: PathBuf::from("/proc"),
        }
    }
}

impl ProcReader for FsProcReader {
    fn read_stat(&self, pid: u32) -> io::Result<String> {
        let bytes = std::fs::read(self.root.join(pid.to_string()).join("stat"))?;
        // Latin-1 decode: each byte maps directly to its Unicode scalar value.
        Ok(bytes.into_iter().map(char::from).collect())
    }

    fn read_fd_targets(&self, pid: u32) -> io::Result<Vec<io::Result<String>>> {
        let dir = self.root.join(pid.to_string()).join("fd");
        let mut results = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let link = std::fs::read_link(entry.path()).map(|p| p.to_string_lossy().into_owned());
            results.push(link);
        }
        Ok(results)
    }
}

/// Options for [`answers_elsewhere`] and [`safe_to_type`].
#[derive(Debug, Clone)]
pub struct RemoteCheckOptions {
    pub platform: Platform,
    pub env: BTreeMap<String, String>,
    pub pid: u32,
    pub own_addresses: Vec<String>,
}

/// Returns `true` only when the current terminal is provably on another machine over SSH
/// while controlling a local Linux desktop (`remote.js::answersElsewhere`).
pub fn answers_elsewhere(opts: &RemoteCheckOptions, proc: &dyn ProcReader) -> bool {
    if opts.platform != Platform::Linux {
        return false;
    }
    let has_hyprland = opts
        .env
        .get("HYPRLAND_INSTANCE_SIGNATURE")
        .is_some_and(|v| !v.is_empty());
    let display = opts.env.get("DISPLAY").map(String::as_str).unwrap_or("");
    if !has_hyprland && !display_local_regex().is_match(display) {
        return false;
    }

    let ssh_conn = opts
        .env
        .get("SSH_CONNECTION")
        .map(String::as_str)
        .unwrap_or("");
    let mut parts = ssh_conn.split(' ');
    let client = plain_ip_str(parts.next().unwrap_or(""));
    let _client_port = parts.next();
    let server = plain_ip_str(parts.next().unwrap_or(""));

    if client.parse::<IpAddr>().is_err()
        || client == server
        || client.starts_with("127.")
        || client == "::1"
        || opts
            .own_addresses
            .iter()
            .any(|addr| plain_ip_str(addr) == client)
    {
        return false;
    }

    let Ok(self_stat_text) = proc.read_stat(opts.pid) else {
        return false;
    };
    let Some(self_stat) = parse_proc_stat(&self_stat_text) else {
        return false;
    };
    if self_stat.terminal == 0 || self_stat.session <= 0 {
        return false;
    }

    let Ok(leader_stat_text) = proc.read_stat(self_stat.session as u32) else {
        return false;
    };
    let Some(leader) = parse_proc_stat(&leader_stat_text) else {
        return false;
    };
    if leader.terminal != self_stat.terminal || leader.parent <= 0 {
        return false;
    }

    let Ok(parent_stat_text) = proc.read_stat(leader.parent as u32) else {
        return false;
    };
    let Some(parent) = parse_proc_stat(&parent_stat_text) else {
        return false;
    };
    is_ssh_server_name(&parent.name)
}

/// Returns `true` if process `pid` might display a terminal (conservative: returns `true` on error).
pub fn shows_terminals(pid: u32, proc: &dyn ProcReader) -> bool {
    let Ok(stat_text) = proc.read_stat(pid) else {
        return true;
    };
    let Some(stat) = parse_proc_stat(&stat_text) else {
        return true;
    };
    if is_terminal_process_name(&stat.name) {
        return true;
    }
    let Ok(fds) = proc.read_fd_targets(pid) else {
        return true;
    };
    for fd_res in fds {
        match fd_res {
            Ok(target) => {
                if is_ptmx_target(&target) {
                    return true;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(_) => return true,
        }
    }
    false
}

/// Returns `true` if `window` can safely receive typed text even though it had focus during approval.
pub fn safe_to_type(
    window: &str,
    screen: &mut dyn HeadlessScreen,
    opts: &RemoteCheckOptions,
    proc: &dyn ProcReader,
) -> bool {
    if !answers_elsewhere(opts, proc) {
        return false;
    }
    match screen.owner(window) {
        Ok(Some(pid)) if pid > 0 => !shows_terminals(pid, proc),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// target.js — Target binding, patch geometry, verification & ready wait
// ---------------------------------------------------------------------------

/// Screen abstraction consumed by [`bind_target`], [`Runner`], and [`HeadlessSession`].
pub trait HeadlessScreen {
    fn bounds(&mut self) -> Result<Bounds, HeadlessError>;
    fn cursor(&mut self) -> Result<Point, HeadlessError>;
    fn focus(&mut self) -> Result<Option<String>, HeadlessError>;
    fn crop(&mut self, rect: PatchRect, cancel: &CancelToken) -> Result<Vec<u8>, HeadlessError>;
    fn frame(&mut self, cancel: &CancelToken) -> Result<String, HeadlessError>;
    fn owner(&mut self, _window: &str) -> Result<Option<u32>, HeadlessError> {
        Ok(None)
    }
}

/// Computes the 0–1000 normalized patch around `(x, y)` for a display of size `bounds`.
pub fn patch(x: f64, y: f64, bounds: Bounds) -> PatchRect {
    let w = (240_000.0 / bounds.width as f64).min(1000.0);
    let h = (108_000.0 / bounds.height as f64).min(1000.0);
    let start = |v: f64, size: f64| (v - size / 2.0).max(0.0).min(1000.0 - size);
    PatchRect {
        x: start(x, w),
        y: start(y, h),
        w,
        h,
    }
}

/// Options for [`BoundTarget::wait_ready`].
#[derive(Debug, Clone, Copy)]
pub struct ReadyOptions {
    pub patience_ms: u64,
    pub interval_ms: u64,
}

impl Default for ReadyOptions {
    fn default() -> Self {
        Self {
            patience_ms: 15_000,
            interval_ms: 150,
        }
    }
}

/// A batch of steps bound to the screen geometry, focused window, and target patches
/// captured when approval was requested (`target.js::bindTarget`).
#[derive(Debug, Clone)]
pub struct BoundTarget {
    pub steps: Vec<Step>,
    pub bounds: Bounds,
    review: bool,
    window: Option<String>,
    later: BTreeSet<usize>,
    patches: BTreeMap<usize, PatchRect>,
    expected_crops: BTreeMap<usize, Vec<u8>>,
    started: BTreeSet<usize>,
}

fn target_changed_error() -> HeadlessError {
    HeadlessError::Paused("Paused · The target changed. Ask again.".into())
}

fn read_focus(
    screen: &mut dyn HeadlessScreen,
    cancel: &CancelToken,
) -> Result<Option<String>, HeadlessError> {
    let id = screen.focus().ok().flatten().filter(|s| !s.is_empty());
    cancel.check()?;
    Ok(id)
}

/// Binds `steps` to the current display geometry, focused window (when keyboard input is present),
/// and cropped screen patches around every reviewed pointer step (`target.js::bindTarget`).
pub fn bind_target(
    steps: &[Step],
    screen: &mut dyn HeadlessScreen,
    cancel: &CancelToken,
    review: bool,
) -> Result<BoundTarget, HeadlessError> {
    cancel.check()?;
    let bounds = screen.bounds()?;
    cancel.check()?;
    let at = screen.cursor()?;
    cancel.check()?;

    let mut positioned: Option<(f64, f64)> = None;
    let mut bound = Vec::with_capacity(steps.len());

    for s in steps {
        if let (Some(x), Some(y)) = (s.x, s.y)
            && (s.action == "move" || is_pointer_action(&s.action))
        {
            positioned = Some((x, y));
            bound.push(s.clone());
            continue;
        }
        if !review || !is_pointer_action(&s.action) || s.x.is_some() {
            bound.push(s.clone());
            continue;
        }
        if let Some((px, py)) = positioned {
            let mut copy = s.clone();
            copy.x = Some(px);
            copy.y = Some(py);
            bound.push(copy);
            continue;
        }
        let x = ((at.x - bounds.x) as f64 * 1000.0) / bounds.width as f64;
        let y = ((at.y - bounds.y) as f64 * 1000.0) / bounds.height as f64;
        if !(x >= 0.0 && y >= 0.0 && x < 1000.0 && y < 1000.0) {
            return Err(HeadlessError::PointerOutsideDisplay);
        }
        let mut copy = s.clone();
        copy.x = Some(x);
        copy.y = Some(y);
        bound.push(copy);
    }

    let first_mutating = bound
        .iter()
        .position(|s| s.action.contains("click") || s.action == "open");
    let later: BTreeSet<usize> = match first_mutating {
        Some(idx) => ((idx + 1)..bound.len()).collect(),
        None => BTreeSet::new(),
    };

    let has_typing = bound.iter().any(|s| is_keyboard_action(&s.action));
    let window = if has_typing {
        let win = read_focus(screen, cancel)?;
        if win.is_none() {
            return Err(HeadlessError::Paused(
                "Paused · Can’t check which window has focus here, so this typing can’t be checked."
                    .into(),
            ));
        }
        win
    } else {
        None
    };

    let mut patches = BTreeMap::new();
    let mut expected_crops = BTreeMap::new();
    if review {
        for (idx, step) in bound.iter().enumerate() {
            if is_pointer_action(&step.action)
                && let (Some(x), Some(y)) = (step.x, step.y)
            {
                let rect = patch(x, y, bounds);
                let crop = screen.crop(rect, cancel)?;
                cancel.check()?;
                patches.insert(idx, rect);
                expected_crops.insert(idx, crop);
            }
        }
    }

    Ok(BoundTarget {
        steps: bound,
        bounds,
        review,
        window,
        later,
        patches,
        expected_crops,
        started: BTreeSet::new(),
    })
}

impl BoundTarget {
    /// Returns the bound window ID if keyboard input was present.
    pub fn window(&self) -> Option<&str> {
        self.window.as_deref()
    }

    fn check_display(
        &self,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
    ) -> Result<(), HeadlessError> {
        let current = screen.bounds()?;
        cancel.check()?;
        if current != self.bounds {
            return Err(target_changed_error());
        }
        Ok(())
    }

    fn shown(
        &self,
        step_index: usize,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
    ) -> Result<bool, HeadlessError> {
        let Some(&rect) = self.patches.get(&step_index) else {
            return Ok(true);
        };
        let current = screen.crop(rect, cancel)?;
        cancel.check()?;
        Ok(self.expected_crops.get(&step_index) == Some(&current))
    }

    fn restored(
        &self,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
    ) -> Result<bool, HeadlessError> {
        if let Some(ref win) = self.window {
            let current = read_focus(screen, cancel)?;
            if current.as_deref() != Some(win.as_str()) {
                return Ok(false);
            }
        }
        for &idx in self.patches.keys() {
            if !self.shown(idx, screen, cancel)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn mismatch_error(&self, step_index: usize) -> HeadlessError {
        if !self.later.contains(&step_index) || self.started.contains(&step_index) {
            return target_changed_error();
        }
        HeadlessError::Retarget {
            step_index,
            message: "Paused · The target changed after a click. Ask again.".into(),
        }
    }

    /// Runs before every input of the approved batch. Returns [`HeadlessError::Retarget`]
    /// when a step after a click/open sees a changed target before it has started.
    pub fn verify(
        &mut self,
        step_index: usize,
        method: &str,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
    ) -> Result<(), HeadlessError> {
        self.check_display(screen, cancel)?;
        let Some(step) = self.steps.get(step_index) else {
            return Err(target_changed_error());
        };
        let check_patch = self.review && (method == "click" || method == "scroll");
        let ok = if is_keyboard_action(&step.action) {
            let current = read_focus(screen, cancel)?;
            current.as_deref() == self.window.as_deref()
        } else if check_patch {
            self.shown(step_index, screen, cancel)?
        } else {
            true
        };
        if !ok {
            return Err(self.mismatch_error(step_index));
        }
        if method != "move" {
            self.started.insert(step_index);
        }
        Ok(())
    }

    /// Waits after terminal approval until the original window focus and target patches
    /// are restored, refusing to type into the terminal running Opensky itself.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_ready(
        &self,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
        opts: ReadyOptions,
        mut remote_check: impl FnMut(&str, &mut dyn HeadlessScreen) -> bool,
        mut on_wait: impl FnMut(),
        mut sleep: impl FnMut(u64),
        mut now_ms: impl FnMut() -> u64,
    ) -> Result<(), HeadlessError> {
        let deadline = now_ms().saturating_add(opts.patience_ms);

        if let Some(ref win) = self.window {
            let answered = read_focus(screen, cancel)?;
            let Some(answered) = answered else {
                return Err(HeadlessError::Paused(
                    "Paused · Can’t check which window answered the prompt. Nothing was sent."
                        .into(),
                ));
            };
            if answered == *win && !remote_check(win, screen) {
                return Err(HeadlessError::Paused(
                    "Paused · This could type into the terminal running Opensky. Nothing was sent."
                        .into(),
                ));
            }
        }

        let mut waited = false;
        loop {
            cancel.check()?;
            self.check_display(screen, cancel)?;
            if self.restored(screen, cancel)? {
                return cancel.check();
            }
            if now_ms() >= deadline {
                return Err(target_changed_error());
            }
            if !waited {
                on_wait();
                waited = true;
            }
            sleep(opts.interval_ms);
        }
    }
}

// ---------------------------------------------------------------------------
// runner.js — Headless action loop, pointer guard, and text chunking
// ---------------------------------------------------------------------------

/// Actions that require the Electron desktop app (`runner.js::unsupported`).
pub const UNSUPPORTED_ACTIONS: &[&str] = &["copy_region", "record"];

/// Windows wheel rest delay in milliseconds (`pointer.js::wheelRest`).
pub const WHEEL_REST_MS: u64 = 100;

/// Pointer takeover tolerance mode (`input-guard.js::pointerMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerMode {
    Sensitive,
    Standard,
    Controller,
}

impl PointerMode {
    /// Resolves an optional mode name, defaulting to `Standard` on Windows and `Sensitive` elsewhere.
    pub fn resolve(value: Option<&str>, platform: Platform) -> Self {
        match value {
            Some("sensitive") => Self::Sensitive,
            Some("standard") => Self::Standard,
            Some("controller") => Self::Controller,
            _ if platform == Platform::Windows => Self::Standard,
            _ => Self::Sensitive,
        }
    }

    /// Logical pixel tolerance threshold.
    pub const fn limit(self) -> f64 {
        match self {
            Self::Sensitive => 5.0,
            Self::Standard => 10.0,
            Self::Controller => 16.0,
        }
    }
}

/// Returns `true` when `current` drifted farther than `mode`'s tolerance from `expected`.
pub fn moved_during_action(mode: PointerMode, expected: Point, current: Point) -> bool {
    let dx = (expected.x - current.x) as f64;
    let dy = (expected.y - current.y) as f64;
    dx.hypot(dy) > mode.limit()
}

/// Projects normalized `0..=1000` grid coordinates onto `bounds` (`runner.js::toScreen`).
pub fn to_screen(bounds: Bounds, x: f64, y: f64) -> Point {
    let ox = ((x * bounds.width as f64) / 1000.0).round() as i32;
    let oy = ((y * bounds.height as f64) / 1000.0).round() as i32;
    Point {
        x: bounds.x + ox.min(bounds.width - 1),
        y: bounds.y + oy.min(bounds.height - 1),
    }
}

/// Validates a batch of steps and rejects desktop-only actions (`runner.js::supported`).
pub fn supported(steps: &[Step]) -> Result<(), HeadlessError> {
    if steps.is_empty() {
        return Err(HeadlessError::Validation("No steps provided.".into()));
    }
    for s in steps {
        if UNSUPPORTED_ACTIONS.contains(&s.action.as_str()) {
            let label = s.action.replace('_', " ");
            return Err(HeadlessError::UnsupportedAction(format!(
                "{label} needs the desktop app."
            )));
        }
        match s.action.as_str() {
            "click" | "double_click" | "right_click" | "move" | "scroll" | "press" | "type"
            | "open" | "wait" | "label" | "box" | "line" => {}
            other => {
                return Err(HeadlessError::Validation(format!(
                    "Unsupported action: {other}"
                )));
            }
        }
        if matches!(s.action.as_str(), "press" | "type" | "open")
            && s.text.as_deref().unwrap_or("").is_empty()
        {
            return Err(HeadlessError::Validation(format!(
                "{} requires text.",
                s.action
            )));
        }
        if s.action == "scroll" && s.dy.is_none() {
            return Err(HeadlessError::Validation("scroll requires dy.".into()));
        }
    }
    Ok(())
}

/// Splits text into macOS key-event batches of at most 60 code points (`input-guard.js::macText`).
pub fn mac_text_chunks(text: &str) -> Vec<Vec<String>> {
    let mut char_count: usize = 0;
    let mut has_control = false;
    let mut has_letter = false;
    for c in text.chars() {
        char_count += 1;
        if c.is_control() {
            has_control = true;
        }
        if c.is_alphabetic() {
            has_letter = true;
        }
    }
    let alone = !has_control && (char_count <= 60 || !has_letter);

    let mut batches: Vec<Vec<String>> = Vec::new();
    let mut part: Vec<String> = Vec::new();
    let mut total: usize = 0;
    let mut last_utf16: usize = 0;
    let mut last_chars: usize = 0;

    for c in text.chars() {
        let control = c.is_control();
        if total + 1 > 60 && !control {
            if !part.is_empty() {
                batches.push(std::mem::take(&mut part));
            }
            total = 0;
            last_utf16 = 0;
            last_chars = 0;
        }
        total += 1;
        let piece_utf16 = c.len_utf16();
        let joined_utf16 = last_utf16 + piece_utf16;
        let joined_chars = last_chars + 1;
        let max_utf16 = if control { 20 } else { 18 };

        if (alone && c != ' ')
            || part.is_empty()
            || joined_utf16 > max_utf16
            || (joined_chars > 12 && !control)
        {
            let mut s = String::with_capacity(c.len_utf8());
            s.push(c);
            part.push(s);
            last_utf16 = piece_utf16;
            last_chars = 1;
        } else if let Some(last) = part.last_mut() {
            last.push(c);
            last_utf16 = joined_utf16;
            last_chars = joined_chars;
        }
    }
    if !part.is_empty() {
        batches.push(part);
    }
    batches
}

/// Normalizes `\r\n` and `\r` to `\n` for Windows per-character typing (`input-guard.js::typeWindowsText`).
pub fn windows_type_chars(text: &str) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

/// Low-level input driver consumed by [`Runner`].
pub trait HeadlessDriver {
    fn move_to(&mut self, point: Point) -> Result<(), HeadlessError>;
    fn click(&mut self, point: Point, button: ClickButton, count: u8) -> Result<(), HeadlessError>;
    fn scroll(&mut self, dy: i32) -> Result<(), HeadlessError>;
    fn press(&mut self, chord: &str, cancel: &CancelToken) -> Result<(), HeadlessError>;
    fn type_text(&mut self, text: &str, cancel: &CancelToken) -> Result<(), HeadlessError>;
    fn typing(&mut self) -> bool;
    fn active(&mut self) -> Option<String>;
}

/// Configuration for [`Runner`].
#[derive(Debug, Clone, Copy)]
pub struct RunnerConfig {
    pub platform: Platform,
    pub slow: bool,
    pub mode: PointerMode,
}

impl RunnerConfig {
    pub fn new(platform: Platform, slow: bool, pointer: Option<&str>) -> Self {
        Self {
            platform,
            slow,
            mode: PointerMode::resolve(pointer, platform),
        }
    }
}

/// Electron-free action runner (`runner.js::createRunner`).
pub struct Runner {
    pub config: RunnerConfig,
    busy: bool,
}

impl Runner {
    pub fn new(config: RunnerConfig) -> Self {
        Self {
            config,
            busy: false,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.busy
    }

    /// Executes `steps` against `driver` and `screen` with takeover detection,
    /// optional target verification, and cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn act(
        &mut self,
        steps: &[Step],
        driver: &mut dyn HeadlessDriver,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
        geometry: Option<Bounds>,
        mut verify: impl FnMut(usize, &str, &mut dyn HeadlessScreen) -> Result<(), HeadlessError>,
        mut open_fn: impl FnMut(&str) -> Result<(), HeadlessError>,
        mut on_mark: impl FnMut(MarkPayload),
        mut delay: impl FnMut(u64),
    ) -> Result<String, HeadlessError> {
        supported(steps)?;
        if self.busy {
            return Err(HeadlessError::Paused(
                "Paused · Another action is pending.".into(),
            ));
        }
        self.busy = true;
        let result = self.execute(
            steps,
            driver,
            screen,
            cancel,
            geometry,
            &mut verify,
            &mut open_fn,
            &mut on_mark,
            &mut delay,
        );
        self.busy = false;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        steps: &[Step],
        driver: &mut dyn HeadlessDriver,
        screen: &mut dyn HeadlessScreen,
        cancel: &CancelToken,
        geometry: Option<Bounds>,
        verify: &mut VerifyFn<'_>,
        open_fn: &mut dyn FnMut(&str) -> Result<(), HeadlessError>,
        on_mark: &mut dyn FnMut(MarkPayload),
        delay: &mut dyn FnMut(u64),
    ) -> Result<String, HeadlessError> {
        let windows = self.config.platform == Platform::Windows;
        let exact_click = windows || self.config.platform == Platform::Linux;
        let mode = self.config.mode;
        let slow = self.config.slow;

        let bounds = match geometry {
            Some(b) => b,
            None => screen.bounds()?,
        };
        cancel.check()?;
        let mut last = screen.cursor()?;
        cancel.check()?;

        for (idx, s) in steps.iter().enumerate() {
            let a = s.action.as_str();
            cancel.check()?;

            let key_target = if windows && (a == "press" || a == "type") {
                driver.active()
            } else {
                None
            };

            let pointer_input = a.contains("click") || a == "scroll";
            let mut observed = Point::default();
            if !is_mark_action(a) && a != "open" {
                observed = check_takeover(mode, last, driver, screen, cancel)?;
            }

            if is_mark_action(a) {
                on_mark(MarkPayload {
                    action: s.action.clone(),
                    x: s.x,
                    y: s.y,
                    w: s.w,
                    h: s.h,
                    text: s.text.clone(),
                });
                continue;
            }

            if a == "open" {
                verify(idx, "open", screen)?;
                cancel.check()?;
                open_fn(s.text.as_deref().unwrap_or(""))?;
                cancel.check()?;
                pause(220, delay, cancel)?;
                continue;
            }

            if a == "wait" {
                pause(400, delay, cancel)?;
                continue;
            }

            if let (Some(x), Some(y)) = (s.x, s.y)
                && (a == "move" || pointer_input)
            {
                let target = to_screen(bounds, x, y);
                let start = last;
                let frames = if slow { 16 } else { 1 };
                for i in 1..=frames {
                    let next = Point {
                        x: start.x
                            + (((target.x - start.x) as f64 * i as f64) / frames as f64).round()
                                as i32,
                        y: start.y
                            + (((target.y - start.y) as f64 * i as f64) / frames as f64).round()
                                as i32,
                    };
                    send_move(idx, next, last, mode, driver, screen, cancel, verify)?;
                    last = next;
                    if frames > 1 {
                        pause(12, delay, cancel)?;
                    }
                }
                if a.contains("click") {
                    pause(15, delay, cancel)?;
                } else if windows && a == "scroll" {
                    pause(WHEEL_REST_MS, delay, cancel)?;
                }
                if pointer_input {
                    observed = check_takeover(mode, last, driver, screen, cancel)?;
                }
            }

            if (windows && pointer_input) || (a == "scroll" && s.x.is_some()) {
                align_pointer(idx, last, observed, mode, driver, screen, cancel, verify)?;
            }

            if a.contains("click") {
                let current = check_takeover(mode, last, driver, screen, cancel)?;
                if exact_click {
                    align_pointer(idx, last, current, mode, driver, screen, cancel, verify)?;
                }
                let button = if a == "right_click" {
                    ClickButton::Right
                } else {
                    ClickButton::Left
                };
                let count = if a == "double_click" { 2 } else { 1 };
                verify(idx, "click", screen)?;
                cancel.check()?;
                let cur = check_takeover(mode, last, driver, screen, cancel)?;
                if exact_click && cur != last {
                    return Err(HeadlessError::Paused(
                        "Paused · The pointer moved off target".into(),
                    ));
                }
                cancel.check()?;
                driver.click(last, button, count)?;
                cancel.check()?;
            }

            if a == "scroll" {
                check_takeover(mode, last, driver, screen, cancel)?;
                verify(idx, "scroll", screen)?;
                cancel.check()?;
                let cur = check_takeover(mode, last, driver, screen, cancel)?;
                if s.x.is_some() && cur != last {
                    return Err(HeadlessError::Paused(
                        "Paused · The pointer moved off target".into(),
                    ));
                }
                cancel.check()?;
                driver.scroll(s.dy.unwrap_or(0))?;
                cancel.check()?;
            }

            if a == "press" {
                verify(idx, "press", screen)?;
                cancel.check()?;
                check_takeover(mode, last, driver, screen, cancel)?;
                cancel.check()?;
                if windows && (key_target.is_none() || driver.active() != key_target) {
                    return Err(target_changed_error());
                }
                driver.press(s.text.as_deref().unwrap_or(""), cancel)?;
                cancel.check()?;
            }

            if a == "type" {
                let text = s.text.as_deref().unwrap_or("");
                if windows {
                    for ch in windows_type_chars(text) {
                        check_takeover(mode, last, driver, screen, cancel)?;
                        if key_target.is_none() || driver.active() != key_target {
                            return Err(target_changed_error());
                        }
                        verify(idx, "type", screen)?;
                        cancel.check()?;
                        check_takeover(mode, last, driver, screen, cancel)?;
                        cancel.check()?;
                        if driver.active() != key_target {
                            return Err(target_changed_error());
                        }
                        let mut buf = [0u8; 4];
                        driver.type_text(ch.encode_utf8(&mut buf), cancel)?;
                        cancel.check()?;
                        pause(15, delay, cancel)?;
                    }
                } else {
                    let chunks: Vec<String> = match self.config.platform {
                        Platform::Linux => text.chars().map(|c| c.to_string()).collect(),
                        Platform::MacOs => mac_text_chunks(text)
                            .into_iter()
                            .map(|parts| parts.concat())
                            .collect(),
                        _ => {
                            let chars: Vec<char> = text.chars().collect();
                            chars
                                .chunks(60)
                                .map(|c| c.iter().collect::<String>())
                                .collect()
                        }
                    };
                    for chunk in chunks {
                        check_takeover(mode, last, driver, screen, cancel)?;
                        verify(idx, "type", screen)?;
                        cancel.check()?;
                        check_takeover(mode, last, driver, screen, cancel)?;
                        cancel.check()?;
                        driver.type_text(&chunk, cancel)?;
                        cancel.check()?;
                        pause(12, delay, cancel)?;
                    }
                }
            }

            pause(if slow { 250 } else { 55 }, delay, cancel)?;
        }

        Ok(String::new())
    }
}

fn pause(ms: u64, delay: &mut dyn FnMut(u64), cancel: &CancelToken) -> Result<(), HeadlessError> {
    delay(ms);
    cancel.check()
}

fn check_takeover(
    mode: PointerMode,
    last: Point,
    driver: &mut dyn HeadlessDriver,
    screen: &mut dyn HeadlessScreen,
    cancel: &CancelToken,
) -> Result<Point, HeadlessError> {
    let current = screen.cursor()?;
    cancel.check()?;
    if moved_during_action(mode, last, current) || driver.typing() {
        return Err(HeadlessError::Paused("Paused · You took control".into()));
    }
    Ok(current)
}

#[allow(clippy::too_many_arguments)]
type VerifyFn<'a> =
    dyn FnMut(usize, &str, &mut dyn HeadlessScreen) -> Result<(), HeadlessError> + 'a;

#[allow(clippy::too_many_arguments)]
fn send_move(
    step_index: usize,
    next: Point,
    last: Point,
    mode: PointerMode,
    driver: &mut dyn HeadlessDriver,
    screen: &mut dyn HeadlessScreen,
    cancel: &CancelToken,
    verify: &mut VerifyFn<'_>,
) -> Result<(), HeadlessError> {
    verify(step_index, "move", screen)?;
    cancel.check()?;
    check_takeover(mode, last, driver, screen, cancel)?;
    cancel.check()?;
    driver.move_to(next)?;
    cancel.check()
}

#[allow(clippy::too_many_arguments)]
fn align_pointer(
    step_index: usize,
    target: Point,
    current: Point,
    mode: PointerMode,
    driver: &mut dyn HeadlessDriver,
    screen: &mut dyn HeadlessScreen,
    cancel: &CancelToken,
    verify: &mut VerifyFn<'_>,
) -> Result<(), HeadlessError> {
    if current == target {
        return Ok(());
    }
    send_move(
        step_index, target, target, mode, driver, screen, cancel, verify,
    )?;
    let observed = screen.cursor()?;
    cancel.check()?;
    if observed == target {
        return Ok(());
    }
    if !moved_during_action(mode, target, observed) {
        send_move(
            step_index, target, target, mode, driver, screen, cancel, verify,
        )?;
        let observed2 = screen.cursor()?;
        cancel.check()?;
        if observed2 == target {
            return Ok(());
        }
    }
    Err(HeadlessError::Paused(
        "Paused · The pointer moved off target".into(),
    ))
}

// ---------------------------------------------------------------------------
// cli.js — Argument parsing, provider selection, reporter, session & main
// ---------------------------------------------------------------------------

/// Provider metadata entry in the CLI provider table (`cli.js::providers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderSpec {
    pub id: &'static str,
    pub env_var: Option<&'static str>,
    pub key_var: Option<&'static str>,
    pub default_model: &'static str,
}

/// Default provider table in auto-detection priority order (`cli.js::providers`).
pub const DEFAULT_PROVIDERS: &[ProviderSpec] = &[
    ProviderSpec {
        id: "openrouter",
        env_var: Some("OPENROUTER_API_KEY"),
        key_var: None,
        default_model: "openai/gpt-6.1-terra",
    },
    ProviderSpec {
        id: "vercel",
        env_var: Some("AI_GATEWAY_API_KEY"),
        key_var: None,
        default_model: "openai/gpt-6.1-terra",
    },
    ProviderSpec {
        id: "custom",
        env_var: Some("OPENSKY_CUSTOM_BASE_URL"),
        key_var: Some("OPENSKY_CUSTOM_API_KEY"),
        default_model: "",
    },
    ProviderSpec {
        id: "ollama",
        env_var: None,
        key_var: None,
        default_model: "qwen3-vl:2b-instruct",
    },
    ProviderSpec {
        id: "chatgpt",
        env_var: None,
        key_var: None,
        default_model: "",
    },
];

const PROVIDER_ENV_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "AI_GATEWAY_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENSKY_CUSTOM_API_KEY",
    "OPENROUTER_API_KEY",
    "TRUSTEDROUTER_API_KEY",
];

/// Reads provider settings once and strips credentials (`*_API_KEY` and known provider keys)
/// from `env` so launched helpers and apps never inherit secrets (`providers.js::takeProviderEnvironment`).
pub fn take_provider_environment(env: &mut BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut settings = BTreeMap::new();
    for &name in PROVIDER_ENV_KEYS
        .iter()
        .chain(["OPENSKY_CUSTOM_BASE_URL", "OPENSKY_MODEL"].iter())
    {
        if let Some(val) = env.get(name) {
            settings.insert(name.to_string(), val.clone());
        }
    }
    env.retain(|name, _| {
        let bytes = name.as_bytes();
        let is_api_key =
            bytes.len() >= 8 && bytes[bytes.len() - 8..].eq_ignore_ascii_case(b"_API_KEY");
        !is_api_key
            && !PROVIDER_ENV_KEYS
                .iter()
                .any(|key| name.eq_ignore_ascii_case(key))
    });
    settings
}

/// Parsed CLI options (`cli.js::parse`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub json: bool,
    pub slow: bool,
    pub help: bool,
    pub request: String,
}

/// Generates CLI help text matching `cli.js::usage`.
pub fn usage(table: &[ProviderSpec]) -> String {
    let ids: Vec<&str> = table.iter().map(|p| p.id).collect();
    format!(
        "Usage: opensky-cli [--provider <id>] [--model <id>] [--json] [--slow] [request…]\n\
         \n\
         Runs one request, or reads one request per line from stdin.\n\
         Progress goes to stderr and answers to stdout.\n\
         \n\
         \x20\x20--provider <id>  {}\n\
         \x20\x20--model <id>     Model ID. Defaults depend on the provider.\n\
         \x20\x20--json           Print NDJSON events on stdout.\n\
         \x20\x20--slow           Move the pointer slowly.\n\
         \x20\x20-h, --help       Show this help.\n\
         \n\
         Ctrl+C cancels the current request. Press it again to exit.\n",
        ids.join(", ")
    )
}

/// Parses CLI arguments without the executable path (`cli.js::parse`).
pub fn parse_args(argv: &[String]) -> Result<CliOptions, HeadlessError> {
    let mut opts = CliOptions::default();
    let mut positionals: Vec<&str> = Vec::new();
    let mut i = 0;
    let mut after_double_dash = false;

    while i < argv.len() {
        let arg = argv[i].as_str();
        if after_double_dash {
            positionals.push(arg);
            i += 1;
            continue;
        }
        if arg == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if arg == "--json" {
            opts.json = true;
            i += 1;
            continue;
        }
        if arg == "--slow" {
            opts.slow = true;
            i += 1;
            continue;
        }
        if arg == "--help" || arg == "-h" {
            opts.help = true;
            i += 1;
            continue;
        }
        if arg == "--provider" {
            let val = argv.get(i + 1).ok_or_else(|| {
                HeadlessError::usage("Option '--provider <value>' argument missing")
            })?;
            opts.provider = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--provider=") {
            opts.provider = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg == "--model" {
            let val = argv
                .get(i + 1)
                .ok_or_else(|| HeadlessError::usage("Option '--model <value>' argument missing"))?;
            opts.model = Some(val.clone());
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--model=") {
            opts.model = Some(val.to_string());
            i += 1;
            continue;
        }
        if arg.starts_with('-') && arg.len() > 1 {
            return Err(HeadlessError::usage(format!("Unknown option '{arg}'")));
        }
        positionals.push(arg);
        i += 1;
    }

    opts.request = positionals.join(" ").trim_start().to_string();
    Ok(opts)
}

/// Resolved provider configuration (`cli.js::selectProvider`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedProvider {
    pub id: String,
    pub model: String,
    pub key: String,
    pub base_url: Option<String>,
}

/// Selects and validates a provider from CLI options and environment (`cli.js::selectProvider`).
pub fn select_provider(
    options: &CliOptions,
    env: &BTreeMap<String, String>,
    table: &[ProviderSpec],
) -> Result<SelectedProvider, HeadlessError> {
    let detected_id = match options.provider.as_deref() {
        Some(id) => Some(id),
        None => table
            .iter()
            .find(|p| {
                p.env_var
                    .is_some_and(|var| env.get(var).is_some_and(|v| !v.is_empty()))
            })
            .map(|p| p.id),
    };

    let Some(id) = detected_id else {
        let variables: Vec<String> = table
            .iter()
            .filter_map(|p| {
                let ev = p.env_var?;
                Some(match p.key_var {
                    Some(kv) => format!("{ev} (+ {kv})"),
                    None => ev.to_string(),
                })
            })
            .collect();
        let local: Vec<&str> = table
            .iter()
            .filter(|p| p.env_var.is_none())
            .map(|p| p.id)
            .collect();
        return Err(HeadlessError::unconfigured(format!(
            "No provider configured. Set {}, or pass --provider {}.",
            variables.join(", "),
            local.join("|")
        )));
    };

    let Some(entry) = table.iter().find(|p| p.id == id) else {
        let all: Vec<&str> = table.iter().map(|p| p.id).collect();
        return Err(HeadlessError::usage(format!(
            "Unknown provider {id}. Choose {}.",
            all.join(", ")
        )));
    };

    if let Some(ev) = entry.env_var
        && !env.get(ev).is_some_and(|v| !v.is_empty())
    {
        return Err(HeadlessError::usage(format!("Set {ev} to use {id}.")));
    }

    let model = options
        .model
        .clone()
        .unwrap_or_else(|| entry.default_model.to_string());

    if id == "custom" && model.is_empty() {
        let msg = "Pass --model with the model ID your gateway uses.";
        if options.provider.is_none() && options.model.is_none() {
            return Err(HeadlessError::unconfigured(msg));
        }
        return Err(HeadlessError::usage(msg));
    }

    let key_env = entry.key_var.or(entry.env_var);
    let key = key_env
        .and_then(|k| env.get(k))
        .cloned()
        .unwrap_or_default();

    let base_url = if id == "custom" {
        env.get("OPENSKY_CUSTOM_BASE_URL").cloned()
    } else {
        None
    };

    Ok(SelectedProvider {
        id: id.to_string(),
        model,
        key,
        base_url,
    })
}

/// Returns `true` if `c` is a Unicode control or format character that should be escaped
/// for safe terminal output (`approve.js::printable`). Newlines and tabs are kept.
fn needs_terminal_escape(c: char) -> bool {
    if c == '\n' || c == '\t' {
        return false;
    }
    if c.is_control() {
        return true;
    }
    let cp = c as u32;
    matches!(
        cp,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

fn push_u16_escape(out: &mut String, unit: u16) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("\\u");
    out.push(HEX[((unit >> 12) & 0xf) as usize] as char);
    out.push(HEX[((unit >> 8) & 0xf) as usize] as char);
    out.push(HEX[((unit >> 4) & 0xf) as usize] as char);
    out.push(HEX[(unit & 0xf) as usize] as char);
}

/// Escapes control and format characters as `\uXXXX` (or UTF-16 surrogate pairs) so
/// model output cannot inject ANSI escapes or bidi overrides (`approve.js::printable`).
pub fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut utf16 = [0u16; 2];
    for c in text.chars() {
        if needs_terminal_escape(c) {
            for &unit in c.encode_utf16(&mut utf16).iter() {
                push_u16_escape(&mut out, unit);
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Structured event emitted by [`HeadlessSession`] and formatted by [`Reporter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CliEvent {
    Status {
        text: String,
    },
    Action {
        steps: Vec<Step>,
    },
    Mark {
        action: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        x: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        y: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        w: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        h: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    Done {
        text: String,
    },
    Error {
        message: String,
    },
}

/// Formats a human-readable progress line for `event` (`cli.js::describe`).
pub fn describe_event(event: &CliEvent) -> String {
    match event {
        CliEvent::Action { steps } => {
            let names: Vec<&str> = steps.iter().map(|s| s.action.as_str()).collect();
            format!("Acting: {}", names.join(", "))
        }
        CliEvent::Mark {
            action, x, y, text, ..
        } => {
            let quoted = match text.as_deref() {
                Some(t) if !t.is_empty() => format!(" “{t}”"),
                _ => String::new(),
            };
            let xs = x.map(format_coord).unwrap_or_else(|| "undefined".into());
            let ys = y.map(format_coord).unwrap_or_else(|| "undefined".into());
            format!("Mark: {action}{quoted} at {xs}, {ys}")
        }
        CliEvent::Status { text } | CliEvent::Done { text } => text.clone(),
        CliEvent::Error { message } => message.clone(),
    }
}

fn format_coord(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn push_coord(out: &mut String, v: f64) {
    use std::fmt::Write as _;
    if v.fract() == 0.0 {
        let _ = write!(out, "{}", v as i64);
    } else {
        let _ = write!(out, "{v}");
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                push_u16_escape(out, c as u16);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_step_json(out: &mut String, step: &Step) {
    use std::fmt::Write as _;
    out.push_str("{\"action\":");
    push_json_str(out, &step.action);
    if let Some(x) = step.x {
        out.push_str(",\"x\":");
        push_coord(out, x);
    }
    if let Some(y) = step.y {
        out.push_str(",\"y\":");
        push_coord(out, y);
    }
    if let Some(w) = step.w {
        out.push_str(",\"w\":");
        push_coord(out, w);
    }
    if let Some(h) = step.h {
        out.push_str(",\"h\":");
        push_coord(out, h);
    }
    if let Some(dy) = step.dy {
        let _ = write!(out, ",\"dy\":{dy}");
    }
    if let Some(ref text) = step.text {
        out.push_str(",\"text\":");
        push_json_str(out, text);
    }
    out.push('}');
}

/// Serializes a [`CliEvent`] as a single compact JSON object line for `--json` NDJSON output.
pub fn cli_event_to_json(event: &CliEvent) -> String {
    let mut out = String::new();
    match event {
        CliEvent::Status { text } => {
            out.push_str("{\"type\":\"status\",\"text\":");
            push_json_str(&mut out, text);
            out.push('}');
        }
        CliEvent::Action { steps } => {
            out.push_str("{\"type\":\"action\",\"steps\":[");
            for (i, step) in steps.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_step_json(&mut out, step);
            }
            out.push_str("]}");
        }
        CliEvent::Mark {
            action,
            x,
            y,
            w,
            h,
            text,
        } => {
            out.push_str("{\"type\":\"mark\",\"action\":");
            push_json_str(&mut out, action);
            if let Some(x) = x {
                out.push_str(",\"x\":");
                push_coord(&mut out, *x);
            }
            if let Some(y) = y {
                out.push_str(",\"y\":");
                push_coord(&mut out, *y);
            }
            if let Some(w) = w {
                out.push_str(",\"w\":");
                push_coord(&mut out, *w);
            }
            if let Some(h) = h {
                out.push_str(",\"h\":");
                push_coord(&mut out, *h);
            }
            if let Some(text) = text {
                out.push_str(",\"text\":");
                push_json_str(&mut out, text);
            }
            out.push('}');
        }
        CliEvent::Done { text } => {
            out.push_str("{\"type\":\"done\",\"text\":");
            push_json_str(&mut out, text);
            out.push('}');
        }
        CliEvent::Error { message } => {
            out.push_str("{\"type\":\"error\",\"message\":");
            push_json_str(&mut out, message);
            out.push('}');
        }
    }
    out
}

/// Writes [`CliEvent`]s to stdout/stderr with streaming-status deduplication (`cli.js::reporter`).
pub struct Reporter<O: Write, E: Write> {
    pub json: bool,
    pub stdout: O,
    pub stderr: E,
    previous_status: String,
}

impl<O: Write, E: Write> Reporter<O, E> {
    pub fn new(json: bool, stdout: O, stderr: E) -> Self {
        Self {
            json,
            stdout,
            stderr,
            previous_status: String::new(),
        }
    }

    pub fn emit(&mut self, event: &CliEvent) {
        if self.json {
            let line = cli_event_to_json(event);
            let _ = writeln!(self.stdout, "{}", printable(&line));
            return;
        }
        match event {
            CliEvent::Done { text } => {
                self.previous_status.clear();
                let _ = writeln!(self.stdout, "{}", printable(text));
            }
            CliEvent::Error { message } => {
                self.previous_status.clear();
                let _ = writeln!(self.stderr, "{}", printable(message));
            }
            _ => {
                let text = describe_event(event);
                let is_status = matches!(event, CliEvent::Status { .. });
                if is_status {
                    let skip =
                        !self.previous_status.is_empty() && text.starts_with(&self.previous_status);
                    if !skip {
                        let _ = writeln!(self.stderr, "{}", printable(&text));
                    }
                    self.previous_status = text;
                } else {
                    self.previous_status.clear();
                    let _ = writeln!(self.stderr, "{}", printable(&text));
                }
            }
        }
    }
}

/// Double-Ctrl+C interrupt state machine (`cli.js::main` SIGINT handler).
#[derive(Debug, Clone)]
pub struct InterruptTracker {
    cancelled_at_ms: Option<u64>,
    exiting: bool,
}

impl Default for InterruptTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of a SIGINT press.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterruptAction {
    /// Cancel only the currently running request; remain open for subsequent requests.
    CancelCurrent,
    /// Exit the CLI with code 130.
    Exit,
}

impl InterruptTracker {
    pub const fn new() -> Self {
        Self {
            cancelled_at_ms: None,
            exiting: false,
        }
    }

    pub const fn is_exiting(&self) -> bool {
        self.exiting
    }

    /// Processes a SIGINT at `now_ms`. A second press within 2000 ms (or any press while idle)
    /// triggers [`InterruptAction::Exit`].
    pub fn on_sigint(&mut self, session_busy: bool, now_ms: u64) -> InterruptAction {
        let outside_window = match self.cancelled_at_ms {
            None => true,
            Some(prev) => now_ms.saturating_sub(prev) > 2000,
        };
        if session_busy && outside_window {
            self.cancelled_at_ms = Some(now_ms);
            InterruptAction::CancelCurrent
        } else {
            self.exiting = true;
            InterruptAction::Exit
        }
    }
}

/// Outcome of a single request executed by [`HeadlessSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionResult {
    pub ok: bool,
    pub text: Option<String>,
    pub message: Option<String>,
    pub cancelled: bool,
    pub exit: Option<i32>,
}

impl SessionResult {
    pub fn ok(text: impl Into<String>) -> Self {
        Self {
            ok: true,
            text: Some(text.into()),
            message: None,
            cancelled: false,
            exit: None,
        }
    }

    pub fn err(message: impl Into<String>, cancelled: bool, exit: Option<i32>) -> Self {
        Self {
            ok: false,
            text: None,
            message: Some(message.into()),
            cancelled,
            exit,
        }
    }
}

/// Provider state supplied to [`HeadlessSession`]: either configured or missing/unconfigured.
#[derive(Debug, Clone)]
pub enum ProviderConfig {
    Ready(SelectedProvider),
    Missing(HeadlessError),
}

/// Result of matching a local built-in command or rejecting desktop-only commands.
#[derive(Debug, Clone, PartialEq)]
pub enum CommandClassification {
    /// Desktop-only computer command (`"use this window"`, `"check my computer"`).
    DesktopCommand,
    /// Desktop-only browser command.
    BrowserCommand,
    /// Desktop-only workflow or numbered control command.
    WorkflowOrNumber,
    /// Local built-in shortcut step that needs no model.
    LocalShortcut(Step),
    /// Regular request routed to the model client.
    ModelRequest,
}

/// Classifies an input line for [`HeadlessSession::run`].
pub trait CommandClassifier {
    fn classify(&mut self, input: &str) -> CommandClassification;
    fn reset(&mut self) {}
    fn completed(&mut self, _step: &Step) {}
}

/// Default classifier handling desktop/browser/workflow/number rejections.
#[derive(Debug, Default)]
pub struct DefaultClassifier;

fn number_command_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:show numbers|hide numbers|(?:click|press|select|choose|tap|open)?\s*#?\d+)$",
        )
        .expect("valid number command regex")
    })
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

impl CommandClassifier for DefaultClassifier {
    fn classify(&mut self, input: &str) -> CommandClassification {
        let trimmed = input.trim();
        if trimmed.eq_ignore_ascii_case("use this window")
            || starts_with_ignore_ascii_case(trimmed, "use this window ")
            || trimmed.eq_ignore_ascii_case("check my computer")
            || starts_with_ignore_ascii_case(trimmed, "check my computer ")
        {
            return CommandClassification::DesktopCommand;
        }
        if trimmed.eq_ignore_ascii_case("use chrome")
            || trimmed.eq_ignore_ascii_case("use browser")
            || starts_with_ignore_ascii_case(trimmed, "browser ")
            || trimmed.eq_ignore_ascii_case("connect browser")
        {
            return CommandClassification::BrowserCommand;
        }
        if trimmed.starts_with('/')
            || starts_with_ignore_ascii_case(trimmed, "run workflow")
            || number_command_regex().is_match(trimmed)
        {
            return CommandClassification::WorkflowOrNumber;
        }
        CommandClassification::ModelRequest
    }
}

/// Interactive approval callback (`approve.js::terminalApprover`).
pub trait ApprovalHandler {
    fn approve(&mut self, steps: &[Step], cancel: &CancelToken) -> Result<(), HeadlessError>;
}

/// Model client interface driven by [`HeadlessSession`].
pub trait ModelClient {
    fn ask(
        &mut self,
        prompt: &str,
        ctx: &mut dyn SessionCallbacks,
    ) -> Result<String, HeadlessError>;
    fn interrupt(&mut self) {}
    fn close(&mut self) {}
}

/// Callbacks exposed to a [`ModelClient`] during a request.
pub trait SessionCallbacks {
    fn status(&mut self, text: &str);
    fn selected(&mut self, model: &str) {
        self.status(&format!("Model: {model}"));
    }
    fn frame(&mut self) -> Result<String, HeadlessError>;
    fn act(&mut self, steps: &[Step], local_only: bool) -> Result<String, HeadlessError>;
}

/// Headless automation session orchestrating local shortcuts, model requests, target binding,
/// approval retries, and runner execution (`cli.js::createSession`).
pub struct HeadlessSession<D, S, O, A, C>
where
    D: HeadlessDriver,
    S: HeadlessScreen,
    O: ProcessLauncher,
    A: ApprovalHandler,
    C: CommandClassifier,
{
    pub provider: ProviderConfig,
    pub runner: Runner,
    pub driver: D,
    pub screen: S,
    pub opener: HeadlessOpener<O>,
    pub approver: A,
    pub classifier: C,
    pub ready_options: ReadyOptions,
    pub remote_options: Option<RemoteCheckOptions>,
    pub busy: bool,
    pub cancel: CancelToken,
}

impl<D, S, O, A, C> HeadlessSession<D, S, O, A, C>
where
    D: HeadlessDriver,
    S: HeadlessScreen,
    O: ProcessLauncher,
    A: ApprovalHandler,
    C: CommandClassifier,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: ProviderConfig,
        runner: Runner,
        driver: D,
        screen: S,
        opener: HeadlessOpener<O>,
        approver: A,
        classifier: C,
    ) -> Self {
        Self {
            provider,
            runner,
            driver,
            screen,
            opener,
            approver,
            classifier,
            ready_options: ReadyOptions::default(),
            remote_options: None,
            busy: false,
            cancel: CancelToken::new(),
        }
    }

    /// Cancels the active request.
    pub fn cancel_current(&self) {
        self.cancel.cancel();
    }

    /// Executes a batch of steps with review, target binding, and retargeting loop (`cli.js::perform`).
    pub fn perform(
        &mut self,
        steps: &[Step],
        local_only: bool,
        emit: &mut dyn FnMut(CliEvent),
        proc_reader: &dyn ProcReader,
        sleep: &mut dyn FnMut(u64),
        now_ms: &mut dyn FnMut() -> u64,
    ) -> Result<String, HeadlessError> {
        self.cancel.check()?;
        if !local_only {
            self.classifier.reset();
        }
        emit(CliEvent::Action {
            steps: steps.to_vec(),
        });

        let cancel = self.cancel.clone();
        if local_only {
            return self.runner.act(
                steps,
                &mut self.driver,
                &mut self.screen,
                &cancel,
                None,
                |_, _, _| Ok(()),
                |name| self.opener.open(name),
                |m| {
                    emit(CliEvent::Mark {
                        action: m.action,
                        x: m.x,
                        y: m.y,
                        w: m.w,
                        h: m.h,
                        text: m.text,
                    });
                },
                &mut *sleep,
            );
        }

        supported(steps)?;
        let review = steps.iter().any(needs_review);

        if !review {
            if !steps.iter().any(|s| is_keyboard_action(&s.action)) {
                return self.runner.act(
                    steps,
                    &mut self.driver,
                    &mut self.screen,
                    &cancel,
                    None,
                    |_, _, _| Ok(()),
                    |name| self.opener.open(name),
                    |m| {
                        emit(CliEvent::Mark {
                            action: m.action,
                            x: m.x,
                            y: m.y,
                            w: m.w,
                            h: m.h,
                            text: m.text,
                        });
                    },
                    &mut *sleep,
                );
            }
            let mut target = bind_target(steps, &mut self.screen, &cancel, false)?;
            let bound_steps = target.steps.clone();
            let bounds = target.bounds;
            return self.runner.act(
                &bound_steps,
                &mut self.driver,
                &mut self.screen,
                &cancel,
                Some(bounds),
                |idx, method, scr| target.verify(idx, method, scr, &cancel),
                |name| self.opener.open(name),
                |m| {
                    emit(CliEvent::Mark {
                        action: m.action,
                        x: m.x,
                        y: m.y,
                        w: m.w,
                        h: m.h,
                        text: m.text,
                    });
                },
                &mut *sleep,
            );
        }

        // Guarded review loop: retarget remaining steps when a click/open changes the screen.
        let mut rest: Vec<Step> = steps.to_vec();
        loop {
            let mut target = bind_target(&rest, &mut self.screen, &cancel, true)?;
            self.approver.approve(&target.steps, &cancel)?;
            let remote_opts = self.remote_options.clone();
            target.wait_ready(
                &mut self.screen,
                &cancel,
                self.ready_options,
                |win, scr| match remote_opts.as_ref() {
                    Some(opts) => safe_to_type(win, scr, opts, proc_reader),
                    None => false,
                },
                || {
                    emit(CliEvent::Status {
                        text: "Allowed. Waiting until the target is visible and focused again…"
                            .into(),
                    });
                },
                &mut *sleep,
                &mut *now_ms,
            )?;

            let bound_steps = target.steps.clone();
            let bounds = target.bounds;
            match self.runner.act(
                &bound_steps,
                &mut self.driver,
                &mut self.screen,
                &cancel,
                Some(bounds),
                |idx, method, scr| target.verify(idx, method, scr, &cancel),
                |name| self.opener.open(name),
                |m| {
                    emit(CliEvent::Mark {
                        action: m.action,
                        x: m.x,
                        y: m.y,
                        w: m.w,
                        h: m.h,
                        text: m.text,
                    });
                },
                &mut *sleep,
            ) {
                Ok(out) => return Ok(out),
                Err(HeadlessError::Retarget { step_index, .. }) if !cancel.is_cancelled() => {
                    rest = bound_steps[step_index..].to_vec();
                    emit(CliEvent::Status {
                        text: "The target changed after a click. Asking about the rest…".into(),
                    });
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Runs a single request line through classification, local shortcuts, or `client`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_request(
        &mut self,
        input: &str,
        client: &mut dyn ModelClient,
        emit: &mut dyn FnMut(CliEvent),
        proc_reader: &dyn ProcReader,
        sleep: &mut dyn FnMut(u64),
        now_ms: &mut dyn FnMut() -> u64,
    ) -> SessionResult {
        self.busy = true;
        self.cancel = CancelToken::new();

        let result = match self.classifier.classify(input) {
            CommandClassification::DesktopCommand => {
                SessionResult::err("Type computer commands in the bar.", false, None)
            }
            CommandClassification::BrowserCommand => {
                SessionResult::err("Type browser commands in the bar.", false, None)
            }
            CommandClassification::WorkflowOrNumber => SessionResult::err(
                "Workflows and numbered controls need the desktop app.",
                false,
                None,
            ),
            CommandClassification::LocalShortcut(step) => {
                match self.perform(
                    std::slice::from_ref(&step),
                    true,
                    emit,
                    proc_reader,
                    sleep,
                    now_ms,
                ) {
                    Ok(text) => {
                        self.classifier.completed(&step);
                        let reply = if text.is_empty() {
                            "Done".to_string()
                        } else {
                            text
                        };
                        SessionResult::ok(reply)
                    }
                    Err(e) => SessionResult::err(e.to_string(), e.is_cancelled(), e.exit_code()),
                }
            }
            CommandClassification::ModelRequest => {
                let text = input.trim_end();
                match &self.provider {
                    ProviderConfig::Missing(err) => {
                        SessionResult::err(err.to_string(), false, err.exit_code())
                    }
                    ProviderConfig::Ready(prov) => {
                        let is_chatgpt = prov.id == "chatgpt";
                        let mut bridge = SessionBridge {
                            session: self,
                            emit,
                            proc_reader,
                            sleep,
                            now_ms,
                        };
                        match client.ask(text, &mut bridge) {
                            Ok(reply) => SessionResult::ok(reply),
                            Err(e) => {
                                let mut msg = e.to_string();
                                if is_chatgpt && msg.contains("Sign in with ChatGPT") {
                                    msg.push_str(" Run codex login first.");
                                }
                                SessionResult::err(msg, e.is_cancelled(), e.exit_code())
                            }
                        }
                    }
                }
            }
        };

        self.busy = false;
        if result.ok {
            emit(CliEvent::Done {
                text: result.text.clone().unwrap_or_default(),
            });
        } else {
            emit(CliEvent::Error {
                message: result.message.clone().unwrap_or_default(),
            });
        }
        result
    }
}

struct SessionBridge<'a, D, S, O, A, C>
where
    D: HeadlessDriver,
    S: HeadlessScreen,
    O: ProcessLauncher,
    A: ApprovalHandler,
    C: CommandClassifier,
{
    session: &'a mut HeadlessSession<D, S, O, A, C>,
    emit: &'a mut dyn FnMut(CliEvent),
    proc_reader: &'a dyn ProcReader,
    sleep: &'a mut dyn FnMut(u64),
    now_ms: &'a mut dyn FnMut() -> u64,
}

impl<D, S, O, A, C> SessionCallbacks for SessionBridge<'_, D, S, O, A, C>
where
    D: HeadlessDriver,
    S: HeadlessScreen,
    O: ProcessLauncher,
    A: ApprovalHandler,
    C: CommandClassifier,
{
    fn status(&mut self, text: &str) {
        if !text.is_empty() {
            (self.emit)(CliEvent::Status {
                text: text.to_string(),
            });
        }
    }

    fn frame(&mut self) -> Result<String, HeadlessError> {
        let cancel = self.session.cancel.clone();
        match self.session.screen.frame(&cancel) {
            Ok(img) => {
                if cancel.is_cancelled() {
                    Ok(String::new())
                } else {
                    Ok(img)
                }
            }
            Err(_) if cancel.is_cancelled() => Ok(String::new()),
            Err(e) => Err(e),
        }
    }

    fn act(&mut self, steps: &[Step], local_only: bool) -> Result<String, HeadlessError> {
        self.session.perform(
            steps,
            local_only,
            self.emit,
            self.proc_reader,
            self.sleep,
            self.now_ms,
        )
    }
}

/// Top-level headless CLI entry point mirroring `cli.js::main`.
#[allow(clippy::too_many_arguments)]
pub fn run_cli<O, E, F>(
    argv: &[String],
    env: &mut BTreeMap<String, String>,
    stdin_lines: &[String],
    mut stdout: O,
    mut stderr: E,
    table: &[ProviderSpec],
    mut run_line: F,
) -> i32
where
    O: Write,
    E: Write,
    F: FnMut(&ProviderConfig, &CliOptions, &str, &mut Reporter<&mut O, &mut E>) -> SessionResult,
{
    let settings = take_provider_environment(env);
    let options = match parse_args(argv) {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(stderr, "{}\nRun opensky-cli --help for usage.", e);
            return 2;
        }
    };
    if options.help {
        let _ = write!(stdout, "{}", usage(table));
        return 0;
    }

    let mut reporter = Reporter::new(options.json, &mut stdout, &mut stderr);
    let provider = match select_provider(&options, &settings, table) {
        Ok(p) => ProviderConfig::Ready(p),
        Err(e) => {
            if !e.is_unconfigured() {
                reporter.emit(&CliEvent::Error {
                    message: e.to_string(),
                });
                return e.exit_code().unwrap_or(1);
            }
            ProviderConfig::Missing(e)
        }
    };

    let one_shot = !options.request.is_empty();
    let lines: Vec<String> = if one_shot {
        vec![options.request.clone()]
    } else {
        stdin_lines.to_vec()
    };

    let mut code = 0;
    for raw in lines {
        let text = raw.trim_start();
        if text.is_empty() {
            continue;
        }
        let res = run_line(&provider, &options, text, &mut reporter);
        if !res.ok {
            code = res
                .exit
                .unwrap_or(if res.cancelled && one_shot { 130 } else { 1 });
        }
    }
    code
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    // -- open.js tests ------------------------------------------------------

    #[test]
    fn linux_folder_parses_xdg_user_dirs_safely() {
        let content = r#"
# Comment line
XDG_DESKTOP_DIR="$HOME/My Desktop"
XDG_DOWNLOAD_DIR="$HOME/Downloads/\"Inbox\"" # trailing comment
XDG_PICTURES_DIR="/mnt/data/Pics"
XDG_VIDEOS_DIR="$HOME/Clips"
"#;
        assert_eq!(
            linux_folder(content, "desktop", "/home/alice").as_deref(),
            Some("/home/alice/My Desktop")
        );
        assert_eq!(
            linux_folder(content, "downloads", "/home/alice").as_deref(),
            Some("/home/alice/Downloads/\"Inbox\"")
        );
        assert_eq!(
            linux_folder(content, "pictures", "/home/alice").as_deref(),
            Some("/mnt/data/Pics")
        );
        assert_eq!(linux_folder(content, "documents", "/home/alice"), None);
    }

    #[test]
    fn linux_folder_rejects_shell_injection_and_nul() {
        let bad = "XDG_DESKTOP_DIR=\"$HOME/a\" ; rm -rf /\nXDG_VIDEOS_DIR=\"/tmp/a\0b\"\n";
        assert_eq!(linux_folder(bad, "desktop", "/home/alice"), None);
        assert_eq!(linux_folder(bad, "videos", "/home/alice"), None);
    }

    #[derive(Default)]
    struct MockLauncher {
        calls: Vec<(String, Vec<String>)>,
        dirs: BTreeSet<PathBuf>,
    }

    impl ProcessLauncher for MockLauncher {
        fn exec(&mut self, program: &str, args: &[String]) -> Result<(), HeadlessError> {
            self.calls.push((format!("exec:{program}"), args.to_vec()));
            Ok(())
        }
        fn detach(&mut self, program: &str, args: &[String]) -> Result<(), HeadlessError> {
            self.calls
                .push((format!("detach:{program}"), args.to_vec()));
            Ok(())
        }
        fn open_windows_app(&mut self, name: &str) -> Result<(), HeadlessError> {
            self.calls.push(("winapp".into(), vec![name.into()]));
            Ok(())
        }
        fn launch_linux(&mut self, name: &str) -> Result<(), HeadlessError> {
            self.calls.push(("linux".into(), vec![name.into()]));
            Ok(())
        }
        fn is_directory(&self, path: &Path) -> bool {
            self.dirs.contains(path)
        }
    }

    #[test]
    fn opener_dispatches_per_platform_and_rejects_unlisted() {
        let mut launcher = MockLauncher::default();
        launcher.dirs.insert(PathBuf::from("/Users/a/Movies"));
        let mut mac_open = HeadlessOpener::new(
            Platform::MacOs,
            PathBuf::from("/Users/a"),
            BTreeMap::new(),
            launcher,
        );
        mac_open.open("videos").unwrap();
        mac_open.open("calculator").unwrap();
        assert_eq!(
            mac_open.launcher.calls,
            vec![
                ("exec:/usr/bin/open".into(), vec!["/Users/a/Movies".into()]),
                (
                    "exec:/usr/bin/open".into(),
                    vec!["-a".into(), "Calculator".into()]
                ),
            ]
        );
        assert_eq!(
            mac_open.open("evil-shell").unwrap_err(),
            HeadlessError::Open("Unsupported app".into())
        );

        let win_launcher = MockLauncher::default();
        let mut win_open = HeadlessOpener::new(
            Platform::Windows,
            PathBuf::from("C:\\Users\\a"),
            BTreeMap::new(),
            win_launcher,
        );
        win_open.open("vscode").unwrap();
        win_open.open("calculator").unwrap();
        win_open.open("browser").unwrap();
        assert_eq!(
            win_open.launcher.calls,
            vec![
                ("winapp".into(), vec!["vscode".into()]),
                ("detach:calc.exe".into(), vec![]),
                (
                    "detach:explorer.exe".into(),
                    vec!["https://www.google.com".into()]
                ),
            ]
        );
    }

    // -- remote.js tests ----------------------------------------------------

    #[test]
    fn plain_ip_and_proc_stat_handle_edge_cases() {
        assert_eq!(plain_ip("::ffff:192.168.1.10%eth0"), "192.168.1.10");
        assert_eq!(plain_ip("fe80::1%en0"), "fe80::1");
        assert_eq!(plain_ip("10.0.0.5"), "10.0.0.5");

        let stat = parse_proc_stat("42 (my (weird) proc) S 10 42 15 34816 42").unwrap();
        assert_eq!(stat.name, "my (weird) proc");
        assert_eq!(stat.parent, 10);
        assert_eq!(stat.session, 15);
        assert_eq!(stat.terminal, 34816);
    }

    struct MockProc {
        stats: BTreeMap<u32, String>,
        fds: BTreeMap<u32, Vec<io::Result<String>>>,
    }

    impl ProcReader for MockProc {
        fn read_stat(&self, pid: u32) -> io::Result<String> {
            self.stats
                .get(&pid)
                .cloned()
                .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
        }
        fn read_fd_targets(&self, pid: u32) -> io::Result<Vec<io::Result<String>>> {
            self.fds
                .get(&pid)
                .map(|v| {
                    v.iter()
                        .map(|r| match r {
                            Ok(s) => Ok(s.clone()),
                            Err(e) => Err(io::Error::from(e.kind())),
                        })
                        .collect()
                })
                .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
        }
    }

    #[test]
    fn answers_elsewhere_and_shows_terminals_work_for_ssh() {
        let mut proc = MockProc {
            stats: BTreeMap::new(),
            fds: BTreeMap::new(),
        };
        proc.stats
            .insert(100, "100 (node) S 50 100 50 34816".into());
        proc.stats.insert(50, "50 (bash) S 10 50 50 34816".into());
        proc.stats
            .insert(10, "10 (sshd-session) S 1 10 10 0".into());
        proc.stats.insert(200, "200 (firefox) S 1 200 200 0".into());
        proc.stats
            .insert(201, "201 (alacritty) S 1 201 201 0".into());
        proc.fds.insert(200, vec![Ok("/dev/null".into())]);
        proc.fds.insert(201, vec![Ok("/dev/pts/ptmx".into())]);

        let mut env = BTreeMap::new();
        env.insert("DISPLAY".into(), ":0".into());
        env.insert(
            "SSH_CONNECTION".into(),
            "203.0.113.5 55000 10.0.0.2 22".into(),
        );

        let opts = RemoteCheckOptions {
            platform: Platform::Linux,
            env,
            pid: 100,
            own_addresses: vec!["10.0.0.2".into(), "127.0.0.1".into()],
        };
        assert!(answers_elsewhere(&opts, &proc));
        assert!(!shows_terminals(200, &proc));
        assert!(shows_terminals(201, &proc));

        // Loopback SSH client must return false.
        let mut local_opts = opts.clone();
        local_opts.env.insert(
            "SSH_CONNECTION".into(),
            "127.0.0.1 55000 10.0.0.2 22".into(),
        );
        assert!(!answers_elsewhere(&local_opts, &proc));
    }

    // -- target.js & runner.js tests ----------------------------------------

    struct MockScreen {
        bounds: Bounds,
        cursor: Point,
        focus: Option<String>,
        crop_data: Vec<u8>,
        owner_pid: Option<u32>,
    }

    impl MockScreen {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(0, 0, 1920, 1080),
                cursor: Point::new(500, 500),
                focus: Some("win-1".into()),
                crop_data: vec![1, 2, 3, 4],
                owner_pid: Some(200),
            }
        }
    }

    impl HeadlessScreen for MockScreen {
        fn bounds(&mut self) -> Result<Bounds, HeadlessError> {
            Ok(self.bounds)
        }
        fn cursor(&mut self) -> Result<Point, HeadlessError> {
            Ok(self.cursor)
        }
        fn focus(&mut self) -> Result<Option<String>, HeadlessError> {
            Ok(self.focus.clone())
        }
        fn crop(
            &mut self,
            _rect: PatchRect,
            _cancel: &CancelToken,
        ) -> Result<Vec<u8>, HeadlessError> {
            Ok(self.crop_data.clone())
        }
        fn frame(&mut self, _cancel: &CancelToken) -> Result<String, HeadlessError> {
            Ok("base64-frame".into())
        }
        fn owner(&mut self, _window: &str) -> Result<Option<u32>, HeadlessError> {
            Ok(self.owner_pid)
        }
    }

    #[derive(Default)]
    struct MockDriver {
        log: Vec<String>,
        cursor_ref: Option<Arc<RefCell<Point>>>,
        active: Option<String>,
        typing_flag: bool,
    }

    impl HeadlessDriver for MockDriver {
        fn move_to(&mut self, point: Point) -> Result<(), HeadlessError> {
            self.log.push(format!("move:{},{}", point.x, point.y));
            if let Some(c) = &self.cursor_ref {
                *c.borrow_mut() = point;
            }
            Ok(())
        }
        fn click(
            &mut self,
            point: Point,
            button: ClickButton,
            count: u8,
        ) -> Result<(), HeadlessError> {
            self.log.push(format!(
                "click:{},{}:{:?}:{}",
                point.x, point.y, button, count
            ));
            Ok(())
        }
        fn scroll(&mut self, dy: i32) -> Result<(), HeadlessError> {
            self.log.push(format!("scroll:{dy}"));
            Ok(())
        }
        fn press(&mut self, chord: &str, _cancel: &CancelToken) -> Result<(), HeadlessError> {
            self.log.push(format!("press:{chord}"));
            Ok(())
        }
        fn type_text(&mut self, text: &str, _cancel: &CancelToken) -> Result<(), HeadlessError> {
            self.log.push(format!("type:{text}"));
            Ok(())
        }
        fn typing(&mut self) -> bool {
            self.typing_flag
        }
        fn active(&mut self) -> Option<String> {
            self.active.clone()
        }
    }

    #[test]
    fn patch_and_to_screen_clamping() {
        let b = Bounds::new(100, 50, 1000, 1000);
        let p = patch(0.0, 1000.0, b);
        assert_eq!(p.x, 0.0);
        assert!((p.w - 240.0).abs() < 1e-6);
        assert!((p.y - (1000.0 - 108.0)).abs() < 1e-6);
        assert!((p.h - 108.0).abs() < 1e-6);

        let pt = to_screen(b, 1000.0, 1000.0);
        assert_eq!(pt, Point::new(1099, 1049));
    }

    #[test]
    fn bind_target_retargets_after_click_on_focus_change() {
        let mut screen = MockScreen::new();
        let cancel = CancelToken::new();
        let steps = vec![Step::click(500.0, 500.0), Step::type_text("hello")];
        let mut target = bind_target(&steps, &mut screen, &cancel, true).unwrap();

        // Click step succeeds.
        target.verify(0, "click", &mut screen, &cancel).unwrap();

        // Focus changes before typing step starts -> Retarget at index 1.
        screen.focus = Some("win-2".into());
        let err = target.verify(1, "type", &mut screen, &cancel).unwrap_err();
        assert_eq!(
            err,
            HeadlessError::Retarget {
                step_index: 1,
                message: "Paused · The target changed after a click. Ask again.".into(),
            }
        );
    }

    #[test]
    fn wait_ready_blocks_typing_into_terminal_running_opensky() {
        let mut screen = MockScreen::new();
        let cancel = CancelToken::new();
        let steps = vec![Step::type_text("secret")];
        let target = bind_target(&steps, &mut screen, &cancel, true).unwrap();

        let err = target
            .wait_ready(
                &mut screen,
                &cancel,
                ReadyOptions {
                    patience_ms: 500,
                    interval_ms: 50,
                },
                |_, _| false,
                || {},
                |_| {},
                || 1000,
            )
            .unwrap_err();
        assert_eq!(
            err,
            HeadlessError::Paused(
                "Paused · This could type into the terminal running Opensky. Nothing was sent."
                    .into()
            )
        );
    }

    #[test]
    fn runner_rejects_desktop_only_actions_and_executes_marks() {
        assert_eq!(
            supported(&[Step {
                action: "copy_region".into(),
                ..Step::default()
            }])
            .unwrap_err(),
            HeadlessError::UnsupportedAction("copy region needs the desktop app.".into())
        );

        let mut runner = Runner::new(RunnerConfig::new(Platform::Linux, false, None));
        let mut driver = MockDriver::default();
        let mut screen = MockScreen::new();
        let cancel = CancelToken::new();
        let mut marks = Vec::new();
        let steps = vec![
            Step::mark(
                "label",
                Some(10.0),
                Some(20.0),
                None,
                None,
                Some("Hi".into()),
            ),
            Step::wait(),
        ];
        runner
            .act(
                &steps,
                &mut driver,
                &mut screen,
                &cancel,
                None,
                |_, _, _| Ok(()),
                |_| Ok(()),
                |m| marks.push(m),
                |_| {},
            )
            .unwrap();
        assert_eq!(marks.len(), 1);
        assert_eq!(marks[0].text.as_deref(), Some("Hi"));
    }

    // -- cli.js tests -------------------------------------------------------

    #[test]
    fn parse_args_and_select_provider_match_cli_semantics() {
        let argv: Vec<String> = vec![
            "--provider",
            "custom",
            "--model=my-model",
            "--json",
            "--slow",
            "open",
            "calculator",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_args(&argv).unwrap();
        assert_eq!(opts.provider.as_deref(), Some("custom"));
        assert_eq!(opts.model.as_deref(), Some("my-model"));
        assert!(opts.json);
        assert!(opts.slow);
        assert_eq!(opts.request, "open calculator");

        let mut env = BTreeMap::new();
        env.insert("OPENSKY_CUSTOM_BASE_URL".into(), "https://gw.local".into());
        env.insert("OPENSKY_CUSTOM_API_KEY".into(), "tok-123".into());
        env.insert("EXTRA_API_KEY".into(), "secret".into());
        env.insert("PATH".into(), "/usr/bin".into());

        let taken = take_provider_environment(&mut env);
        assert!(env.contains_key("PATH"));
        assert!(!env.contains_key("OPENSKY_CUSTOM_API_KEY"));
        assert!(!env.contains_key("EXTRA_API_KEY"));

        let selected = select_provider(&opts, &taken, DEFAULT_PROVIDERS).unwrap();
        assert_eq!(selected.id, "custom");
        assert_eq!(selected.model, "my-model");
        assert_eq!(selected.key, "tok-123");
        assert_eq!(selected.base_url.as_deref(), Some("https://gw.local"));

        // Auto-detected custom gateway without --model is marked unconfigured.
        let auto_err =
            select_provider(&CliOptions::default(), &taken, DEFAULT_PROVIDERS).unwrap_err();
        assert!(auto_err.is_unconfigured());
        assert_eq!(auto_err.exit_code(), Some(2));
    }

    #[test]
    fn printable_escapes_ansi_and_bidi_while_keeping_newlines_and_tabs() {
        let raw = "hello\x1b[31mred\n\t\u{202e}rtl";
        assert_eq!(printable(raw), "hello\\u001b[31mred\n\t\\u202ertl");
    }

    #[test]
    fn reporter_deduplicates_growing_status_and_supports_ndjson() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        {
            let mut rep = Reporter::new(false, &mut out, &mut err);
            rep.emit(&CliEvent::Status {
                text: "Thinking".into(),
            });
            rep.emit(&CliEvent::Status {
                text: "Thinking more".into(),
            });
            rep.emit(&CliEvent::Done {
                text: "All set".into(),
            });
        }
        assert_eq!(String::from_utf8(out).unwrap(), "All set\n");
        assert_eq!(String::from_utf8(err).unwrap(), "Thinking\n");

        let mut json_out = Vec::new();
        let mut json_err = Vec::new();
        {
            let mut rep = Reporter::new(true, &mut json_out, &mut json_err);
            rep.emit(&CliEvent::Done { text: "ok".into() });
        }
        assert_eq!(
            String::from_utf8(json_out).unwrap(),
            "{\"type\":\"done\",\"text\":\"ok\"}\n"
        );
        assert!(json_err.is_empty());
    }

    #[test]
    fn interrupt_tracker_requires_second_press_within_two_seconds() {
        let mut tracker = InterruptTracker::new();
        assert_eq!(
            tracker.on_sigint(true, 1000),
            InterruptAction::CancelCurrent
        );
        assert!(!tracker.is_exiting());
        assert_eq!(tracker.on_sigint(true, 2500), InterruptAction::Exit);
        assert!(tracker.is_exiting());
    }

    #[test]
    fn run_cli_handles_help_usage_error_and_unconfigured_local_command() {
        let mut env = BTreeMap::new();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_cli(
            &["--help".into()],
            &mut env,
            &[],
            &mut out,
            &mut err,
            DEFAULT_PROVIDERS,
            |_, _, _, _| unreachable!(),
        );
        assert_eq!(code, 0);
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("Usage: opensky-cli")
        );

        let mut out2 = Vec::new();
        let mut err2 = Vec::new();
        let code2 = run_cli(
            &["--bogus".into()],
            &mut env,
            &[],
            &mut out2,
            &mut err2,
            DEFAULT_PROVIDERS,
            |_, _, _, _| unreachable!(),
        );
        assert_eq!(code2, 2);
        assert!(
            String::from_utf8(err2)
                .unwrap()
                .contains("Run opensky-cli --help for usage.")
        );
    }
}
