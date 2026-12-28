//! Clean-room pure-Rust port of OpenSky's Windows Store/UWP, Start Menu (`.lnk`),
//! and standard system application discovery and safe launcher (`windows-apps.js`).
//!
//! Security & behavioral guarantees:
//! - **Zero `PATH` search**: executables are only resolved from validated fixed Windows
//!   install roots (`ProgramFiles`, `ProgramW6432`, `ProgramFiles(x86)`, `LOCALAPPDATA`,
//!   `SystemRoot`) or exact registered Store/UWP `AppUserModelID`s via `shell:AppsFolder\<id>`.
//! - **Root & traversal hardening**: install roots must begin with an ASCII drive prefix
//!   (`X:\` or `X:/` — rejecting relative paths, drive-relative `C:foo`, and UNC `\\server\share`)
//!   and must never contain `..` traversal components.
//! - **Anti-redirection verification**: candidate executables (and `.lnk` shortcuts) must be
//!   regular files whose canonical OS path (`GetFinalPathNameByHandleW` via `fs::canonicalize`,
//!   normalized without the `\\?\X:\` verbatim drive prefix) matches the expected path
//!   case-insensitively — refusing symlinks, directory junctions, mount points, and `subst` drives.
//! - **Privacy-preserving UWP registration check**: calls `kernel32.dll`'s
//!   `GetPackagesByPackageFamily` as a zero-buffer size query (`ERROR_INSUFFICIENT_BUFFER == 122`
//!   with `count > 0`) to check per-user package registration without enumerating installed apps.
//! - **No-shell detached launch & path-redacted errors**: spawns directly (`shell = false`,
//!   `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`, `Stdio::null()`), tries only the first
//!   verified candidate, returns `None` for Store/handoff apps so `explorer.exe` never receives
//!   subsequent input, and strips local paths/system details from all error messages.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical installed Windows app keys advertised by OpenSky (`windowsApps`), in exact priority order.
pub const WINDOWS_APPS: &[&str] = &[
    "chrome", "edge", "word", "excel", "vscode", "whatsapp", "teams",
];

/// Maximum folder nesting depth scanned inside Start Menu `Programs` directories.
pub const MAX_START_MENU_DEPTH: usize = 4;

/// Maximum number of `.lnk` files inspected during a single Start Menu discovery pass.
pub const MAX_START_MENU_SHORTCUTS: usize = 512;

/// Maximum size in bytes accepted for a `.lnk` binary shortcut file (`256 KiB`).
pub const MAX_LNK_FILE_BYTES: u64 = 256 * 1024;

/// Known shell/script/interpreter binaries never eligible for Start Menu direct app launch.
const BLOCKED_START_MENU_EXECUTABLES: &[&str] = &[
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "wscript.exe",
    "cscript.exe",
    "mshta.exe",
    "rundll32.exe",
    "regsvr32.exe",
    "msiexec.exe",
    "conhost.exe",
];

/// Typed identifier for OpenSky's curated Windows desktop and Store applications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowsAppId {
    Chrome,
    Edge,
    Word,
    Excel,
    VsCode,
    WhatsApp,
    Teams,
}

impl WindowsAppId {
    /// All curated Windows app identifiers in canonical OpenSky order.
    pub const ALL: [Self; 7] = [
        Self::Chrome,
        Self::Edge,
        Self::Word,
        Self::Excel,
        Self::VsCode,
        Self::WhatsApp,
        Self::Teams,
    ];

    /// Canonical lowercase key matching `WINDOWS_APPS`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chrome => "chrome",
            Self::Edge => "edge",
            Self::Word => "word",
            Self::Excel => "excel",
            Self::VsCode => "vscode",
            Self::WhatsApp => "whatsapp",
            Self::Teams => "teams",
        }
    }

    /// Human-facing display label used in OpenSky diagnostics and sanitized errors.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Chrome => "Google Chrome",
            Self::Edge => "Microsoft Edge",
            Self::Word => "Word",
            Self::Excel => "Excel",
            Self::VsCode => "VS Code",
            Self::WhatsApp => "WhatsApp",
            Self::Teams => "Teams",
        }
    }

    /// Parses an exact canonical app key (`"chrome"`, `"vscode"`, `"teams"`, etc.).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "chrome" => Some(Self::Chrome),
            "edge" => Some(Self::Edge),
            "word" => Some(Self::Word),
            "excel" => Some(Self::Excel),
            "vscode" => Some(Self::VsCode),
            "whatsapp" => Some(Self::WhatsApp),
            "teams" => Some(Self::Teams),
            _ => None,
        }
    }

    /// Static specification for this curated application.
    pub const fn spec(self) -> &'static WindowsAppSpec {
        match self {
            Self::Chrome => &CURATED_SPECS[0],
            Self::Edge => &CURATED_SPECS[1],
            Self::Word => &CURATED_SPECS[2],
            Self::Excel => &CURATED_SPECS[3],
            Self::VsCode => &CURATED_SPECS[4],
            Self::WhatsApp => &CURATED_SPECS[5],
            Self::Teams => &CURATED_SPECS[6],
        }
    }
}

/// How a curated Windows application is located and launched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowsAppInstallKind {
    /// Fixed Win32 executable paths under `ProgramFiles` / `ProgramW6432` / `ProgramFiles(x86)`
    /// and an optional per-user fallback under `LOCALAPPDATA`. Launched with zero arguments.
    Win32Executable {
        program_files_paths: &'static [&'static str],
        local_app_data_path: Option<&'static str>,
    },
    /// Packaged Microsoft Store / UWP / MSIX app verified via `GetPackagesByPackageFamily`
    /// and activated via `%SystemRoot%\explorer.exe shell:AppsFolder\<app_user_model_id>`.
    PackagedStoreApp {
        app_user_model_id: &'static str,
        package_family: &'static str,
    },
}

/// Static specification for a curated Windows application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsAppSpec {
    pub id: WindowsAppId,
    pub name: &'static str,
    pub label: &'static str,
    pub kind: WindowsAppInstallKind,
}

const CHROME_REL: &str = "Google/Chrome/Application/chrome.exe";
const CHROME_PATHS: &[&str] = &[CHROME_REL];
const EDGE_PATHS: &[&str] = &["Microsoft/Edge/Application/msedge.exe"];
const WORD_PATHS: &[&str] = &[
    "Microsoft Office/root/Office16/WINWORD.EXE",
    "Microsoft Office/Office16/WINWORD.EXE",
];
const EXCEL_PATHS: &[&str] = &[
    "Microsoft Office/root/Office16/EXCEL.EXE",
    "Microsoft Office/Office16/EXCEL.EXE",
];
const VSCODE_PATHS: &[&str] = &["Microsoft VS Code/Code.exe"];
const VSCODE_USER_REL: &str = "Programs/Microsoft VS Code/Code.exe";

const CURATED_SPECS: [WindowsAppSpec; 7] = [
    WindowsAppSpec {
        id: WindowsAppId::Chrome,
        name: "chrome",
        label: "Google Chrome",
        kind: WindowsAppInstallKind::Win32Executable {
            program_files_paths: CHROME_PATHS,
            local_app_data_path: Some(CHROME_REL),
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::Edge,
        name: "edge",
        label: "Microsoft Edge",
        kind: WindowsAppInstallKind::Win32Executable {
            program_files_paths: EDGE_PATHS,
            local_app_data_path: None,
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::Word,
        name: "word",
        label: "Word",
        kind: WindowsAppInstallKind::Win32Executable {
            program_files_paths: WORD_PATHS,
            local_app_data_path: None,
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::Excel,
        name: "excel",
        label: "Excel",
        kind: WindowsAppInstallKind::Win32Executable {
            program_files_paths: EXCEL_PATHS,
            local_app_data_path: None,
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::VsCode,
        name: "vscode",
        label: "VS Code",
        kind: WindowsAppInstallKind::Win32Executable {
            program_files_paths: VSCODE_PATHS,
            local_app_data_path: Some(VSCODE_USER_REL),
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::WhatsApp,
        name: "whatsapp",
        label: "WhatsApp",
        kind: WindowsAppInstallKind::PackagedStoreApp {
            app_user_model_id: "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
            package_family: "5319275A.WhatsAppDesktop_cv1g1gvanyjgm",
        },
    },
    WindowsAppSpec {
        id: WindowsAppId::Teams,
        name: "teams",
        label: "Teams",
        kind: WindowsAppInstallKind::PackagedStoreApp {
            app_user_model_id: "MSTeams_8wekyb3d8bbwe!MSTeams",
            package_family: "MSTeams_8wekyb3d8bbwe",
        },
    },
];

/// Built-in Windows system utilities and inbox apps supported by OpenSky (`commands.js` / `main.js`),
/// resolved strictly under `%SystemRoot%` without searching `PATH`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsSystemAppSpec {
    pub name: &'static str,
    pub label: &'static str,
    pub system_root_paths: &'static [&'static str],
    pub fixed_arg: Option<&'static str>,
    /// True when the executable delegates to a packaged app or protocol handler (so the spawned
    /// shim basename should NOT be treated as the expected foreground window process).
    pub delegates_handoff: bool,
}

const CALC_PATHS: &[&str] = &["System32/calc.exe"];
const NOTEPAD_PATHS: &[&str] = &["System32/notepad.exe", "notepad.exe"];
const EXPLORER_PATHS: &[&str] = &["explorer.exe"];

/// Built-in Windows inbox tools and protocol-activated apps.
pub const WINDOWS_SYSTEM_APPS: &[WindowsSystemAppSpec] = &[
    WindowsSystemAppSpec {
        name: "calculator",
        label: "Calculator",
        system_root_paths: CALC_PATHS,
        fixed_arg: None,
        // `calc.exe` hands off to packaged `CalculatorApp.exe` (`main.js` line 2348).
        delegates_handoff: true,
    },
    WindowsSystemAppSpec {
        name: "notepad",
        label: "Notepad",
        system_root_paths: NOTEPAD_PATHS,
        fixed_arg: None,
        delegates_handoff: false,
    },
    WindowsSystemAppSpec {
        name: "notes",
        label: "Notes",
        system_root_paths: NOTEPAD_PATHS,
        fixed_arg: None,
        delegates_handoff: false,
    },
    WindowsSystemAppSpec {
        name: "textedit",
        label: "TextEdit",
        system_root_paths: NOTEPAD_PATHS,
        fixed_arg: None,
        delegates_handoff: false,
    },
    WindowsSystemAppSpec {
        name: "files",
        label: "File Explorer",
        system_root_paths: EXPLORER_PATHS,
        fixed_arg: None,
        delegates_handoff: false,
    },
    WindowsSystemAppSpec {
        name: "settings",
        label: "System Settings",
        system_root_paths: EXPLORER_PATHS,
        fixed_arg: Some("ms-settings:"),
        delegates_handoff: true,
    },
    WindowsSystemAppSpec {
        name: "camera",
        label: "Camera",
        system_root_paths: EXPLORER_PATHS,
        fixed_arg: Some("microsoft.windows.camera:"),
        delegates_handoff: true,
    },
    WindowsSystemAppSpec {
        name: "calendar",
        label: "Calendar",
        system_root_paths: EXPLORER_PATHS,
        fixed_arg: Some("outlookcal:"),
        delegates_handoff: true,
    },
];

/// Returns the static curated [`WindowsAppSpec`] for an exact OpenSky app name.
pub fn windows_app_spec(name: &str) -> Option<&'static WindowsAppSpec> {
    WindowsAppId::from_name(name).map(WindowsAppId::spec)
}

/// Returns the static [`WindowsSystemAppSpec`] for a built-in Windows system utility name.
pub fn windows_system_app_spec(name: &str) -> Option<&'static WindowsSystemAppSpec> {
    WINDOWS_SYSTEM_APPS.iter().find(|spec| spec.name == name)
}

/// Sanitized error type returned by Windows app discovery and launching.
///
/// Error strings intentionally omit local user paths and low-level OS error details
/// to match OpenSky's privacy and safety guarantees (`windows-apps.js`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WinAppError {
    #[error("Unsupported app")]
    UnsupportedApp,
    #[error("Could not check whether {label} is installed.")]
    PackageCheckFailed { label: String },
    #[error("{label} was not found in a standard Windows installation.")]
    NotFound { label: String },
    #[error("Could not open {label}.")]
    LaunchFailed { label: String },
}

impl From<WinAppError> for crate::WinError {
    fn from(err: WinAppError) -> Self {
        crate::WinError::Os(err.to_string())
    }
}

/// Origin category for a discovered or resolved Windows application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveredAppSource {
    CuratedWin32,
    CuratedStoreUwp,
    SystemInbox,
    StartMenuShortcut,
}

/// Verified application entry produced by discovery or launch-plan resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredWindowsApp {
    /// Canonical normalized lookup key (e.g. `"chrome"`, `"teams"`, `"obs studio"`).
    pub key: String,
    /// Human-readable application display name (e.g. `"Google Chrome"`, `"Teams"`).
    pub label: String,
    /// How this application was discovered.
    pub source: DiscoveredAppSource,
    /// Verified executable path on a fixed local Windows drive.
    pub executable: String,
    /// Fixed activation arguments (empty for direct Win32 executables;
    /// `["shell:AppsFolder\\<AUMID>"]` or fixed protocol URI for Store/inbox handoffs).
    pub args: Vec<String>,
    /// Expected foreground executable basename (`Some("chrome.exe")`), or `None` when
    /// launched via `explorer.exe` / `calc.exe` handoff where the launcher shim is not
    /// the window that should receive input.
    pub expected_foreground_exe: Option<String>,
}

/// Environment variable lookup abstraction enabling zero-disk deterministic testing.
pub trait EnvLookup {
    fn get_var(&self, key: &str) -> Option<String>;
}

/// Live OS environment variable lookup via [`std::env::var_os`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemEnv;

impl EnvLookup for SystemEnv {
    fn get_var(&self, key: &str) -> Option<String> {
        std::env::var_os(key)?.into_string().ok()
    }
}

impl<T: EnvLookup + ?Sized> EnvLookup for &T {
    fn get_var(&self, key: &str) -> Option<String> {
        (**self).get_var(key)
    }
}

impl EnvLookup for HashMap<&str, &str> {
    fn get_var(&self, key: &str) -> Option<String> {
        if let Some(v) = self.get(key) {
            return Some((*v).to_string());
        }
        self.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| (*v).to_string())
    }
}

impl EnvLookup for HashMap<String, String> {
    fn get_var(&self, key: &str) -> Option<String> {
        if let Some(v) = self.get(key) {
            return Some(v.clone());
        }
        self.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.clone())
    }
}

impl EnvLookup for BTreeMap<&str, &str> {
    fn get_var(&self, key: &str) -> Option<String> {
        if let Some(v) = self.get(key) {
            return Some((*v).to_string());
        }
        self.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| (*v).to_string())
    }
}

impl EnvLookup for BTreeMap<String, String> {
    fn get_var(&self, key: &str) -> Option<String> {
        if let Some(v) = self.get(key) {
            return Some(v.clone());
        }
        self.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.clone())
    }
}

impl EnvLookup for [(&str, &str)] {
    fn get_var(&self, key: &str) -> Option<String> {
        self.iter()
            .find(|(k, _)| *k == key)
            .or_else(|| self.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)))
            .map(|(_, v)| (*v).to_string())
    }
}

/// Configurable dependencies for Windows app discovery and launching (`{ env, exists, installed, run }`).
pub struct WinAppOptions<E, FExists, FInstalled, FRun> {
    pub env: E,
    pub exists: FExists,
    pub installed: FInstalled,
    pub run: FRun,
}

impl
    WinAppOptions<
        SystemEnv,
        fn(&str) -> bool,
        fn(&str) -> Result<bool, String>,
        fn(&str, &[String]) -> Result<(), String>,
    >
{
    /// Production runtime options backed by live Windows environment variables,
    /// anti-redirection file checks, `GetPackagesByPackageFamily`, and detached spawning.
    pub fn system() -> Self {
        Self {
            env: SystemEnv,
            exists: is_unredirected_file,
            installed: is_uwp_package_registered,
            run: spawn_detached_process,
        }
    }
}

impl<E, FExists, FInstalled, FRun> WinAppOptions<E, FExists, FInstalled, FRun> {
    /// Replaces the environment lookup provider.
    pub fn with_env<E2>(self, env: E2) -> WinAppOptions<E2, FExists, FInstalled, FRun> {
        WinAppOptions {
            env,
            exists: self.exists,
            installed: self.installed,
            run: self.run,
        }
    }

    /// Replaces the file-existence / anti-redirection check predicate.
    pub fn with_exists<FExists2>(
        self,
        exists: FExists2,
    ) -> WinAppOptions<E, FExists2, FInstalled, FRun>
    where
        FExists2: FnMut(&str) -> bool,
    {
        WinAppOptions {
            env: self.env,
            exists,
            installed: self.installed,
            run: self.run,
        }
    }

    /// Replaces the UWP package-family registration check callback.
    pub fn with_installed<FInstalled2>(
        self,
        installed: FInstalled2,
    ) -> WinAppOptions<E, FExists, FInstalled2, FRun>
    where
        FInstalled2: FnMut(&str) -> Result<bool, String>,
    {
        WinAppOptions {
            env: self.env,
            exists: self.exists,
            installed,
            run: self.run,
        }
    }

    /// Replaces the process runner callback.
    pub fn with_run<FRun2>(self, run: FRun2) -> WinAppOptions<E, FExists, FInstalled, FRun2>
    where
        FRun2: FnMut(&str, &[String]) -> Result<(), String>,
    {
        WinAppOptions {
            env: self.env,
            exists: self.exists,
            installed: self.installed,
            run,
        }
    }
}

/// Validates that `root` is an anchored local Windows drive directory (`^[A-Za-z]:[\\/]`)
/// with zero `..` traversal components and zero NUL bytes.
///
/// Rejects empty strings, relative paths (`"relative"`), drive-relative paths (`"C:relative"`),
/// UNC shares (`"\\\\server\\share"`), verbatim device prefixes (`"\\\\?\\..."`), and parent
/// traversals (`"D:\\Apps\\.."`).
pub fn is_safe_install_root(root: &str) -> bool {
    let bytes = root.as_bytes();
    if bytes.len() < 3 || root.contains('\0') {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic()
        || bytes[1] != b':'
        || (bytes[2] != b'\\' && bytes[2] != b'/')
    {
        return false;
    }
    !root.split(['\\', '/']).any(|seg| seg == "..")
}

/// Validates that a relative path under an install root is non-empty, contains no drive/UNC prefix,
/// and contains no `.` or `..` traversal segments.
pub fn is_safe_relative_subpath(relative: &str) -> bool {
    if relative.is_empty()
        || relative.contains('\0')
        || relative.contains(':')
        || relative.starts_with('\\')
        || relative.starts_with('/')
    {
        return false;
    }
    !relative
        .split(['\\', '/'])
        .any(|seg| seg.is_empty() || seg == "." || seg == "..")
}

/// Joins a Windows root and relative path using canonical `\` separators (`path.win32.join` subset
/// for safe non-traversing relative paths).
pub fn win32_join(root: &str, relative: &str) -> String {
    let mut out = String::with_capacity(root.len() + 1 + relative.len());
    for ch in root.chars() {
        out.push(if ch == '/' { '\\' } else { ch });
    }
    while out.len() > 3 && out.ends_with('\\') {
        out.pop();
    }
    if !out.ends_with('\\') {
        out.push('\\');
    }
    let rel_trimmed = relative.trim_start_matches(['\\', '/']);
    let mut prev_sep = true;
    for ch in rel_trimmed.chars() {
        let mapped = if ch == '/' { '\\' } else { ch };
        if mapped == '\\' {
            if !prev_sep {
                out.push('\\');
            }
            prev_sep = true;
        } else {
            out.push(mapped);
            prev_sep = false;
        }
    }
    out
}

/// Extracts the trailing filename component after the last `\` or `/` (`path.win32.basename`).
pub fn win32_basename(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['\\', '/']);
    match trimmed.rfind(['\\', '/']) {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    }
}

/// Strips Windows `\\?\` verbatim prefix ONLY when followed by a local drive root (`X:\`),
/// leaving `\\?\UNC\...` or `\\?\Volume{...}` intact so redirected network/volume targets
/// never compare equal to local drive paths.
pub fn strip_win32_verbatim_drive_prefix(path: &str) -> &str {
    let bytes = path.as_bytes();
    if bytes.len() >= 7
        && &bytes[0..4] == b"\\\\?\\"
        && bytes[4].is_ascii_alphabetic()
        && bytes[5] == b':'
        && (bytes[6] == b'\\' || bytes[6] == b'/')
    {
        &path[4..]
    } else {
        path
    }
}

/// Normalizes path separators to Windows `\` and lowercases for canonical path comparison.
fn normalize_win32_path_for_eq(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for c in path.chars() {
        if c == '/' {
            out.push('\\');
        } else if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out
}

/// Compares two Windows paths case-insensitively with `/` normalized to `\`,
/// using a zero-allocation ASCII fast path.
fn win32_paths_eq(a: &str, b: &str) -> bool {
    if a.is_ascii() && b.is_ascii() {
        return a.len() == b.len()
            && a.bytes().zip(b.bytes()).all(|(x, y)| {
                let nx = if x == b'/' {
                    b'\\'
                } else {
                    x.to_ascii_lowercase()
                };
                let ny = if y == b'/' {
                    b'\\'
                } else {
                    y.to_ascii_lowercase()
                };
                nx == ny
            });
    }
    normalize_win32_path_for_eq(a) == normalize_win32_path_for_eq(b)
}

/// Checks that `file` exists as a regular file AND is not redirected elsewhere via symlink,
/// directory junction, mount point, or substituted drive (`windows-apps.js` `isFile`).
pub fn is_unredirected_file(file: &str) -> bool {
    if file.is_empty() || file.contains('\0') {
        return false;
    }
    let Ok(sym_meta) = fs::symlink_metadata(file) else {
        return false;
    };
    if sym_meta.file_type().is_symlink() || !sym_meta.file_type().is_file() {
        return false;
    }
    let Ok(canonical) = fs::canonicalize(file) else {
        return false;
    };
    let Some(canonical_str) = canonical.to_str() else {
        return false;
    };
    let stripped = strip_win32_verbatim_drive_prefix(canonical_str);
    win32_paths_eq(stripped, file)
}

/// Checks whether a Microsoft Store / UWP / MSIX package family is registered for the current
/// Windows user using a zero-buffer `GetPackagesByPackageFamily` size query (`kernel32.dll`).
///
/// Mirrors OpenSky's `registered(family)`: checks `result == ERROR_INSUFFICIENT_BUFFER (122)`
/// and `count > 0`, avoiding enumerating the user's installed packages.
pub fn is_uwp_package_registered(package_family: &str) -> Result<bool, String> {
    if package_family.is_empty() || package_family.contains('\0') {
        return Ok(false);
    }
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetPackagesByPackageFamily(
                package_family_name: *const u16,
                count: *mut u32,
                package_full_names: *mut *mut u16,
                buffer_length: *mut u32,
                buffer: *mut u16,
            ) -> u32;
        }

        let wide: Vec<u16> = package_family
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut count: u32 = 0;
        let mut buffer_length: u32 = 0;
        let code = unsafe {
            GetPackagesByPackageFamily(
                wide.as_ptr(),
                &mut count,
                std::ptr::null_mut(),
                &mut buffer_length,
                std::ptr::null_mut(),
            )
        };
        if code == ERROR_INSUFFICIENT_BUFFER.0 {
            Ok(count > 0)
        } else if code == ERROR_SUCCESS.0 || code == 87 {
            // ERROR_SUCCESS (0) = 0 matching packages; ERROR_INVALID_PARAMETER (87) = malformed family.
            Ok(false)
        } else {
            Err("package registration query failed".to_string())
        }
    }
    #[cfg(not(windows))]
    {
        let _ = package_family;
        Ok(false)
    }
}

/// Spawns `file` directly with `args` (`shell = false`, detached, `Stdio::null()`).
///
/// Any underlying OS error is intentionally discarded so user installation paths cannot leak.
pub fn spawn_detached_process(file: &str, args: &[String]) -> Result<(), String> {
    if file.is_empty() || file.contains('\0') || args.iter().any(|a| a.contains('\0')) {
        return Err("invalid launch parameters".to_string());
    }
    let mut cmd = Command::new(file);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows::Win32::System::Threading::{CREATE_NEW_PROCESS_GROUP, DETACHED_PROCESS};
        cmd.creation_flags((DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP).0);
    }

    let _child = cmd
        .spawn()
        .map_err(|_| "process spawn failed".to_string())?;
    Ok(())
}

fn push_validated_candidate(candidates: &mut Vec<String>, root: Option<&str>, relative: &str) {
    let Some(root_val) = root else {
        return;
    };
    if is_safe_install_root(root_val) && is_safe_relative_subpath(relative) {
        candidates.push(win32_join(root_val, relative));
    }
}

fn unique_program_files_roots<E: EnvLookup>(env: &E) -> Vec<String> {
    let mut roots: Vec<String> = Vec::with_capacity(3);
    for key in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(val) = env.get_var(key)
            && !roots.contains(&val)
        {
            roots.push(val);
        }
    }
    roots
}

/// Resolves a curated OpenSky Windows application (`WINDOWS_APPS`) to its verified launch plan
/// without spawning a process.
pub fn resolve_windows_app_with<E, FExists, FInstalled>(
    name: &str,
    env: &E,
    exists: &mut FExists,
    installed: &mut FInstalled,
) -> Result<DiscoveredWindowsApp, WinAppError>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
    FInstalled: FnMut(&str) -> Result<bool, String>,
{
    let Some(spec) = windows_app_spec(name) else {
        return Err(WinAppError::UnsupportedApp);
    };

    let mut candidates = Vec::new();
    let mut args = Vec::new();
    let source;
    let is_store_app;

    match spec.kind {
        WindowsAppInstallKind::PackagedStoreApp {
            app_user_model_id,
            package_family,
        } => {
            is_store_app = true;
            source = DiscoveredAppSource::CuratedStoreUwp;
            let is_reg =
                installed(package_family).map_err(|_| WinAppError::PackageCheckFailed {
                    label: spec.label.to_string(),
                })?;
            if is_reg {
                push_validated_candidate(
                    &mut candidates,
                    env.get_var("SystemRoot").as_deref(),
                    "explorer.exe",
                );
                args.push(format!("shell:AppsFolder\\{app_user_model_id}"));
            }
        }
        WindowsAppInstallKind::Win32Executable {
            program_files_paths,
            local_app_data_path,
        } => {
            is_store_app = false;
            source = DiscoveredAppSource::CuratedWin32;
            for root in unique_program_files_roots(env) {
                for rel in program_files_paths {
                    push_validated_candidate(&mut candidates, Some(&root), rel);
                }
            }
            if let Some(user_rel) = local_app_data_path {
                push_validated_candidate(
                    &mut candidates,
                    env.get_var("LOCALAPPDATA").as_deref(),
                    user_rel,
                );
            }
        }
    }

    let Some(executable) = candidates.into_iter().find(|c| exists(c)) else {
        return Err(WinAppError::NotFound {
            label: spec.label.to_string(),
        });
    };

    let expected_foreground_exe = if is_store_app {
        None
    } else {
        Some(win32_basename(&executable).to_string())
    };

    Ok(DiscoveredWindowsApp {
        key: spec.name.to_string(),
        label: spec.label.to_string(),
        source,
        executable,
        args,
        expected_foreground_exe,
    })
}

/// Launches a curated OpenSky Windows application (`"chrome"`, `"edge"`, `"word"`, `"excel"`,
/// `"vscode"`, `"whatsapp"`, `"teams"`) using live Windows system settings.
///
/// Returns `Ok(Some(exe_basename))` for direct Win32 applications (e.g. `Some("chrome.exe")`),
/// or `Ok(None)` for Store/UWP applications launched via `explorer.exe` so Explorer is never
/// mistaken for the target foreground window.
pub fn open_windows_app(name: &str) -> Result<Option<String>, WinAppError> {
    let mut opts = WinAppOptions::system();
    open_windows_app_with(name, &mut opts)
}

/// Testable dependency-injected version of [`open_windows_app`] (`openWindowsApp(name, options)`).
pub fn open_windows_app_with<E, FExists, FInstalled, FRun>(
    name: &str,
    opts: &mut WinAppOptions<E, FExists, FInstalled, FRun>,
) -> Result<Option<String>, WinAppError>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
    FInstalled: FnMut(&str) -> Result<bool, String>,
    FRun: FnMut(&str, &[String]) -> Result<(), String>,
{
    let plan = resolve_windows_app_with(name, &opts.env, &mut opts.exists, &mut opts.installed)?;
    if (opts.run)(&plan.executable, &plan.args).is_err() {
        return Err(WinAppError::LaunchFailed { label: plan.label });
    }
    Ok(plan.expected_foreground_exe)
}

/// Discovers all currently installed curated Windows applications from [`WINDOWS_APPS`]
/// without launching them.
pub fn discover_installed_windows_apps() -> Vec<DiscoveredWindowsApp> {
    let mut opts = WinAppOptions::system();
    discover_installed_windows_apps_with(&opts.env, &mut opts.exists, &mut opts.installed)
}

/// Testable dependency-injected version of [`discover_installed_windows_apps`].
pub fn discover_installed_windows_apps_with<E, FExists, FInstalled>(
    env: &E,
    exists: &mut FExists,
    installed: &mut FInstalled,
) -> Vec<DiscoveredWindowsApp>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
    FInstalled: FnMut(&str) -> Result<bool, String>,
{
    let mut out = Vec::with_capacity(WINDOWS_APPS.len());
    for &name in WINDOWS_APPS {
        if let Ok(found) = resolve_windows_app_with(name, env, exists, installed) {
            out.push(found);
        }
    }
    out
}

/// Resolves a built-in Windows system utility (`calculator`, `notepad`, `files`, `settings`,
/// `camera`, `calendar`) strictly under `%SystemRoot%` (never via `PATH`).
pub fn resolve_windows_system_app_with<E, FExists>(
    name: &str,
    env: &E,
    exists: &mut FExists,
) -> Result<DiscoveredWindowsApp, WinAppError>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
{
    let Some(spec) = windows_system_app_spec(name) else {
        return Err(WinAppError::UnsupportedApp);
    };
    let mut candidates = Vec::with_capacity(spec.system_root_paths.len());
    let sys_root = env.get_var("SystemRoot");
    for rel in spec.system_root_paths {
        push_validated_candidate(&mut candidates, sys_root.as_deref(), rel);
    }
    let Some(executable) = candidates.into_iter().find(|c| exists(c)) else {
        return Err(WinAppError::NotFound {
            label: spec.label.to_string(),
        });
    };
    let args = spec
        .fixed_arg
        .map(|arg| vec![arg.to_string()])
        .unwrap_or_default();
    let expected_foreground_exe = if spec.delegates_handoff {
        None
    } else {
        Some(win32_basename(&executable).to_string())
    };
    Ok(DiscoveredWindowsApp {
        key: spec.name.to_string(),
        label: spec.label.to_string(),
        source: DiscoveredAppSource::SystemInbox,
        executable,
        args,
        expected_foreground_exe,
    })
}

/// Normalizes spoken or model-proposed application names onto OpenSky's canonical keys
/// (`commands.js` `appName(text)`).
///
/// Collapses whitespace, lowercases, strips a trailing `.app` suffix, and maps common aliases
/// (`"Google Chrome"` -> `"chrome"`, `"Visual Studio Code"` / `"VS Code"` -> `"vscode"`, etc.).
pub fn normalize_app_name(raw: &str) -> String {
    let mut collapsed = String::with_capacity(raw.len());
    for word in raw.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        for c in word.chars() {
            if c.is_ascii() {
                collapsed.push(c.to_ascii_lowercase());
            } else {
                collapsed.extend(c.to_lowercase());
            }
        }
    }
    if collapsed.ends_with(".app") {
        collapsed.truncate(collapsed.len() - 4);
    }
    match collapsed.as_str() {
        "safari" | "web browser" | "default browser" => "browser".to_string(),
        "google chrome" => "chrome".to_string(),
        "microsoft edge" => "edge".to_string(),
        "microsoft word" => "word".to_string(),
        "microsoft excel" => "excel".to_string(),
        "microsoft teams" => "teams".to_string(),
        "visual studio code" | "vs code" => "vscode".to_string(),
        "finder" | "file explorer" => "files".to_string(),
        "system settings" | "system preferences" => "settings".to_string(),
        "photo booth" => "camera".to_string(),
        "apple music" => "music".to_string(),
        _ => collapsed,
    }
}

/// Strips spoken assistant greetings and politeness wrappers (`commands.js` `spoken(input)`).
fn normalize_spoken_open_utterance(input: &str) -> String {
    let trimmed = input
        .trim()
        .trim_end_matches(['.', '!', '?', '\u{3002}', '\u{FF01}', '\u{FF1F}'])
        .trim();
    let mut collapsed = String::with_capacity(trimmed.len());
    for word in trimmed.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        for c in word.chars() {
            if c.is_ascii() {
                collapsed.push(c.to_ascii_lowercase());
            } else {
                collapsed.extend(c.to_lowercase());
            }
        }
    }

    let mut rest = collapsed.as_str();
    for prefix in [
        "hey, open sky, ",
        "hey, open sky. ",
        "hey, open sky! ",
        "hey, open sky ",
        "hey open sky, ",
        "hey open sky. ",
        "hey open sky! ",
        "hey open sky ",
        "hey, opensky, ",
        "hey, opensky. ",
        "hey, opensky! ",
        "hey, opensky ",
        "hey opensky, ",
        "hey opensky. ",
        "hey opensky! ",
        "hey opensky ",
        "open sky, ",
        "open sky. ",
        "open sky! ",
        "open sky ",
        "opensky, ",
        "opensky. ",
        "opensky! ",
        "opensky ",
        "hey, skystrike, ",
        "hey, skystrike. ",
        "hey, skystrike! ",
        "hey, skystrike ",
        "hey skystrike, ",
        "hey skystrike. ",
        "hey skystrike! ",
        "hey skystrike ",
        "skystrike, ",
        "skystrike. ",
        "skystrike! ",
        "skystrike ",
    ] {
        if let Some(after) = rest.strip_prefix(prefix) {
            rest = after.trim_start();
            break;
        }
    }

    for polite in [
        "please, can you ",
        "please can you ",
        "please, could you ",
        "please could you ",
        "can you ",
        "could you ",
        "please, ",
        "please ",
    ] {
        if let Some(after) = rest.strip_prefix(polite) {
            rest = after.trim_start();
            break;
        }
    }

    if let Some(before) = rest.strip_suffix(", please") {
        rest = before.trim_end();
    } else if let Some(before) = rest.strip_suffix(" please") {
        rest = before.trim_end();
    }

    if rest.len() == collapsed.len() {
        collapsed
    } else {
        rest.to_string()
    }
}

/// Parses a spoken `"open ..."` command into a canonical Windows app key (`WINDOWS_APPS` or
/// [`WINDOWS_SYSTEM_APPS`]), enforcing OpenSky's strict `[a-z ]+` grammar so paths, flags,
/// URLs, `.exe` suffixes, `shell:AppsFolder`, and chained `"and ..."` instructions are rejected.
pub fn parse_spoken_open_windows_app(utterance: &str) -> Option<&'static str> {
    let spoken = normalize_spoken_open_utterance(utterance);
    let mut body = spoken.strip_prefix("open ")?;
    if let Some(after_up) = body.strip_prefix("up ") {
        body = after_up;
    }
    if let Some(after_my) = body.strip_prefix("my ") {
        body = after_my;
    } else if let Some(after_the) = body.strip_prefix("the ") {
        body = after_the;
    }

    // Reject explicit folder requests (`"open my pictures folder"`).
    if body.ends_with(" folder") || body == "folder" {
        return None;
    }
    if let Some(without_app) = body.strip_suffix(" app") {
        body = without_app;
    }

    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_lowercase() || b == b' ') {
        return None;
    }

    // Reject chained voice instructions like `"open word and type hello"`.
    if body.split(' ').any(|w| w == "and" || w == "then") {
        return None;
    }

    let normalized = normalize_app_name(body);
    if let Some(spec) = windows_app_spec(&normalized) {
        return Some(spec.name);
    }
    if let Some(sys) = windows_system_app_spec(&normalized) {
        return Some(sys.name);
    }
    None
}

// ============================================================================
// Pure-Rust [MS-SHLLINK] (.lnk) Binary Parser & Safe Start Menu Discovery
// ============================================================================

/// Expected 16-byte `LinkCLSID` (`00021401-0000-0000-C000-000000000046`) in `[MS-SHLLINK]`.
const LNK_HEADER_CLSID: [u8; 16] = [
    0x01, 0x14, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];

const LNK_HEADER_SIZE: usize = 0x4C;
const LNK_FLAG_HAS_TARGET_ID_LIST: u32 = 1 << 0;
const LNK_FLAG_HAS_LINK_INFO: u32 = 1 << 1;
const LNK_FLAG_HAS_NAME: u32 = 1 << 2;
const LNK_FLAG_HAS_RELATIVE_PATH: u32 = 1 << 3;
const LNK_FLAG_HAS_WORKING_DIR: u32 = 1 << 4;
const LNK_FLAG_HAS_ARGUMENTS: u32 = 1 << 5;
const LNK_FLAG_HAS_ICON_LOCATION: u32 = 1 << 6;
const LNK_FLAG_IS_UNICODE: u32 = 1 << 7;
const LNK_FILE_ATTR_DIRECTORY: u32 = 0x0000_0010;
const LNK_EXTRA_ENV_VAR_SIG: u32 = 0xA000_0001;

/// Structural parse errors when reading a binary Windows Shell Link (`.lnk`) file.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LnkParseError {
    #[error("shortcut header is truncated or malformed")]
    InvalidHeader,
    #[error("shortcut section exceeds file bounds")]
    TruncatedSection,
    #[error("shortcut string contains invalid UTF-16 encoding")]
    InvalidEncoding,
}

/// Parsed fields extracted from a binary `[MS-SHLLINK]` Windows `.lnk` file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedShortcut {
    /// Local volume target path from `LinkInfo` (`LocalBasePath` + `CommonPathSuffix`).
    pub target_path: Option<String>,
    /// Unexpanded target template from `EnvironmentVariableDataBlock` (`0xA0000001`), if present.
    pub env_target_path: Option<String>,
    /// Command-line arguments stored in `StringData` (`COMMAND_LINE_ARGUMENTS`).
    pub arguments: Option<String>,
    /// Working directory stored in `StringData` (`WORKING_DIR`).
    pub working_dir: Option<String>,
    /// Optional shortcut description (`NAME_STRING`).
    pub description: Option<String>,
    /// True if `FileAttributes` marks the target as `FILE_ATTRIBUTE_DIRECTORY`.
    pub is_directory: bool,
    /// True if `LinkInfo` points to a network share (`CommonNetworkRelativeLink`) without a local volume.
    pub is_network_target: bool,
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let slice = buf.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let slice = buf.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_nul_utf16le(buf: &[u8], offset: usize) -> Result<Option<String>, LnkParseError> {
    let Some(tail) = buf.get(offset..) else {
        return Ok(None);
    };
    let pairs = tail.as_chunks::<2>().0;
    let count = pairs
        .iter()
        .position(|&p| p == [0, 0])
        .unwrap_or(pairs.len());
    if count == 0 {
        return Ok(None);
    }
    let mut units = Vec::with_capacity(count);
    for &pair in &pairs[..count] {
        units.push(u16::from_le_bytes(pair));
    }
    String::from_utf16(&units)
        .map(Some)
        .map_err(|_| LnkParseError::InvalidEncoding)
}

fn read_nul_ansi(buf: &[u8], offset: usize) -> Option<String> {
    let tail = buf.get(offset..)?;
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    if end == 0 {
        return None;
    }
    let slice = &tail[..end];
    match std::str::from_utf8(slice) {
        Ok(s) => Some(s.to_string()),
        Err(_) => Some(slice.iter().map(|&b| b as char).collect()),
    }
}

fn combine_lnk_base_and_suffix(base: &str, suffix: Option<&str>) -> String {
    let Some(sfx) = suffix.filter(|s| !s.is_empty()) else {
        return base.to_string();
    };
    if base.ends_with('\\') || base.ends_with('/') || sfx.starts_with('\\') || sfx.starts_with('/')
    {
        format!("{base}{sfx}")
    } else {
        format!("{base}\\{sfx}")
    }
}

fn read_lnk_counted_string(
    bytes: &[u8],
    cursor: &mut usize,
    is_unicode: bool,
) -> Result<String, LnkParseError> {
    let char_count = read_u16_le(bytes, *cursor).ok_or(LnkParseError::TruncatedSection)? as usize;
    *cursor += 2;
    if is_unicode {
        let byte_len = char_count
            .checked_mul(2)
            .ok_or(LnkParseError::TruncatedSection)?;
        let end = cursor
            .checked_add(byte_len)
            .ok_or(LnkParseError::TruncatedSection)?;
        let raw = bytes
            .get(*cursor..end)
            .ok_or(LnkParseError::TruncatedSection)?;
        let mut units = Vec::with_capacity(char_count);
        for pair in raw.as_chunks::<2>().0 {
            units.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        *cursor = end;
        String::from_utf16(&units).map_err(|_| LnkParseError::InvalidEncoding)
    } else {
        let end = cursor
            .checked_add(char_count)
            .ok_or(LnkParseError::TruncatedSection)?;
        let raw = bytes
            .get(*cursor..end)
            .ok_or(LnkParseError::TruncatedSection)?;
        *cursor = end;
        Ok(match std::str::from_utf8(raw) {
            Ok(s) => s.to_string(),
            Err(_) => raw.iter().map(|&b| b as char).collect(),
        })
    }
}

fn skip_lnk_counted_string(
    bytes: &[u8],
    cursor: &mut usize,
    is_unicode: bool,
) -> Result<(), LnkParseError> {
    let char_count = read_u16_le(bytes, *cursor).ok_or(LnkParseError::TruncatedSection)? as usize;
    *cursor += 2;
    if is_unicode {
        let byte_len = char_count
            .checked_mul(2)
            .ok_or(LnkParseError::TruncatedSection)?;
        let end = cursor
            .checked_add(byte_len)
            .ok_or(LnkParseError::TruncatedSection)?;
        let raw = bytes
            .get(*cursor..end)
            .ok_or(LnkParseError::TruncatedSection)?;
        for decoded in std::char::decode_utf16(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair)),
        ) {
            if decoded.is_err() {
                return Err(LnkParseError::InvalidEncoding);
            }
        }
        *cursor = end;
        Ok(())
    } else {
        let end = cursor
            .checked_add(char_count)
            .ok_or(LnkParseError::TruncatedSection)?;
        if end > bytes.len() {
            return Err(LnkParseError::TruncatedSection);
        }
        *cursor = end;
        Ok(())
    }
}

/// Parses a binary Windows `.lnk` payload (`[MS-SHLLINK]`) in pure safe Rust without COM,
/// avoiding MSI self-repair popups and network timeouts.
pub fn parse_lnk_bytes(bytes: &[u8]) -> Result<ParsedShortcut, LnkParseError> {
    if bytes.len() < LNK_HEADER_SIZE {
        return Err(LnkParseError::InvalidHeader);
    }
    let header_size = read_u32_le(bytes, 0).ok_or(LnkParseError::InvalidHeader)? as usize;
    if header_size != LNK_HEADER_SIZE || bytes[4..20] != LNK_HEADER_CLSID {
        return Err(LnkParseError::InvalidHeader);
    }

    let link_flags = read_u32_le(bytes, 20).ok_or(LnkParseError::InvalidHeader)?;
    let file_attrs = read_u32_le(bytes, 24).ok_or(LnkParseError::InvalidHeader)?;

    let mut out = ParsedShortcut {
        is_directory: (file_attrs & LNK_FILE_ATTR_DIRECTORY) != 0,
        ..Default::default()
    };

    let mut cursor = LNK_HEADER_SIZE;

    if (link_flags & LNK_FLAG_HAS_TARGET_ID_LIST) != 0 {
        let id_list_size =
            read_u16_le(bytes, cursor).ok_or(LnkParseError::TruncatedSection)? as usize;
        cursor = cursor
            .checked_add(2)
            .and_then(|c| c.checked_add(id_list_size))
            .ok_or(LnkParseError::TruncatedSection)?;
        if cursor > bytes.len() {
            return Err(LnkParseError::TruncatedSection);
        }
    }

    if (link_flags & LNK_FLAG_HAS_LINK_INFO) != 0 {
        let info_size = read_u32_le(bytes, cursor).ok_or(LnkParseError::TruncatedSection)? as usize;
        let info_end = cursor
            .checked_add(info_size)
            .ok_or(LnkParseError::TruncatedSection)?;
        if info_size < 28 || info_end > bytes.len() {
            return Err(LnkParseError::TruncatedSection);
        }
        let info = &bytes[cursor..info_end];
        let info_header_size =
            read_u32_le(info, 4).ok_or(LnkParseError::TruncatedSection)? as usize;
        if info_header_size < 28 || info_header_size > info_size {
            return Err(LnkParseError::TruncatedSection);
        }
        let info_flags = read_u32_le(info, 8).ok_or(LnkParseError::TruncatedSection)?;
        let has_local_vol = (info_flags & 0x01) != 0;
        let has_network_link = (info_flags & 0x02) != 0;

        if has_network_link && !has_local_vol {
            out.is_network_target = true;
        }
        if has_local_vol {
            if info_header_size >= 36 {
                let base_u = read_u32_le(info, 28).unwrap_or(0) as usize;
                let sfx_u = read_u32_le(info, 32).unwrap_or(0) as usize;
                if base_u > 0
                    && base_u < info_size
                    && let Some(base) = read_nul_utf16le(info, base_u)?
                {
                    let suffix = if sfx_u > 0 && sfx_u < info_size {
                        read_nul_utf16le(info, sfx_u)?
                    } else {
                        None
                    };
                    out.target_path = Some(combine_lnk_base_and_suffix(&base, suffix.as_deref()));
                }
            }
            if out.target_path.is_none() {
                let base_a = read_u32_le(info, 16).unwrap_or(0) as usize;
                let sfx_a = read_u32_le(info, 24).unwrap_or(0) as usize;
                if base_a > 0
                    && base_a < info_size
                    && let Some(base) = read_nul_ansi(info, base_a)
                {
                    let suffix = if sfx_a > 0 && sfx_a < info_size {
                        read_nul_ansi(info, sfx_a)
                    } else {
                        None
                    };
                    out.target_path = Some(combine_lnk_base_and_suffix(&base, suffix.as_deref()));
                }
            }
        }

        cursor = info_end;
    }

    let is_unicode = (link_flags & LNK_FLAG_IS_UNICODE) != 0;

    if (link_flags & LNK_FLAG_HAS_NAME) != 0 {
        out.description = Some(read_lnk_counted_string(bytes, &mut cursor, is_unicode)?);
    }
    if (link_flags & LNK_FLAG_HAS_RELATIVE_PATH) != 0 {
        skip_lnk_counted_string(bytes, &mut cursor, is_unicode)?;
    }
    if (link_flags & LNK_FLAG_HAS_WORKING_DIR) != 0 {
        out.working_dir = Some(read_lnk_counted_string(bytes, &mut cursor, is_unicode)?);
    }
    if (link_flags & LNK_FLAG_HAS_ARGUMENTS) != 0 {
        out.arguments = Some(read_lnk_counted_string(bytes, &mut cursor, is_unicode)?);
    }
    if (link_flags & LNK_FLAG_HAS_ICON_LOCATION) != 0 {
        skip_lnk_counted_string(bytes, &mut cursor, is_unicode)?;
    }

    // Optional ExtraData blocks until TerminalBlock (`block_size < 4`).
    while cursor + 4 <= bytes.len() {
        let Some(block_size) = read_u32_le(bytes, cursor).map(|v| v as usize) else {
            break;
        };
        if block_size < 4 {
            break;
        }
        let Some(block_end) = cursor.checked_add(block_size) else {
            break;
        };
        if block_size < 8 || block_end > bytes.len() {
            break;
        }
        let sig = read_u32_le(bytes, cursor + 4).unwrap_or(0);
        if sig == LNK_EXTRA_ENV_VAR_SIG && block_size >= 788 {
            let unicode_target = read_nul_utf16le(&bytes[cursor + 268..cursor + 788], 0)?;
            out.env_target_path =
                unicode_target.or_else(|| read_nul_ansi(&bytes[cursor + 8..cursor + 268], 0));
        }
        cursor = block_end;
    }

    Ok(out)
}

/// Expands a leading `%VAR%\...` placeholder ONLY when `VAR` is one of the trusted Windows
/// installation root environment variables (`ProgramFiles`, `ProgramW6432`, `ProgramFiles(x86)`,
/// `LOCALAPPDATA`, `SystemRoot`, `windir`).
fn expand_trusted_env_prefix<E: EnvLookup>(raw_path: &str, env: &E) -> Option<String> {
    let rest = raw_path.strip_prefix('%')?;
    let end_pct = rest.find('%')?;
    let var_name = &rest[..end_pct];
    let after_pct = &rest[end_pct + 1..];
    let lookup_key = if var_name.eq_ignore_ascii_case("windir") {
        "SystemRoot"
    } else if [
        "ProgramFiles",
        "ProgramW6432",
        "ProgramFiles(x86)",
        "LOCALAPPDATA",
        "SystemRoot",
    ]
    .iter()
    .any(|trusted| trusted.eq_ignore_ascii_case(var_name))
    {
        var_name
    } else {
        return None;
    };

    let root = env.get_var(lookup_key)?;
    if !is_safe_install_root(&root) {
        return None;
    }
    let relative = after_pct.strip_prefix(['\\', '/'])?;
    if !is_safe_relative_subpath(relative) {
        return None;
    }
    Some(win32_join(&root, relative))
}

fn collect_trusted_install_root_prefixes<E: EnvLookup>(env: &E) -> Vec<String> {
    let mut prefixes = Vec::with_capacity(5);
    for key in [
        "ProgramFiles",
        "ProgramW6432",
        "ProgramFiles(x86)",
        "LOCALAPPDATA",
        "SystemRoot",
    ] {
        let Some(root) = env.get_var(key) else {
            continue;
        };
        if !is_safe_install_root(&root) {
            continue;
        }
        let mut prefix = normalize_win32_path_for_eq(&root);
        if !prefix.ends_with('\\') {
            prefix.push('\\');
        }
        if !prefixes.contains(&prefix) {
            prefixes.push(prefix);
        }
    }
    prefixes
}

fn is_under_trusted_root_prefixes(target: &str, prefixes: &[String]) -> bool {
    if !is_safe_install_root(target) {
        return false;
    }
    let normalized_target = normalize_win32_path_for_eq(target);
    prefixes.iter().any(|prefix| {
        normalized_target
            .strip_prefix(prefix.as_str())
            .is_some_and(is_safe_relative_subpath)
    })
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn ends_with_ignore_ascii_case(s: &str, suffix: &str) -> bool {
    s.len()
        .checked_sub(suffix.len())
        .and_then(|start| s.get(start..))
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

fn looks_like_uninstaller_name(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.eq_ignore_ascii_case("uninstall")
        || starts_with_ignore_ascii_case(trimmed, "uninstall ")
        || ends_with_ignore_ascii_case(trimmed, " uninstall")
        || starts_with_ignore_ascii_case(trimmed, "unins0")
        || trimmed.eq_ignore_ascii_case("uninst.exe")
        || trimmed.eq_ignore_ascii_case("uninstall.exe")
}

/// Validates a parsed `.lnk` shortcut against SkyStrike/OpenSky zero-trust launch rules:
/// 1. Not a directory or network share.
/// 2. Zero command-line arguments (preventing script/flag/URL payload injection).
/// 3. Direct `.exe` target (not a shell/script host or uninstaller).
/// 4. Anchored inside a validated Windows installation root (`ProgramFiles*`, `LOCALAPPDATA`, `SystemRoot`).
/// 5. Verified via `exists` (`is_unredirected_file` in production).
pub fn validate_parsed_start_menu_shortcut<E, FExists>(
    shortcut_label: &str,
    parsed: &ParsedShortcut,
    env: &E,
    exists: &mut FExists,
) -> Option<DiscoveredWindowsApp>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
{
    let trusted_prefixes = collect_trusted_install_root_prefixes(env);
    validate_parsed_start_menu_shortcut_with_roots(
        shortcut_label,
        parsed,
        env,
        &trusted_prefixes,
        exists,
    )
}

fn validate_parsed_start_menu_shortcut_with_roots<E, FExists>(
    shortcut_label: &str,
    parsed: &ParsedShortcut,
    env: &E,
    trusted_prefixes: &[String],
    exists: &mut FExists,
) -> Option<DiscoveredWindowsApp>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
{
    let clean_label = shortcut_label.trim();
    if clean_label.is_empty() || looks_like_uninstaller_name(clean_label) {
        return None;
    }
    if parsed.is_directory || parsed.is_network_target {
        return None;
    }
    if parsed
        .arguments
        .as_deref()
        .is_some_and(|args| !args.trim().is_empty())
    {
        return None;
    }

    // Prefer trusted `%VAR%\...` expansion when present, falling back to `LinkInfo` local path.
    let candidate = parsed
        .env_target_path
        .as_deref()
        .and_then(|raw| {
            if raw.starts_with('%') {
                expand_trusted_env_prefix(raw, env)
            } else {
                Some(raw.replace('/', "\\"))
            }
        })
        .or_else(|| parsed.target_path.as_deref().map(|p| p.replace('/', "\\")))?;

    if !ends_with_ignore_ascii_case(&candidate, ".exe") {
        return None;
    }
    let basename = win32_basename(&candidate);
    if basename.is_empty()
        || looks_like_uninstaller_name(basename)
        || BLOCKED_START_MENU_EXECUTABLES
            .iter()
            .any(|blocked| basename.eq_ignore_ascii_case(blocked))
    {
        return None;
    }
    if !is_under_trusted_root_prefixes(&candidate, trusted_prefixes) {
        return None;
    }
    if !exists(&candidate) {
        return None;
    }

    let key = normalize_app_name(clean_label);
    if key.is_empty() {
        return None;
    }

    Some(DiscoveredWindowsApp {
        key,
        label: clean_label.to_string(),
        source: DiscoveredAppSource::StartMenuShortcut,
        expected_foreground_exe: Some(basename.to_string()),
        executable: candidate,
        args: Vec::new(),
    })
}

/// Returns the validated system-wide (`ProgramData`) and per-user (`APPDATA`) Start Menu
/// `Programs` directories in system-first priority order.
pub fn start_menu_programs_roots<E: EnvLookup>(env: &E) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    const SUBPATH: &str = "Microsoft/Windows/Start Menu/Programs";
    for key in ["ProgramData", "APPDATA"] {
        if let Some(base) = env.get_var(key)
            && is_safe_install_root(&base)
        {
            let dir = win32_join(&base, SUBPATH);
            if !out.contains(&dir) {
                out.push(dir);
            }
        }
    }
    out
}

fn collect_lnk_files_bounded(
    dir: &Path,
    depth: usize,
    budget: &mut usize,
    out: &mut Vec<(String, std::path::PathBuf)>,
) {
    if depth > MAX_START_MENU_DEPTH || *budget == 0 {
        return;
    }
    let Ok(sym_meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if sym_meta.file_type().is_symlink() || !sym_meta.file_type().is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<fs::DirEntry> = entries.filter_map(Result::ok).collect();
    sorted.sort_by_cached_key(|e| e.file_name());

    for entry in sorted {
        if *budget == 0 {
            break;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_dir() {
            collect_lnk_files_bounded(&path, depth + 1, budget, out);
        } else if meta.file_type().is_file() && meta.len() <= MAX_LNK_FILE_BYTES {
            let is_lnk = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("lnk"));
            if !is_lnk {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(path_str) = path.to_str() else {
                continue;
            };
            if !is_unredirected_file(path_str) {
                continue;
            }
            *budget -= 1;
            out.push((stem.to_string(), path));
        }
    }
}

/// Scans Windows Start Menu `Programs` folders (`%ProgramData%` then `%APPDATA%`) and returns
/// verified, zero-argument, unredirected local `.exe` applications.
pub fn discover_start_menu_apps() -> Vec<DiscoveredWindowsApp> {
    let mut exists = is_unredirected_file;
    discover_start_menu_apps_with(&SystemEnv, &mut exists)
}

/// Testable dependency-injected Start Menu `.lnk` scanner using live directory entries under
/// the `ProgramData` / `APPDATA` roots reported by `env`.
pub fn discover_start_menu_apps_with<E, FExists>(
    env: &E,
    exists: &mut FExists,
) -> Vec<DiscoveredWindowsApp>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
{
    let roots = start_menu_programs_roots(env);
    let mut shortcut_files = Vec::new();
    let mut budget = MAX_START_MENU_SHORTCUTS;
    for root in roots {
        collect_lnk_files_bounded(Path::new(&root), 0, &mut budget, &mut shortcut_files);
    }

    let trusted_prefixes = collect_trusted_install_root_prefixes(env);
    let mut discovered = Vec::new();
    let mut seen_keys = HashSet::new();
    for (label, lnk_path) in shortcut_files {
        let Ok(bytes) = fs::read(&lnk_path) else {
            continue;
        };
        let Ok(parsed) = parse_lnk_bytes(&bytes) else {
            continue;
        };
        if let Some(app) = validate_parsed_start_menu_shortcut_with_roots(
            &label,
            &parsed,
            env,
            &trusted_prefixes,
            exists,
        ) && seen_keys.insert(app.key.clone())
        {
            discovered.push(app);
        }
    }
    discovered
}

/// Discovers the unified set of installed Windows applications in strict trust priority:
/// 1. Curated OpenSky `WINDOWS_APPS` (Win32 + Store/UWP)
/// 2. Built-in Windows system utilities (`WINDOWS_SYSTEM_APPS`)
/// 3. Verified zero-argument Start Menu `.lnk` shortcuts
pub fn discover_all_windows_apps() -> Vec<DiscoveredWindowsApp> {
    let mut opts = WinAppOptions::system();
    discover_all_windows_apps_with(&opts.env, &mut opts.exists, &mut opts.installed)
}

/// Testable dependency-injected version of [`discover_all_windows_apps`].
pub fn discover_all_windows_apps_with<E, FExists, FInstalled>(
    env: &E,
    exists: &mut FExists,
    installed: &mut FInstalled,
) -> Vec<DiscoveredWindowsApp>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
    FInstalled: FnMut(&str) -> Result<bool, String>,
{
    let mut catalog = discover_installed_windows_apps_with(env, exists, installed);
    let mut seen_keys: HashSet<String> = catalog.iter().map(|a| a.key.clone()).collect();

    for sys in WINDOWS_SYSTEM_APPS {
        // Skip duplicate aliases (`notes`, `textedit`) in catalog listings once `notepad` is added.
        if matches!(sys.name, "notes" | "textedit") {
            continue;
        }
        if let Ok(found) = resolve_windows_system_app_with(sys.name, env, exists)
            && seen_keys.insert(found.key.clone())
        {
            catalog.push(found);
        }
    }

    for shortcut_app in discover_start_menu_apps_with(env, exists) {
        if seen_keys.insert(shortcut_app.key.clone()) {
            catalog.push(shortcut_app);
        }
    }

    catalog
}

/// Safely launches an application by canonical name, spoken alias, system inbox name, or
/// verified Start Menu `.lnk` display name (in that exact trust priority order).
///
/// Rejects raw paths, URLs, shell arguments, or unregistered targets with [`WinAppError`].
pub fn open_discovered_windows_app(query: &str) -> Result<Option<String>, WinAppError> {
    let mut opts = WinAppOptions::system();
    open_discovered_windows_app_with(query, &mut opts)
}

/// Testable dependency-injected version of [`open_discovered_windows_app`].
pub fn open_discovered_windows_app_with<E, FExists, FInstalled, FRun>(
    query: &str,
    opts: &mut WinAppOptions<E, FExists, FInstalled, FRun>,
) -> Result<Option<String>, WinAppError>
where
    E: EnvLookup,
    FExists: FnMut(&str) -> bool,
    FInstalled: FnMut(&str) -> Result<bool, String>,
    FRun: FnMut(&str, &[String]) -> Result<(), String>,
{
    // Reject strings containing path separators, colons, quotes, slashes, or shell flags up front.
    let trimmed = query.trim();
    if trimmed.is_empty()
        || trimmed.contains(['\\', '/', ':', '"', '\'', '\0', '\r', '\n'])
        || ends_with_ignore_ascii_case(trimmed, ".exe")
    {
        return Err(WinAppError::UnsupportedApp);
    }

    let normalized = normalize_app_name(trimmed);
    if normalized.is_empty() || normalized == "__proto__" {
        return Err(WinAppError::UnsupportedApp);
    }

    if windows_app_spec(&normalized).is_some() {
        return open_windows_app_with(&normalized, opts);
    }

    if windows_system_app_spec(&normalized).is_some() {
        let plan = resolve_windows_system_app_with(&normalized, &opts.env, &mut opts.exists)?;
        if (opts.run)(&plan.executable, &plan.args).is_err() {
            return Err(WinAppError::LaunchFailed { label: plan.label });
        }
        return Ok(plan.expected_foreground_exe);
    }

    let start_menu = discover_start_menu_apps_with(&opts.env, &mut opts.exists);
    let Some(plan) = start_menu.into_iter().find(|app| app.key == normalized) else {
        return Err(WinAppError::UnsupportedApp);
    };
    if (opts.run)(&plan.executable, &plan.args).is_err() {
        return Err(WinAppError::LaunchFailed { label: plan.label });
    }
    Ok(plan.expected_foreground_exe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_env() -> HashMap<&'static str, &'static str> {
        HashMap::from([
            ("ProgramFiles", "C:\\Program Files"),
            ("ProgramFiles(x86)", "C:\\Program Files (x86)"),
            ("LOCALAPPDATA", "D:\\Profile"),
            ("SystemRoot", "C:\\Windows"),
            ("PATH", "C:\\Other"),
        ])
    }

    fn encode_utf16_nul(s: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity((s.len() + 1) * 2);
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn append_lnk_unicode_string(buf: &mut Vec<u8>, text: &str) {
        let units: Vec<u16> = text.encode_utf16().collect();
        buf.extend_from_slice(&(units.len() as u16).to_le_bytes());
        for u in units {
            buf.extend_from_slice(&u.to_le_bytes());
        }
    }

    /// Builds a spec-compliant `[MS-SHLLINK]` binary `.lnk` buffer for deterministic unit tests.
    fn build_test_lnk(
        local_target: Option<&str>,
        arguments: Option<&str>,
        env_block_target: Option<&str>,
        is_directory: bool,
        is_network_only: bool,
    ) -> Vec<u8> {
        let mut flags = LNK_FLAG_IS_UNICODE;
        if local_target.is_some() || is_network_only {
            flags |= LNK_FLAG_HAS_LINK_INFO;
        }
        if arguments.is_some() {
            flags |= LNK_FLAG_HAS_ARGUMENTS;
        }

        let mut buf = vec![0u8; LNK_HEADER_SIZE];
        buf[0..4].copy_from_slice(&(LNK_HEADER_SIZE as u32).to_le_bytes());
        buf[4..20].copy_from_slice(&LNK_HEADER_CLSID);
        buf[20..24].copy_from_slice(&flags.to_le_bytes());
        let attrs = if is_directory {
            LNK_FILE_ATTR_DIRECTORY
        } else {
            0x20
        };
        buf[24..28].copy_from_slice(&attrs.to_le_bytes());

        if local_target.is_some() || is_network_only {
            // 36-byte Unicode LinkInfo header.
            let mut info = vec![0u8; 36];
            info[4..8].copy_from_slice(&36u32.to_le_bytes());
            if is_network_only {
                info[8..12].copy_from_slice(&0x02u32.to_le_bytes());
            } else if let Some(target) = local_target {
                info[8..12].copy_from_slice(&0x01u32.to_le_bytes());
                let ansi_base_off = info.len() as u32;
                info.extend_from_slice(target.as_bytes());
                info.push(0);
                let ansi_sfx_off = info.len() as u32;
                info.push(0);
                let uni_base_off = info.len() as u32;
                info.extend_from_slice(&encode_utf16_nul(target));
                let uni_sfx_off = info.len() as u32;
                info.extend_from_slice(&0u16.to_le_bytes());

                info[16..20].copy_from_slice(&ansi_base_off.to_le_bytes());
                info[24..28].copy_from_slice(&ansi_sfx_off.to_le_bytes());
                info[28..32].copy_from_slice(&uni_base_off.to_le_bytes());
                info[32..36].copy_from_slice(&uni_sfx_off.to_le_bytes());
            }
            let total_info = info.len() as u32;
            info[0..4].copy_from_slice(&total_info.to_le_bytes());
            buf.extend_from_slice(&info);
        }

        if let Some(args) = arguments {
            append_lnk_unicode_string(&mut buf, args);
        }

        if let Some(env_target) = env_block_target {
            let mut block = vec![0u8; 788];
            block[0..4].copy_from_slice(&788u32.to_le_bytes());
            block[4..8].copy_from_slice(&LNK_EXTRA_ENV_VAR_SIG.to_le_bytes());
            let ansi = env_target.as_bytes();
            let copy_a = ansi.len().min(259);
            block[8..8 + copy_a].copy_from_slice(&ansi[..copy_a]);
            let wide = encode_utf16_nul(env_target);
            let copy_u = wide.len().min(520);
            block[268..268 + copy_u].copy_from_slice(&wide[..copy_u]);
            buf.extend_from_slice(&block);
        }

        // Terminal block (0x00000000)
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf
    }

    #[test]
    fn curated_catalog_matches_opensky_exact_keys_and_spoken_commands() {
        let expected_apps: &[&str] = &[
            "chrome", "edge", "word", "excel", "vscode", "whatsapp", "teams",
        ];
        assert_eq!(WINDOWS_APPS, expected_apps);
        for (label, expected) in [
            ("Microsoft Edge", "edge"),
            ("WhatsApp", "whatsapp"),
            ("Microsoft Excel", "excel"),
            ("Word", "word"),
            ("Microsoft Teams", "teams"),
            ("VS Code", "vscode"),
            ("Visual Studio Code", "vscode"),
            ("Google Chrome", "chrome"),
        ] {
            let spoken = format!("Open up my {label} app");
            assert_eq!(parse_spoken_open_windows_app(&spoken), Some(expected));
            assert_eq!(
                parse_spoken_open_windows_app(&format!("open {expected}")),
                Some(expected)
            );
            assert_eq!(
                parse_spoken_open_windows_app(&format!(
                    "Hey OpenSky, please could you open {label}, please!"
                )),
                Some(expected)
            );
            assert_eq!(normalize_app_name(label), expected);
        }
    }

    #[test]
    fn paths_extra_arguments_and_store_ids_cannot_become_launch_commands() {
        for bad in [
            "word /m",
            "edge https://example.org",
            "word and type hello",
            "excel.exe",
            "C:\\Apps\\Code.exe",
            "shell:AppsFolder\\other!App",
            "whatsapp:",
            "__proto__",
            "",
        ] {
            assert_eq!(
                parse_spoken_open_windows_app(&format!("open {bad}")),
                None,
                "spoken parser must reject {bad:?}"
            );
            let mut opts = WinAppOptions {
                env: sample_env(),
                exists: |_: &str| -> bool { panic!("exists must not run for {bad:?}") },
                installed: |_: &str| -> Result<bool, String> {
                    panic!("installed must not run for {bad:?}")
                },
                run: |_: &str, _: &[String]| -> Result<(), String> {
                    panic!("run must not execute for {bad:?}")
                },
            };
            assert_eq!(
                open_windows_app_with(bad, &mut opts),
                Err(WinAppError::UnsupportedApp)
            );
            assert_eq!(
                open_discovered_windows_app_with(bad, &mut opts),
                Err(WinAppError::UnsupportedApp)
            );
        }
    }

    #[test]
    fn finds_chrome_outside_path_via_each_install_root() {
        for key in [
            "ProgramFiles",
            "ProgramW6432",
            "ProgramFiles(x86)",
            "LOCALAPPDATA",
        ] {
            let root = if key == "LOCALAPPDATA" {
                "D:\\Profile"
            } else {
                "C:\\Program Files"
            };
            let expected_file = format!("{root}\\Google\\Chrome\\Application\\chrome.exe");
            let env = HashMap::from([(key, root), ("PATH", "D:\\Tools")]);
            let launched = Cell::new(false);

            let mut opts = WinAppOptions {
                env,
                exists: |candidate: &str| candidate == expected_file,
                installed: |_: &str| Ok(false),
                run: |actual: &str, argv: &[String]| {
                    assert_eq!(actual, expected_file);
                    assert!(argv.is_empty());
                    launched.set(true);
                    Ok(())
                },
            };

            let res = open_windows_app_with("chrome", &mut opts).unwrap();
            assert_eq!(res.as_deref(), Some("chrome.exe"));
            assert!(launched.get());
        }
    }

    #[test]
    fn missing_chrome_install_never_launches_namesake_from_path() {
        let env = sample_env();
        let path_chrome = format!("{}\\chrome.exe", env["PATH"]);
        let mut opts = WinAppOptions {
            env,
            exists: |candidate: &str| candidate == path_chrome,
            installed: |_: &str| Ok(false),
            run: |_: &str, _: &[String]| panic!("must never spawn from PATH"),
        };

        let err = open_windows_app_with("chrome", &mut opts).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Google Chrome was not found in a standard Windows installation."
        );
    }

    #[test]
    fn system_chrome_install_takes_precedence_over_user_copy() {
        let env = sample_env();
        let expected = format!(
            "{}\\Google\\Chrome\\Application\\chrome.exe",
            env["ProgramFiles"]
        );
        let mut spawned = Vec::new();
        let mut opts = WinAppOptions {
            env,
            exists: |_: &str| true,
            installed: |_: &str| Ok(false),
            run: |file: &str, argv: &[String]| {
                assert!(argv.is_empty());
                spawned.push(file.to_string());
                Ok(())
            },
        };

        let res = open_windows_app_with("chrome", &mut opts).unwrap();
        assert_eq!(res.as_deref(), Some("chrome.exe"));
        assert_eq!(spawned, vec![expected]);
    }

    #[test]
    fn edge_office_and_vscode_use_fixed_executable_paths_with_no_arguments() {
        let env = sample_env();
        for (name, expected_file, expected_base) in [
            (
                "edge",
                "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
                "msedge.exe",
            ),
            (
                "word",
                "C:\\Program Files\\Microsoft Office\\root\\Office16\\WINWORD.EXE",
                "WINWORD.EXE",
            ),
            (
                "excel",
                "C:\\Program Files (x86)\\Microsoft Office\\Office16\\EXCEL.EXE",
                "EXCEL.EXE",
            ),
            (
                "vscode",
                "D:\\Profile\\Programs\\Microsoft VS Code\\Code.exe",
                "Code.exe",
            ),
        ] {
            let mut opts = WinAppOptions {
                env: &env,
                exists: |path: &str| path == expected_file,
                installed: |_: &str| Ok(false),
                run: |actual: &str, argv: &[String]| {
                    assert_eq!(actual, expected_file);
                    assert!(argv.is_empty());
                    Ok(())
                },
            };

            let got = open_windows_app_with(name, &mut opts).unwrap();
            assert_eq!(got.as_deref(), Some(expected_base));
        }
    }

    #[test]
    fn store_apps_require_registration_and_launch_only_by_fixed_identifier() {
        let env = sample_env();
        let explorer = "C:\\Windows\\explorer.exe";
        for (name, aumid, family) in [
            (
                "whatsapp",
                "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
                "5319275A.WhatsAppDesktop_cv1g1gvanyjgm",
            ),
            (
                "teams",
                "MSTeams_8wekyb3d8bbwe!MSTeams",
                "MSTeams_8wekyb3d8bbwe",
            ),
        ] {
            let expected_arg = format!("shell:AppsFolder\\{aumid}");
            let mut opts = WinAppOptions {
                env: &env,
                exists: |path: &str| path == explorer,
                installed: |queried: &str| Ok(queried == family),
                run: |actual: &str, argv: &[String]| {
                    assert_eq!(actual, explorer);
                    assert_eq!(argv, std::slice::from_ref(&expected_arg));
                    Ok(())
                },
            };
            // Store apps return None so Explorer does not receive subsequent keyboard/mouse input.
            assert_eq!(open_windows_app_with(name, &mut opts).unwrap(), None);

            let mut unregistered_opts = WinAppOptions {
                env: &env,
                exists: |path: &str| path == explorer,
                installed: |_: &str| Ok(false),
                run: |_: &str, _: &[String]| panic!("must not launch unregistered Store app"),
            };
            let err = open_windows_app_with(name, &mut unregistered_opts).unwrap_err();
            assert!(err.to_string().contains("was not found"));
        }
    }

    #[test]
    fn missing_files_and_invalid_install_folders_never_fall_back_to_path() {
        for bad_root in [
            "",
            "relative",
            "C:relative",
            "\\\\server\\share",
            "D:\\Apps\\..",
            "\\\\?\\C:\\Program Files",
        ] {
            assert!(!is_safe_install_root(bad_root), "{bad_root:?}");
            let env = HashMap::from([("ProgramFiles", bad_root), ("PATH", "C:\\Other")]);
            let mut opts = WinAppOptions {
                env,
                exists: |_: &str| {
                    panic!("exists must never be called for invalid root {bad_root:?}")
                },
                installed: |_: &str| Ok(false),
                run: |_: &str, _: &[String]| panic!("run must never be called"),
            };
            let err = open_windows_app_with("edge", &mut opts).unwrap_err();
            assert!(err.to_string().contains("was not found"));
        }

        let mut word_opts = WinAppOptions {
            env: sample_env(),
            exists: |_: &str| false,
            installed: |_: &str| Ok(false),
            run: |_: &str, _: &[String]| panic!("run must not be called"),
        };
        let word_err = open_windows_app_with("word", &mut word_opts)
            .unwrap_err()
            .to_string();
        assert!(word_err.contains("was not found"));
    }

    #[test]
    fn launch_errors_omit_local_paths_and_never_try_another_program() {
        let env = sample_env();
        for (name, label) in [("vscode", "VS Code"), ("chrome", "Google Chrome")] {
            let mut attempts = 0usize;
            let mut opts = WinAppOptions {
                env: &env,
                exists: |file: &str| name == "vscode" || file.starts_with("D:\\Profile\\"),
                installed: |_: &str| Ok(false),
                run: |file: &str, _: &[String]| {
                    attempts += 1;
                    Err(format!("spawn {file} EACCES"))
                },
            };
            let err = open_windows_app_with(name, &mut opts).unwrap_err();
            assert_eq!(err.to_string(), format!("Could not open {label}."));
            assert!(!err.to_string().contains("C:\\"));
            assert!(!err.to_string().contains("D:\\"));
            assert_eq!(attempts, 1);
        }
    }

    #[test]
    fn package_lookup_errors_omit_system_details() {
        let mut opts = WinAppOptions {
            env: sample_env(),
            exists: |_: &str| true,
            installed: |_: &str| Err("private installation path C:\\Users\\Secret".to_string()),
            run: |_: &str, _: &[String]| panic!("must not launch on package query failure"),
        };
        let err = open_windows_app_with("teams", &mut opts).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Could not check whether Teams is installed."
        );
        assert!(!err.to_string().contains("Secret"));
    }

    #[test]
    fn live_windows_can_query_package_without_starting_explorer() {
        let empty_env: HashMap<&str, &str> = HashMap::new();
        let mut opts = WinAppOptions {
            env: empty_env,
            exists: |_: &str| panic!("exists must not run without SystemRoot"),
            installed: is_uwp_package_registered,
            run: |_: &str, _: &[String]| panic!("run must not run without SystemRoot"),
        };
        let err = open_windows_app_with("whatsapp", &mut opts).unwrap_err();
        assert!(err.to_string().contains("was not found"));
    }

    #[test]
    fn is_unredirected_file_accepts_real_file_and_rejects_dir_or_missing() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temp_dir = std::env::temp_dir().join(format!("skystrike_win_apps_test_{nonce}"));
        fs::create_dir_all(&temp_dir).unwrap();
        // Canonicalize the temp directory first (in case %TEMP% traverses 8.3 short names).
        let canonical_dir = fs::canonicalize(&temp_dir).unwrap();
        let clean_dir =
            strip_win32_verbatim_drive_prefix(canonical_dir.to_str().unwrap()).to_string();
        let exe_path = win32_join(&clean_dir, "TestApp.exe");
        fs::write(&exe_path, b"MZ").unwrap();

        assert!(is_unredirected_file(&exe_path));
        // Case-insensitive match on the exact canonical drive path succeeds.
        assert!(is_unredirected_file(&exe_path.to_lowercase()));
        // Directories and non-existent files are rejected.
        assert!(!is_unredirected_file(&clean_dir));
        assert!(!is_unredirected_file(&win32_join(
            &clean_dir,
            "Missing.exe"
        )));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn verbatim_prefix_strip_preserves_unc_redirections() {
        assert_eq!(
            strip_win32_verbatim_drive_prefix("\\\\?\\C:\\Program Files\\App\\app.exe"),
            "C:\\Program Files\\App\\app.exe"
        );
        assert_eq!(
            strip_win32_verbatim_drive_prefix("\\\\?\\UNC\\server\\share\\app.exe"),
            "\\\\?\\UNC\\server\\share\\app.exe"
        );
    }

    #[test]
    fn pure_rust_lnk_parser_and_start_menu_validator_enforce_zero_trust_rules() {
        let env = sample_env();
        let obs_exe = "C:\\Program Files\\obs-studio\\bin\\64bit\\obs64.exe";

        // 1. Clean local Win32 shortcut with zero arguments -> admitted.
        let valid_lnk = build_test_lnk(Some(obs_exe), None, None, false, false);
        let parsed = parse_lnk_bytes(&valid_lnk).unwrap();
        assert_eq!(parsed.target_path.as_deref(), Some(obs_exe));
        assert_eq!(parsed.arguments, None);
        let discovered =
            validate_parsed_start_menu_shortcut("OBS Studio", &parsed, &env, &mut |p: &str| {
                p == obs_exe
            })
            .expect("valid Start Menu shortcut should be accepted");
        assert_eq!(discovered.key, "obs studio");
        assert_eq!(discovered.executable, obs_exe);
        assert!(discovered.args.is_empty());
        assert_eq!(
            discovered.expected_foreground_exe.as_deref(),
            Some("obs64.exe")
        );

        // 2. EnvironmentVariableDataBlock (`%ProgramFiles%\...`) -> safely expanded.
        let env_lnk = build_test_lnk(
            None,
            None,
            Some("%ProgramFiles%\\obs-studio\\bin\\64bit\\obs64.exe"),
            false,
            false,
        );
        let parsed_env = parse_lnk_bytes(&env_lnk).unwrap();
        let from_env =
            validate_parsed_start_menu_shortcut("OBS Studio", &parsed_env, &env, &mut |p: &str| {
                p == obs_exe
            })
            .expect("trusted %ProgramFiles% expansion should succeed");
        assert_eq!(from_env.executable, obs_exe);

        // 3. Shortcut with injected arguments -> rejected.
        let arg_lnk = build_test_lnk(
            Some(obs_exe),
            Some("--remote-debugging-port=9222"),
            None,
            false,
            false,
        );
        let parsed_arg = parse_lnk_bytes(&arg_lnk).unwrap();
        assert!(
            validate_parsed_start_menu_shortcut("OBS Studio", &parsed_arg, &env, &mut |_| true)
                .is_none()
        );

        // 4. Shortcut pointing to blocked shell interpreter (`powershell.exe` / `cmd.exe`) -> rejected.
        let ps_exe = "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
        let ps_lnk = build_test_lnk(Some(ps_exe), None, None, false, false);
        let parsed_ps = parse_lnk_bytes(&ps_lnk).unwrap();
        assert!(
            validate_parsed_start_menu_shortcut("PowerShell", &parsed_ps, &env, &mut |_| true)
                .is_none()
        );

        // 5. Shortcut pointing outside trusted install roots (`E:\Portable\hack.exe`) -> rejected.
        let untrusted_lnk =
            build_test_lnk(Some("E:\\Portable\\hack.exe"), None, None, false, false);
        let parsed_untrusted = parse_lnk_bytes(&untrusted_lnk).unwrap();
        assert!(
            validate_parsed_start_menu_shortcut("Hack", &parsed_untrusted, &env, &mut |_| true)
                .is_none()
        );

        // 6. Network-only shortcut, directory shortcut, and uninstaller shortcut -> rejected.
        let net_lnk = build_test_lnk(None, None, None, false, true);
        let net_parsed = parse_lnk_bytes(&net_lnk).unwrap();
        let net_res =
            validate_parsed_start_menu_shortcut("RemoteApp", &net_parsed, &env, &mut |_| true);
        assert!(net_res.is_none());
        let dir_lnk = build_test_lnk(Some(obs_exe), None, None, true, false);
        let dir_parsed = parse_lnk_bytes(&dir_lnk).unwrap();
        let dir_res =
            validate_parsed_start_menu_shortcut("OBS Folder", &dir_parsed, &env, &mut |_| true);
        assert!(dir_res.is_none());
        assert!(
            validate_parsed_start_menu_shortcut("Uninstall OBS", &parsed, &env, &mut |_| true)
                .is_none()
        );
    }

    #[test]
    fn end_to_end_start_menu_scan_and_system_app_discovery() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let raw_temp = std::env::temp_dir().join(format!("skystrike_startmenu_{nonce}"));
        fs::create_dir_all(&raw_temp).unwrap();
        let canon_temp = fs::canonicalize(&raw_temp).unwrap();
        let root = strip_win32_verbatim_drive_prefix(canon_temp.to_str().unwrap()).to_string();

        let prog_files = win32_join(&root, "Program Files");
        let prog_data = win32_join(&root, "ProgramData");
        let sys_root = win32_join(&root, "Windows");

        let app_dir = win32_join(&prog_files, "Blender Foundation/Blender");
        let blender_exe = win32_join(&app_dir, "blender.exe");
        let calc_exe = win32_join(&sys_root, "System32/calc.exe");
        let notepad_exe = win32_join(&sys_root, "System32/notepad.exe");
        let start_programs =
            win32_join(&prog_data, "Microsoft/Windows/Start Menu/Programs/Graphics");

        fs::create_dir_all(&app_dir).unwrap();
        fs::create_dir_all(win32_join(&sys_root, "System32")).unwrap();
        fs::create_dir_all(&start_programs).unwrap();
        fs::write(&blender_exe, b"MZ").unwrap();
        fs::write(&calc_exe, b"MZ").unwrap();
        fs::write(&notepad_exe, b"MZ").unwrap();

        let lnk_bytes = build_test_lnk(Some(&blender_exe), None, None, false, false);
        fs::write(win32_join(&start_programs, "Blender.lnk"), &lnk_bytes).unwrap();
        // Uninstaller shortcut alongside it must be ignored.
        fs::write(
            win32_join(&start_programs, "Uninstall Blender.lnk"),
            &lnk_bytes,
        )
        .unwrap();

        let env = HashMap::from([
            ("ProgramFiles".to_string(), prog_files),
            ("ProgramData".to_string(), prog_data),
            ("SystemRoot".to_string(), sys_root),
        ]);

        let mut exists = is_unredirected_file;
        let mut installed = |_: &str| Ok(false);
        let all = discover_all_windows_apps_with(&env, &mut exists, &mut installed);
        let has_calc = all
            .iter()
            .any(|a| a.key == "calculator" && a.expected_foreground_exe.is_none());
        assert!(has_calc);
        let has_notepad = all.iter().any(|a| {
            a.key == "notepad" && a.expected_foreground_exe.as_deref() == Some("notepad.exe")
        });
        assert!(has_notepad);
        let has_blender = all
            .iter()
            .any(|a| a.key == "blender" && a.executable == blender_exe);
        assert!(has_blender);
        assert!(!all.iter().any(|a| a.key.contains("uninstall")));

        let mut spawned: Vec<(String, Vec<String>)> = Vec::new();
        {
            let mut opts = WinAppOptions {
                env,
                exists: is_unredirected_file,
                installed: |_: &str| Ok(false),
                run: |exe: &str, argv: &[String]| {
                    spawned.push((exe.to_string(), argv.to_vec()));
                    Ok(())
                },
            };
            let fg = open_discovered_windows_app_with("Blender", &mut opts).unwrap();
            assert_eq!(fg.as_deref(), Some("blender.exe"));

            // Calculator launches calc.exe and returns None due to packaged UWP handoff.
            let calc_fg = open_discovered_windows_app_with("Calculator", &mut opts).unwrap();
            assert_eq!(calc_fg, None);
        }
        assert_eq!(
            spawned,
            vec![(blender_exe, Vec::new()), (calc_exe, Vec::new())]
        );

        let _ = fs::remove_dir_all(&raw_temp);
    }
}
