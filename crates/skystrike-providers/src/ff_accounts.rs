//! Multi-account subscription CLI detector ported from Freefall's
//! `src/freefall/accounts.py` and `app/Sources/FreefallCore/AgentAccounts.swift`.
//!
//! Runs each agent CLI's own read-only status command in parallel with a
//! per-command timeout:
//! - ChatGPT (`codex login status`)
//! - Claude (`claude auth status`)
//! - Antigravity (`agy login --status`)
//!
//! Security boundary:
//! - Executables are discovered only in usual install folders and absolute
//!   `PATH` entries (never empty, relative, or current-directory entries), or
//!   via an explicit absolute `FREEFALL_CODEX_BIN` for Codex.
//! - Each CLI runs with a strictly allowlisted environment (no API keys) and
//!   the user's home directory as working directory.
//! - Credential files and tokens are never opened, read, or copied. Raw CLI
//!   output is reduced to an [`AccountStatus`] category and immediately dropped
//!   so emails or masked API keys never persist.
//!
//! Platform note:
//! - Default trust verification checks absolute paths, canonical regular-file
//!   targets, Windows executable extensions (`.exe`, `.cmd`, `.bat`), and
//!   non-world-writable Unix mode bits without requiring `unsafe` or extra
//!   crates. Callers that enforce full OS ACL / owner-SID verification can
//!   supply a custom predicate to [`find_cli_with`], [`check_cli_with`], and
//!   [`detect_with`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Per-command status timeout (`TIMEOUT = 5.0` in Freefall).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum combined stdout+stderr bytes captured before classifying and dropping.
pub const OUTPUT_LIMIT: usize = 64 * 1024;

/// Shared version-probe budget used when multiple Codex installs exist.
pub const PROBE_BUDGET: Duration = Duration::from_secs(5);

/// Provider display name returned for a usable ChatGPT sign-in route.
pub const CHATGPT_PROVIDER_NAME: &str = "ChatGPT plan";

/// Explicit absolute-path override environment variable for the Codex CLI.
pub const EXPLICIT_CODEX_BIN_ENV: &str = "FREEFALL_CODEX_BIN";

/// CLI-specific configuration directory variables preserved besides [`ENV_KEEP`].
/// These point to a CLI's own settings folder and are never API keys.
pub const CONFIG_ENV_VARS: &[&str] = &["CLAUDE_CONFIG_DIR"];

/// Allowed executable extensions on Windows (`_WIN_EXTS` in `chatgpt.py`).
pub const WINDOWS_ALLOWED_EXTS: &[&str] = &[".exe", ".cmd", ".bat"];

/// Trusted POSIX group IDs (`wheel` and `admin` on macOS).
pub const TRUSTED_POSIX_GIDS: &[u32] = &[0, 80];

/// Standard POSIX system binary folders.
pub const POSIX_SYSTEM_DIRS: &[&str] = &["/usr/bin", "/bin", "/usr/sbin", "/sbin"];

/// Cross-platform environment variables allowed through to status subprocesses.
pub const ENV_KEEP: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "CODEX_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "all_proxy",
    "__CF_USER_TEXT_ENCODING",
];

/// Additional Windows environment variables needed to spawn `.exe`/`.cmd` CLIs.
pub const WIN_ENV_KEEP: &[&str] = &[
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "SYSTEMDRIVE",
    "USERPROFILE",
    "USERNAME",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "TEMP",
    "TMP",
    "HOMEDRIVE",
    "HOMEPATH",
];

const CHATGPT_APP_CODEX_REL: &str = "Applications/ChatGPT.app/Contents/Resources/codex-cli/bin";

/// Supported subscription agent CLIs, matching `AgentCLI` in Freefall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentCli {
    Codex,
    Claude,
    Antigravity,
}

impl AgentCli {
    /// Fixed display order matching `AgentCLI.allCases` and `CLIS`.
    pub const ALL: &'static [AgentCli] = &[Self::Codex, Self::Claude, Self::Antigravity];

    /// Stable identifier (`"codex"`, `"claude"`, `"antigravity"`).
    pub const fn id(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "antigravity",
        }
    }

    /// Executable base name without platform extension.
    pub const fn binary(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "agy",
        }
    }

    /// Read-only sign-in status arguments. Never interactive, never initiates login.
    pub const fn status_args(self) -> &'static [&'static str] {
        match self {
            Self::Codex => &["login", "status"],
            Self::Claude => &["auth", "status"],
            Self::Antigravity => &["login", "--status"],
        }
    }

    /// Human-readable subscription account label.
    pub const fn account_name(self) -> &'static str {
        match self {
            Self::Codex => "ChatGPT",
            Self::Claude => "Claude",
            Self::Antigravity => "Antigravity",
        }
    }

    /// Optional env var holding an explicit absolute path override for this CLI.
    pub const fn explicit_env_var(self) -> Option<&'static str> {
        match self {
            Self::Codex => Some(EXPLICIT_CODEX_BIN_ENV),
            Self::Claude | Self::Antigravity => None,
        }
    }

    /// Action triggered when selecting this account card.
    pub const fn route(self) -> AgentRoute {
        match self {
            Self::Codex => AgentRoute::Provider(CHATGPT_PROVIDER_NAME),
            // Anthropic terms prohibit routing third-party apps through a Claude plan.
            Self::Claude => AgentRoute::Manual("Anthropic"),
            // No Antigravity route yet; Gemini API key is the nearest option.
            Self::Antigravity => AgentRoute::Manual("Gemini"),
        }
    }

    /// Short CLI route description matching `accounts.py`'s `CLIS[*].route`.
    pub const fn route_summary(self) -> &'static str {
        match self {
            Self::Codex => "provider chatgpt: (no API key)",
            Self::Claude => "an Anthropic API key (other apps may not use a Claude plan)",
            Self::Antigravity => "a Gemini API key (no Antigravity route yet)",
        }
    }

    /// One-line description shown under "Signed in on this Mac".
    pub const fn card_line(self) -> &'static str {
        match self {
            Self::Codex => "Your ChatGPT plan through the Codex CLI. No API key.",
            Self::Claude => {
                "Anthropic lets only its own apps use a Claude plan. Add an Anthropic API key instead."
            }
            Self::Antigravity => {
                "Freefall cannot use Antigravity yet. A Gemini API key works today."
            }
        }
    }

    /// Action button title matching `AgentCLI.buttonTitle`.
    pub const fn button_title(self) -> &'static str {
        match self {
            Self::Codex => "Use ChatGPT",
            Self::Claude => "Add Anthropic key",
            Self::Antigravity => "Add Gemini key",
        }
    }

    /// Reduces exit code and raw status output to a category. Output is never retained.
    pub fn classify(self, exit_code: i32, output: &str) -> AccountStatus {
        match self {
            Self::Codex => classify_codex(exit_code, output),
            Self::Claude => classify_claude(exit_code, output),
            Self::Antigravity => classify_exit(exit_code, output),
        }
    }
}

/// Action taken when a user clicks an account card button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AgentRoute {
    /// Switch directly to this provider (no API key needed).
    Provider(&'static str),
    /// Open manual API key setup for this provider name.
    Manual(&'static str),
}

/// Categorized subscription sign-in state (raw CLI text is discarded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AccountStatus {
    Checking,
    Missing,
    SignedIn,
    ApiKeyOnly,
    SignedOut,
    Unknown,
    TimedOut,
}

impl AccountStatus {
    /// Kebab-case wire string matching `accounts.py`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checking => "checking",
            Self::Missing => "missing",
            Self::SignedIn => "signed-in",
            Self::ApiKeyOnly => "api-key-only",
            Self::SignedOut => "signed-out",
            Self::Unknown => "unknown",
            Self::TimedOut => "timed-out",
        }
    }

    /// True only when a subscription account is actively signed in.
    pub const fn is_signed_in(self) -> bool {
        matches!(self, Self::SignedIn)
    }

    /// Plain-language status text matching `accounts.py`'s `summary()`.
    pub fn doctor_label(self, timeout: Duration) -> String {
        match self {
            Self::Checking => "checking".to_owned(),
            Self::SignedIn => "signed in".to_owned(),
            Self::ApiKeyOnly => "signed in with an API key".to_owned(),
            Self::SignedOut => "not signed in".to_owned(),
            Self::Unknown => "sign-in state unknown".to_owned(),
            Self::TimedOut => format!("no answer within {} s", format_timeout(timeout)),
            Self::Missing => "not found".to_owned(),
        }
    }
}

/// Ephemeral subprocess result passed immediately to [`AgentCli::classify`] and dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeResult {
    pub exit_code: i32,
    pub output: String,
}

/// Classifies `codex login status` output.
pub fn classify_codex(exit_code: i32, output: &str) -> AccountStatus {
    let lower = output.to_ascii_lowercase();
    if exit_code != 0 || lower.contains("not logged in") {
        return AccountStatus::SignedOut;
    }
    if lower.contains("chatgpt") {
        return AccountStatus::SignedIn;
    }
    if lower.contains("api key") {
        return AccountStatus::ApiKeyOnly;
    }
    AccountStatus::Unknown
}

/// Classifies `claude auth status` JSON output (reads only boolean `loggedIn`).
pub fn classify_claude(exit_code: i32, output: &str) -> AccountStatus {
    if exit_code != 0 {
        return AccountStatus::SignedOut;
    }
    let (Some(start), Some(end)) = (output.find('{'), output.rfind('}')) else {
        return AccountStatus::Unknown;
    };
    if end <= start {
        return AccountStatus::Unknown;
    }
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&output[start..=end]) else {
        return AccountStatus::Unknown;
    };
    match map.get("loggedIn") {
        Some(Value::Bool(true)) => AccountStatus::SignedIn,
        Some(Value::Bool(false)) => AccountStatus::SignedOut,
        _ => AccountStatus::Unknown,
    }
}

/// Classifies status commands that report sign-in solely through exit code.
pub const fn classify_exit(exit_code: i32, _output: &str) -> AccountStatus {
    if exit_code == 0 {
        AccountStatus::SignedIn
    } else {
        AccountStatus::SignedOut
    }
}

/// Pure POSIX owner/mode safety rule matching `ChatGPTPlan.safeOwner`.
///
/// Requires owner to be `root` (`0`) or `my_uid`, forbids world-write (`0o002`),
/// and permits group-write (`0o020`) only for trusted groups (`wheel`/`admin`).
pub fn safe_posix_owner(uid: u32, gid: u32, mode: u32, my_uid: u32) -> bool {
    if (uid != 0 && uid != my_uid) || (mode & 0o002 != 0) {
        return false;
    }
    (mode & 0o020 == 0) || TRUSTED_POSIX_GIDS.contains(&gid)
}

/// Expands a leading `~`, `~/...`, or `~\...` against `home`.
pub fn expand_tilde(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

/// Returns usual CLI install folders, searched before `PATH` so earlier PATH
/// entries cannot shadow a standard installation.
pub fn candidate_dirs(
    home: &Path,
    env: &BTreeMap<String, String>,
    nvm_bins: &[PathBuf],
) -> Vec<PathBuf> {
    if cfg!(windows) {
        let local = env_get(env, "LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Local"));
        let roaming = env_get(env, "APPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"));
        let codex_bin = local.join("OpenAI").join("Codex").join("bin");
        let mut dirs = newest_subdirs(&codex_bin);
        dirs.push(codex_bin);
        dirs.push(roaming.join("npm"));
        dirs.push(home.join(".local").join("bin"));
        dirs.push(home.join(".cargo").join("bin"));
        return dirs;
    }

    let mut dirs = vec![
        home.join(".local/bin"),
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
        home.join(".npm-global/bin"),
        home.join(".bun/bin"),
        home.join(".volta/bin"),
        home.join(".cargo/bin"),
    ];
    let mut nvm_sorted = nvm_bins.to_vec();
    nvm_sorted.sort_by(|a, b| b.cmp(a));
    dirs.extend(nvm_sorted);
    dirs.push(PathBuf::from(format!("/{CHATGPT_APP_CODEX_REL}")));
    dirs.push(home.join(CHATGPT_APP_CODEX_REL));
    dirs
}

/// Filters `PATH` entries to absolute directories only, skipping empty,
/// relative, and current-working-directory entries.
pub fn path_dirs(path_var: Option<&str>, cwd: Option<&Path>) -> Vec<PathBuf> {
    let Some(raw) = path_var else {
        return Vec::new();
    };
    let cwd_norm = cwd.map(normalize_for_compare);
    let mut out = Vec::new();
    for entry in std::env::split_paths(raw) {
        if entry.as_os_str().is_empty() || !entry.is_absolute() {
            continue;
        }
        if let Some(ref here) = cwd_norm
            && normalize_for_compare(&entry) == *here
        {
            continue;
        }
        out.push(entry);
    }
    out
}

/// Candidate executable filenames for `cli` (respecting `PATHEXT` order on Windows).
pub fn cli_binary_names(cli: AgentCli, env: &BTreeMap<String, String>) -> Vec<String> {
    if !cfg!(windows) {
        return vec![cli.binary().to_owned()];
    }
    let pathext = env_get(env, "PATHEXT")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".COM;.EXE;.BAT;.CMD");
    let mut seen = BTreeSet::new();
    let mut names = Vec::new();
    for raw_ext in pathext.split(';') {
        let ext = raw_ext.trim().to_ascii_lowercase();
        if WINDOWS_ALLOWED_EXTS.contains(&ext.as_str()) && seen.insert(ext.clone()) {
            names.push(format!("{}{ext}", cli.binary()));
        }
    }
    names
}

/// Default pure-Rust executable trust check (no `unsafe`).
///
/// Enforces:
/// - `path` is absolute
/// - on Windows, extension is one of `.exe`, `.cmd`, `.bat`
/// - canonical target exists and is a regular file with an existing parent directory
/// - on Unix, target is executable and neither target nor parent is world-writable
pub fn trusted_executable_default(path: &Path) -> bool {
    if !path.is_absolute() {
        return false;
    }
    if cfg!(windows) && !has_allowed_windows_ext(path) {
        return false;
    }
    let Ok(real) = fs::canonicalize(path) else {
        return false;
    };
    let Ok(meta) = fs::metadata(&real) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(real_parent) = real.parent() else {
        return false;
    };
    #[cfg(unix)]
    {
        if !parent.is_dir() || !real_parent.is_dir() {
            return false;
        }
        use std::os::unix::fs::PermissionsExt;
        let file_mode = meta.permissions().mode();
        if file_mode & 0o111 == 0 || file_mode & 0o002 != 0 {
            return false;
        }
        for dir in [parent, real_parent] {
            let Ok(dmeta) = fs::metadata(dir) else {
                return false;
            };
            if dmeta.permissions().mode() & 0o002 != 0 {
                return false;
            }
        }
        true
    }
    #[cfg(not(unix))]
    {
        parent.is_dir() && real_parent.is_dir()
    }
}

/// Finds the first trusted executable for `cli` using default discovery rules.
pub fn find_cli(cli: AgentCli, env: &BTreeMap<String, String>, home: &Path) -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok();
    find_cli_with(
        cli,
        env,
        home,
        cwd.as_deref(),
        &[],
        trusted_executable_default,
    )
}

/// Finds the first trusted executable for `cli` with injectable `cwd`, `nvm_bins`,
/// and `is_trusted` predicate.
///
/// If an explicit override variable exists and is non-empty (`FREEFALL_CODEX_BIN`
/// for Codex), it must be absolute and pass `is_trusted`; no fallback search runs.
pub fn find_cli_with(
    cli: AgentCli,
    env: &BTreeMap<String, String>,
    home: &Path,
    cwd: Option<&Path>,
    nvm_bins: &[PathBuf],
    is_trusted: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    if let Some(var) = cli.explicit_env_var()
        && let Some(raw) = env_get(env, var)
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let explicit = expand_tilde(trimmed, home);
            return (explicit.is_absolute() && is_trusted(&explicit)).then_some(explicit);
        }
    }

    let names = cli_binary_names(cli, env);
    let mut seen_dirs = BTreeSet::new();
    let mut search_dirs = candidate_dirs(home, env, nvm_bins);
    search_dirs.extend(path_dirs(env_get(env, "PATH"), cwd));

    for dir in search_dirs {
        if !dir.is_absolute() {
            continue;
        }
        let dir_key = normalize_for_compare(&dir);
        if !seen_dirs.insert(dir_key) || !dir.is_dir() {
            continue;
        }
        for name in &names {
            let candidate = dir.join(name);
            if is_trusted(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Builds the trimmed child environment passed to a CLI status command.
///
/// Strips API keys and unrelated variables, keeps [`ENV_KEEP`] (plus
/// [`WIN_ENV_KEEP`] on Windows), `LC_*`, and [`CONFIG_ENV_VARS`], and rebuilds
/// `PATH` strictly from existing safe directories.
pub fn child_env(
    executable: &Path,
    env: &BTreeMap<String, String>,
    home: &Path,
    nvm_bins: &[PathBuf],
) -> BTreeMap<String, String> {
    child_env_with(executable, env, home, nvm_bins, is_safe_dir_default)
}

/// Same as [`child_env`], with an injectable directory safety predicate.
pub fn child_env_with(
    executable: &Path,
    env: &BTreeMap<String, String>,
    home: &Path,
    nvm_bins: &[PathBuf],
    is_safe_dir: impl Fn(&Path) -> bool,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in env {
        if is_allowed_env_key(k) {
            out.insert(k.clone(), v.clone());
        }
    }

    let mut folders = Vec::new();
    if let Some(parent) = executable.parent() {
        folders.push(parent.to_path_buf());
    }
    if let Ok(real) = fs::canonicalize(executable)
        && let Some(real_parent) = real.parent()
    {
        folders.push(real_parent.to_path_buf());
    }
    folders.extend(candidate_dirs(home, env, nvm_bins));
    if cfg!(windows) {
        let root = env_get(env, "SYSTEMROOT")
            .filter(|s| !s.is_empty())
            .unwrap_or(r"C:\Windows");
        let root_path = Path::new(root);
        folders.push(root_path.join("System32"));
        folders.push(root_path.to_path_buf());
        let program_files = env_get(env, "PROGRAMFILES")
            .filter(|s| !s.is_empty())
            .unwrap_or(r"C:\Program Files");
        folders.push(Path::new(program_files).join("nodejs"));
    } else {
        folders.extend(POSIX_SYSTEM_DIRS.iter().map(PathBuf::from));
    }

    let mut seen = BTreeSet::new();
    let mut trusted_path = Vec::new();
    for dir in folders {
        if !dir.is_absolute() {
            continue;
        }
        let key = if cfg!(windows) {
            dir.to_string_lossy().to_ascii_lowercase()
        } else {
            dir.to_string_lossy().into_owned()
        };
        if seen.insert(key) && dir.is_dir() && is_safe_dir(&dir) {
            trusted_path.push(dir);
        }
    }
    if let Ok(joined) = std::env::join_paths(trusted_path) {
        out.insert("PATH".to_owned(), joined.to_string_lossy().into_owned());
    }
    out
}

/// Runs a CLI status command with capped combined output and a hard timeout.
///
/// Returns `None` if the process fails to start or exceeds `timeout` (in which
/// case it is terminated before returning).
pub fn run_status(
    executable: &Path,
    args: &[&str],
    env: &BTreeMap<String, String>,
    cwd: &Path,
    timeout: Duration,
    limit: usize,
) -> Option<ProbeResult> {
    let mut cmd = Command::new(executable);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(env)
        .current_dir(cwd);

    let mut child = cmd.spawn().ok()?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let (done_tx, done_rx) = mpsc::channel();
    let mut reader_count = 0usize;
    if let Some(out) = stdout {
        let shared = Arc::clone(&buf);
        let tx = done_tx.clone();
        reader_count += 1;
        thread::spawn(move || {
            drain_capped(out, &shared, limit);
            let _ = tx.send(());
        });
    }
    if let Some(err) = stderr {
        let shared = Arc::clone(&buf);
        let tx = done_tx.clone();
        reader_count += 1;
        thread::spawn(move || {
            drain_capped(err, &shared, limit);
            let _ = tx.send(());
        });
    }
    drop(done_tx);

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    terminate_child(&mut child, pid);
                    break None;
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                terminate_child(&mut child, pid);
                break None;
            }
        }
    };

    // Wait briefly for stdout/stderr EOF; a lingering grandchild holding a pipe
    // must not stall detection indefinitely (matches AgentAccounts.swift).
    let mut finished = 0usize;
    let eof_deadline = Instant::now() + Duration::from_millis(300);
    while finished < reader_count {
        let Some(remaining) = eof_deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if done_rx.recv_timeout(remaining).is_ok() {
            finished += 1;
        } else {
            break;
        }
    }
    if finished < reader_count {
        kill_process_tree(pid);
        let grace_deadline = Instant::now() + Duration::from_secs(1);
        while finished < reader_count {
            let Some(remaining) = grace_deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if done_rx.recv_timeout(remaining).is_ok() {
                finished += 1;
            } else {
                break;
            }
        }
    }

    let exit_code = status?.code().unwrap_or(-1);
    let raw = match buf.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    Some(ProbeResult {
        exit_code,
        output: String::from_utf8_lossy(&raw).into_owned(),
    })
}

/// Checks a single CLI's subscription status using default discovery and runner.
pub fn check_cli(
    cli: AgentCli,
    env: &BTreeMap<String, String>,
    home: &Path,
    timeout: Duration,
) -> AccountStatus {
    let cwd = std::env::current_dir().ok();
    check_cli_with(
        cli,
        env,
        home,
        cwd.as_deref(),
        &[],
        timeout,
        trusted_executable_default,
        is_safe_dir_default,
        |c, exe, child_env, workdir, limit_timeout| {
            run_status(
                exe,
                c.status_args(),
                child_env,
                workdir,
                limit_timeout,
                OUTPUT_LIMIT,
            )
        },
    )
}

/// Checks a single CLI with injectable trust, directory safety, and process runner.
#[allow(clippy::too_many_arguments)]
pub fn check_cli_with(
    cli: AgentCli,
    env: &BTreeMap<String, String>,
    home: &Path,
    cwd: Option<&Path>,
    nvm_bins: &[PathBuf],
    timeout: Duration,
    is_trusted: impl Fn(&Path) -> bool,
    is_safe_dir: impl Fn(&Path) -> bool,
    runner: impl Fn(AgentCli, &Path, &BTreeMap<String, String>, &Path, Duration) -> Option<ProbeResult>,
) -> AccountStatus {
    let Some(exe) = find_cli_with(cli, env, home, cwd, nvm_bins, is_trusted) else {
        return AccountStatus::Missing;
    };
    let trimmed_env = child_env_with(&exe, env, home, nvm_bins, is_safe_dir);
    let Some(result) = runner(cli, &exe, &trimmed_env, home, timeout) else {
        return AccountStatus::TimedOut;
    };
    // Raw output is reduced to a category and dropped here.
    cli.classify(result.exit_code, &result.output)
}

/// Detects all specified CLIs concurrently using default discovery and runner.
pub fn detect(
    clis: &[AgentCli],
    env: &BTreeMap<String, String>,
    home: &Path,
    timeout: Duration,
) -> BTreeMap<AgentCli, AccountStatus> {
    let cwd = std::env::current_dir().ok();
    detect_with(
        clis,
        env,
        home,
        cwd.as_deref(),
        &[],
        timeout,
        trusted_executable_default,
        is_safe_dir_default,
        |c, exe, child_env, workdir, limit_timeout| {
            run_status(
                exe,
                c.status_args(),
                child_env,
                workdir,
                limit_timeout,
                OUTPUT_LIMIT,
            )
        },
    )
}

/// Detects all specified CLIs in parallel threads with injectable predicates/runner.
#[allow(clippy::too_many_arguments)]
pub fn detect_with(
    clis: &[AgentCli],
    env: &BTreeMap<String, String>,
    home: &Path,
    cwd: Option<&Path>,
    nvm_bins: &[PathBuf],
    timeout: Duration,
    is_trusted: impl Fn(&Path) -> bool + Sync,
    is_safe_dir: impl Fn(&Path) -> bool + Sync,
    runner: impl Fn(AgentCli, &Path, &BTreeMap<String, String>, &Path, Duration) -> Option<ProbeResult>
    + Sync,
) -> BTreeMap<AgentCli, AccountStatus> {
    let results = Mutex::new(BTreeMap::new());
    thread::scope(|scope| {
        for &cli in clis {
            let results = &results;
            let is_trusted = &is_trusted;
            let is_safe_dir = &is_safe_dir;
            let runner = &runner;
            scope.spawn(move || {
                let status = check_cli_with(
                    cli,
                    env,
                    home,
                    cwd,
                    nvm_bins,
                    timeout,
                    is_trusted,
                    is_safe_dir,
                    runner,
                );
                match results.lock() {
                    Ok(mut map) => {
                        map.insert(cli, status);
                    }
                    Err(poisoned) => {
                        poisoned.into_inner().insert(cli, status);
                    }
                }
            });
        }
    });
    match results.into_inner() {
        Ok(map) => map,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Returns signed-in CLIs in Freefall's fixed card order.
pub fn signed_in(found: &BTreeMap<AgentCli, AccountStatus>) -> Vec<AgentCli> {
    AgentCli::ALL
        .iter()
        .copied()
        .filter(|cli| found.get(cli).is_some_and(|s| s.is_signed_in()))
        .collect()
}

/// Plain summary lines for doctor output using [`DEFAULT_TIMEOUT`].
pub fn summary(found: &BTreeMap<AgentCli, AccountStatus>) -> Vec<String> {
    summary_with_timeout(found, DEFAULT_TIMEOUT)
}

/// Plain summary lines for doctor output with a custom timeout display value.
pub fn summary_with_timeout(
    found: &BTreeMap<AgentCli, AccountStatus>,
    timeout: Duration,
) -> Vec<String> {
    AgentCli::ALL
        .iter()
        .map(|&cli| {
            let state = found.get(&cli).copied().unwrap_or(AccountStatus::Missing);
            let mut line = format!(
                "{} ({}): {}",
                cli.account_name(),
                cli.binary(),
                state.doctor_label(timeout)
            );
            if state == AccountStatus::SignedIn {
                line.push_str("; use ");
                line.push_str(cli.route_summary());
            }
            line
        })
        .collect()
}

/// Snapshots the current process environment into a `BTreeMap` (lossy UTF-8).
pub fn env_map_from_os() -> BTreeMap<String, String> {
    std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect()
}

/// Resolves the current user's home directory from `env`.
pub fn default_home(env: &BTreeMap<String, String>) -> Option<PathBuf> {
    let (primary, fallback) = if cfg!(windows) {
        ("USERPROFILE", "HOME")
    } else {
        ("HOME", "USERPROFILE")
    };
    env_get(env, primary)
        .or_else(|| env_get(env, fallback))
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn env_get<'a>(env: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    if let Some(v) = env.get(key) {
        return Some(v.as_str());
    }
    if cfg!(windows) {
        return env
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str());
    }
    None
}

fn is_allowed_env_key(key: &str) -> bool {
    if key.starts_with("LC_") {
        return true;
    }
    let matches_key = |candidate: &str| {
        if cfg!(windows) {
            key.eq_ignore_ascii_case(candidate)
        } else {
            key == candidate
        }
    };
    if ENV_KEEP.iter().any(|&k| matches_key(k)) {
        return true;
    }
    if CONFIG_ENV_VARS.iter().any(|&k| matches_key(k)) {
        return true;
    }
    cfg!(windows) && WIN_ENV_KEEP.iter().any(|&k| matches_key(k))
}

fn has_allowed_windows_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let dotted = format!(".{}", ext.to_ascii_lowercase());
    WINDOWS_ALLOWED_EXTS.contains(&dotted.as_str())
}

fn is_safe_dir_default(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        if !dir.is_absolute() || !dir.is_dir() {
            return false;
        }
        use std::os::unix::fs::PermissionsExt;
        let Ok(meta) = fs::metadata(dir) else {
            return false;
        };
        meta.permissions().mode() & 0o002 == 0
    }
    #[cfg(not(unix))]
    {
        dir.is_absolute() && dir.is_dir()
    }
}

fn newest_subdirs(parent: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut items: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_dir() {
                return None;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            Some((modified, path))
        })
        .collect();
    items.sort_by(|(t1, p1), (t2, p2)| t2.cmp(t1).then_with(|| p2.cmp(p1)));
    items.into_iter().map(|(_, p)| p).collect()
}

fn normalize_for_compare(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy();
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text.into_owned()
    }
}

fn drain_capped(mut reader: impl Read, buf: &Arc<Mutex<Vec<u8>>>, limit: usize) {
    let mut chunk = [0u8; 4096];
    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        let mut guard = match buf.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.len() < limit {
            let keep = n.min(limit - guard.len());
            guard.extend_from_slice(&chunk[..keep]);
        }
    }
}

fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let root = std::env::var("SYSTEMROOT").unwrap_or_else(|_| r"C:\Windows".to_owned());
        let taskkill = Path::new(&root).join("System32").join("taskkill.exe");
        let _ = Command::new(taskkill)
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

fn terminate_child(child: &mut Child, pid: u32) {
    kill_process_tree(pid);
    let _ = child.kill();
    let _ = child.wait();
}

fn format_timeout(timeout: Duration) -> String {
    let secs = timeout.as_secs_f64();
    if (secs - secs.round()).abs() < 1e-6 {
        format!("{}", secs.round() as u64)
    } else {
        format!("{secs:.1}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "skystrike_ff_accounts_{label}_{}_{}",
                std::process::id(),
                n
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_file(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, b"stub").expect("write stub");
    }

    #[test]
    fn cli_metadata_matches_freefall_reference() {
        assert_eq!(
            AgentCli::ALL,
            &[AgentCli::Codex, AgentCli::Claude, AgentCli::Antigravity]
        );
        assert_eq!(AgentCli::Codex.binary(), "codex");
        assert_eq!(AgentCli::Codex.status_args(), &["login", "status"]);
        assert_eq!(AgentCli::Codex.account_name(), "ChatGPT");
        assert_eq!(
            AgentCli::Codex.explicit_env_var(),
            Some("FREEFALL_CODEX_BIN")
        );
        assert_eq!(
            AgentCli::Codex.route(),
            AgentRoute::Provider(CHATGPT_PROVIDER_NAME)
        );

        assert_eq!(AgentCli::Claude.binary(), "claude");
        assert_eq!(AgentCli::Claude.status_args(), &["auth", "status"]);
        assert_eq!(AgentCli::Claude.account_name(), "Claude");
        assert_eq!(AgentCli::Claude.explicit_env_var(), None);
        assert_eq!(AgentCli::Claude.route(), AgentRoute::Manual("Anthropic"));

        assert_eq!(AgentCli::Antigravity.binary(), "agy");
        assert_eq!(AgentCli::Antigravity.status_args(), &["login", "--status"]);
        assert_eq!(AgentCli::Antigravity.account_name(), "Antigravity");
        assert_eq!(AgentCli::Antigravity.explicit_env_var(), None);
        assert_eq!(AgentCli::Antigravity.route(), AgentRoute::Manual("Gemini"));
    }

    #[test]
    fn classify_codex_categories() {
        assert_eq!(
            classify_codex(0, "Logged in using ChatGPT"),
            AccountStatus::SignedIn
        );
        assert_eq!(
            classify_codex(0, "Logged in using API key - sk-***1234"),
            AccountStatus::ApiKeyOnly
        );
        assert_eq!(classify_codex(0, "Not logged in"), AccountStatus::SignedOut);
        assert_eq!(
            classify_codex(1, "Logged in using ChatGPT"),
            AccountStatus::SignedOut
        );
        assert_eq!(
            classify_codex(0, "Logged in via unknown method"),
            AccountStatus::Unknown
        );
        // ChatGPT takes precedence if both words appear with exit code 0.
        assert_eq!(
            classify_codex(0, "ChatGPT (not an API key)"),
            AccountStatus::SignedIn
        );
    }

    #[test]
    fn classify_claude_json_only_reads_boolean_logged_in() {
        assert_eq!(
            classify_claude(0, r#"{"loggedIn": true, "email": "alice@example.com"}"#),
            AccountStatus::SignedIn
        );
        assert_eq!(
            classify_claude(0, "noise {\"loggedIn\":false} trailing"),
            AccountStatus::SignedOut
        );
        assert_eq!(
            classify_claude(1, r#"{"loggedIn": true}"#),
            AccountStatus::SignedOut
        );
        assert_eq!(
            classify_claude(0, r#"{"loggedIn": "true"}"#),
            AccountStatus::Unknown
        );
        assert_eq!(
            classify_claude(0, r#"{"loggedIn": 1}"#),
            AccountStatus::Unknown
        );
        assert_eq!(classify_claude(0, "{}"), AccountStatus::Unknown);
        assert_eq!(classify_claude(0, "not json"), AccountStatus::Unknown);
        assert_eq!(classify_claude(0, "}{"), AccountStatus::Unknown);
    }

    #[test]
    fn classify_antigravity_uses_exit_code_only() {
        assert_eq!(
            AgentCli::Antigravity.classify(0, "anything"),
            AccountStatus::SignedIn
        );
        assert_eq!(
            AgentCli::Antigravity.classify(0, ""),
            AccountStatus::SignedIn
        );
        assert_eq!(
            AgentCli::Antigravity.classify(1, "signed in"),
            AccountStatus::SignedOut
        );
        assert_eq!(
            AgentCli::Antigravity.classify(2, ""),
            AccountStatus::SignedOut
        );
    }

    #[test]
    fn safe_posix_owner_rules() {
        assert!(safe_posix_owner(0, 0, 0o755, 501));
        assert!(safe_posix_owner(501, 20, 0o755, 501));
        assert!(safe_posix_owner(0, 80, 0o775, 501)); // admin group writable
        assert!(!safe_posix_owner(502, 20, 0o755, 501)); // other owner
        assert!(!safe_posix_owner(501, 20, 0o777, 501)); // world writable
        assert!(!safe_posix_owner(501, 20, 0o775, 501)); // untrusted group writable
    }

    #[test]
    fn path_dirs_rejects_empty_relative_and_cwd() {
        let tmp = TempDir::new("path_dirs");
        let cwd = tmp.path().join("cwd");
        let good = tmp.path().join("good");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir_all(&good).unwrap();

        let joined = std::env::join_paths([
            PathBuf::from(""),
            PathBuf::from("."),
            PathBuf::from("relative/bin"),
            cwd.clone(),
            good.clone(),
        ])
        .unwrap();
        let filtered = path_dirs(Some(&joined.to_string_lossy()), Some(&cwd));
        assert_eq!(filtered, vec![good]);
    }

    #[test]
    fn find_cli_respects_explicit_codex_override_without_fallback() {
        let tmp = TempDir::new("explicit");
        let home = tmp.path().join("home");
        let bin = home.join(".local").join("bin");
        let exe_name = if cfg!(windows) { "codex.exe" } else { "codex" };
        let fallback = bin.join(exe_name);
        make_file(&fallback);

        let mut env = BTreeMap::new();
        env.insert(
            EXPLICIT_CODEX_BIN_ENV.to_owned(),
            "relative/codex".to_owned(),
        );
        assert_eq!(
            find_cli_with(AgentCli::Codex, &env, &home, None, &[], |p| p.is_file()),
            None
        );

        let explicit = tmp.path().join("custom").join(exe_name);
        make_file(&explicit);
        env.insert(
            EXPLICIT_CODEX_BIN_ENV.to_owned(),
            explicit.to_string_lossy().into_owned(),
        );
        assert_eq!(
            find_cli_with(AgentCli::Codex, &env, &home, None, &[], |p| p.is_file()),
            Some(explicit)
        );
    }

    #[test]
    fn find_cli_prefers_candidate_dirs_over_path_and_skips_untrusted() {
        let tmp = TempDir::new("order");
        let home = tmp.path().join("home");
        let cand_dir = home.join(".local").join("bin");
        let path_dir = tmp.path().join("path_bin");
        let exe_name = if cfg!(windows) {
            "claude.exe"
        } else {
            "claude"
        };
        let cand_bin = cand_dir.join(exe_name);
        let path_bin = path_dir.join(exe_name);
        make_file(&cand_bin);
        make_file(&path_bin);

        let mut env = BTreeMap::new();
        env.insert("PATH".to_owned(), path_dir.to_string_lossy().into_owned());

        // Candidate dir wins when both are trusted.
        let found = find_cli_with(AgentCli::Claude, &env, &home, None, &[], |p| p.is_file());
        assert_eq!(found, Some(cand_bin.clone()));

        // Untrusted candidate is skipped in favor of trusted PATH entry.
        let found = find_cli_with(AgentCli::Claude, &env, &home, None, &[], |p| p == path_bin);
        assert_eq!(found, Some(path_bin));
    }

    #[test]
    fn child_env_strips_api_keys_and_preserves_config_and_locale() {
        let tmp = TempDir::new("env");
        let home = tmp.path().join("home");
        let exe_dir = tmp.path().join("bin");
        let untrusted_dir = tmp.path().join("untrusted");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&exe_dir).unwrap();
        fs::create_dir_all(&untrusted_dir).unwrap();
        let exe = exe_dir.join("codex");
        make_file(&exe);

        let mut env = BTreeMap::new();
        env.insert("HOME".to_owned(), home.to_string_lossy().into_owned());
        env.insert("LANG".to_owned(), "en_US.UTF-8".to_owned());
        env.insert("LC_ALL".to_owned(), "en_US.UTF-8".to_owned());
        env.insert("CLAUDE_CONFIG_DIR".to_owned(), "/custom/claude".to_owned());
        env.insert("CODEX_HOME".to_owned(), "/custom/codex".to_owned());
        env.insert("OPENAI_API_KEY".to_owned(), "sk-secret".to_owned());
        env.insert("ANTHROPIC_API_KEY".to_owned(), "sk-ant-secret".to_owned());
        env.insert("GEMINI_API_KEY".to_owned(), "AIza-secret".to_owned());
        env.insert("UNRELATED_SECRET".to_owned(), "nope".to_owned());
        env.insert(
            "PATH".to_owned(),
            untrusted_dir.to_string_lossy().into_owned(),
        );

        let trimmed = child_env_with(&exe, &env, &home, &[], |d| d == exe_dir);
        assert!(!trimmed.contains_key("OPENAI_API_KEY"));
        assert!(!trimmed.contains_key("ANTHROPIC_API_KEY"));
        assert!(!trimmed.contains_key("GEMINI_API_KEY"));
        assert!(!trimmed.contains_key("UNRELATED_SECRET"));
        assert_eq!(trimmed.get("LANG").map(String::as_str), Some("en_US.UTF-8"));
        assert_eq!(
            trimmed.get("LC_ALL").map(String::as_str),
            Some("en_US.UTF-8")
        );
        assert_eq!(
            trimmed.get("CLAUDE_CONFIG_DIR").map(String::as_str),
            Some("/custom/claude")
        );
        assert_eq!(
            trimmed.get("CODEX_HOME").map(String::as_str),
            Some("/custom/codex")
        );
        let path_entries: Vec<PathBuf> =
            std::env::split_paths(trimmed.get("PATH").unwrap()).collect();
        assert_eq!(path_entries, vec![exe_dir]);
    }

    #[test]
    fn detect_with_runs_all_clis_and_discards_output() {
        let tmp = TempDir::new("detect");
        let home = tmp.path().join("home");
        let bin = home.join(".local").join("bin");
        let codex_name = if cfg!(windows) { "codex.exe" } else { "codex" };
        let claude_name = if cfg!(windows) {
            "claude.exe"
        } else {
            "claude"
        };
        make_file(&bin.join(codex_name));
        make_file(&bin.join(claude_name));

        let env = BTreeMap::new();
        let found = detect_with(
            AgentCli::ALL,
            &env,
            &home,
            None,
            &[],
            DEFAULT_TIMEOUT,
            |p| p.is_file(),
            |d| d.is_dir(),
            |cli, _exe, child_env, _cwd, _timeout| {
                assert!(!child_env.contains_key("OPENAI_API_KEY"));
                match cli {
                    AgentCli::Codex => Some(ProbeResult {
                        exit_code: 0,
                        output: "Logged in using ChatGPT".to_owned(),
                    }),
                    AgentCli::Claude => None, // simulates timeout
                    AgentCli::Antigravity => unreachable!("agy is missing"),
                }
            },
        );

        assert_eq!(found.get(&AgentCli::Codex), Some(&AccountStatus::SignedIn));
        assert_eq!(found.get(&AgentCli::Claude), Some(&AccountStatus::TimedOut));
        assert_eq!(
            found.get(&AgentCli::Antigravity),
            Some(&AccountStatus::Missing)
        );
        assert_eq!(signed_in(&found), vec![AgentCli::Codex]);

        let lines = summary(&found);
        assert_eq!(
            lines,
            vec![
                "ChatGPT (codex): signed in; use provider chatgpt: (no API key)",
                "Claude (claude): no answer within 5 s",
                "Antigravity (agy): not found",
            ]
        );
    }

    #[test]
    fn expand_tilde_handles_home_prefixes() {
        let home = Path::new("/users/demo");
        assert_eq!(expand_tilde("~", home), PathBuf::from("/users/demo"));
        assert_eq!(
            expand_tilde("~/bin/codex", home),
            PathBuf::from("/users/demo/bin/codex")
        );
        assert_eq!(
            expand_tilde("/abs/codex", home),
            PathBuf::from("/abs/codex")
        );
    }

    #[test]
    fn account_status_wire_strings_match_python() {
        assert_eq!(AccountStatus::SignedIn.as_str(), "signed-in");
        assert_eq!(AccountStatus::ApiKeyOnly.as_str(), "api-key-only");
        assert_eq!(AccountStatus::SignedOut.as_str(), "signed-out");
        assert_eq!(AccountStatus::Unknown.as_str(), "unknown");
        assert_eq!(AccountStatus::TimedOut.as_str(), "timed-out");
        assert_eq!(AccountStatus::Missing.as_str(), "missing");
        assert_eq!(AccountStatus::Checking.as_str(), "checking");
    }

    #[test]
    fn cli_binary_names_filters_pathext_on_windows() {
        let mut env = BTreeMap::new();
        env.insert(
            "PATHEXT".to_owned(),
            ".COM;.VBS;.CMD;.EXE;.PS1;.exe".to_owned(),
        );
        let names = cli_binary_names(AgentCli::Codex, &env);
        if cfg!(windows) {
            assert_eq!(names, vec!["codex.cmd", "codex.exe"]);
        } else {
            assert_eq!(names, vec!["codex"]);
        }
    }
}
