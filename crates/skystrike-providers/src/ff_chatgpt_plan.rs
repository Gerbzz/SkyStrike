//! ChatGPT subscription plan account detection and hardened Codex app-server
//! multimodal turn framing in pure Rust.
//!
//! Clean-room port of Freefall's `providers/chatgpt.py` and `ChatGPTPlan.swift`:
//! - Detects and classifies Codex CLI installation and ChatGPT subscription sign-in
//!   state without ever reading, copying, or forwarding credential files.
//! - Enforces fail-closed binary/folder trust rules (Windows DACL evaluator and
//!   POSIX owner/mode rules), trimmed child environments (no API keys), and
//!   locked-down `codex app-server` launch flags (shell/browser/apps/plugins/MCP off).
//! - Speaks newline-delimited JSON-RPC 2.0 over stdio via a multiplexed `CodexClient`
//!   with per-thread event queues, paginated `mcpServerStatus/list` verification,
//!   inline base64 data-URL vision framing, `callId`-deduplicated `freefall_commands`
//!   streaming deltas, `willRetry` recovery, disallowed-tool fail-closed denial, and
//!   best-effort `turn/interrupt` cancellation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

use crate::ProviderError;

// ---------------------------------------------------------------------------
// Constants & Metadata
// ---------------------------------------------------------------------------

/// Provider display name in UI/settings.
pub const PROVIDER_NAME: &str = "ChatGPT plan";

/// One-line explainer shown next to the ChatGPT plan option.
pub const PROVIDER_EXPLAINER: &str = "Plans with your ChatGPT plan through the Codex CLI you signed in with. No API key; Freefall only runs the CLI and never reads your Codex sign-in.";

/// Arguments passed to `codex` to initiate browser sign-in.
pub const SIGN_IN_ARGUMENTS: &[&str] = &["login"];

/// Maximum time allowed for the interactive browser sign-in flow.
pub const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(180);

/// The sole dynamic tool exposed to Codex during a Freefall turn.
pub const TOOL_NAME: &str = "freefall_commands";

/// Maximum command lines accepted per dynamic tool call.
pub const MAX_LINES_PER_CALL: usize = 24;

/// Maximum characters kept per command line.
pub const MAX_LINE_CHARS: usize = 2000;

/// Tool description sent in `thread/start` `dynamicTools`.
pub const TOOL_DESCRIPTION: &str = "Hand Freefall the next command lines to run on the user's Mac. Each string is one command in the Freefall grammar from your instructions (for example: press cmd+t, click 412 230, type \"hello\", done \"summary\"). Freefall checks every line with its safety gate before anything happens.";

/// System instruction preamble prepended to every turn's `baseInstructions`.
pub const TOOL_PREAMBLE: &str = "You are running inside Freefall through the Codex CLI. You have exactly one tool, freefall_commands. Deliver this turn's command lines by calling freefall_commands once with all of them, then end your turn. Do not write the commands as chat text and do not use any other tool.\n\n";

/// Codex built-in features turned off for the locked-down app-server process
/// when the installed Codex version supports them.
pub const DISABLE_FEATURES: &[&str] = &[
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "web_search_request",
    "web_search_cached",
    "standalone_web_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
];

/// Fail-closed required disabled features: refuse to run a Codex CLI that
/// cannot disable these.
pub const REQUIRED_DISABLED: &[&str] = &["shell_tool"];

/// Thread item types permitted during a turn. Any other item type causes the
/// turn to be interrupted and fail closed.
pub const ALLOWED_ITEMS: &[&str] = &[
    "userMessage",
    "agentMessage",
    "reasoning",
    "plan",
    "dynamicToolCall",
    "contextCompaction",
];

/// Legacy v1 approval RPC methods (denied with `{"decision": "abort"}`).
pub const V1_APPROVALS: &[&str] = &["execCommandApproval", "applyPatchApproval"];

/// v2 approval RPC methods (denied with `{"decision": "cancel"}`).
pub const V2_APPROVALS: &[&str] = &[
    "item/commandExecution/requestApproval",
    "item/fileChange/requestApproval",
];

/// Next-step hint when Codex is not signed in.
pub const SIGN_IN_HINT: &str = "Run `codex login` in Terminal and choose Sign in with ChatGPT.";

/// Next-step hint when no trusted Codex CLI was found.
pub const INSTALL_HINT: &str = "Freefall could not find a trusted Codex CLI. Install it yourself (see developers.openai.com/codex), run `codex login`, or set codex_bin / FREEFALL_CODEX_BIN to its absolute path.";

/// Error returned when `codex mcp list --json` cannot be read completely.
pub const MCP_LIST_FAILED: &str =
    "could not list Codex MCP servers, so Freefall cannot turn them off";

/// Total wall-clock budget for probing multiple `codex --version` candidates.
pub const PROBE_BUDGET: Duration = Duration::from_secs(5);

/// How long a failed `--version` probe stays cached before retrying.
pub const FAILED_PROBE_TTL: Duration = Duration::from_secs(60);

/// Maximum JSON-RPC line length accepted from Codex stdout (32 MiB).
pub const MAX_RPC_LINE_BYTES: usize = 32 * 1024 * 1024;

/// Default per-turn timeout.
pub const DEFAULT_TURN_TIMEOUT: Duration = Duration::from_secs(90);

const CHATGPT_APP_CODEX_REL: &str = "Applications/ChatGPT.app/Contents/Resources/codex-cli/bin";
const WIN_EXECUTABLE_EXTS: &[&str] = &[".exe", ".cmd", ".bat"];
const POSIX_SYSTEM_PATH: &[&str] = &["/usr/bin", "/bin", "/usr/sbin", "/sbin"];
const TRUSTED_POSIX_GIDS: &[u32] = &[0, 80]; // wheel, admin
const MAX_MCP_STATUS_PAGES: usize = 50;
const STDERR_RING_CAPACITY: usize = 20;

const ENV_KEEP: &[&str] = &[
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

const WIN_ENV_KEEP: &[&str] = &[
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

/// Returns the JSON schema for the `freefall_commands` dynamic tool.
pub fn tool_spec() -> Value {
    json!({
        "type": "function",
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": MAX_LINES_PER_CALL,
                    "description": "Command lines, in order, one command per string."
                }
            },
            "required": ["lines"],
            "additionalProperties": false
        }
    })
}

// ---------------------------------------------------------------------------
// Account & Sign-In Detection (ChatGPTPlan.swift + chatgpt.py)
// ---------------------------------------------------------------------------

/// Classified sign-in state of the local Codex CLI.
///
/// The raw output of `codex login status` is reduced to one of these variants
/// and discarded immediately so masked API keys are never retained or logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SignInStatus {
    Unchecked,
    Missing,
    ChatGpt,
    ApiKey,
    SignedOut,
    Unknown,
}

impl SignInStatus {
    /// One plain sentence for Settings and onboarding.
    pub fn summary(self) -> &'static str {
        match self {
            Self::Unchecked => "Checking for the Codex CLI",
            Self::Missing => "Codex CLI not found. Install it, then run codex login in Terminal.",
            Self::ChatGpt => "Codex CLI found, signed in with ChatGPT.",
            Self::ApiKey => {
                "Codex is signed in with an API key, not a ChatGPT plan. Sign in with ChatGPT to use the plan."
            }
            Self::SignedOut => {
                "Codex CLI found but not signed in. Sign in with ChatGPT to use the plan."
            }
            Self::Unknown => "Codex CLI found; could not tell if it is signed in.",
        }
    }

    /// The ChatGPT plan option can be enabled only with a ChatGPT sign-in.
    pub fn is_usable(self) -> bool {
        self == Self::ChatGpt
    }

    /// Whether the UI should offer "Sign in with ChatGPT" (CLI is present but
    /// not yet signed in with ChatGPT).
    pub fn can_sign_in(self) -> bool {
        matches!(self, Self::SignedOut | Self::ApiKey | Self::Unknown)
    }

    /// Canonical lowercase status string matching `chatgpt.py`'s `login_status`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unchecked => "unchecked",
            Self::Missing => "missing",
            Self::ChatGpt => "chatgpt",
            Self::ApiKey => "api-key",
            Self::SignedOut => "signed-out",
            Self::Unknown => "unknown",
        }
    }
}

/// Interactive browser sign-in progress state for `codex login`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignInProgress {
    Idle,
    /// `codex login` is running; `page` is the OpenAI HTTPS sign-in link if printed.
    Waiting {
        page: Option<String>,
    },
    Failed(String),
}

/// Classifies the exit code and combined stdout/stderr of `codex login status`.
pub fn classify_login_status(exit_code: i32, output: &str) -> SignInStatus {
    if exit_code != 0 {
        return SignInStatus::SignedOut;
    }
    let lower = output.to_ascii_lowercase();
    if lower.contains("not logged in") {
        return SignInStatus::SignedOut;
    }
    if lower.contains("chatgpt") {
        return SignInStatus::ChatGpt;
    }
    if lower.contains("api key") {
        return SignInStatus::ApiKey;
    }
    SignInStatus::Unknown
}

/// Extracts the sign-in link printed by `codex login`, only when it is
/// `https://auth.openai.com` with no userinfo and no explicit port.
pub fn sign_in_page(output: &str) -> Option<String> {
    for raw_word in output.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>'))
    {
        if !raw_word.starts_with("https://") {
            continue;
        }
        let candidate = raw_word.trim_end_matches(['.', ',', ';', ')']);
        if is_allowed_openai_auth_url(candidate) {
            return Some(candidate.to_string());
        }
    }
    None
}

fn is_allowed_openai_auth_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.contains('@') || authority.contains(':') {
        return false;
    }
    authority.eq_ignore_ascii_case("auth.openai.com")
}

/// Human-readable message when `codex login` ended without a ChatGPT sign-in.
/// Returns `None` when sign-in succeeded (`after.is_usable()`).
pub fn sign_in_failure(
    exit_code: Option<i32>,
    timed_out: bool,
    cancelled: bool,
    after: SignInStatus,
) -> Option<String> {
    if after.is_usable() {
        return None;
    }
    if cancelled {
        return Some("Sign-in cancelled.".to_string());
    }
    if timed_out {
        return Some("Sign-in took longer than 3 minutes, so it stopped. Try again.".to_string());
    }
    if after == SignInStatus::ApiKey {
        return Some(
            "Codex is still signed in with an API key. Pick \"Sign in with ChatGPT\" on the page."
                .to_string(),
        );
    }
    if let Some(code) = exit_code
        && code != 0
    {
        return Some(format!(
            "Codex could not finish signing in (exit {code}). Try again."
        ));
    }
    Some("Codex did not report a ChatGPT sign-in. Try again.".to_string())
}

/// Account metadata returned by Codex's `account/read` JSON-RPC call.
///
/// Only account type, plan, and non-secret metadata are parsed; tokens are
/// never requested or stored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexAccount {
    pub account_type: Option<String>,
    pub plan_type: Option<String>,
    pub email: Option<String>,
}

impl CodexAccount {
    /// Parses the `result` object of `account/read` into a `CodexAccount`,
    /// returning `None` when no active account is present.
    pub fn from_rpc_result(result: &Value) -> Option<Self> {
        let acct = result.get("account")?.as_object()?;
        if acct.is_empty() {
            return None;
        }
        let account_type = acct
            .get("type")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let plan_type = acct
            .get("planType")
            .or_else(|| acct.get("plan_type"))
            .or_else(|| acct.get("plan"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let email = acct
            .get("email")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        Some(Self {
            account_type,
            plan_type,
            email,
        })
    }

    /// Returns `true` when the account represents a ChatGPT subscription plan.
    pub fn is_chatgpt_plan(&self) -> bool {
        self.account_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("chatgpt"))
    }
}

/// Formats a Codex JSON-RPC error into plain words, unwrapping embedded API
/// JSON bodies and appending model-plan guidance when applicable.
pub fn codex_error(prefix: &str, err: Option<&Value>, model: Option<&str>) -> String {
    let raw = err
        .and_then(|v| v.get("message"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");

    let mut text = raw.to_string();
    let mut code = String::new();

    if let Some(start) = raw.find('{') {
        let mut de = serde_json::Deserializer::from_str(&raw[start..]).into_iter::<Value>();
        if let Some(Ok(body)) = de.next() {
            let inner = body.get("error").filter(|v| v.is_object()).unwrap_or(&body);
            if let Some(msg) = inner
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let lead = raw[..start].trim_matches(|c: char| c.is_whitespace() || c == ':');
                text = if lead.is_empty() {
                    msg.to_string()
                } else {
                    format!("{lead}: {msg}")
                };
                if let Some(c) = inner.get("code").and_then(Value::as_str) {
                    code = c.to_string();
                }
            }
        }
    }

    let truncated = truncate_chars(&text, 300);
    let mut out = format!("{prefix}: {truncated}");

    if code == "model_not_found" || matches_model_not_on_plan(raw) {
        match model {
            Some(m) if !m.is_empty() => {
                let m_short = truncate_chars(m, 80);
                out.push_str(&format!(
                    " Freefall asked Codex for \"{m_short}\". Set the model to \"default\" so Codex picks one your ChatGPT plan includes."
                ));
            }
            Some(_) => {
                out.push_str(
                    " Freefall asked for no model, so Codex used the model in its own settings (the \"model\" line in ~/.codex/config.toml). Remove that line or set a model your ChatGPT plan includes.",
                );
            }
            None => {
                out.push_str(
                    " Set the model to \"default\", and check the \"model\" line in ~/.codex/config.toml.",
                );
            }
        }
    }

    out
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Pure-Rust equivalent of `(?i)model_not_found|model is not supported|model[^.]{0,80}does not exist`.
fn matches_model_not_on_plan(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("model_not_found") || lower.contains("model is not supported") {
        return true;
    }
    let needle = "model";
    let target = "does not exist";
    let mut search_from = 0;
    while let Some(rel) = lower[search_from..].find(needle) {
        let after_model = search_from + rel + needle.len();
        let tail = &lower[after_model..];
        for (char_count, (byte_idx, ch)) in tail.char_indices().enumerate() {
            if tail[byte_idx..].starts_with(target) {
                return true;
            }
            if ch == '.' || char_count >= 80 {
                break;
            }
        }
        if tail.starts_with(target) {
            return true;
        }
        search_from = after_model;
    }
    false
}

// ---------------------------------------------------------------------------
// File Trust Rules: Windows DACL Evaluator + POSIX Owner/Mode
// ---------------------------------------------------------------------------

/// Well-known Windows SIDs trusted to own or modify the Codex CLI.
pub const WIN_SID_SYSTEM: &str = "S-1-5-18";
pub const WIN_SID_ADMINISTRATORS: &str = "S-1-5-32-544";
pub const WIN_SID_TRUSTED_INSTALLER: &str =
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";
pub const WIN_SID_OWNER_RIGHTS: &str = "S-1-3-4";
pub const WIN_SID_CREATOR_OWNER: &str = "S-1-3-0";

/// Access mask bits that allow modifying, replacing, or taking ownership of a file/folder.
pub const WIN_WRITE_RIGHTS: u32 =
    0x2 | 0x4 | 0x10 | 0x40 | 0x100 | 0x10000 | 0x40000 | 0x80000 | 0x1000_0000 | 0x4000_0000;

/// ACE types: `ACCESS_ALLOWED_ACE` (0), `ACCESS_ALLOWED_CALLBACK_ACE` (9).
pub const WIN_ALLOW_ACE_TYPES: &[u8] = &[0, 9];
/// ACE types: `ACCESS_DENIED_ACE` (1), `ACCESS_DENIED_CALLBACK_ACE` (10).
pub const WIN_DENY_ACE_TYPES: &[u8] = &[1, 10];
/// ACE flag: `INHERIT_ONLY_ACE`.
pub const WIN_INHERIT_ONLY_ACE: u8 = 0x08;

/// Decoded Windows Access Control Entry used by `win_acl_trusted`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinAce {
    pub ace_type: u8,
    pub flags: u8,
    pub mask: u32,
    pub sid: String,
}

/// Evaluates Freefall's Windows DACL trust rule (fail-closed).
///
/// The owner must be `user`, `SYSTEM`, `Administrators`, or `TrustedInstaller`,
/// `aces` must not be `None` (NULL DACL grants Everyone full control), no
/// unknown ACE types may appear, and no allow ACE may grant write rights to any
/// untrusted SID. On folders, inherit-only ACEs are also checked (allowing
/// `CREATOR_OWNER`).
pub fn win_acl_trusted(owner: &str, aces: Option<&[WinAce]>, user: &str, folder: bool) -> bool {
    let is_allowed_base = |sid: &str| {
        sid == user
            || sid == WIN_SID_SYSTEM
            || sid == WIN_SID_ADMINISTRATORS
            || sid == WIN_SID_TRUSTED_INSTALLER
    };
    if !is_allowed_base(owner) {
        return false;
    }
    let Some(aces) = aces else {
        return false;
    };
    for ace in aces {
        let inherit_only = (ace.flags & WIN_INHERIT_ONLY_ACE) != 0;
        if inherit_only && !folder {
            continue;
        }
        if WIN_DENY_ACE_TYPES.contains(&ace.ace_type) {
            continue;
        }
        if !WIN_ALLOW_ACE_TYPES.contains(&ace.ace_type) {
            return false;
        }
        if (ace.mask & WIN_WRITE_RIGHTS) != 0 {
            let sid_ok = is_allowed_base(&ace.sid)
                || ace.sid == WIN_SID_OWNER_RIGHTS
                || (inherit_only && ace.sid == WIN_SID_CREATOR_OWNER);
            if !sid_ok {
                return false;
            }
        }
    }
    true
}

/// POSIX owner/mode trust rule matching `ChatGPTPlan.swift` (`safeOwner`).
///
/// Owned by root (0) or `me`, not world-writable (`0o002`), and group-writable
/// (`0o020`) only for wheel (0) or admin (80).
pub fn posix_safe_owner(uid: u32, gid: u32, mode: u16, me: u32) -> bool {
    if (uid != 0 && uid != me) || (mode & 0o002) != 0 {
        return false;
    }
    (mode & 0o020) == 0 || TRUSTED_POSIX_GIDS.contains(&gid)
}

/// Checks whether a path on disk passes platform owner/permission checks.
pub fn safe_owner_path(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        // Without libc getuid(), trust root-owned or check mode bits strictly.
        let mode = (meta.mode() & 0o7777) as u16;
        if (mode & 0o002) != 0 {
            return false;
        }
        (mode & 0o020) == 0 || TRUSTED_POSIX_GIDS.contains(&meta.gid())
    }
    #[cfg(not(unix))]
    {
        path.exists()
    }
}

// ---------------------------------------------------------------------------
// CLI Discovery, PATH Filtering, Probe Cache & Child Environment
// ---------------------------------------------------------------------------

/// Usual Codex install folders, searched before `PATH` so an earlier `PATH`
/// entry cannot shadow a standard install.
pub fn candidate_directories(
    home: &Path,
    nvm_bins: &[PathBuf],
    env: &HashMap<String, String>,
    windows: bool,
) -> Vec<PathBuf> {
    if windows {
        let local = env
            .get("LOCALAPPDATA")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Local"));
        let roaming = env
            .get("APPDATA")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Roaming"));
        let codex_bin = local.join("OpenAI").join("Codex").join("bin");
        let mut out = newest_subdirs(&codex_bin);
        out.push(codex_bin);
        out.push(roaming.join("npm"));
        out.push(home.join(".local").join("bin"));
        out.push(home.join(".cargo").join("bin"));
        return out;
    }

    let mut dirs = vec![
        home.join(".local").join("bin"),
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
        home.join(".npm-global").join("bin"),
        home.join(".bun").join("bin"),
        home.join(".volta").join("bin"),
        home.join(".cargo").join("bin"),
    ];
    let mut nvm_sorted = nvm_bins.to_vec();
    nvm_sorted.sort_by(|a, b| b.cmp(a));
    dirs.extend(nvm_sorted);
    dirs.push(PathBuf::from(format!("/{CHATGPT_APP_CODEX_REL}")));
    dirs.push(home.join(CHATGPT_APP_CODEX_REL));
    dirs
}

fn newest_subdirs(parent: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };
    let mut items: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .map(|entry| {
            let path = entry.path();
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (mtime, path)
        })
        .collect();
    items.sort_by_key(|a| std::cmp::Reverse(a.0));
    items.into_iter().map(|(_, p)| p).collect()
}

/// Filters a `PATH` string to absolute directories only, skipping empty,
/// relative, and current-working-directory entries.
pub fn path_directories(path_var: Option<&str>, cwd: Option<&Path>, windows: bool) -> Vec<PathBuf> {
    let Some(raw) = path_var else {
        return Vec::new();
    };
    let sep = if windows { ';' } else { ':' };
    let cwd_norm = cwd.map(normalize_path_for_cmp);
    let mut out = Vec::new();
    for entry in raw.split(sep) {
        if entry.is_empty() {
            continue;
        }
        let is_abs = if windows {
            is_windows_abs(entry)
        } else {
            entry.starts_with('/')
        };
        if !is_abs {
            continue;
        }
        let p = PathBuf::from(entry);
        if let Some(ref c) = cwd_norm {
            let p_norm = normalize_path_for_cmp(&p);
            let same = if windows {
                p_norm.eq_ignore_ascii_case(c)
            } else {
                p_norm == *c
            };
            if same {
                continue;
            }
        }
        out.push(p);
    }
    out
}

fn is_windows_abs(s: &str) -> bool {
    let bytes = s.as_bytes();
    (bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/'))
        || s.starts_with("\\\\")
}

fn normalize_path_for_cmp(p: &Path) -> String {
    let resolved = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    resolved
        .to_string_lossy()
        .trim_end_matches(['/', '\\'])
        .to_string()
}

/// Executable file names a Codex CLI may have on this platform.
pub fn codex_executable_names(env: &HashMap<String, String>, windows: bool) -> Vec<String> {
    if !windows {
        return vec!["codex".to_string()];
    }
    let pathext = env
        .get("PATHEXT")
        .or_else(|| {
            env.iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("PATHEXT"))
                .map(|(_, v)| v)
        })
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(".COM;.EXE;.BAT;.CMD");

    let mut seen: HashSet<&'static str> = HashSet::with_capacity(WIN_EXECUTABLE_EXTS.len());
    let mut out = Vec::with_capacity(WIN_EXECUTABLE_EXTS.len());
    for ext in pathext.split(';') {
        let trimmed = ext.trim();
        if let Some(&canonical) = WIN_EXECUTABLE_EXTS
            .iter()
            .find(|e| e.eq_ignore_ascii_case(trimmed))
            && seen.insert(canonical)
        {
            out.push(format!("codex{canonical}"));
        }
    }
    out
}

/// Validates that an MCP server name is a safe bare TOML key (`^[A-Za-z0-9_-]+$`).
pub fn is_valid_bare_key(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Expands a leading `~` or `~/` using `home`.
pub fn expand_tilde(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

/// Builds a trimmed environment for Codex child processes.
///
/// Retains only runtime/proxy/locale variables and strips all API keys
/// (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.). `PATH` is rebuilt from
/// trusted candidate and system directories only.
pub fn child_env_with_trust<F>(
    codex: &Path,
    env: &HashMap<String, String>,
    home: &Path,
    nvm_bins: &[PathBuf],
    windows: bool,
    mut is_safe_dir: F,
) -> HashMap<String, String>
where
    F: FnMut(&Path) -> bool,
{
    let mut out = HashMap::new();
    for (k, v) in env {
        let keep = if windows {
            ENV_KEEP.iter().any(|e| e.eq_ignore_ascii_case(k))
                || WIN_ENV_KEEP.iter().any(|e| e.eq_ignore_ascii_case(k))
                || k.as_bytes()
                    .get(..3)
                    .is_some_and(|p| p.eq_ignore_ascii_case(b"LC_"))
        } else {
            ENV_KEEP.contains(&k.as_str()) || k.starts_with("LC_")
        };
        if keep {
            out.insert(k.clone(), v.clone());
        }
    }

    let mut folders: Vec<PathBuf> = Vec::new();
    if let Some(parent) = codex.parent() {
        folders.push(parent.to_path_buf());
    }
    if let Ok(real) = std::fs::canonicalize(codex)
        && let Some(real_parent) = real.parent()
    {
        folders.push(real_parent.to_path_buf());
    }
    folders.extend(candidate_directories(home, nvm_bins, env, windows));
    if windows {
        let sys_root = env.get("SYSTEMROOT").map_or(r"C:\Windows", String::as_str);
        folders.push(PathBuf::from(sys_root).join("System32"));
        folders.push(PathBuf::from(sys_root));
        let prog_files = env
            .get("PROGRAMFILES")
            .map_or(r"C:\Program Files", String::as_str);
        folders.push(PathBuf::from(prog_files).join("nodejs"));
    } else {
        for &d in POSIX_SYSTEM_PATH {
            folders.push(PathBuf::from(d));
        }
    }

    let mut trusted_path: Vec<String> = Vec::with_capacity(folders.len());
    for folder in folders {
        let s = folder.to_string_lossy();
        if !trusted_path.iter().any(|p| p == s.as_ref()) && is_safe_dir(&folder) {
            trusted_path.push(s.into_owned());
        }
    }
    let sep = if windows { ";" } else { ":" };
    out.insert("PATH".to_string(), trusted_path.join(sep));
    out
}

/// Convenience wrapper for `child_env_with_trust` using the current platform's
/// directory existence and owner checks.
pub fn child_env(
    codex: &Path,
    env: &HashMap<String, String>,
    home: &Path,
) -> HashMap<String, String> {
    child_env_with_trust(codex, env, home, &[], cfg!(windows), |dir| {
        dir.is_dir() && safe_owner_path(dir)
    })
}

type ProbeCacheKey = (String, u128, u64);
type ProbeCacheEntry = (bool, Instant);

/// Process-wide cache of `codex --version` probe results keyed by
/// `(canonical_path, mtime_nanos, size_bytes)`.
#[derive(Default)]
pub struct ProbeCache {
    entries: Mutex<HashMap<ProbeCacheKey, ProbeCacheEntry>>,
}

impl ProbeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks whether `codex` responds to `--version` with exit code 0, using
    /// cached results for unchanged binaries (failed probes expire after
    /// `FAILED_PROBE_TTL`).
    pub fn answers_version<F>(&self, codex: &Path, timeout: Duration, mut probe: F) -> bool
    where
        F: FnMut(&Path, Duration) -> bool,
    {
        let Ok(meta) = std::fs::metadata(codex) else {
            return false;
        };
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut canon = normalize_path_for_cmp(codex);
        if cfg!(windows) {
            canon.make_ascii_lowercase();
        }
        let key = (canon, mtime, meta.len());
        let now = Instant::now();
        if let Ok(guard) = self.entries.lock()
            && let Some(&(ok, ts)) = guard.get(&key)
            && (ok || now.saturating_duration_since(ts) < FAILED_PROBE_TTL)
        {
            return ok;
        }
        let ok = probe(codex, timeout);
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert(key, (ok, now));
        }
        ok
    }
}

/// Finds the first trusted Codex CLI binary using injectable trust and probe
/// hooks (purely testable across platforms).
#[allow(clippy::too_many_arguments)]
pub fn find_codex_with_hooks<T, W>(
    explicit: Option<&str>,
    env: &HashMap<String, String>,
    home: &Path,
    nvm_bins: &[PathBuf],
    cwd: Option<&Path>,
    windows: bool,
    mut is_trusted: T,
    mut works: W,
) -> Option<PathBuf>
where
    T: FnMut(&Path) -> bool,
    W: FnMut(&Path, Duration) -> bool,
{
    let explicit_val = explicit
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env.get("FREEFALL_CODEX_BIN").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if let Some(raw) = explicit_val {
        let expanded = expand_tilde(raw, home);
        let abs = if windows {
            is_windows_abs(&expanded.to_string_lossy())
        } else {
            expanded.is_absolute()
        };
        return (abs && is_trusted(&expanded)).then_some(expanded);
    }

    let names = codex_executable_names(env, windows);
    let path_var = env.get("PATH").map(String::as_str);
    let mut dirs = candidate_directories(home, nvm_bins, env, windows);
    dirs.extend(path_directories(path_var, cwd, windows));

    let mut seen_dirs = HashSet::new();
    let mut seen_real = HashSet::new();
    let mut found = Vec::new();

    for dir in dirs {
        let dir_key = dir.to_string_lossy().to_string();
        if !seen_dirs.insert(dir_key) {
            continue;
        }
        for name in &names {
            let candidate = dir.join(name);
            if !is_trusted(&candidate) {
                continue;
            }
            let mut real_key = normalize_path_for_cmp(&candidate);
            if windows {
                real_key.make_ascii_lowercase();
            }
            if seen_real.insert(real_key) {
                found.push(candidate);
            }
        }
    }

    if found.len() <= 1 {
        return found.into_iter().next();
    }

    let deadline = Instant::now() + PROBE_BUDGET;
    for exe in &found {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        if works(exe, deadline.saturating_duration_since(now)) {
            return Some(exe.clone());
        }
    }
    found.into_iter().next()
}

// ---------------------------------------------------------------------------
// Lockdown Inspection & Launch Argv Builder
// ---------------------------------------------------------------------------

/// Parses `codex features list` stdout into a set of feature names.
pub fn parse_available_features(stdout: &str) -> HashSet<String> {
    stdout
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(ToOwned::to_owned)
        .collect()
}

/// Parses `codex mcp list --json` stdout into server names.
///
/// Fails closed (returns `None`) if JSON is malformed, not an array, or any
/// entry lacks a non-empty string `"name"` field.
pub fn parse_mcp_server_names(stdout: &str) -> Option<Vec<String>> {
    let data: Value = serde_json::from_str(stdout).ok()?;
    let arr = data.as_array()?;
    let mut names = Vec::with_capacity(arr.len());
    for item in arr {
        let name = item.as_object()?.get("name")?.as_str()?;
        if name.is_empty() {
            return None;
        }
        names.push(name.to_string());
    }
    Some(names)
}

/// Builds the `--disable <feature>` flags for the intersection of
/// `DISABLE_FEATURES` and `available_features`.
pub fn disable_feature_flags(available: &HashSet<String>) -> Vec<String> {
    let mut flags = Vec::new();
    for &feat in DISABLE_FEATURES {
        if available.contains(feat) {
            flags.push("--disable".to_string());
            flags.push(feat.to_string());
        }
    }
    flags
}

/// Builds the locked-down `codex app-server` command line.
///
/// Fails closed if any `REQUIRED_DISABLED` feature is unsupported, if the MCP
/// server list could not be read (`mcp_names == None`), or if any MCP server
/// name is not a bare TOML key.
pub fn build_launch_argv(
    codex: &Path,
    available_features: &HashSet<String>,
    mcp_names: Option<&[String]>,
) -> Result<Vec<String>, ProviderError> {
    let missing: Vec<&str> = REQUIRED_DISABLED
        .iter()
        .copied()
        .filter(|f| !available_features.contains(*f))
        .collect();
    if !missing.is_empty() {
        return Err(ProviderError::PolicyRejected(format!(
            "this Codex CLI cannot turn off {}, so Freefall will not run it. Update Codex (`codex --version`) and try again.",
            missing.join(", ")
        )));
    }

    let Some(names) = mcp_names else {
        return Err(ProviderError::PolicyRejected(MCP_LIST_FAILED.to_string()));
    };

    let flags = disable_feature_flags(available_features);
    let mut argv = Vec::with_capacity(4 + flags.len() + names.len() * 2);
    argv.push(codex.to_string_lossy().into_owned());
    argv.push("app-server".to_string());
    argv.extend(flags);
    argv.push("-c".to_string());
    argv.push("web_search=\"disabled\"".to_string());

    for name in names {
        if !is_valid_bare_key(name) {
            return Err(ProviderError::PolicyRejected(format!(
                "cannot turn off the Codex MCP server {name:?} for Freefall; rename or disable it in ~/.codex/config.toml"
            )));
        }
        argv.push("-c".to_string());
        argv.push(format!("mcp_servers.{name}.enabled=false"));
    }

    Ok(argv)
}

/// Extracts the MCP server names that `build_launch_argv` explicitly disabled.
pub fn disabled_mcp_servers(argv: &[String]) -> HashSet<String> {
    argv.iter()
        .filter_map(|arg| {
            arg.strip_prefix("mcp_servers.")
                .and_then(|rest| rest.strip_suffix(".enabled=false"))
                .map(ToOwned::to_owned)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 Transport & Multiplexed CodexClient
// ---------------------------------------------------------------------------

/// Newline-delimited JSON-RPC transport abstraction (stdio subprocess or mock).
pub trait JsonRpcTransport: Send + Sync {
    fn send<'a>(
        &'a self,
        msg: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProviderError>> + Send + 'a>>;

    fn recv<'a>(&'a self) -> Pin<Box<dyn Future<Output = Option<Value>> + Send + 'a>>;

    fn close<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

    fn stderr_tail(&self) -> String {
        String::new()
    }
}

/// Runs `codex app-server` as a child process speaking newline-delimited
/// JSON-RPC over stdio, with a bounded stderr ring buffer and tree cleanup.
pub struct ProcessTransport {
    stdin: AsyncMutex<Option<ChildStdin>>,
    stdout: AsyncMutex<Option<BufReader<ChildStdout>>>,
    child: AsyncMutex<Option<Child>>,
    stderr_ring: Arc<Mutex<VecDeque<String>>>,
    stderr_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl ProcessTransport {
    /// Spawns the locked-down Codex child process with a trimmed environment.
    pub fn spawn(
        argv: &[String],
        cwd: Option<&Path>,
        env: &HashMap<String, String>,
    ) -> Result<Self, ProviderError> {
        let Some((program, args)) = argv.split_first() else {
            return Err(ProviderError::Config(
                "empty Codex app-server argv".to_string(),
            ));
        };
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env_clear()
            .envs(env);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        let mut child = cmd.spawn().map_err(|e| {
            ProviderError::Transport(format!("could not start the Codex CLI ({e})"))
        })?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().map(BufReader::new);
        let stderr = child.stderr.take();

        let stderr_ring = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAPACITY)));
        let ring_clone = Arc::clone(&stderr_ring);
        let stderr_task = stderr.map(|err| {
            tokio::spawn(async move {
                let mut reader = BufReader::new(err);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                    if let Ok(mut guard) = ring_clone.lock() {
                        if guard.len() == STDERR_RING_CAPACITY {
                            guard.pop_front();
                        }
                        guard.push_back(trimmed);
                    }
                    line.clear();
                }
            })
        });

        Ok(Self {
            stdin: AsyncMutex::new(stdin),
            stdout: AsyncMutex::new(stdout),
            child: AsyncMutex::new(Some(child)),
            stderr_ring,
            stderr_task: Mutex::new(stderr_task),
        })
    }
}

impl JsonRpcTransport for ProcessTransport {
    fn send<'a>(
        &'a self,
        msg: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), ProviderError>> + Send + 'a>> {
        Box::pin(async move {
            let mut line = serde_json::to_string(&msg).map_err(|e| {
                ProviderError::Transport(format!("failed to encode Codex JSON-RPC message: {e}"))
            })?;
            line.push('\n');
            let mut guard = self.stdin.lock().await;
            let Some(stdin) = guard.as_mut() else {
                return Err(ProviderError::Transport(
                    "the Codex CLI is not running".to_string(),
                ));
            };
            stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|_| ProviderError::Transport("the Codex CLI closed its input".into()))?;
            stdin
                .flush()
                .await
                .map_err(|_| ProviderError::Transport("the Codex CLI closed its input".into()))?;
            Ok(())
        })
    }

    fn recv<'a>(&'a self) -> Pin<Box<dyn Future<Output = Option<Value>> + Send + 'a>> {
        Box::pin(async move {
            let mut guard = self.stdout.lock().await;
            let reader = guard.as_mut()?;
            let mut buf = Vec::new();
            loop {
                buf.clear();
                let n = match reader.read_until(b'\n', &mut buf).await {
                    Ok(n) => n,
                    Err(_) => return None,
                };
                if n == 0 {
                    return None;
                }
                if buf.len() > MAX_RPC_LINE_BYTES {
                    continue;
                }
                if let Ok(val) = serde_json::from_slice::<Value>(&buf)
                    && val.is_object()
                {
                    return Some(val);
                }
            }
        })
    }

    fn close<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            // Drop stdin first so Codex sees EOF and can exit cleanly.
            {
                let mut stdin_guard = self.stdin.lock().await;
                let _ = stdin_guard.take();
            }
            if let Some(mut child) = self.child.lock().await.take() {
                let waited = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                if waited.is_err() {
                    if let Some(pid) = child.id() {
                        kill_pid_tree(pid);
                    }
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
            if let Ok(mut task_guard) = self.stderr_task.lock()
                && let Some(handle) = task_guard.take()
            {
                handle.abort();
            }
        })
    }

    fn stderr_tail(&self) -> String {
        let Ok(guard) = self.stderr_ring.lock() else {
            return String::new();
        };
        let skip = guard.len().saturating_sub(3);
        let mut total_len = 0usize;
        for (i, line) in guard.iter().skip(skip).enumerate() {
            if i > 0 {
                total_len += 3;
            }
            total_len += line.len();
        }
        let mut joined = String::with_capacity(total_len);
        for (i, line) in guard.iter().skip(skip).enumerate() {
            if i > 0 {
                joined.push_str(" | ");
            }
            joined.push_str(line);
        }
        let char_count = joined.chars().count();
        if char_count <= 400 {
            joined
        } else {
            let byte_start = joined
                .char_indices()
                .nth(char_count - 400)
                .map_or(joined.len(), |(idx, _)| idx);
            joined.drain(..byte_start);
            joined
        }
    }
}

/// Best-effort process-tree termination (Windows uses `taskkill /F /T /PID`).
fn kill_pid_tree(pid: u32) {
    #[cfg(windows)]
    {
        let root = std::env::var("SYSTEMROOT").unwrap_or_else(|_| r"C:\Windows".to_string());
        let taskkill = PathBuf::from(root).join("System32").join("taskkill.exe");
        let _ = std::process::Command::new(taskkill)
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

type PendingRpcMap = HashMap<u64, oneshot::Sender<Result<Value, ProviderError>>>;

/// Multiplexed JSON-RPC 2.0 client for `codex app-server`.
///
/// Routes incoming server requests and notifications to the subscribed
/// `threadId` queue and correlates JSON-RPC responses by request `id`.
pub struct CodexClient {
    transport: Arc<dyn JsonRpcTransport>,
    next_id: AtomicU64,
    closed: Arc<AtomicBool>,
    pending: Arc<Mutex<PendingRpcMap>>,
    threads: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<Option<Value>>>>>,
    reader: Mutex<Option<tokio::task::JoinHandle<()>>>,
    account: Mutex<Option<CodexAccount>>,
}

impl CodexClient {
    pub fn new(transport: Arc<dyn JsonRpcTransport>) -> Self {
        Self {
            transport,
            next_id: AtomicU64::new(0),
            closed: Arc::new(AtomicBool::new(false)),
            pending: Arc::new(Mutex::new(HashMap::new())),
            threads: Arc::new(Mutex::new(HashMap::new())),
            reader: Mutex::new(None),
            account: Mutex::new(None),
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn account(&self) -> Option<CodexAccount> {
        self.account.lock().ok().and_then(|g| g.clone())
    }

    pub fn stderr_tail(&self) -> String {
        self.transport.stderr_tail()
    }

    /// Starts the background reader loop, completes the `initialize` /
    /// `initialized` handshake, and queries `account/read`.
    pub async fn start(&self, client_version: &str) -> Result<Option<CodexAccount>, ProviderError> {
        let transport = Arc::clone(&self.transport);
        let closed = Arc::clone(&self.closed);
        let pending = Arc::clone(&self.pending);
        let threads = Arc::clone(&self.threads);

        let handle = tokio::spawn(async move {
            while let Some(msg) = transport.recv().await {
                if msg.get("method").is_some() {
                    let tx = msg
                        .get("params")
                        .and_then(Value::as_object)
                        .and_then(|p| p.get("threadId"))
                        .and_then(Value::as_str)
                        .and_then(|tid| threads.lock().ok().and_then(|g| g.get(tid).cloned()));
                    if let Some(tx) = tx {
                        let _ = tx.send(Some(msg));
                    } else if let Some(id) = msg.get("id").cloned() {
                        let _ = transport
                            .send(json!({
                                "id": id,
                                "error": {
                                    "code": -32601,
                                    "message": "not supported by Freefall"
                                }
                            }))
                            .await;
                    }
                } else if let Some(id) = msg.get("id").and_then(Value::as_u64) {
                    let tx = pending.lock().ok().and_then(|mut g| g.remove(&id));
                    if let Some(tx) = tx {
                        let _ = tx.send(Ok(msg));
                    }
                }
            }

            closed.store(true, Ordering::Release);
            let tail = transport.stderr_tail();
            let gone_msg = if tail.is_empty() {
                "the Codex CLI stopped".to_string()
            } else {
                format!("the Codex CLI stopped: {tail}")
            };
            if let Ok(mut guard) = pending.lock() {
                for (_, tx) in guard.drain() {
                    let _ = tx.send(Err(ProviderError::Transport(gone_msg.clone())));
                }
            }
            if let Ok(guard) = threads.lock() {
                for tx in guard.values() {
                    let _ = tx.send(None);
                }
            }
        });

        if let Ok(mut guard) = self.reader.lock() {
            *guard = Some(handle);
        }

        self.request(
            "initialize",
            json!({
                "clientInfo": {
                    "name": "freefall",
                    "title": "Freefall",
                    "version": client_version
                },
                "capabilities": {
                    "experimentalApi": true
                }
            }),
            Duration::from_secs(30),
        )
        .await?;

        self.transport
            .send(json!({ "method": "initialized" }))
            .await?;

        let acct_val = self
            .request("account/read", json!({}), Duration::from_secs(30))
            .await?;
        let parsed = CodexAccount::from_rpc_result(&acct_val);
        if let Ok(mut guard) = self.account.lock() {
            *guard = parsed.clone();
        }
        Ok(parsed)
    }

    /// Sends a JSON-RPC request and awaits its correlated response within `timeout`.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, ProviderError> {
        if self.is_closed() {
            return Err(ProviderError::Transport(
                "the Codex CLI is not running".to_string(),
            ));
        }
        let rid = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let (tx, rx) = oneshot::channel();
        if let Ok(mut guard) = self.pending.lock() {
            guard.insert(rid, tx);
        }

        if let Err(err) = self
            .transport
            .send(json!({
                "method": method,
                "id": rid,
                "params": params
            }))
            .await
        {
            if let Ok(mut guard) = self.pending.lock() {
                guard.remove(&rid);
            }
            return Err(err);
        }

        let response = match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res?,
            Ok(Err(_)) => {
                return Err(ProviderError::Transport(
                    "the Codex CLI stopped before answering".to_string(),
                ));
            }
            Err(_) => {
                if let Ok(mut guard) = self.pending.lock() {
                    guard.remove(&rid);
                }
                return Err(ProviderError::Transport(format!(
                    "the Codex CLI did not answer {method} in {} s",
                    timeout.as_secs()
                )));
            }
        };

        if let Some(err) = response.get("error") {
            return Err(ProviderError::Transport(codex_error(
                &format!("Codex {method} failed"),
                Some(err),
                None,
            )));
        }

        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    }

    /// Sends a JSON-RPC reply to a server-initiated request (best-effort).
    pub async fn reply(&self, request: &Value, result: Option<Value>, error: Option<Value>) {
        let Some(id) = request.get("id").cloned() else {
            return;
        };
        let body = if let Some(err) = error {
            json!({ "id": id, "error": err })
        } else {
            json!({ "id": id, "result": result.unwrap_or(Value::Null) })
        };
        let _ = self.transport.send(body).await;
    }

    /// Verifies that the running app-server has zero active MCP servers and
    /// zero exposed MCP tools (paginated up to 50 pages, fail closed).
    pub async fn verify_no_mcp(&self, disabled: &HashSet<String>) -> Result<(), ProviderError> {
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_MCP_STATUS_PAGES {
            let mut params = json!({ "detail": "toolsAndAuthOnly" });
            if let Some(ref c) = cursor {
                params["cursor"] = Value::String(c.clone());
            }
            let page = self
                .request("mcpServerStatus/list", params, Duration::from_secs(30))
                .await
                .map_err(|exc| {
                    ProviderError::PolicyRejected(format!(
                        "could not confirm that Codex MCP servers are off ({exc}), so Freefall will not use this Codex"
                    ))
                })?;

            let Some(data) = page.get("data").and_then(Value::as_array) else {
                return Err(ProviderError::PolicyRejected(
                    "could not confirm that Codex MCP servers are off (unexpected answer)"
                        .to_string(),
                ));
            };

            for server in data {
                let name = server.get("name").and_then(Value::as_str);
                let has_tools = server
                    .get("tools")
                    .map(|t| match t {
                        Value::Array(a) => !a.is_empty(),
                        Value::Object(m) => !m.is_empty(),
                        Value::Null | Value::Bool(false) => false,
                        _ => true,
                    })
                    .unwrap_or(false);
                let is_disabled = name.is_some_and(|n| disabled.contains(n));
                if !is_disabled || has_tools {
                    return Err(ProviderError::PolicyRejected(format!(
                        "the Codex MCP server {name:?} is still on, so Freefall will not use this Codex. Disable it in ~/.codex/config.toml"
                    )));
                }
            }

            cursor = page
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            if cursor.is_none() {
                return Ok(());
            }
        }
        Err(ProviderError::PolicyRejected(
            "could not confirm that Codex MCP servers are off (too many pages)".to_string(),
        ))
    }

    /// Subscribes to server requests and notifications for `thread_id`.
    pub fn subscribe(&self, thread_id: &str) -> mpsc::UnboundedReceiver<Option<Value>> {
        let (tx, rx) = mpsc::unbounded_channel();
        if self.is_closed() {
            let _ = tx.send(None);
        }
        if let Ok(mut guard) = self.threads.lock() {
            guard.insert(thread_id.to_string(), tx);
        }
        rx
    }

    /// Unsubscribes `thread_id` from incoming event routing.
    pub fn unsubscribe(&self, thread_id: &str) {
        if let Ok(mut guard) = self.threads.lock() {
            guard.remove(thread_id);
        }
    }

    /// Closes the underlying transport and stops the background reader task.
    pub async fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.transport.close().await;
        if let Ok(mut guard) = self.reader.lock()
            && let Some(handle) = guard.take()
        {
            handle.abort();
        }
    }
}

// ---------------------------------------------------------------------------
// Multimodal Turn Framing, Command Splitting & Streaming Turn Execution
// ---------------------------------------------------------------------------

/// One conversation message passed into `build_input`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Captured screen frame encoded inline as a data URL (never written to disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionFrame {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

impl VisionFrame {
    pub fn new(mime_type: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            mime_type: mime_type.into(),
            bytes,
        }
    }

    /// Encodes the frame as `data:<mime_type>;base64,<payload>`.
    pub fn data_url(&self) -> String {
        let b64_len = self.bytes.len().div_ceil(3) * 4;
        let mut out = String::with_capacity("data:;base64,".len() + self.mime_type.len() + b64_len);
        out.push_str("data:");
        out.push_str(&self.mime_type);
        out.push_str(";base64,");
        BASE64_STANDARD.encode_string(&self.bytes, &mut out);
        out
    }
}

/// Streamed text delta carrying its character offset and retry attempt number
/// so callers can deduplicate retried lines cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamDelta {
    pub text: String,
    pub offset: usize,
    pub attempt: usize,
}

/// Wall-clock timing and token usage marks for one Codex turn.
#[derive(Debug, Clone)]
pub struct StreamTiming {
    pub request_start: Instant,
    pub headers_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub done_at: Option<Instant>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub truncated: bool,
}

impl Default for StreamTiming {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamTiming {
    pub fn new() -> Self {
        Self {
            request_start: Instant::now(),
            headers_at: None,
            first_token_at: None,
            done_at: None,
            input_tokens: None,
            output_tokens: None,
            truncated: false,
        }
    }

    pub fn mark_headers(&mut self) {
        if self.headers_at.is_none() {
            self.headers_at = Some(Instant::now());
        }
    }

    pub fn mark_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    pub fn mark_done(&mut self) {
        self.done_at = Some(Instant::now());
    }
}

/// Normalizes `freefall_commands` tool arguments into clean, non-blank command
/// lines capped at `MAX_LINES_PER_CALL` lines and `MAX_LINE_CHARS` chars each.
pub fn split_lines(raw: &Value) -> Vec<String> {
    let items_val = match raw {
        Value::Object(map) => match map.get("lines") {
            Some(v) => v,
            None => return Vec::new(),
        },
        other => other,
    };

    let raw_items: Vec<&str> = match items_val {
        Value::String(s) => vec![s.as_str()],
        Value::Array(arr) => arr
            .iter()
            .take(MAX_LINES_PER_CALL)
            .filter_map(Value::as_str)
            .collect(),
        _ => return Vec::new(),
    };

    let mut out = Vec::new();
    for item in raw_items {
        for part in item.split(['\r', '\n']) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                out.push(truncate_chars(trimmed, MAX_LINE_CHARS).to_string());
                if out.len() >= MAX_LINES_PER_CALL {
                    return out;
                }
            }
        }
    }
    out
}

/// Builds `(baseInstructions, turnInputItems)` for a multimodal Codex turn.
///
/// Images are attached inline as `{"type": "image", "url": "data:..."}` items
/// before the text element and are never written to disk.
pub fn build_input(messages: &[ChatMessage], images: &[VisionFrame]) -> (String, Vec<Value>) {
    let mut instructions = String::from(TOOL_PREAMBLE);
    let mut first_sys = true;
    let mut convo_count = 0usize;
    let mut first_convo: Option<&str> = None;

    for m in messages {
        if m.content.is_empty() {
            continue;
        }
        if m.role == "system" {
            if !first_sys {
                instructions.push_str("\n\n");
            }
            instructions.push_str(&m.content);
            first_sys = false;
        } else {
            convo_count += 1;
            if first_convo.is_none() {
                first_convo = Some(m.content.as_str());
            }
        }
    }

    let final_text = if convo_count == 0 {
        "Look at the screen and choose the next commands.".to_string()
    } else if convo_count == 1 {
        first_convo.unwrap_or("").to_string()
    } else {
        let mut text = String::new();
        let mut first = true;
        for m in messages {
            if m.role != "system" && !m.content.is_empty() {
                if !first {
                    text.push_str("\n\n");
                }
                text.push('[');
                text.push_str(&m.role);
                text.push_str("]\n");
                text.push_str(&m.content);
                first = false;
            }
        }
        text
    };

    let mut items = Vec::with_capacity(images.len() + 1);
    for f in images {
        items.push(json!({ "type": "image", "url": f.data_url() }));
    }
    items.push(json!({
        "type": "text",
        "text": final_text,
        "text_elements": []
    }));

    (instructions, items)
}

/// Builds the JSON-RPC `thread/start` parameter payload for an ephemeral,
/// read-only, approval-free Codex thread with `freefall_commands` only.
pub fn build_thread_start_params(instructions: &str, model: &str, workdir: Option<&Path>) -> Value {
    let mut params = json!({
        "baseInstructions": instructions,
        "sandbox": "read-only",
        "approvalPolicy": "never",
        "ephemeral": true,
        "dynamicTools": [tool_spec()],
        "config": { "web_search": "disabled" },
        "serviceName": "freefall"
    });
    if let Some(dir) = workdir {
        params["cwd"] = Value::String(dir.to_string_lossy().to_string());
    }
    if !model.is_empty() {
        params["model"] = Value::String(model.to_string());
    }
    params
}

/// Builds the JSON-RPC `turn/start` parameter payload.
pub fn build_turn_start_params(thread_id: &str, input: Vec<Value>, effort: Option<&str>) -> Value {
    let mut params = json!({
        "threadId": thread_id,
        "input": input
    });
    if let Some(eff) = effort.filter(|s| !s.is_empty()) {
        params["effort"] = Value::String(eff.to_string());
    }
    params
}

/// Denies any unexpected server-initiated request from Codex.
pub async fn deny_server_request(client: &CodexClient, msg: &Value) {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    if V2_APPROVALS.contains(&method) {
        client
            .reply(msg, Some(json!({ "decision": "cancel" })), None)
            .await;
    } else if V1_APPROVALS.contains(&method) {
        client
            .reply(msg, Some(json!({ "decision": "abort" })), None)
            .await;
    } else {
        client
            .reply(
                msg,
                None,
                Some(json!({
                    "code": -32601,
                    "message": "not supported by Freefall"
                })),
            )
            .await;
    }
}

/// Outcome of a single completed Codex app-server turn.
#[derive(Debug, Clone)]
pub struct TurnExecutionResult {
    pub deltas: Vec<StreamDelta>,
    pub timing: StreamTiming,
    pub thread_id: String,
    pub turn_id: String,
}

/// High-level ChatGPT plan provider driving ephemeral turns over a `CodexClient`.
#[derive(Debug, Clone)]
pub struct ChatGptPlanProvider {
    pub model: String,
    pub name: String,
    pub codex_bin: Option<PathBuf>,
    pub workdir: Option<PathBuf>,
    pub effort: String,
    pub turn_timeout: Duration,
}

impl ChatGptPlanProvider {
    pub fn new(
        model: &str,
        codex_bin: Option<PathBuf>,
        workdir: Option<PathBuf>,
        effort: impl Into<String>,
    ) -> Self {
        let normalized_model = if model.is_empty() || model == "default" {
            String::new()
        } else {
            model.to_string()
        };
        let display_model = if normalized_model.is_empty() {
            "default"
        } else {
            normalized_model.as_str()
        };
        Self {
            name: format!("chatgpt:{display_model}"),
            model: normalized_model,
            codex_bin,
            workdir,
            effort: effort.into(),
            turn_timeout: DEFAULT_TURN_TIMEOUT,
        }
    }

    /// Executes one ephemeral multimodal turn on `client`, invoking `on_delta`
    /// as soon as each command line arrives.
    ///
    /// On error, timeout, or disallowed tool invocation, unsubscribes the
    /// thread and issues a best-effort `turn/interrupt` so Codex stops work.
    pub async fn execute_turn<F>(
        &self,
        client: &Arc<CodexClient>,
        messages: &[ChatMessage],
        images: &[VisionFrame],
        mut on_delta: F,
    ) -> Result<TurnExecutionResult, ProviderError>
    where
        F: FnMut(&StreamDelta),
    {
        let mut timing = StreamTiming::new();
        let (instructions, items) = build_input(messages, images);

        let started = client
            .request(
                "thread/start",
                build_thread_start_params(&instructions, &self.model, self.workdir.as_deref()),
                Duration::from_secs(60),
            )
            .await?;

        let thread_id = started
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Transport("Codex thread/start returned no thread id".to_string())
            })?
            .to_string();

        let mut rx = client.subscribe(&thread_id);
        let mut turn_id = String::new();
        let mut finished = false;
        let mut sent_lines = 0usize;
        let mut fallback_text = String::new();
        let mut calls_seen: HashSet<String> = HashSet::new();
        let attempt = 0usize;
        let mut attempt_len = 0usize;
        let mut deltas = Vec::new();

        let outcome: Result<(), ProviderError> = async {
            let turn = client
                .request(
                    "turn/start",
                    build_turn_start_params(&thread_id, items, Some(self.effort.as_str())),
                    Duration::from_secs(60),
                )
                .await?;
            turn_id = turn
                .get("turn")
                .and_then(|t| t.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            timing.mark_headers();

            let deadline = tokio::time::Instant::now() + self.turn_timeout;
            loop {
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    return Err(ProviderError::Transport(format!(
                        "the Codex turn took longer than {} s",
                        self.turn_timeout.as_secs()
                    )));
                }
                let maybe_msg = match tokio::time::timeout(remaining, rx.recv()).await {
                    Ok(Some(msg)) => msg,
                    Ok(None) => None,
                    Err(_) => {
                        return Err(ProviderError::Transport(format!(
                            "the Codex turn took longer than {} s",
                            self.turn_timeout.as_secs()
                        )));
                    }
                };
                let Some(msg) = maybe_msg else {
                    let tail = client.stderr_tail();
                    let detail = if tail.is_empty() {
                        "the Codex CLI stopped mid-turn".to_string()
                    } else {
                        format!("the Codex CLI stopped mid-turn: {tail}")
                    };
                    return Err(ProviderError::Transport(detail));
                };

                let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
                let params = msg.get("params").unwrap_or(&Value::Null);

                if msg.get("id").is_some() {
                    let tool_matches = method == "item/tool/call"
                        && params.get("tool").and_then(Value::as_str) == Some(TOOL_NAME)
                        && params
                            .get("namespace")
                            .and_then(Value::as_str)
                            .is_none_or(str::is_empty);

                    if tool_matches {
                        let call_id = params.get("callId").and_then(Value::as_str).unwrap_or("");
                        let repeat = if call_id.is_empty() {
                            false
                        } else if calls_seen.contains(call_id) {
                            true
                        } else {
                            calls_seen.insert(call_id.to_string());
                            false
                        };
                        let lines = if repeat {
                            Vec::new()
                        } else {
                            split_lines(params.get("arguments").unwrap_or(&Value::Null))
                        };

                        client
                            .reply(
                                &msg,
                                Some(json!({
                                    "success": true,
                                    "contentItems": [{
                                        "type": "inputText",
                                        "text": format!(
                                            "Freefall received {} line(s). Each one goes through its safety gate; you will see the result in the next screenshot. End your turn now.",
                                            lines.len()
                                        )
                                    }]
                                })),
                                None,
                            )
                            .await;

                        for line in lines {
                            timing.mark_token();
                            sent_lines += 1;
                            let delta_text = format!("{line}\n");
                            let delta = StreamDelta {
                                text: delta_text,
                                offset: attempt_len,
                                attempt,
                            };
                            attempt_len += delta.text.len();
                            on_delta(&delta);
                            deltas.push(delta);
                        }
                        continue;
                    }

                    deny_server_request(client, &msg).await;
                    let req_name = if method.is_empty() { "a tool" } else { method };
                    return Err(ProviderError::PolicyRejected(format!(
                        "Codex asked for {req_name}, which Freefall does not allow; the step was stopped"
                    )));
                }

                match method {
                    "item/started" => {
                        let item = params.get("item").unwrap_or(&Value::Null);
                        let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                        let tool = item.get("tool").and_then(Value::as_str);
                        let allowed = ALLOWED_ITEMS.contains(&kind)
                            && (kind != "dynamicToolCall" || tool == Some(TOOL_NAME));
                        if !allowed {
                            return Err(ProviderError::PolicyRejected(format!(
                                "Codex started a {kind} step, which Freefall does not allow; the step was stopped"
                            )));
                        }
                    }
                    "item/agentMessage/delta" => {
                        if let Some(d) = params.get("delta").and_then(Value::as_str) {
                            fallback_text.push_str(d);
                        }
                    }
                    "thread/tokenUsage/updated" => {
                        if let Some(last) = params
                            .get("tokenUsage")
                            .and_then(|u| u.get("last"))
                            .and_then(Value::as_object)
                        {
                            if let Some(inp) = last.get("inputTokens").and_then(Value::as_u64) {
                                timing.input_tokens = Some(inp);
                            }
                            if let Some(out) = last.get("outputTokens").and_then(Value::as_u64) {
                                timing.output_tokens = Some(out);
                            }
                        }
                    }
                    "error" => {
                        let will_retry = params
                            .get("willRetry")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        if !will_retry {
                            let err = params.get("error");
                            return Err(ProviderError::Transport(codex_error(
                                "Codex error",
                                err,
                                Some(self.model.as_str()),
                            )));
                        }
                        // Retry preserves already-emitted tool call lines; drop only
                        // partial chat text from the failed attempt.
                        fallback_text.clear();
                    }
                    "turn/completed" => {
                        finished = true;
                        let t = params.get("turn").unwrap_or(&Value::Null);
                        if t.get("status").and_then(Value::as_str) == Some("failed") {
                            let err = t.get("error");
                            return Err(ProviderError::Transport(codex_error(
                                "Codex turn failed",
                                err,
                                Some(self.model.as_str()),
                            )));
                        }
                        break;
                    }
                    _ => {}
                }
            }

            if sent_lines == 0 {
                let trimmed = fallback_text.trim();
                if !trimmed.is_empty() {
                    timing.mark_token();
                    let delta = StreamDelta {
                        text: format!("{trimmed}\n"),
                        offset: attempt_len,
                        attempt,
                    };
                    on_delta(&delta);
                    deltas.push(delta);
                }
            }

            Ok(())
        }
        .await;

        client.unsubscribe(&thread_id);
        if !turn_id.is_empty() && !finished && !client.is_closed() {
            let client_clone = Arc::clone(client);
            let tid = thread_id.clone();
            let turn_id_clone = turn_id.clone();
            tokio::spawn(async move {
                let _ = client_clone
                    .request(
                        "turn/interrupt",
                        json!({ "threadId": tid, "turnId": turn_id_clone }),
                        Duration::from_secs(5),
                    )
                    .await;
            });
        }
        timing.mark_done();

        outcome?;
        Ok(TurnExecutionResult {
            deltas,
            timing,
            thread_id,
            turn_id,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    type MockResponder = Box<dyn Fn(&Value, &mpsc::UnboundedSender<Option<Value>>) + Send + Sync>;

    struct MockTransport {
        sent: Arc<Mutex<Vec<Value>>>,
        incoming_tx: mpsc::UnboundedSender<Option<Value>>,
        incoming_rx: AsyncMutex<mpsc::UnboundedReceiver<Option<Value>>>,
        responder: Option<MockResponder>,
        closed: AtomicBool,
        stderr: String,
    }

    impl MockTransport {
        fn new<F>(responder: F) -> Self
        where
            F: Fn(&Value, &mpsc::UnboundedSender<Option<Value>>) + Send + Sync + 'static,
        {
            let (tx, rx) = mpsc::unbounded_channel();
            Self {
                sent: Arc::new(Mutex::new(Vec::new())),
                incoming_tx: tx,
                incoming_rx: AsyncMutex::new(rx),
                responder: Some(Box::new(responder)),
                closed: AtomicBool::new(false),
                stderr: String::new(),
            }
        }

        fn sent_messages(&self) -> Vec<Value> {
            self.sent.lock().unwrap().clone()
        }
    }

    impl JsonRpcTransport for MockTransport {
        fn send<'a>(
            &'a self,
            msg: Value,
        ) -> Pin<Box<dyn Future<Output = Result<(), ProviderError>> + Send + 'a>> {
            Box::pin(async move {
                self.sent.lock().unwrap().push(msg.clone());
                if let Some(ref f) = self.responder {
                    f(&msg, &self.incoming_tx);
                }
                Ok(())
            })
        }

        fn recv<'a>(&'a self) -> Pin<Box<dyn Future<Output = Option<Value>> + Send + 'a>> {
            Box::pin(async move { self.incoming_rx.lock().await.recv().await.flatten() })
        }

        fn close<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(async move {
                self.closed.store(true, Ordering::Release);
                let _ = self.incoming_tx.send(None);
            })
        }

        fn stderr_tail(&self) -> String {
            self.stderr.clone()
        }
    }

    #[test]
    fn classify_login_status_all_variants() {
        assert_eq!(
            classify_login_status(0, "Logged in using ChatGPT"),
            SignInStatus::ChatGpt
        );
        assert_eq!(
            classify_login_status(0, "Logged in with an API key (sk-****)"),
            SignInStatus::ApiKey
        );
        assert_eq!(
            classify_login_status(1, "Logged in using ChatGPT"),
            SignInStatus::SignedOut
        );
        assert_eq!(
            classify_login_status(0, "Not logged in"),
            SignInStatus::SignedOut
        );
        assert_eq!(
            classify_login_status(0, "Something unexpected"),
            SignInStatus::Unknown
        );

        assert!(SignInStatus::ChatGpt.is_usable());
        assert!(!SignInStatus::ApiKey.is_usable());
        assert!(SignInStatus::SignedOut.can_sign_in());
        assert!(SignInStatus::ApiKey.can_sign_in());
        assert!(SignInStatus::Unknown.can_sign_in());
        assert!(!SignInStatus::Missing.can_sign_in());
        assert!(!SignInStatus::ChatGpt.can_sign_in());
    }

    #[test]
    fn sign_in_page_validates_openai_https_only() {
        let out = "Open https://auth.openai.com/oauth/authorize?client_id=abc, in your browser.";
        assert_eq!(
            sign_in_page(out).as_deref(),
            Some("https://auth.openai.com/oauth/authorize?client_id=abc")
        );
        assert_eq!(sign_in_page("Visit http://auth.openai.com/login"), None);
        assert_eq!(
            sign_in_page("Visit https://evil.example.com/auth.openai.com"),
            None
        );
        assert_eq!(
            sign_in_page("Visit https://user@auth.openai.com/login"),
            None
        );
        assert_eq!(
            sign_in_page("Visit https://auth.openai.com:8443/login"),
            None
        );
    }

    #[test]
    fn sign_in_failure_messages() {
        assert_eq!(
            sign_in_failure(Some(0), false, false, SignInStatus::ChatGpt),
            None
        );
        assert_eq!(
            sign_in_failure(Some(1), false, true, SignInStatus::SignedOut).as_deref(),
            Some("Sign-in cancelled.")
        );
        assert!(
            sign_in_failure(None, true, false, SignInStatus::SignedOut)
                .unwrap()
                .contains("3 minutes")
        );
        assert!(
            sign_in_failure(Some(0), false, false, SignInStatus::ApiKey)
                .unwrap()
                .contains("API key")
        );
        assert!(
            sign_in_failure(Some(42), false, false, SignInStatus::SignedOut)
                .unwrap()
                .contains("exit 42")
        );
    }

    #[test]
    fn codex_error_unwraps_json_and_adds_model_guidance() {
        let err = json!({
            "message": "HTTP 404: {\"error\":{\"code\":\"model_not_found\",\"message\":\"The model `gpt-x` does not exist\"}}"
        });
        let msg = codex_error("Codex turn failed", Some(&err), Some("gpt-x"));
        assert!(msg.contains("Codex turn failed: HTTP 404: The model `gpt-x` does not exist"));
        assert!(msg.contains("Freefall asked Codex for \"gpt-x\""));

        let msg_empty = codex_error("Codex error", Some(&err), Some(""));
        assert!(msg_empty.contains("~/.codex/config.toml"));

        let msg_none = codex_error("Codex error", Some(&err), None);
        assert!(msg_none.contains("Set the model to \"default\""));
    }

    #[test]
    fn win_acl_trusted_enforces_fail_closed_rules() {
        let me = "S-1-5-21-1000";
        let other = "S-1-5-21-2000";

        let safe_aces = vec![
            WinAce {
                ace_type: 0,
                flags: 0,
                mask: WIN_WRITE_RIGHTS,
                sid: me.to_string(),
            },
            WinAce {
                ace_type: 0,
                flags: 0,
                mask: 0x1, // read-only for other
                sid: other.to_string(),
            },
        ];
        assert!(win_acl_trusted(me, Some(&safe_aces), me, false));
        assert!(win_acl_trusted(WIN_SID_SYSTEM, Some(&safe_aces), me, false));
        assert!(!win_acl_trusted(other, Some(&safe_aces), me, false));
        assert!(!win_acl_trusted(me, None, me, false)); // NULL DACL

        let bad_write = vec![WinAce {
            ace_type: 0,
            flags: 0,
            mask: 0x2,
            sid: other.to_string(),
        }];
        assert!(!win_acl_trusted(me, Some(&bad_write), me, false));

        // Inherit-only write for other: ignored on file, rejected on folder.
        let inherit_write = vec![WinAce {
            ace_type: 0,
            flags: WIN_INHERIT_ONLY_ACE,
            mask: 0x2,
            sid: other.to_string(),
        }];
        assert!(win_acl_trusted(me, Some(&inherit_write), me, false));
        assert!(!win_acl_trusted(me, Some(&inherit_write), me, true));

        // Inherit-only CREATOR_OWNER allowed on folder.
        let creator_owner = vec![WinAce {
            ace_type: 0,
            flags: WIN_INHERIT_ONLY_ACE,
            mask: WIN_WRITE_RIGHTS,
            sid: WIN_SID_CREATOR_OWNER.to_string(),
        }];
        assert!(win_acl_trusted(me, Some(&creator_owner), me, true));

        // Unknown ACE type fails closed.
        let unknown_ace = vec![WinAce {
            ace_type: 5,
            flags: 0,
            mask: 0,
            sid: me.to_string(),
        }];
        assert!(!win_acl_trusted(me, Some(&unknown_ace), me, false));
    }

    #[test]
    fn posix_safe_owner_rules() {
        assert!(posix_safe_owner(0, 0, 0o755, 501));
        assert!(posix_safe_owner(501, 20, 0o755, 501));
        assert!(posix_safe_owner(0, 80, 0o775, 501)); // Homebrew admin group
        assert!(!posix_safe_owner(502, 20, 0o755, 501)); // different uid
        assert!(!posix_safe_owner(501, 20, 0o757, 501)); // world-writable
        assert!(!posix_safe_owner(501, 20, 0o775, 501)); // non-trusted group-writable
    }

    #[test]
    fn path_filtering_and_child_env_strip_api_keys() {
        let dirs = path_directories(
            Some(":relative:/usr/bin:/tmp/cwd:/opt/bin"),
            Some(Path::new("/tmp/cwd")),
            false,
        );
        assert_eq!(
            dirs,
            vec![PathBuf::from("/usr/bin"), PathBuf::from("/opt/bin")]
        );

        let mut env = HashMap::new();
        env.insert("OPENAI_API_KEY".into(), "sk-secret".into());
        env.insert("ANTHROPIC_API_KEY".into(), "sk-ant-secret".into());
        env.insert("HOME".into(), "/Users/test".into());
        env.insert("LC_ALL".into(), "en_US.UTF-8".into());
        env.insert("HTTPS_PROXY".into(), "http://127.0.0.1:8080".into());

        let trimmed = child_env_with_trust(
            Path::new("/usr/local/bin/codex"),
            &env,
            Path::new("/Users/test"),
            &[],
            false,
            |_| true,
        );
        assert!(!trimmed.contains_key("OPENAI_API_KEY"));
        assert!(!trimmed.contains_key("ANTHROPIC_API_KEY"));
        assert_eq!(trimmed.get("HOME").map(String::as_str), Some("/Users/test"));
        assert_eq!(
            trimmed.get("LC_ALL").map(String::as_str),
            Some("en_US.UTF-8")
        );
        assert!(trimmed.get("PATH").unwrap().contains("/usr/local/bin"));
    }

    #[test]
    fn launch_argv_locks_down_features_and_mcp_servers() {
        let features =
            parse_available_features("shell_tool  on\napps  on\nweb_search_request  on\n");
        let mcp = parse_mcp_server_names(r#"[{"name":"github"},{"name":"linear_1"}]"#);
        let argv = build_launch_argv(Path::new("/usr/local/bin/codex"), &features, mcp.as_deref())
            .expect("valid launch argv");
        assert!(argv.contains(&"app-server".to_string()));
        assert!(argv.contains(&"shell_tool".to_string()));
        assert!(argv.contains(&"web_search=\"disabled\"".to_string()));
        assert!(argv.contains(&"mcp_servers.github.enabled=false".to_string()));
        assert!(argv.contains(&"mcp_servers.linear_1.enabled=false".to_string()));

        let disabled = disabled_mcp_servers(&argv);
        assert!(disabled.contains("github"));
        assert!(disabled.contains("linear_1"));

        // Missing shell_tool fails closed.
        let no_shell = parse_available_features("apps on\n");
        assert!(
            build_launch_argv(Path::new("/usr/local/bin/codex"), &no_shell, Some(&[])).is_err()
        );

        // Unreadable MCP list fails closed.
        assert!(build_launch_argv(Path::new("/usr/local/bin/codex"), &features, None).is_err());

        // Non-bare-key MCP server name fails closed.
        let bad_mcp = vec!["bad.server".to_string()];
        assert!(
            build_launch_argv(Path::new("/usr/local/bin/codex"), &features, Some(&bad_mcp))
                .is_err()
        );
    }

    #[test]
    fn split_lines_and_build_input_multimodal() {
        let lines = split_lines(&json!({
            "lines": ["  click 10 20 \r\n\n type \"hi\" ", "   ", "done \"ok\""]
        }));
        assert_eq!(lines, vec!["click 10 20", "type \"hi\"", "done \"ok\""]);

        let messages = vec![
            ChatMessage::new("system", "Use Freefall grammar."),
            ChatMessage::new("user", "Open browser"),
            ChatMessage::new("assistant", "click 10 20"),
        ];
        let frames = vec![VisionFrame::new("image/png", vec![0x89, 0x50, 0x4E, 0x47])];
        let (instructions, items) = build_input(&messages, &frames);
        assert!(instructions.starts_with(TOOL_PREAMBLE));
        assert!(instructions.contains("Use Freefall grammar."));
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["type"], "image");
        assert!(
            items[0]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
        assert_eq!(items[1]["type"], "text");
        assert!(
            items[1]["text"]
                .as_str()
                .unwrap()
                .contains("[user]\nOpen browser")
        );
        assert!(
            items[1]["text"]
                .as_str()
                .unwrap()
                .contains("[assistant]\nclick 10 20")
        );
    }

    #[tokio::test]
    async fn client_verify_no_mcp_and_streaming_turn_with_dedup() {
        let transport = Arc::new(MockTransport::new(|msg, tx| {
            let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
            let id = msg.get("id").and_then(Value::as_u64);
            match method {
                "initialize" => {
                    let _ = tx.send(Some(json!({ "id": id, "result": { "ok": true } })));
                }
                "account/read" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": {
                            "account": {
                                "type": "chatgpt",
                                "planType": "plus"
                            }
                        }
                    })));
                }
                "mcpServerStatus/list" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": {
                            "data": [{ "name": "github", "tools": [] }]
                        }
                    })));
                }
                "thread/start" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": { "thread": { "id": "thr_1" } }
                    })));
                }
                "turn/start" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": { "turn": { "id": "turn_1" } }
                    })));
                    // First tool call
                    let _ = tx.send(Some(json!({
                        "id": 100,
                        "method": "item/tool/call",
                        "params": {
                            "threadId": "thr_1",
                            "tool": TOOL_NAME,
                            "callId": "call_1",
                            "arguments": { "lines": ["click 100 200", "press enter"] }
                        }
                    })));
                    // Retryable error followed by duplicate delivery of call_1
                    let _ = tx.send(Some(json!({
                        "method": "error",
                        "params": { "threadId": "thr_1", "willRetry": true, "error": { "message": "transient" } }
                    })));
                    let _ = tx.send(Some(json!({
                        "id": 101,
                        "method": "item/tool/call",
                        "params": {
                            "threadId": "thr_1",
                            "tool": TOOL_NAME,
                            "callId": "call_1",
                            "arguments": { "lines": ["click 100 200", "press enter"] }
                        }
                    })));
                    let _ = tx.send(Some(json!({
                        "method": "thread/tokenUsage/updated",
                        "params": {
                            "threadId": "thr_1",
                            "tokenUsage": { "last": { "inputTokens": 420, "outputTokens": 35 } }
                        }
                    })));
                    let _ = tx.send(Some(json!({
                        "method": "turn/completed",
                        "params": { "threadId": "thr_1", "turn": { "id": "turn_1", "status": "completed" } }
                    })));
                }
                _ => {}
            }
        }));

        let client = Arc::new(CodexClient::new(transport.clone()));
        let acct = client
            .start("0.4.0")
            .await
            .expect("start ok")
            .expect("account");
        assert!(acct.is_chatgpt_plan());
        assert_eq!(acct.plan_type.as_deref(), Some("plus"));

        let mut disabled = HashSet::new();
        disabled.insert("github".to_string());
        client.verify_no_mcp(&disabled).await.expect("mcp verified");

        let provider = ChatGptPlanProvider::new("default", None, None, "low");
        let mut streamed = Vec::new();
        let res = provider
            .execute_turn(&client, &[ChatMessage::new("user", "click it")], &[], |d| {
                streamed.push(d.text.clone())
            })
            .await
            .expect("turn ok");

        assert_eq!(streamed, vec!["click 100 200\n", "press enter\n"]);
        assert_eq!(res.deltas.len(), 2);
        assert_eq!(res.deltas[0].offset, 0);
        assert_eq!(res.deltas[1].offset, "click 100 200\n".len());
        assert_eq!(res.timing.input_tokens, Some(420));
        assert_eq!(res.timing.output_tokens, Some(35));

        client.close().await;
    }

    #[tokio::test]
    async fn disallowed_approval_request_is_denied_and_fails_closed() {
        let transport = Arc::new(MockTransport::new(|msg, tx| {
            let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
            let id = msg.get("id").and_then(Value::as_u64);
            match method {
                "initialize" => {
                    let _ = tx.send(Some(json!({ "id": id, "result": {} })));
                }
                "account/read" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": { "account": { "type": "chatgpt" } }
                    })));
                }
                "thread/start" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": { "thread": { "id": "thr_2" } }
                    })));
                }
                "turn/start" => {
                    let _ = tx.send(Some(json!({
                        "id": id,
                        "result": { "turn": { "id": "turn_2" } }
                    })));
                    let _ = tx.send(Some(json!({
                        "id": 77,
                        "method": "item/commandExecution/requestApproval",
                        "params": { "threadId": "thr_2" }
                    })));
                }
                "turn/interrupt" => {
                    let _ = tx.send(Some(json!({ "id": id, "result": {} })));
                }
                _ => {}
            }
        }));

        let client = Arc::new(CodexClient::new(transport.clone()));
        client.start("0.4.0").await.expect("start ok");

        let provider = ChatGptPlanProvider::new("default", None, None, "low");
        let err = provider
            .execute_turn(
                &client,
                &[ChatMessage::new("user", "run shell")],
                &[],
                |_| {},
            )
            .await
            .expect_err("must fail closed");
        assert!(matches!(err, ProviderError::PolicyRejected(_)));

        // Give the spawned turn/interrupt task a moment to send.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let sent = transport.sent_messages();
        assert!(sent.iter().any(|m| {
            m.get("id").and_then(Value::as_u64) == Some(77)
                && m.get("result")
                    .and_then(|r| r.get("decision"))
                    .and_then(Value::as_str)
                    == Some("cancel")
        }));
        assert!(
            sent.iter()
                .any(|m| { m.get("method").and_then(Value::as_str) == Some("turn/interrupt") })
        );

        client.close().await;
    }
}
