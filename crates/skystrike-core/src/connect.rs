//! Non-destructive coding-agent MCP auto-configurator (`connect` / `disconnect`) and
//! SHA-256 manifest-verified `SKILL.md` installer.
//!
//! Covers all 7 coding-agent hosts:
//! - [`HostClient::ClaudeCode`] (`~/.claude.json`, Standard JSON)
//! - [`HostClient::Codex`] (`~/.codex/config.toml`, comment-preserving TOML)
//! - [`HostClient::Cursor`] (`~/.cursor/mcp.json`, Standard JSON)
//! - [`HostClient::Antigravity`] (`~/.gemini/config/mcp_config.json`, Standard JSON)
//! - [`HostClient::GeminiCli`] (`~/.gemini/settings.json`, Standard JSON)
//! - [`HostClient::OpenCode`] (`~/.config/opencode/opencode.json`, OpenCode JSON)
//! - [`HostClient::GitHubCopilot`] (`~/.copilot/mcp-config.json`, Copilot JSON)
//!
//! Security & integrity invariants:
//! - Refuses symbolic links, Windows NTFS reparse points/junctions, non-regular files,
//!   and multi-hardlink files (`nlink > 1`) before writing.
//! - Atomic write protocol: unique sibling `create_new` temp file -> permission copy ->
//!   `sync_all()` -> `fs::rename()` with automatic temp cleanup on error.
//! - Preserves UTF-8 BOMs, existing sibling servers/providers/models, and ALL TOML
//!   comments and formatting when patching or unpatching `config.toml`.
//! - `SKILL.md` installation writes `.skystrike-skill-manifest.json` with FIPS 180-4
//!   SHA-256 verification and refuses to overwrite or delete locally modified skills
//!   unless `force == true`.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ledger::json_codec::{
    JsonValue, from_json_str, parse_json_str, sha256_hex, to_json_value,
};
use crate::mcp_server::protocol::{
    as_array, as_object, as_object_mut, jarr, jbool, jobj, jstr, to_pretty_json,
};

/// Server entry key written into every host MCP configuration.
pub const MCP_SERVER_KEY: &str = "skystrike";
/// Embedded SkyStrike `SKILL.md` bundled directly into the binary.
pub const EMBEDDED_SKILL_MD: &str = include_str!("../../../skills/skystrike/SKILL.md");
/// Skill directory basename installed under each host's skills folder.
pub const SKILL_DIR_NAME: &str = "skystrike";
/// Skill markdown filename.
pub const SKILL_FILENAME: &str = "SKILL.md";
/// SHA-256 drift-detection manifest filename placed beside `SKILL.md`.
pub const SKILL_MANIFEST_FILENAME: &str = ".skystrike-skill-manifest.json";
/// Current schema version of `.skystrike-skill-manifest.json`.
pub const SKILL_MANIFEST_SCHEMA_VERSION: u8 = 1;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Linux desktop session environment variable names forwarded by Codex when running on Linux.
pub const CODEX_LINUX_ENV_VARS: &[&str] = &[
    "WAYLAND_DISPLAY",
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "XDG_SESSION_TYPE",
    "XDG_CURRENT_DESKTOP",
    "DBUS_SESSION_BUS_ADDRESS",
    "SKYSTRIKE_SESSION",
];

// ============================================================================
// Errors & Outcomes
// ============================================================================

/// Typed errors produced by host config patching and `SKILL.md` installation.
#[derive(Debug, Error)]
pub enum ConnectError {
    #[error("unknown host client '{0}'")]
    UnknownHost(String),
    #[error("refusing symbolic link or reparse point at '{path}'")]
    SymlinkRefused { path: PathBuf },
    #[error("refusing multi-hardlink file at '{path}' (links={links})")]
    HardlinkRefused { path: PathBuf, links: u64 },
    #[error("path '{path}' is not a regular file")]
    NotRegularFile { path: PathBuf },
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("home directory could not be determined")]
    HomeUnavailable,
    #[error("invalid host configuration format: {0}")]
    InvalidConfigFormat(String),
    #[error(
        "skill at '{path}' was modified locally (expected sha256 {expected_sha256}, found {actual_sha256}); pass force=true to overwrite"
    )]
    SkillModifiedLocally {
        path: PathBuf,
        expected_sha256: String,
        actual_sha256: String,
    },
    #[error(
        "unmanaged existing skill at '{path}' (sha256 {actual_sha256}); pass force=true to replace"
    )]
    UnmanagedExistingSkill {
        path: PathBuf,
        actual_sha256: String,
    },
    #[error("corrupt skill manifest at '{path}': {detail}")]
    CorruptSkillManifest { path: PathBuf, detail: String },
    #[error("I/O failure during {operation} on '{path}': {source}")]
    Io {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Result status returned by [`connect`] and [`disconnect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectOutcome {
    Added,
    Updated,
    AlreadyConnected,
    Removed,
    AlreadyDisconnected,
}

/// Detailed report returned after connecting or disconnecting a host client.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectReport {
    pub host: HostClient,
    pub config_path: PathBuf,
    pub outcome: ConnectOutcome,
}

// ============================================================================
// 7 Coding-Agent HostClient Definitions
// ============================================================================

/// Configuration wire format used by a supported coding-agent host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostConfigFormat {
    /// Standard `{ "mcpServers": { "skystrike": { "command": ..., "args": ["mcp"] } } }`.
    StandardJson,
    /// GitHub Copilot `{ "mcpServers": { "skystrike": { "type": "local", "command": ..., "args": ["mcp"], "tools": ["*"] } } }`.
    CopilotJson,
    /// OpenCode `{ "mcp": { "servers": { "skystrike": { "type": "local", "command": [..., "mcp"], "pool": true, "cwd": ... } } } }`.
    OpenCodeJson,
    /// Codex TOML `[mcp_servers.skystrike]`.
    CodexToml,
}

/// All 7 supported coding-agent hosts for `skystrike-cli connect|disconnect <host>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HostClient {
    ClaudeCode,
    Codex,
    Cursor,
    Antigravity,
    GeminiCli,
    #[serde(rename = "opencode")]
    OpenCode,
    #[serde(rename = "github-copilot")]
    GitHubCopilot,
}

/// Static configuration descriptor for one [`HostClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostDescriptor {
    pub host: HostClient,
    pub cli_name: &'static str,
    pub format: HostConfigFormat,
    pub relative_config_path: &'static str,
    pub env_dir_override: Option<&'static str>,
    pub relative_skill_dir: &'static str,
}

/// Complete registry of all 7 supported coding-agent hosts.
pub const HOST_DESCRIPTORS: &[HostDescriptor] = &[
    HostDescriptor {
        host: HostClient::ClaudeCode,
        cli_name: "claude-code",
        format: HostConfigFormat::StandardJson,
        relative_config_path: ".claude.json",
        env_dir_override: Some("CLAUDE_CONFIG_DIR"),
        relative_skill_dir: ".claude/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::Codex,
        cli_name: "codex",
        format: HostConfigFormat::CodexToml,
        relative_config_path: ".codex/config.toml",
        env_dir_override: Some("CODEX_HOME"),
        relative_skill_dir: ".codex/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::Cursor,
        cli_name: "cursor",
        format: HostConfigFormat::StandardJson,
        relative_config_path: ".cursor/mcp.json",
        env_dir_override: None,
        relative_skill_dir: ".cursor/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::Antigravity,
        cli_name: "antigravity",
        format: HostConfigFormat::StandardJson,
        relative_config_path: ".gemini/config/mcp_config.json",
        env_dir_override: None,
        relative_skill_dir: ".gemini/config/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::GeminiCli,
        cli_name: "gemini-cli",
        format: HostConfigFormat::StandardJson,
        relative_config_path: ".gemini/settings.json",
        env_dir_override: None,
        relative_skill_dir: ".gemini/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::OpenCode,
        cli_name: "opencode",
        format: HostConfigFormat::OpenCodeJson,
        relative_config_path: ".config/opencode/opencode.json",
        env_dir_override: None,
        relative_skill_dir: ".config/opencode/skills/skystrike",
    },
    HostDescriptor {
        host: HostClient::GitHubCopilot,
        cli_name: "github-copilot",
        format: HostConfigFormat::CopilotJson,
        relative_config_path: ".copilot/mcp-config.json",
        env_dir_override: Some("COPILOT_HOME"),
        relative_skill_dir: ".copilot/skills/skystrike",
    },
];

impl HostClient {
    /// Returns all 7 supported coding-agent host variants.
    pub const fn all() -> &'static [Self] {
        &[
            Self::ClaudeCode,
            Self::Codex,
            Self::Cursor,
            Self::Antigravity,
            Self::GeminiCli,
            Self::OpenCode,
            Self::GitHubCopilot,
        ]
    }

    /// Returns the static [`HostDescriptor`] for this host.
    pub fn descriptor(self) -> &'static HostDescriptor {
        HOST_DESCRIPTORS
            .iter()
            .find(|d| d.host == self)
            .expect("every HostClient has a descriptor")
    }

    /// Canonical CLI slug for this host.
    pub fn cli_name(self) -> &'static str {
        self.descriptor().cli_name
    }

    /// Resolves the target config file path using explicit override > host env var > user home.
    pub fn resolve_config_path(
        self,
        explicit_override: Option<&Path>,
        env_dir_override: Option<&OsStr>,
        home_dir: Option<&Path>,
    ) -> Result<PathBuf, ConnectError> {
        if let Some(explicit) = explicit_override {
            if explicit.as_os_str().is_empty() {
                return Err(ConnectError::InvalidPath(
                    "explicit config path cannot be empty".into(),
                ));
            }
            return Ok(explicit.to_path_buf());
        }
        let desc = self.descriptor();
        if let Some(dir_os) =
            env_dir_override.filter(|v| v.to_str().is_none_or(|s| !s.trim().is_empty()))
        {
            let dir = PathBuf::from(dir_os);
            if !dir.is_absolute() {
                return Err(ConnectError::InvalidPath(format!(
                    "{} must be an absolute directory path",
                    desc.env_dir_override.unwrap_or("host config dir")
                )));
            }
            let file_name = Path::new(desc.relative_config_path)
                .file_name()
                .ok_or_else(|| ConnectError::InvalidPath("descriptor missing file name".into()))?;
            return Ok(dir.join(file_name));
        }
        let home = home_dir.ok_or(ConnectError::HomeUnavailable)?;
        Ok(join_slash_rel(home, desc.relative_config_path))
    }

    /// Resolves the host's default config path from live process environment.
    pub fn default_config_path(
        self,
        explicit_override: Option<&Path>,
    ) -> Result<PathBuf, ConnectError> {
        let env_val = self
            .descriptor()
            .env_dir_override
            .and_then(std::env::var_os);
        let home = detect_home_dir();
        self.resolve_config_path(explicit_override, env_val.as_deref(), home.as_deref())
    }
}

impl fmt::Display for HostClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cli_name())
    }
}

impl FromStr for HostClient {
    type Err = ConnectError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "claude-code" | "claude" | "claudecode" => Ok(Self::ClaudeCode),
            "codex" => Ok(Self::Codex),
            "cursor" => Ok(Self::Cursor),
            "antigravity" | "agy" => Ok(Self::Antigravity),
            "gemini-cli" | "gemini" | "geminicli" => Ok(Self::GeminiCli),
            "opencode" | "open-code" => Ok(Self::OpenCode),
            "github-copilot" | "copilot" | "github_copilot" => Ok(Self::GitHubCopilot),
            other => Err(ConnectError::UnknownHost(other.to_owned())),
        }
    }
}

fn join_slash_rel(base: &Path, rel: &str) -> PathBuf {
    let mut out = base.to_path_buf();
    for segment in rel.split('/') {
        if !segment.is_empty() {
            out.push(segment);
        }
    }
    out
}

/// Resolves the current user's home directory without external crates.
pub fn detect_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(p) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(p));
        }
        if let (Some(drive), Some(path)) =
            (std::env::var_os("HOMEDRIVE"), std::env::var_os("HOMEPATH"))
        {
            let mut full = PathBuf::from(drive);
            full.push(path);
            if !full.as_os_str().is_empty() {
                return Some(full);
            }
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

// ============================================================================
// Public Connect / Disconnect / Print-Config API
// ============================================================================

/// Atomically patches `host`'s configuration file to register `binary_path` as SkyStrike's
/// stdio MCP server (`["mcp"]`).
///
/// Refuses symlinks, NTFS reparse points, and multi-hardlink files. Preserves sibling
/// servers, BOMs, and all TOML comments.
pub fn connect(
    host: HostClient,
    binary_path: &Path,
    config_path_override: Option<&Path>,
) -> Result<ConnectReport, ConnectError> {
    let command = validate_binary_path(binary_path)?;
    let config_path = host.default_config_path(config_path_override)?;
    connect_at_path(host, command, &config_path)
}

/// Atomically patches `config_path` directly (useful for deterministic testing and explicit `--host-config`).
pub fn connect_at_path(
    host: HostClient,
    binary_path: &str,
    config_path: &Path,
) -> Result<ConnectReport, ConnectError> {
    if binary_path.trim().is_empty() || !Path::new(binary_path).is_absolute() {
        return Err(ConnectError::InvalidPath(
            "binary_path must be a non-empty absolute executable path".into(),
        ));
    }
    let original = read_existing_safe(config_path)?;
    let edited = edit_host_config(host, original.as_deref(), Some(binary_path), binary_path)?;
    let outcome = match edited {
        Some((outcome, next_content)) => {
            atomic_write_safe(config_path, next_content.as_bytes())?;
            outcome
        }
        None => ConnectOutcome::AlreadyConnected,
    };
    Ok(ConnectReport {
        host,
        config_path: config_path.to_path_buf(),
        outcome,
    })
}

/// Atomically removes SkyStrike's managed MCP server entry from `host`'s config file.
///
/// Only removes an entry whose command matches `expected_binary_path` (or the current
/// executable when `None`) and whose shape is strictly SkyStrike-managed, never touching
/// user-customized wrappers or sibling entries.
pub fn disconnect(
    host: HostClient,
    expected_binary_path: Option<&Path>,
    config_path_override: Option<&Path>,
) -> Result<ConnectReport, ConnectError> {
    let owned_exe = match expected_binary_path {
        Some(p) => p.to_path_buf(),
        None => std::env::current_exe().map_err(|e| ConnectError::Io {
            operation: "current_exe",
            path: PathBuf::new(),
            source: e,
        })?,
    };
    let expected = validate_binary_path(&owned_exe)?;
    let config_path = host.default_config_path(config_path_override)?;
    disconnect_at_path(host, expected, &config_path)
}

/// Atomically unpatches `config_path` directly.
pub fn disconnect_at_path(
    host: HostClient,
    expected_binary_path: &str,
    config_path: &Path,
) -> Result<ConnectReport, ConnectError> {
    let original = read_existing_safe(config_path)?;
    let Some(existing_text) = original else {
        return Ok(ConnectReport {
            host,
            config_path: config_path.to_path_buf(),
            outcome: ConnectOutcome::AlreadyDisconnected,
        });
    };
    let edited = edit_host_config(host, Some(&existing_text), None, expected_binary_path)?;
    let outcome = match edited {
        Some((outcome, next_content)) => {
            atomic_write_safe(config_path, next_content.as_bytes())?;
            outcome
        }
        None => ConnectOutcome::AlreadyDisconnected,
    };
    Ok(ConnectReport {
        host,
        config_path: config_path.to_path_buf(),
        outcome,
    })
}

/// Renders a read-only copy/paste configuration snippet (`skystrike-cli mcp --print-config`).
pub fn print_config_snippet(host: HostClient, binary_path: &Path) -> Result<String, ConnectError> {
    let cmd = validate_binary_path(binary_path)?;
    match edit_host_config(host, None, Some(cmd), cmd)? {
        Some((_, text)) => Ok(text),
        None => Err(ConnectError::InvalidConfigFormat(
            "failed to render snippet".into(),
        )),
    }
}

fn validate_binary_path(binary_path: &Path) -> Result<&str, ConnectError> {
    if !binary_path.is_absolute() {
        return Err(ConnectError::InvalidPath(format!(
            "binary path '{}' must be absolute",
            binary_path.display()
        )));
    }
    let s = binary_path
        .to_str()
        .ok_or_else(|| ConnectError::InvalidPath("binary path must be valid UTF-8".into()))?;
    if s.trim().is_empty() || s.contains('\0') || s.contains('\n') || s.contains('\r') {
        return Err(ConnectError::InvalidPath(
            "binary path contains invalid control characters".into(),
        ));
    }
    Ok(s)
}

fn edit_host_config(
    host: HostClient,
    original: Option<&str>,
    binary_to_add: Option<&str>,
    expected_managed_binary: &str,
) -> Result<Option<(ConnectOutcome, String)>, ConnectError> {
    match host.descriptor().format {
        HostConfigFormat::CodexToml => edit_codex_toml(
            original.unwrap_or(""),
            binary_to_add,
            expected_managed_binary,
            default_codex_env_vars(),
        ),
        HostConfigFormat::StandardJson => edit_json_config(
            original.unwrap_or("{}"),
            binary_to_add,
            expected_managed_binary,
            JsonProfile::Standard,
        ),
        HostConfigFormat::CopilotJson => edit_json_config(
            original.unwrap_or("{}"),
            binary_to_add,
            expected_managed_binary,
            JsonProfile::Copilot,
        ),
        HostConfigFormat::OpenCodeJson => edit_json_config(
            original.unwrap_or("{}"),
            binary_to_add,
            expected_managed_binary,
            JsonProfile::OpenCode,
        ),
    }
}

fn default_codex_env_vars() -> &'static [&'static str] {
    if cfg!(target_os = "linux") {
        CODEX_LINUX_ENV_VARS
    } else {
        &[]
    }
}

// ============================================================================
// JSON Config Patch / Unpatch (Standard, Copilot, OpenCode)
// ============================================================================

#[derive(Clone, Copy)]
enum JsonProfile {
    Standard,
    Copilot,
    OpenCode,
}

fn edit_json_config(
    raw: &str,
    binary_to_add: Option<&str>,
    expected_managed_binary: &str,
    profile: JsonProfile,
) -> Result<Option<(ConnectOutcome, String)>, ConnectError> {
    let has_bom = raw.starts_with('\u{feff}');
    let body = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let body_trimmed = body.trim();
    let mut root = if body_trimmed.is_empty() {
        jobj([])
    } else {
        parse_json_str(body_trimmed)
            .map_err(|e| ConnectError::InvalidConfigFormat(e.to_string()))?
    };
    let root_map = as_object_mut(&mut root)
        .ok_or_else(|| ConnectError::InvalidConfigFormat("JSON root must be an object".into()))?;

    let changed = match profile {
        JsonProfile::Standard => {
            edit_mcp_servers_map(root_map, binary_to_add, expected_managed_binary, false)?
        }
        JsonProfile::Copilot => {
            edit_mcp_servers_map(root_map, binary_to_add, expected_managed_binary, true)?
        }
        JsonProfile::OpenCode => {
            edit_opencode_map(root_map, binary_to_add, expected_managed_binary)?
        }
    };

    if !changed {
        return Ok(None);
    }

    let mut rendered =
        to_pretty_json(&root).map_err(|e| ConnectError::InvalidConfigFormat(e.to_string()))?;
    if has_bom {
        rendered.insert(0, '\u{feff}');
    }
    rendered.push('\n');
    let outcome = if binary_to_add.is_some() {
        ConnectOutcome::Added
    } else {
        ConnectOutcome::Removed
    };
    Ok(Some((outcome, rendered)))
}

fn standard_entry(command: &str) -> JsonValue {
    jobj([
        ("command", jstr(command)),
        ("args", jarr(vec![jstr("mcp")])),
    ])
}

fn copilot_entry(command: &str) -> JsonValue {
    jobj([
        ("type", jstr("local")),
        ("command", jstr(command)),
        ("args", jarr(vec![jstr("mcp")])),
        ("tools", jarr(vec![jstr("*")])),
    ])
}

fn opencode_pool_cwd(command: &str) -> Option<&str> {
    Path::new(command)
        .parent()
        .filter(|dir| dir.is_absolute() && !dir.as_os_str().is_empty())
        .and_then(Path::to_str)
}

fn opencode_entry(command: &str) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("type".to_owned(), jstr("local"));
    map.insert("command".to_owned(), jarr(vec![jstr(command), jstr("mcp")]));
    map.insert("pool".to_owned(), jbool(true));
    if let Some(dir) = opencode_pool_cwd(command) {
        map.insert("cwd".to_owned(), jstr(dir));
    }
    JsonValue::Object(map)
}

fn is_managed_standard_json(entry: &JsonValue, expected_binary: &str) -> bool {
    as_object(entry).is_some_and(|obj| {
        obj.len() == 2
            && obj.get("command").and_then(JsonValue::as_str) == Some(expected_binary)
            && obj.get("args") == Some(&jarr(vec![jstr("mcp")]))
    })
}

fn is_managed_copilot_json(entry: &JsonValue, expected_binary: &str) -> bool {
    as_object(entry).is_some_and(|obj| {
        obj.len() == 4
            && obj.get("type").and_then(JsonValue::as_str) == Some("local")
            && obj.get("command").and_then(JsonValue::as_str) == Some(expected_binary)
            && obj.get("args") == Some(&jarr(vec![jstr("mcp")]))
            && obj.get("tools") == Some(&jarr(vec![jstr("*")]))
    })
}

fn is_managed_opencode_json(entry: &JsonValue, expected_binary: &str) -> bool {
    as_object(entry).is_some_and(|obj| {
        let pool = obj.get("pool");
        let cwd = obj.get("cwd");
        let expected_len = 2 + usize::from(pool.is_some()) + usize::from(cwd.is_some());
        obj.len() == expected_len
            && pool.is_none_or(|v| *v == jbool(true))
            && obj.get("type").and_then(JsonValue::as_str) == Some("local")
            && obj.get("command").and_then(as_array).is_some_and(|arr| {
                arr.len() == 2
                    && arr[0].as_str() == Some(expected_binary)
                    && arr[1].as_str() == Some("mcp")
            })
            && cwd.is_none_or(|v| {
                opencode_pool_cwd(expected_binary).is_some_and(|dir| v.as_str() == Some(dir))
            })
    })
}

fn edit_mcp_servers_map(
    root: &mut BTreeMap<String, JsonValue>,
    binary_to_add: Option<&str>,
    expected_managed_binary: &str,
    copilot: bool,
) -> Result<bool, ConnectError> {
    if let Some(command) = binary_to_add {
        let servers_val = root
            .entry("mcpServers".to_owned())
            .or_insert_with(|| jobj([]));
        let servers = as_object_mut(servers_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcpServers' must be a JSON object".into())
        })?;
        if servers.contains_key(MCP_SERVER_KEY) {
            return Ok(false);
        }
        let entry = if copilot {
            copilot_entry(command)
        } else {
            standard_entry(command)
        };
        servers.insert(MCP_SERVER_KEY.to_owned(), entry);
        Ok(true)
    } else {
        let Some(servers_val) = root.get_mut("mcpServers") else {
            return Ok(false);
        };
        let servers = as_object_mut(servers_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcpServers' must be a JSON object".into())
        })?;
        let managed = servers.get(MCP_SERVER_KEY).is_some_and(|e| {
            if copilot {
                is_managed_copilot_json(e, expected_managed_binary)
            } else {
                is_managed_standard_json(e, expected_managed_binary)
            }
        });
        if !managed {
            return Ok(false);
        }
        servers.remove(MCP_SERVER_KEY);
        if servers.is_empty() {
            root.remove("mcpServers");
        }
        Ok(true)
    }
}

fn edit_opencode_map(
    root: &mut BTreeMap<String, JsonValue>,
    binary_to_add: Option<&str>,
    expected_managed_binary: &str,
) -> Result<bool, ConnectError> {
    if let Some(command) = binary_to_add {
        let mcp_val = root.entry("mcp".to_owned()).or_insert_with(|| jobj([]));
        let mcp = as_object_mut(mcp_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcp' must be a JSON object".into())
        })?;
        let servers_val = mcp.entry("servers".to_owned()).or_insert_with(|| jobj([]));
        let servers = as_object_mut(servers_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcp.servers' must be a JSON object".into())
        })?;
        if servers.contains_key(MCP_SERVER_KEY) {
            return Ok(false);
        }
        servers.insert(MCP_SERVER_KEY.to_owned(), opencode_entry(command));
        Ok(true)
    } else {
        let Some(mcp_val) = root.get_mut("mcp") else {
            return Ok(false);
        };
        let mcp = as_object_mut(mcp_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcp' must be a JSON object".into())
        })?;
        let Some(servers_val) = mcp.get_mut("servers") else {
            return Ok(false);
        };
        let servers = as_object_mut(servers_val).ok_or_else(|| {
            ConnectError::InvalidConfigFormat("'mcp.servers' must be a JSON object".into())
        })?;
        if !servers
            .get(MCP_SERVER_KEY)
            .is_some_and(|e| is_managed_opencode_json(e, expected_managed_binary))
        {
            return Ok(false);
        }
        servers.remove(MCP_SERVER_KEY);
        if servers.is_empty() {
            mcp.remove("servers");
        }
        if mcp.is_empty() {
            root.remove("mcp");
        }
        Ok(true)
    }
}

// ============================================================================
// Pure-Rust Comment-Preserving Codex TOML Safe Merge / Unmerge
// ============================================================================

/// Pure-Rust comment-preserving editor for Codex `~/.codex/config.toml`.
///
/// Preserves every `#` comment, inline comment, blank line, line-ending style (`\r\n` vs `\n`),
/// key ordering, and unrelated table verbatim while safely adding, updating, or removing
/// `[mcp_servers.skystrike]`.
pub fn edit_codex_toml(
    raw: &str,
    binary_to_add: Option<&str>,
    expected_managed_binary: &str,
    env_vars: &[&str],
) -> Result<Option<(ConnectOutcome, String)>, ConnectError> {
    let has_bom = raw.starts_with('\u{feff}');
    let body = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let eol = if body.contains("\r\n") { "\r\n" } else { "\n" };

    let lines: Vec<String> = if body.is_empty() {
        Vec::new()
    } else {
        body.split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_owned())
            .collect()
    };
    // Trim a single trailing empty sentinel produced by split('\n') on trailing newline.
    let mut lines = lines;
    if body.ends_with('\n') && lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    // Locate all `[...]` section headers and check for malformed inline `mcp_servers = ...`.
    let mut target_ranges: Vec<(usize, usize)> = Vec::new();
    let mut current_header: Option<String> = None;
    let mut current_start = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        if let Some(hdr) = parse_toml_section_header(line)? {
            if current_header.as_deref() == Some("mcp_servers.skystrike") {
                target_ranges.push((current_start, idx));
            }
            current_header = Some(hdr);
            current_start = idx;
        } else if current_header.is_none()
            && let Some((key, val)) = parse_toml_kv(line)
            && key == "mcp_servers"
        {
            // Refuse malformed non-table `mcp_servers = ...` assignment at root.
            if !val.trim().starts_with('{') {
                return Err(ConnectError::InvalidConfigFormat(
                    "'mcp_servers' must be a TOML table".into(),
                ));
            }
            return Err(ConnectError::InvalidConfigFormat(
                "inline 'mcp_servers = { ... }' table cannot be safely merged; expand to [mcp_servers]".into(),
            ));
        }
    }
    if current_header.as_deref() == Some("mcp_servers.skystrike") {
        target_ranges.push((current_start, lines.len()));
    }
    if target_ranges.len() > 1 {
        return Err(ConnectError::InvalidConfigFormat(
            "duplicate [mcp_servers.skystrike] sections found".into(),
        ));
    }

    if let Some(command) = binary_to_add {
        if let Some(&(start, end)) = target_ranges.first() {
            // Section already exists: only upgrade managed entries missing required env_vars.
            let entries = parse_section_entries(&lines[start + 1..end])?;
            if env_vars.is_empty()
                || !is_managed_toml_section(&entries, expected_managed_binary, env_vars)
                || entries.contains_key("env_vars")
            {
                return Ok(None);
            }
            // Insert `env_vars = [...]` directly after the last non-blank entry line in the section.
            let mut insert_at = end;
            while insert_at > start + 1 && lines[insert_at - 1].trim().is_empty() {
                insert_at -= 1;
            }
            lines.insert(
                insert_at,
                format!("env_vars = {}", format_toml_string_array(env_vars)),
            );
            return Ok(Some((
                ConnectOutcome::Updated,
                join_toml_lines(&lines, eol, has_bom),
            )));
        }

        // Append brand-new `[mcp_servers.skystrike]` block preserving all prior comments/tables.
        if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.push(String::new());
        }
        lines.push(format!("[mcp_servers.{MCP_SERVER_KEY}]"));
        lines.push(format!("command = {}", format_toml_string(command)));
        lines.push(format!("args = {}", format_toml_string_array(&["mcp"])));
        if !env_vars.is_empty() {
            lines.push(format!("env_vars = {}", format_toml_string_array(env_vars)));
        }
        Ok(Some((
            ConnectOutcome::Added,
            join_toml_lines(&lines, eol, has_bom),
        )))
    } else {
        let Some(&(start, end)) = target_ranges.first() else {
            return Ok(None);
        };
        let entries = parse_section_entries(&lines[start + 1..end])?;
        if !is_managed_toml_section(&entries, expected_managed_binary, env_vars) {
            return Ok(None);
        }

        // Remove the `[mcp_servers.skystrike]` block (and one leading blank separator line if safe).
        let mut remove_start = start;
        if remove_start > 0 && lines[remove_start - 1].trim().is_empty() && end == lines.len() {
            remove_start -= 1;
        }
        lines.drain(remove_start..end);
        // Avoid double blank lines at splice point without touching comment lines.
        if remove_start > 0
            && remove_start < lines.len()
            && lines[remove_start - 1].trim().is_empty()
            && lines[remove_start].trim().is_empty()
        {
            lines.remove(remove_start);
        }
        Ok(Some((
            ConnectOutcome::Removed,
            join_toml_lines(&lines, eol, has_bom),
        )))
    }
}

fn join_toml_lines(lines: &[String], eol: &str, has_bom: bool) -> String {
    let mut out = String::new();
    if has_bom {
        out.push('\u{feff}');
    }
    if lines.is_empty() {
        return out;
    }
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push_str(eol);
        }
        out.push_str(line);
    }
    out.push_str(eol);
    out
}

/// Strips a trailing `# ...` comment outside quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' => return &line[..i],
                _ => {}
            }
        }
    }
    line
}

fn parse_toml_section_header(line: &str) -> Result<Option<String>, ConnectError> {
    let clean = strip_toml_comment(line).trim();
    if !clean.starts_with('[') {
        return Ok(None);
    }
    let inner = if let Some(s) = clean.strip_prefix("[[").and_then(|s| s.strip_suffix("]]")) {
        s.trim()
    } else if let Some(s) = clean.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        s.trim()
    } else {
        return Err(ConnectError::InvalidConfigFormat(format!(
            "unterminated TOML section header '{clean}'"
        )));
    };
    if inner.is_empty() {
        return Err(ConnectError::InvalidConfigFormat(
            "empty TOML section header".into(),
        ));
    }
    // Normalize dotted segments (stripping optional quotes around segments).
    let normalized = inner
        .split('.')
        .map(|seg| {
            let t = seg.trim();
            t.strip_prefix('"')
                .and_then(|x| x.strip_suffix('"'))
                .or_else(|| t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')))
                .unwrap_or(t)
        })
        .collect::<Vec<_>>()
        .join(".");
    Ok(Some(normalized))
}

fn parse_toml_kv(line: &str) -> Option<(&str, &str)> {
    let clean = strip_toml_comment(line).trim();
    if clean.is_empty() || clean.starts_with('[') {
        return None;
    }
    let (k, v) = clean.split_once('=')?;
    Some((k.trim(), v.trim()))
}

fn parse_section_entries(
    section_lines: &[String],
) -> Result<BTreeMap<String, String>, ConnectError> {
    let mut map = BTreeMap::new();
    for line in section_lines {
        let clean = strip_toml_comment(line).trim();
        if clean.is_empty() {
            continue;
        }
        let Some((k, v)) = clean.split_once('=') else {
            return Err(ConnectError::InvalidConfigFormat(format!(
                "malformed TOML line inside [mcp_servers.{MCP_SERVER_KEY}]: '{clean}'"
            )));
        };
        let key = k.trim().to_owned();
        if map.insert(key.clone(), v.trim().to_owned()).is_some() {
            return Err(ConnectError::InvalidConfigFormat(format!(
                "duplicate TOML key '{key}'"
            )));
        }
    }
    Ok(map)
}

fn is_managed_toml_section(
    entries: &BTreeMap<String, String>,
    expected_binary: &str,
    expected_env_vars: &[&str],
) -> bool {
    let has_env = entries.contains_key("env_vars");
    if entries.len() != 2 + usize::from(has_env) {
        return false;
    }
    let Some(cmd_raw) = entries.get("command") else {
        return false;
    };
    let Some(args_raw) = entries.get("args") else {
        return false;
    };
    if parse_toml_string(cmd_raw).as_deref() != Some(expected_binary) {
        return false;
    }
    if parse_toml_string_array(args_raw).as_deref() != Some(&["mcp".to_owned()][..]) {
        return false;
    }
    if let Some(env_raw) = entries.get("env_vars") {
        let expected: Vec<String> = expected_env_vars.iter().map(|s| (*s).to_owned()).collect();
        if expected.is_empty()
            || parse_toml_string_array(env_raw).as_deref() != Some(expected.as_slice())
        {
            return false;
        }
    }
    true
}

fn format_toml_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_toml_string_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format_toml_string(item));
    }
    out.push(']');
    out
}

fn parse_toml_string(raw: &str) -> Option<String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Some(inner.to_owned());
    }
    let inner = s.strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                _ => return None,
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn parse_toml_string_array(raw: &str) -> Option<Vec<String>> {
    let inner = raw.trim().strip_prefix('[')?.strip_suffix(']')?.trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for ch in inner.chars() {
        if in_double {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            current.push(ch);
            if ch == '\'' {
                in_single = false;
            }
        } else if ch == ',' {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                items.push(parse_toml_string(trimmed)?);
            }
            current.clear();
        } else {
            if ch == '"' {
                in_double = true;
            } else if ch == '\'' {
                in_single = true;
            }
            current.push(ch);
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        items.push(parse_toml_string(tail)?);
    }
    Some(items)
}

// ============================================================================
// Symlink / Reparse-Point / Hardlink Refusal & Atomic File Write
// ============================================================================

fn check_not_symlink_or_reparse(path: &Path) -> Result<Option<fs::Metadata>, ConnectError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(ConnectError::Io {
                operation: "symlink_metadata",
                path: path.to_path_buf(),
                source: e,
            });
        }
    };
    if is_symlink_or_reparse(&meta) {
        return Err(ConnectError::SymlinkRefused {
            path: path.to_path_buf(),
        });
    }
    Ok(Some(meta))
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
    }
    #[cfg(not(windows))]
    {
        meta.file_type().is_symlink()
    }
}

/// On macOS, `/var`, `/tmp`, and `/etc` are SIP-protected Apple OS symlinks into `/private/...`.
#[cfg(target_os = "macos")]
fn is_macos_sip_root_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var" | "/tmp" | "/etc"))
        && fs::read_link(path)
            .ok()
            .and_then(|t| t.to_str().map(|s| s.starts_with("private/")))
            .unwrap_or(false)
}

#[cfg(not(target_os = "macos"))]
fn is_macos_sip_root_symlink(_path: &Path) -> bool {
    false
}

/// Validates that `path` (if present) is a regular file with `nlink == 1` and zero symlinks
/// or NTFS reparse points along its existing parent directory chain.
pub fn ensure_safe_regular_file(path: &Path) -> Result<Option<fs::Permissions>, ConnectError> {
    // Reject symlinks/junctions on any existing ancestor directory component.
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let mut cursor = PathBuf::new();
        for comp in parent.components() {
            cursor.push(comp.as_os_str());
            if is_macos_sip_root_symlink(&cursor) {
                continue;
            }
            if cursor.exists() || fs::symlink_metadata(&cursor).is_ok() {
                let _ = check_not_symlink_or_reparse(&cursor)?;
            }
        }
    }

    let Some(meta) = check_not_symlink_or_reparse(path)? else {
        return Ok(None);
    };
    if !meta.is_file() {
        return Err(ConnectError::NotRegularFile {
            path: path.to_path_buf(),
        });
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(ConnectError::HardlinkRefused {
                path: path.to_path_buf(),
                links: meta.nlink(),
            });
        }
    }

    #[cfg(windows)]
    {
        let (attrs, links) = win_fs::query_attributes_and_links(path)?;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(ConnectError::SymlinkRefused {
                path: path.to_path_buf(),
            });
        }
        if links > 1 {
            return Err(ConnectError::HardlinkRefused {
                path: path.to_path_buf(),
                links: u64::from(links),
            });
        }
    }

    Ok(Some(meta.permissions()))
}

fn read_existing_safe(path: &Path) -> Result<Option<String>, ConnectError> {
    if ensure_safe_regular_file(path)?.is_none() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| ConnectError::Io {
        operation: "read_to_string",
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok(Some(text))
}

fn atomic_write_safe(path: &Path, bytes: &[u8]) -> Result<(), ConnectError> {
    let existing_perms = ensure_safe_regular_file(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            ConnectError::InvalidPath(format!("path '{}' has no parent", path.display()))
        })?;
    fs::create_dir_all(parent).map_err(|e| ConnectError::Io {
        operation: "create_dir_all",
        path: parent.to_path_buf(),
        source: e,
    })?;
    let _ = check_not_symlink_or_reparse(parent)?;

    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = path
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("skystrike");
    let tmp_path = parent.join(format!(".{stem}.tmp.{}.{seq}", std::process::id()));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let write_res = (|| -> io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        if let Some(perms) = existing_perms {
            f.set_permissions(perms)?;
        }
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConnectError::Io {
            operation: "atomic_write",
            path: path.to_path_buf(),
            source: err,
        });
    }
    Ok(())
}

#[cfg(windows)]
mod win_fs {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    #[repr(C)]
    #[derive(Default)]
    struct Filetime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: Filetime,
        last_access_time: Filetime,
        last_write_time: Filetime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }

    pub(super) fn query_attributes_and_links(path: &Path) -> Result<(u32, u32), ConnectError> {
        let file = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .map_err(|e| ConnectError::Io {
                operation: "open_attributes",
                path: path.to_path_buf(),
                source: e,
            })?;
        let mut info = ByHandleFileInformation::default();
        // SAFETY: `file` owns a live Win32 file handle and `info` is valid writable memory.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        if ok == 0 {
            return Err(ConnectError::Io {
                operation: "GetFileInformationByHandle",
                path: path.to_path_buf(),
                source: io::Error::last_os_error(),
            });
        }
        Ok((info.file_attributes, info.number_of_links))
    }
}

// ============================================================================
// SKILL.md SHA-256 Manifest Installer
// ============================================================================

/// Target directory preset for deploying SkyStrike's embedded `SKILL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SkillTarget {
    Host(HostClient),
    SharedAgents,
}

impl SkillTarget {
    /// Resolves the destination skill directory beneath `home_dir`.
    pub fn resolve_dir(self, home_dir: &Path) -> PathBuf {
        match self {
            Self::Host(host) => join_slash_rel(home_dir, host.descriptor().relative_skill_dir),
            Self::SharedAgents => join_slash_rel(home_dir, ".agents/skills/skystrike"),
        }
    }
}

/// On-disk SHA-256 manifest written as `.skystrike-skill-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillManifest {
    pub schema_version: u8,
    pub skill_name: String,
    pub skill_sha256: String,
    pub installed_by_version: String,
}

/// Inspection outcome returned by [`skill_status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SkillStatus {
    NotInstalled,
    InstalledClean {
        sha256: String,
        up_to_date: bool,
    },
    ModifiedLocally {
        expected_sha256: String,
        actual_sha256: String,
    },
    UnmanagedExisting {
        actual_sha256: String,
    },
    CorruptManifest {
        detail: String,
    },
}

/// Result status returned by [`install_skill`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillInstallOutcome {
    Installed,
    Updated,
    UpToDate,
}

/// Result status returned by [`uninstall_skill`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillUninstallOutcome {
    Removed,
    AlreadyAbsent,
}

/// Computes the FIPS 180-4 SHA-256 hex digest of the embedded `skills/skystrike/SKILL.md`.
pub fn embedded_skill_sha256() -> String {
    sha256_hex(EMBEDDED_SKILL_MD.as_bytes())
}

/// Audits an installed skill directory against `.skystrike-skill-manifest.json` and the
/// embedded `SKILL.md` SHA-256 digest.
pub fn skill_status(target_dir: &Path) -> Result<SkillStatus, ConnectError> {
    skill_status_against(target_dir, EMBEDDED_SKILL_MD.as_bytes())
}

/// Audits `target_dir` against explicit `expected_latest_bytes`.
pub fn skill_status_against(
    target_dir: &Path,
    expected_latest_bytes: &[u8],
) -> Result<SkillStatus, ConnectError> {
    let skill_path = target_dir.join(SKILL_FILENAME);
    let manifest_path = target_dir.join(SKILL_MANIFEST_FILENAME);

    let skill_meta = ensure_safe_regular_file(&skill_path)?;
    let manifest_meta = ensure_safe_regular_file(&manifest_path)?;

    match (skill_meta, manifest_meta) {
        (None, None) => Ok(SkillStatus::NotInstalled),
        (None, Some(_)) => Ok(SkillStatus::CorruptManifest {
            detail: "manifest exists without SKILL.md".into(),
        }),
        (Some(_), None) => {
            let actual = read_file_sha256(&skill_path)?;
            Ok(SkillStatus::UnmanagedExisting {
                actual_sha256: actual,
            })
        }
        (Some(_), Some(_)) => {
            let manifest = match read_manifest(&manifest_path) {
                Ok(m) => m,
                Err(ConnectError::CorruptSkillManifest { detail, .. }) => {
                    return Ok(SkillStatus::CorruptManifest { detail });
                }
                Err(other) => return Err(other),
            };
            let actual = read_file_sha256(&skill_path)?;
            if actual != manifest.skill_sha256 {
                return Ok(SkillStatus::ModifiedLocally {
                    expected_sha256: manifest.skill_sha256,
                    actual_sha256: actual,
                });
            }
            let latest = sha256_hex(expected_latest_bytes);
            Ok(SkillStatus::InstalledClean {
                up_to_date: actual == latest,
                sha256: actual,
            })
        }
    }
}

/// Atomically installs or upgrades the embedded `SKILL.md` and `.skystrike-skill-manifest.json`
/// into `target_dir`.
///
/// Refuses to overwrite a locally edited or unmanaged `SKILL.md` unless `force == true`.
pub fn install_skill(target_dir: &Path, force: bool) -> Result<SkillInstallOutcome, ConnectError> {
    install_skill_bytes(target_dir, EMBEDDED_SKILL_MD.as_bytes(), force)
}

/// Atomically installs or upgrades arbitrary `skill_bytes` with SHA-256 manifest tracking.
pub fn install_skill_bytes(
    target_dir: &Path,
    skill_bytes: &[u8],
    force: bool,
) -> Result<SkillInstallOutcome, ConnectError> {
    let status = skill_status_against(target_dir, skill_bytes)?;
    let skill_path = target_dir.join(SKILL_FILENAME);
    let manifest_path = target_dir.join(SKILL_MANIFEST_FILENAME);

    let outcome = match status {
        SkillStatus::NotInstalled => SkillInstallOutcome::Installed,
        SkillStatus::InstalledClean {
            up_to_date: true, ..
        } => return Ok(SkillInstallOutcome::UpToDate),
        SkillStatus::InstalledClean {
            up_to_date: false, ..
        } => SkillInstallOutcome::Updated,
        SkillStatus::ModifiedLocally {
            expected_sha256,
            actual_sha256,
        } => {
            if !force {
                return Err(ConnectError::SkillModifiedLocally {
                    path: skill_path,
                    expected_sha256,
                    actual_sha256,
                });
            }
            SkillInstallOutcome::Updated
        }
        SkillStatus::UnmanagedExisting { actual_sha256 } => {
            if !force {
                return Err(ConnectError::UnmanagedExistingSkill {
                    path: skill_path,
                    actual_sha256,
                });
            }
            SkillInstallOutcome::Updated
        }
        SkillStatus::CorruptManifest { detail } => {
            if !force {
                return Err(ConnectError::CorruptSkillManifest {
                    path: manifest_path,
                    detail,
                });
            }
            SkillInstallOutcome::Updated
        }
    };

    let digest = sha256_hex(skill_bytes);
    let manifest = SkillManifest {
        schema_version: SKILL_MANIFEST_SCHEMA_VERSION,
        skill_name: SKILL_DIR_NAME.to_owned(),
        skill_sha256: digest,
        installed_by_version: env!("CARGO_PKG_VERSION").to_owned(),
    };
    let manifest_val =
        to_json_value(&manifest).map_err(|e| ConnectError::InvalidConfigFormat(e.to_string()))?;
    let mut manifest_json = to_pretty_json(&manifest_val)
        .map_err(|e| ConnectError::InvalidConfigFormat(e.to_string()))?;
    manifest_json.push('\n');

    atomic_write_safe(&skill_path, skill_bytes)?;
    atomic_write_safe(&manifest_path, manifest_json.as_bytes())?;
    Ok(outcome)
}

/// Safely removes `SKILL.md` and `.skystrike-skill-manifest.json`, refusing to delete
/// locally edited skills unless `force == true`.
pub fn uninstall_skill(
    target_dir: &Path,
    force: bool,
) -> Result<SkillUninstallOutcome, ConnectError> {
    let status = skill_status(target_dir)?;
    let skill_path = target_dir.join(SKILL_FILENAME);
    let manifest_path = target_dir.join(SKILL_MANIFEST_FILENAME);

    match status {
        SkillStatus::NotInstalled => return Ok(SkillUninstallOutcome::AlreadyAbsent),
        SkillStatus::InstalledClean { .. } => {}
        SkillStatus::ModifiedLocally {
            expected_sha256,
            actual_sha256,
        } if !force => {
            return Err(ConnectError::SkillModifiedLocally {
                path: skill_path,
                expected_sha256,
                actual_sha256,
            });
        }
        SkillStatus::UnmanagedExisting { actual_sha256 } if !force => {
            return Err(ConnectError::UnmanagedExistingSkill {
                path: skill_path,
                actual_sha256,
            });
        }
        SkillStatus::CorruptManifest { detail } if !force => {
            return Err(ConnectError::CorruptSkillManifest {
                path: manifest_path,
                detail,
            });
        }
        _ => {}
    }

    for p in [&manifest_path, &skill_path] {
        if ensure_safe_regular_file(p)?.is_some() {
            fs::remove_file(p).map_err(|e| ConnectError::Io {
                operation: "remove_file",
                path: p.to_path_buf(),
                source: e,
            })?;
        }
    }
    Ok(SkillUninstallOutcome::Removed)
}

fn read_file_sha256(path: &Path) -> Result<String, ConnectError> {
    let bytes = fs::read(path).map_err(|e| ConnectError::Io {
        operation: "read",
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok(sha256_hex(&bytes))
}

fn read_manifest(path: &Path) -> Result<SkillManifest, ConnectError> {
    let text = fs::read_to_string(path).map_err(|e| ConnectError::Io {
        operation: "read_manifest",
        path: path.to_path_buf(),
        source: e,
    })?;
    let manifest: SkillManifest =
        from_json_str(&text).map_err(|e| ConnectError::CorruptSkillManifest {
            path: path.to_path_buf(),
            detail: e.to_string(),
        })?;
    if manifest.schema_version != SKILL_MANIFEST_SCHEMA_VERSION {
        return Err(ConnectError::CorruptSkillManifest {
            path: path.to_path_buf(),
            detail: format!("unsupported schema_version {}", manifest.schema_version),
        });
    }
    if manifest.skill_sha256.len() != 64
        || !manifest.skill_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(ConnectError::CorruptSkillManifest {
            path: path.to_path_buf(),
            detail: "invalid SHA-256 hex digest in manifest".into(),
        });
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "skystrike_connect_test_{label}_{}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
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

    fn test_binary() -> String {
        if cfg!(windows) {
            r"C:\Program Files\SkyStrike\skystrike-cli.exe".to_owned()
        } else {
            "/usr/local/bin/skystrike-cli".to_owned()
        }
    }

    #[test]
    fn all_7_host_clients_have_unique_descriptors_and_parse_aliases() {
        assert_eq!(HostClient::all().len(), 7);
        assert_eq!(HOST_DESCRIPTORS.len(), 7);

        let cases = [
            ("claude-code", HostClient::ClaudeCode, ".claude.json"),
            ("claude", HostClient::ClaudeCode, ".claude.json"),
            ("codex", HostClient::Codex, ".codex/config.toml"),
            ("cursor", HostClient::Cursor, ".cursor/mcp.json"),
            (
                "antigravity",
                HostClient::Antigravity,
                ".gemini/config/mcp_config.json",
            ),
            (
                "agy",
                HostClient::Antigravity,
                ".gemini/config/mcp_config.json",
            ),
            ("gemini-cli", HostClient::GeminiCli, ".gemini/settings.json"),
            (
                "opencode",
                HostClient::OpenCode,
                ".config/opencode/opencode.json",
            ),
            (
                "github-copilot",
                HostClient::GitHubCopilot,
                ".copilot/mcp-config.json",
            ),
            (
                "copilot",
                HostClient::GitHubCopilot,
                ".copilot/mcp-config.json",
            ),
        ];
        for (alias, expected_host, expected_rel) in cases {
            let parsed: HostClient = alias.parse().unwrap();
            assert_eq!(parsed, expected_host);
            assert_eq!(parsed.descriptor().relative_config_path, expected_rel);
        }
    }

    #[test]
    fn roundtrip_connect_and_disconnect_across_all_7_hosts_preserves_siblings() {
        let tmp = TempDir::new("all7");
        let bin = test_binary();

        for &host in HostClient::all() {
            let cfg_path = host
                .resolve_config_path(None, None, Some(tmp.path()))
                .unwrap();

            // Seed a pre-existing config with comments/sibling servers to prove non-destructive merge.
            if let Some(parent) = cfg_path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            match host.descriptor().format {
                HostConfigFormat::CodexToml => {
                    fs::write(
                        &cfg_path,
                        "# Keep my top comment!\nmodel = \"gpt-5\" # inline comment\n\n[mcp_servers.other]\ncommand = \"other-mcp\"\nargs = [\"serve\"]\n",
                    )
                    .unwrap();
                }
                HostConfigFormat::OpenCodeJson => {
                    fs::write(
                        &cfg_path,
                        "{\"theme\":\"dark\",\"mcp\":{\"servers\":{\"other\":{\"type\":\"local\",\"command\":[\"other\"]}}}}\n",
                    )
                    .unwrap();
                }
                HostConfigFormat::StandardJson | HostConfigFormat::CopilotJson => {
                    // Include UTF-8 BOM on ClaudeCode to verify BOM preservation.
                    let prefix = if host == HostClient::ClaudeCode {
                        "\u{feff}"
                    } else {
                        ""
                    };
                    fs::write(
                        &cfg_path,
                        format!(
                            "{prefix}{{\"mcpServers\":{{\"other\":{{\"command\":\"other\",\"args\":[]}}}},\"model\":\"keep-me\"}}\n"
                        ),
                    )
                    .unwrap();
                }
            }

            // Connect -> Added.
            let r1 = connect_at_path(host, &bin, &cfg_path).unwrap();
            assert_eq!(r1.outcome, ConnectOutcome::Added, "host={host}");

            // Repeat connect -> AlreadyConnected (idempotent).
            let r2 = connect_at_path(host, &bin, &cfg_path).unwrap();
            assert_eq!(r2.outcome, ConnectOutcome::AlreadyConnected, "host={host}");

            let after_connect = fs::read_to_string(&cfg_path).unwrap();
            assert!(after_connect.contains("skystrike"), "host={host}");
            assert!(after_connect.contains("other"), "host={host}");
            if host == HostClient::Codex {
                assert!(after_connect.contains("# Keep my top comment!"));
                assert!(after_connect.contains("# inline comment"));
            }
            if host == HostClient::ClaudeCode {
                assert!(after_connect.starts_with('\u{feff}'));
            }

            // Disconnect with wrong binary path does NOT remove unmanaged/foreign entry.
            let foreign = if cfg!(windows) {
                r"C:\Foreign\other.exe"
            } else {
                "/opt/foreign/other"
            };
            let r_foreign = disconnect_at_path(host, foreign, &cfg_path).unwrap();
            assert_eq!(
                r_foreign.outcome,
                ConnectOutcome::AlreadyDisconnected,
                "host={host}"
            );

            // Disconnect with matching binary -> Removed, keeping sibling server & comments intact!
            let r3 = disconnect_at_path(host, &bin, &cfg_path).unwrap();
            assert_eq!(r3.outcome, ConnectOutcome::Removed, "host={host}");
            let after_disconnect = fs::read_to_string(&cfg_path).unwrap();
            assert!(!after_disconnect.contains("skystrike"), "host={host}");
            assert!(after_disconnect.contains("other"), "host={host}");
            if host == HostClient::Codex {
                assert!(after_disconnect.contains("# Keep my top comment!"));
                assert!(after_disconnect.contains("# inline comment"));
            }

            // Second disconnect -> AlreadyDisconnected.
            let r4 = disconnect_at_path(host, &bin, &cfg_path).unwrap();
            assert_eq!(r4.outcome, ConnectOutcome::AlreadyDisconnected);
        }
    }

    #[test]
    fn refuses_hardlinked_config_files_and_symlinks() {
        let tmp = TempDir::new("links");
        let bin = test_binary();

        // Hardlink refusal works without elevation on both Windows NTFS and POSIX!
        let original = tmp.path().join("real.json");
        let hardlink = tmp.path().join("shared_mcp.json");
        fs::write(&original, "{}\n").unwrap();
        fs::hard_link(&original, &hardlink).unwrap();

        let err = connect_at_path(HostClient::Cursor, &bin, &hardlink).unwrap_err();
        assert!(
            matches!(err, ConnectError::HardlinkRefused { links, .. } if links >= 2),
            "expected HardlinkRefused, got {err:?}"
        );

        // Also test symlink refusal when the OS allows unprivileged symlink creation.
        let sym_target = tmp.path().join("sym_target.json");
        let sym_path = tmp.path().join("sym_mcp.json");
        fs::write(&sym_target, "{}\n").unwrap();
        #[cfg(windows)]
        let sym_created = std::os::windows::fs::symlink_file(&sym_target, &sym_path).is_ok();
        #[cfg(unix)]
        let sym_created = std::os::unix::fs::symlink(&sym_target, &sym_path).is_ok();
        if sym_created {
            let err = connect_at_path(HostClient::Cursor, &bin, &sym_path).unwrap_err();
            assert!(
                matches!(err, ConnectError::SymlinkRefused { .. }),
                "expected SymlinkRefused, got {err:?}"
            );
        }
    }

    #[test]
    fn codex_toml_linux_env_vars_upgrade_preserves_comments() {
        let bin = "/usr/local/bin/skystrike-cli";
        let initial = "# User Codex config\nmodel = \"o3\"\n\n# Managed entry\n[mcp_servers.skystrike]\ncommand = \"/usr/local/bin/skystrike-cli\"\nargs = [\"mcp\"]\n\n[mcp_servers.other]\ncommand = \"other\"\n";
        let (outcome, updated) = edit_codex_toml(initial, Some(bin), bin, CODEX_LINUX_ENV_VARS)
            .unwrap()
            .expect("should upgrade managed section with env_vars");
        assert_eq!(outcome, ConnectOutcome::Updated);
        assert!(updated.contains("# User Codex config"));
        assert!(updated.contains("# Managed entry"));
        assert!(updated.contains("env_vars = [\"WAYLAND_DISPLAY\""));
        assert!(updated.contains("[mcp_servers.other]"));

        // Second pass with env_vars already present is a no-op.
        assert!(
            edit_codex_toml(&updated, Some(bin), bin, CODEX_LINUX_ENV_VARS)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn skill_installer_tracks_sha256_detects_local_edits_and_supports_clean_upgrade() {
        let tmp = TempDir::new("skill");
        let dir = tmp.path().join("skills").join("skystrike");

        assert_eq!(skill_status(&dir).unwrap(), SkillStatus::NotInstalled);

        // Install embedded SKILL.md.
        assert_eq!(
            install_skill(&dir, false).unwrap(),
            SkillInstallOutcome::Installed
        );
        assert_eq!(
            skill_status(&dir).unwrap(),
            SkillStatus::InstalledClean {
                sha256: embedded_skill_sha256(),
                up_to_date: true,
            }
        );

        // Re-installing identical skill -> UpToDate.
        assert_eq!(
            install_skill(&dir, false).unwrap(),
            SkillInstallOutcome::UpToDate
        );

        // Upgrading cleanly to newer skill bytes succeeds without force.
        let v2 = b"---\nname: skystrike\n---\n# SkyStrike v0.5.1\n";
        assert_eq!(
            install_skill_bytes(&dir, v2, false).unwrap(),
            SkillInstallOutcome::Updated
        );
        assert_eq!(
            skill_status_against(&dir, v2).unwrap(),
            SkillStatus::InstalledClean {
                sha256: sha256_hex(v2),
                up_to_date: true,
            }
        );

        // Local user edit triggers SHA-256 dirty detection and refuses overwrite/uninstall without force!
        fs::write(dir.join(SKILL_FILENAME), "# User custom edit\n").unwrap();
        assert!(matches!(
            skill_status(&dir).unwrap(),
            SkillStatus::ModifiedLocally { .. }
        ));
        assert!(matches!(
            install_skill(&dir, false).unwrap_err(),
            ConnectError::SkillModifiedLocally { .. }
        ));
        assert!(matches!(
            uninstall_skill(&dir, false).unwrap_err(),
            ConnectError::SkillModifiedLocally { .. }
        ));

        // Force reinstall restores clean state; clean uninstall removes both files.
        assert_eq!(
            install_skill(&dir, true).unwrap(),
            SkillInstallOutcome::Updated
        );
        assert_eq!(
            uninstall_skill(&dir, false).unwrap(),
            SkillUninstallOutcome::Removed
        );
        assert_eq!(skill_status(&dir).unwrap(), SkillStatus::NotInstalled);
    }

    #[test]
    fn env_overrides_and_print_config_snippet_work_for_all_7_hosts() {
        let bin = test_binary();
        let abs_dir = if cfg!(windows) {
            PathBuf::from(r"C:\CustomAgentHome")
        } else {
            PathBuf::from("/opt/custom-agent-home")
        };

        // Env overrides resolve correctly and reject relative directories.
        let codex_path = HostClient::Codex
            .resolve_config_path(None, Some(abs_dir.as_os_str()), None)
            .unwrap();
        assert_eq!(codex_path, abs_dir.join("config.toml"));
        assert!(
            HostClient::Codex
                .resolve_config_path(None, Some(OsStr::new("relative/dir")), None)
                .is_err()
        );

        let copilot_path = HostClient::GitHubCopilot
            .resolve_config_path(None, Some(abs_dir.as_os_str()), None)
            .unwrap();
        assert_eq!(copilot_path, abs_dir.join("mcp-config.json"));

        // Every host renders a valid read-only preview snippet.
        for &host in HostClient::all() {
            let snippet = print_config_snippet(host, Path::new(&bin)).unwrap();
            assert!(snippet.contains("skystrike"), "host={host}");
            if host == HostClient::Codex {
                assert!(snippet.contains("[mcp_servers.skystrike]"));
            } else {
                assert!(
                    parse_json_str(&snippet).is_ok(),
                    "host={host} invalid JSON snippet"
                );
            }
        }
    }
}
