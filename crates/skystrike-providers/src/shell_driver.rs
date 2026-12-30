//! Sans-I/O coding-agent shell supervision, streaming base64 media-eliding
//! `RecordScanner`, ephemeral attach-only `McpBinding` injection, and ambient
//! host MCP isolation scanning.
//!
//! Design invariants:
//! - Pure sans-I/O protocol state machines ([`AcpDriver`], [`NdjsonDriver`],
//!   [`TextDriver`], unified behind [`ShellDriver`] / [`DriverEngine`]): the
//!   caller feeds [`WireInput`] events and executes emitted [`ShellEffect`]s,
//!   keeping process supervision, pipe I/O, and tests 100% deterministic.
//! - [`ShellCompletion`] enforces single-winner atomic CAS lifecycle closure
//!   where success (`Settled`) strictly requires observing a protocol terminal
//!   (`TerminalSeen`) first.
//! - [`RecordScanner`] elides base64 media payloads while streaming stdout in
//!   arbitrary chunk sizes (`1 MiB` control / `32 MiB` media / `64 MiB` history
//!   during ACP `session/load`) and runs post-parse AST verification
//!   ([`verify_media_placeholders`]) so JSON property order can never bypass
//!   type validation.
//! - [`McpBinding`] injects strictly attach-only ephemeral MCP registrations
//!   (`mcp --attach-only`) without ever mutating persistent user host configs.
//! - [`scan_ambient_mcp_isolation`] inspects host and project ancestor configs
//!   read-only and fails closed on unreadable, oversized, or conflicting files.
//! - Executable resolution ([`resolve_shell_executable`]) refuses `.cmd`/`.bat`
//!   shell shims and resolves npm packages directly to their confined JS entry
//!   under `node.exe`.

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use skystrike_core::authority::{ProposalOrigin, SurfaceBindingRef};
use skystrike_core::ledger::json_codec::sha256_hex;
use thiserror::Error;

/// Default MCP server registration name used by SkyStrike across hosts.
pub const DEFAULT_MCP_SERVER_NAME: &str = "skystrike";

/// Invocation environment variable keys carried exclusively by live [`McpBinding`]s.
pub const MCP_BINDING_ENV_KEYS: [&str; 4] = [
    "SKYSTRIKE_IPC_ENDPOINT",
    "SKYSTRIKE_IPC_INSTANCE",
    "SKYSTRIKE_SHELL_RUN_ID",
    "SKYSTRIKE_SHELL_SESSION_ID",
];

/// Display/session environment variables forwarded alongside Codex MCP bindings
/// so attach-only callbacks can locate display-scoped owners.
pub const CODEX_FORWARD_ENV_VARS: &[&str] = &[
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "SKYSTRIKE_SESSION",
];

/// Built-in SkyStrike inbound MCP tool names eligible for ACP `allow_once`
/// callback verification.
pub const SKYSTRIKE_MCP_TOOL_NAMES: &[&str] = &[
    "desktop_observe",
    "desktop_act",
    "overlay_annotate",
    "session_status",
    "session_resume",
    "session_stop",
    "terminal_exec",
    "terminal_op",
    "browser_act",
    "browser_observe",
];

/// Maximum configuration file bytes read during ambient MCP isolation checks (`8 MiB`).
pub const MAX_HOST_CONFIG_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum sanitized assistant reply bytes accumulated per shell turn (`256 KiB`).
pub const MAX_SHELL_REPLY_BYTES: usize = 256 * 1024;

/// Maximum resume handle length accepted across shell transports.
pub const MAX_RESUME_HANDLE_BYTES: usize = 4096;

/// Minimum contiguous payload length before [`RecordScanner`] begins streaming
/// base64 elision inside a JSON string field.
const MEDIA_ELISION_TRIGGER_BYTES: usize = 128;

// ============================================================================
// Shell Routing & Capability Validation
// ============================================================================

/// Selects whether a coding-agent shell uses its native provider credentials or
/// routes model calls through SkyStrike's loopback `CliModelProxy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellRoute {
    #[default]
    Native,
    Relay,
}

/// Wire protocol family spoken by an external coding-agent CLI when proxied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelayWireDialect {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
    GeminiHttp,
    OpenAiRealtime,
    OllamaChat,
}

impl RelayWireDialect {
    /// Returns `true` when this wire protocol supports turn-based HTTP proxying.
    pub const fn supports_turn_http_relay(self) -> bool {
        matches!(
            self,
            Self::OpenAiChat | Self::OpenAiResponses | Self::AnthropicMessages | Self::GeminiHttp
        )
    }

    /// Returns `true` when this wire protocol is a continuous realtime session.
    pub const fn is_realtime(self) -> bool {
        matches!(self, Self::OpenAiRealtime)
    }
}

/// Definitive pre-flight refusal reasons when validating a shell relay route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ShellRouteError {
    #[error("This shell does not support model relay.")]
    Unsupported,
    #[error("Choose a model profile for shell relay.")]
    Unconfigured,
    #[error(
        "This backend runs a continuous realtime session; choose a turn-based HTTP model profile for shell relay."
    )]
    RequiresTurnHttp,
    #[error("This shell and model profile use incompatible request formats.")]
    UnsupportedDialect,
    #[error("Set up credentials for the shell relay model profile before starting.")]
    MissingCredential,
}

impl ShellRouteError {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Unsupported => "shell_relay_unsupported",
            Self::Unconfigured => "shell_relay_unconfigured",
            Self::RequiresTurnHttp => "shell_relay_requires_turn_http",
            Self::UnsupportedDialect => "shell_relay_unsupported_dialect",
            Self::MissingCredential => "shell_relay_missing_credential",
        }
    }
}

/// Validated upstream relay target permitted to back a coding-agent shell turn.
#[derive(Clone, PartialEq, Eq)]
pub struct ValidatedRelayPlan {
    pub shell_kind: ShellKind,
    pub client_dialect: RelayWireDialect,
    pub upstream_dialect: RelayWireDialect,
    pub model: String,
    pub endpoint: String,
}

impl ValidatedRelayPlan {
    /// Validates shell support, turn-HTTP compatibility, and non-empty endpoint/model.
    pub fn new(
        shell_kind: ShellKind,
        upstream_dialect: RelayWireDialect,
        model: impl Into<String>,
        endpoint: impl Into<String>,
        has_credential: bool,
    ) -> Result<Self, ShellRouteError> {
        let client_dialect = shell_kind.relay_dialect()?;
        if upstream_dialect.is_realtime() {
            return Err(ShellRouteError::RequiresTurnHttp);
        }
        if !upstream_dialect.supports_turn_http_relay() {
            return Err(ShellRouteError::UnsupportedDialect);
        }
        let model = model.into();
        let endpoint = endpoint.into();
        if model.trim().is_empty() || endpoint.trim().is_empty() {
            return Err(ShellRouteError::Unconfigured);
        }
        if !has_credential && !is_loopback_endpoint(&endpoint) {
            return Err(ShellRouteError::MissingCredential);
        }
        Ok(Self {
            shell_kind,
            client_dialect,
            upstream_dialect,
            model,
            endpoint,
        })
    }
}

fn is_loopback_endpoint(url: &str) -> bool {
    let trimmed = url.trim();
    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = if authority.starts_with('[') {
        authority.split(']').next().unwrap_or_default()
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    matches!(host, "127.0.0.1" | "localhost" | "[::1")
}

// ============================================================================
// Shell & Host Descriptors
// ============================================================================

/// Supported external coding-agent shell families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShellKind {
    Claude,
    Codex,
    Agy,
    OpenCode,
    Gemini,
    Dsh,
    Cursor,
    Copilot,
    Qwen,
    Goose,
    Droid,
    Grok,
    Cline,
    Kiro,
    Custom,
}

impl ShellKind {
    /// Returns the client wire dialect expected when routing this shell through
    /// SkyStrike's loopback `CliModelProxy`.
    pub const fn relay_dialect(self) -> Result<RelayWireDialect, ShellRouteError> {
        match self {
            Self::Codex => Ok(RelayWireDialect::OpenAiResponses),
            Self::Claude => Ok(RelayWireDialect::AnthropicMessages),
            Self::OpenCode => Ok(RelayWireDialect::OpenAiChat),
            Self::Gemini => Ok(RelayWireDialect::GeminiHttp),
            Self::Agy
            | Self::Dsh
            | Self::Cursor
            | Self::Copilot
            | Self::Qwen
            | Self::Goose
            | Self::Droid
            | Self::Grok
            | Self::Cline
            | Self::Kiro
            | Self::Custom => Err(ShellRouteError::Unsupported),
        }
    }
}

/// Wire framing protocol spoken between SkyStrike and a supervised shell process.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellTransport {
    Ndjson,
    #[serde(rename = "acp")]
    AcpStdio,
    Text,
}

/// Mechanism used to inject an ephemeral attach-only MCP callback into a shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum McpDelivery {
    ClaudeConfig,
    CodexOverride,
    AcpServers,
    None,
}

/// Session continuation strategy supported by a shell transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContinuationMode {
    ClaudeSession,
    CodexThread,
    AcpNegotiated,
    OneShot,
}

/// When the external agent connects back to SkyStrike's attach-only MCP endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttachmentTiming {
    EarlyBeforePrompt,
    LateAfterPrompt,
    None,
}

/// Prompt delivery mode for `ShellTransport::Text` custom shells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextInputMode {
    #[default]
    Stdin,
    Argument,
}

/// Static descriptor for a built-in coding-agent shell CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShellDescriptor {
    pub kind: ShellKind,
    pub id: &'static str,
    pub executable: &'static str,
    pub args: &'static [&'static str],
    pub transport: ShellTransport,
    pub mcp: McpDelivery,
    pub attachment_timing: AttachmentTiming,
    pub continuation: ContinuationMode,
    pub env_set: &'static [(&'static str, &'static str)],
    pub env_scrub: &'static [&'static str],
}

const fn acp_descriptor(
    kind: ShellKind,
    id: &'static str,
    args: &'static [&'static str],
) -> ShellDescriptor {
    ShellDescriptor {
        kind,
        id,
        executable: id,
        args,
        transport: ShellTransport::AcpStdio,
        mcp: McpDelivery::AcpServers,
        attachment_timing: AttachmentTiming::EarlyBeforePrompt,
        continuation: ContinuationMode::AcpNegotiated,
        env_set: &[],
        env_scrub: &[],
    }
}

/// Built-in descriptors for all 15 supported external coding-agent shells.
pub static SHELL_DESCRIPTORS: &[ShellDescriptor] = {
    use ShellKind::*;
    &[
        ShellDescriptor {
            kind: Claude,
            id: "claude",
            executable: "claude",
            args: &[
                "-p",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--verbose",
                "--strict-mcp-config",
            ],
            transport: ShellTransport::Ndjson,
            mcp: McpDelivery::ClaudeConfig,
            attachment_timing: AttachmentTiming::LateAfterPrompt,
            continuation: ContinuationMode::ClaudeSession,
            env_set: &[],
            env_scrub: &[
                "CLAUDECODE",
                "CLAUDE_CODE_ENTRYPOINT",
                "CLAUDE_CODE_SESSION_ID",
            ],
        },
        ShellDescriptor {
            kind: Codex,
            id: "codex",
            executable: "codex",
            args: &["exec", "--skip-git-repo-check", "--json", "-"],
            transport: ShellTransport::Ndjson,
            mcp: McpDelivery::CodexOverride,
            attachment_timing: AttachmentTiming::LateAfterPrompt,
            continuation: ContinuationMode::CodexThread,
            env_set: &[],
            env_scrub: &["CODEX_THREAD_ID", "CODEX_SESSION_ID"],
        },
        ShellDescriptor {
            env_set: &[("AGY_CLI_DISABLE_AUTO_UPDATE", "true")],
            env_scrub: &["AGY_PERMISSION_MODE", "AGY_AUTO_APPROVE"],
            ..acp_descriptor(Agy, "agy", &["acp"])
        },
        ShellDescriptor {
            env_set: &[
                ("OPENCODE_CLIENT", "acp"),
                ("OPENCODE_ENABLE_QUESTION_TOOL", "false"),
            ],
            env_scrub: &[
                "OPENCODE_AUTH_CONTENT",
                "OPENCODE_PERMISSION",
                "OPENCODE_CONFIG_CONTENT",
                "OPENCODE_CONFIG",
                "OPENCODE_CONFIG_DIR",
            ],
            ..acp_descriptor(OpenCode, "opencode", &["acp"])
        },
        ShellDescriptor {
            env_set: &[("NO_BROWSER", "true")],
            env_scrub: &["GEMINI_APPROVAL_MODE", "GEMINI_YOLO"],
            ..acp_descriptor(Gemini, "gemini", &["--acp", "--approval-mode", "default"])
        },
        ShellDescriptor {
            env_scrub: &["DSH_PERMISSION_MODE"],
            ..acp_descriptor(Dsh, "dsh", &["--profile", "acp"])
        },
        ShellDescriptor {
            executable: "",
            attachment_timing: AttachmentTiming::LateAfterPrompt,
            ..acp_descriptor(Custom, "custom", &[])
        },
        ShellDescriptor {
            executable: "cursor-agent",
            env_scrub: &["CURSOR_AUTO_APPROVE", "CURSOR_UNSAFE_ALLOW_ALL"],
            ..acp_descriptor(Cursor, "cursor", &["--disable-auto-update", "acp"])
        },
        ShellDescriptor {
            env_scrub: &["COPILOT_ALLOW_ALL", "COPILOT_ASSISTED_APPROVAL"],
            ..acp_descriptor(Copilot, "copilot", &["--acp"])
        },
        ShellDescriptor {
            env_scrub: &["QWEN_APPROVAL_MODE", "QWEN_YOLO"],
            ..acp_descriptor(Qwen, "qwen", &["--acp"])
        },
        ShellDescriptor {
            env_scrub: &["GOOSE_MODE"],
            ..acp_descriptor(Goose, "goose", &["acp"])
        },
        ShellDescriptor {
            env_set: &[
                ("DROID_DISABLE_AUTO_UPDATE", "true"),
                ("FACTORY_DROID_AUTO_UPDATE_ENABLED", "false"),
            ],
            ..acp_descriptor(Droid, "droid", &["exec", "--output-format", "acp"])
        },
        acp_descriptor(Grok, "grok", &["agent", "stdio"]),
        ShellDescriptor {
            mcp: McpDelivery::None,
            attachment_timing: AttachmentTiming::None,
            env_set: &[("CLINE_SESSION_BACKEND_MODE", "local")],
            ..acp_descriptor(Cline, "cline", &["--acp"])
        },
        ShellDescriptor {
            executable: "kiro-cli",
            ..acp_descriptor(
                Kiro,
                "kiro",
                &["acp", "--agent-engine", "v3", "--auth-method", "cli"],
            )
        },
    ]
};

/// Looks up the static descriptor for `kind`.
pub fn shell_descriptor(kind: ShellKind) -> Option<&'static ShellDescriptor> {
    SHELL_DESCRIPTORS.iter().find(|d| d.kind == kind)
}

/// Persistent coding-agent host applications recognized by the ambient MCP scanner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HostKind {
    ClaudeCode,
    Codex,
    GeminiCli,
    OpenCode,
    Cursor,
    Antigravity,
    GithubCopilot,
}

/// Serialization format of a coding-agent host MCP configuration file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostConfigFormat {
    StandardJson,
    CopilotJson,
    OpenCodeJson,
    CodexToml,
}

/// Static location and format metadata for each coding-agent host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMcpDescriptor {
    pub host: HostKind,
    pub format: HostConfigFormat,
    pub relative_path: &'static str,
}

/// Canonical descriptors for all 7 supported coding-agent MCP host configs.
pub static HOST_MCP_DESCRIPTORS: &[HostMcpDescriptor] = &[
    HostMcpDescriptor {
        host: HostKind::ClaudeCode,
        format: HostConfigFormat::StandardJson,
        relative_path: ".claude.json",
    },
    HostMcpDescriptor {
        host: HostKind::Codex,
        format: HostConfigFormat::CodexToml,
        relative_path: ".codex/config.toml",
    },
    HostMcpDescriptor {
        host: HostKind::GeminiCli,
        format: HostConfigFormat::StandardJson,
        relative_path: ".gemini/settings.json",
    },
    HostMcpDescriptor {
        host: HostKind::OpenCode,
        format: HostConfigFormat::OpenCodeJson,
        relative_path: ".config/opencode/opencode.json",
    },
    HostMcpDescriptor {
        host: HostKind::Cursor,
        format: HostConfigFormat::StandardJson,
        relative_path: ".cursor/mcp.json",
    },
    HostMcpDescriptor {
        host: HostKind::Antigravity,
        format: HostConfigFormat::StandardJson,
        relative_path: ".gemini/config/mcp_config.json",
    },
    HostMcpDescriptor {
        host: HostKind::GithubCopilot,
        format: HostConfigFormat::CopilotJson,
        relative_path: ".copilot/mcp-config.json",
    },
];

/// Looks up the static host descriptor for `host`.
pub fn host_mcp_descriptor(host: HostKind) -> &'static HostMcpDescriptor {
    HOST_MCP_DESCRIPTORS
        .iter()
        .find(|d| d.host == host)
        .expect("every HostKind has a HostMcpDescriptor")
}

/// User-configured shell profile passed into [`DriverEngine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellProfile {
    pub kind: ShellKind,
    #[serde(default)]
    pub route: ShellRoute,
    #[serde(default)]
    pub desktop_enabled: bool,
    #[serde(default)]
    pub transport_override: Option<ShellTransport>,
    #[serde(default)]
    pub executable: Option<PathBuf>,
    #[serde(default)]
    pub argv: Vec<String>,
    #[serde(default)]
    pub text_input: TextInputMode,
}

impl ShellProfile {
    /// Creates a standard profile for a built-in shell kind.
    pub fn builtin(kind: ShellKind, desktop_enabled: bool) -> Self {
        Self {
            kind,
            route: ShellRoute::Native,
            desktop_enabled,
            transport_override: None,
            executable: None,
            argv: Vec::new(),
            text_input: TextInputMode::Stdin,
        }
    }

    /// Resolves and validates the effective [`ShellDescriptor`] for this profile,
    /// rejecting Windows `.cmd`/`.bat` wrappers on custom executables.
    pub fn resolve_descriptor(&self) -> Result<ShellDescriptor, ShellError> {
        let mut desc =
            *shell_descriptor(self.kind).ok_or(ShellFailure::ShellProtocolUnsupported)?;
        if self.kind == ShellKind::Custom {
            let exe = self
                .executable
                .as_deref()
                .ok_or(ShellFailure::ShellNotFound)?;
            if is_forbidden_batch_wrapper(exe) {
                return Err(ShellFailure::ShellProtocolUnsupported.into());
            }
            if let Some(transport) = self.transport_override {
                desc.transport = transport;
            }
            if desc.transport == ShellTransport::Text {
                desc.continuation = ContinuationMode::OneShot;
                desc.mcp = McpDelivery::None;
                desc.attachment_timing = AttachmentTiming::None;
            }
        } else if self.transport_override.is_some() {
            return Err(ShellFailure::ShellProtocolUnsupported.into());
        }
        if self.desktop_enabled && desc.mcp == McpDelivery::None {
            return Err(ShellFailure::ShellProtocolUnsupported.into());
        }
        Ok(desc)
    }
}

// ============================================================================
// Atomic ShellCompletion State Machine
// ============================================================================

/// Monotonic lifecycle stages shared between supervisor and wire driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum CompletionState {
    Starting = 0,
    Negotiating = 1,
    Prompting = 2,
    TerminalSeen = 3,
    Settled = 4,
    Cancelled = 5,
    Failed = 6,
}

impl CompletionState {
    const ALL: [Self; 7] = [
        Self::Starting,
        Self::Negotiating,
        Self::Prompting,
        Self::TerminalSeen,
        Self::Settled,
        Self::Cancelled,
        Self::Failed,
    ];

    /// Returns `true` when this state represents final run closure.
    pub const fn is_final(self) -> bool {
        matches!(self, Self::Settled | Self::Cancelled | Self::Failed)
    }
}

/// Atomic single-winner completion latch shared across supervisor and driver.
///
/// Success (`Settled`) strictly requires observing a protocol terminal
/// (`TerminalSeen`) first; cancellation or failure may close any pre-final stage,
/// and only one closer can win the CAS.
#[derive(Default)]
pub struct ShellCompletion(AtomicU8);

impl ShellCompletion {
    pub const fn new() -> Self {
        Self(AtomicU8::new(CompletionState::Starting as u8))
    }

    pub fn load(&self) -> CompletionState {
        let raw = self.0.load(Ordering::Acquire) as usize;
        CompletionState::ALL
            .get(raw)
            .copied()
            .unwrap_or(CompletionState::Failed)
    }

    /// Attempts an atomic `from -> to` transition following the strict DAG.
    #[must_use]
    pub fn transition(&self, from: CompletionState, to: CompletionState) -> bool {
        use CompletionState::*;
        let allowed = matches!(
            (from, to),
            (Starting, Negotiating)
                | (Negotiating, Prompting)
                | (Prompting, TerminalSeen)
                | (TerminalSeen, Settled)
                | (
                    Starting | Negotiating | Prompting | TerminalSeen,
                    Cancelled | Failed
                )
        );
        allowed
            && self
                .0
                .compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    }

    /// Atomically attempts to close any non-final state into `Cancelled` or `Failed`.
    /// Returns `Some(previous)` if this caller won closure, or `None` if already final.
    pub fn try_close(&self, terminal: CompletionState) -> Option<CompletionState> {
        if !matches!(
            terminal,
            CompletionState::Cancelled | CompletionState::Failed
        ) {
            return None;
        }
        loop {
            let current = self.load();
            if current.is_final() {
                return None;
            }
            if self.transition(current, terminal) {
                return Some(current);
            }
        }
    }
}

impl fmt::Debug for ShellCompletion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ShellCompletion")
            .field(&self.load())
            .finish()
    }
}

// ============================================================================
// Core Sans-I/O Contract Types
// ============================================================================

/// Identifier of the active shell profile.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ShellProfileId(pub String);

/// Opaque session/thread continuation token negotiated with a coding agent.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ResumeHandle(pub String);

/// Operational protocol phases reported via [`ShellEffect::Status`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellPhase {
    Idle,
    Starting,
    Initializing,
    Opening,
    Resuming,
    Loading,
    Prompting,
    Settling,
}

impl ShellPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Initializing => "initializing",
            Self::Opening => "opening",
            Self::Resuming => "resuming",
            Self::Loading => "loading",
            Self::Prompting => "prompting",
            Self::Settling => "settling",
        }
    }
}

/// Lifecycle state of an ephemeral attach-only MCP callback registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentState {
    NotRequired,
    PendingAttach,
    Bound,
    Failed,
    TimedOut,
    Retired,
}

/// Stable failure taxonomy for coding-agent shell supervision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellFailure {
    ShellNotFound,
    ShellLoginRequired,
    ShellMcpMissing,
    ShellAttachFailed,
    ShellBusy,
    ShellTimeout,
    ShellResumeUnavailable,
    ShellResumeLimit,
    ShellProtocolUnsupported,
    ShellProtocolError,
    ShellApprovalRequired,
    ShellExited,
    ShellInterrupted,
}

impl ShellFailure {
    pub const fn code(self) -> &'static str {
        match self {
            Self::ShellNotFound => "shell_not_found",
            Self::ShellLoginRequired => "shell_login_required",
            Self::ShellMcpMissing => "shell_mcp_missing",
            Self::ShellAttachFailed => "shell_attach_failed",
            Self::ShellBusy => "shell_busy",
            Self::ShellTimeout => "shell_timeout",
            Self::ShellResumeUnavailable => "shell_resume_unavailable",
            Self::ShellResumeLimit => "shell_resume_limit",
            Self::ShellProtocolUnsupported => "shell_protocol_unsupported",
            Self::ShellProtocolError => "shell_protocol_error",
            Self::ShellApprovalRequired => "shell_approval_required",
            Self::ShellExited => "shell_exited",
            Self::ShellInterrupted => "shell_interrupted",
        }
    }
}

/// Error wrapper returned by [`ShellDriver`] and preparation helpers.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0:?}")]
pub struct ShellError(pub ShellFailure);

impl From<ShellFailure> for ShellError {
    fn from(value: ShellFailure) -> Self {
        Self(value)
    }
}

/// Exit status abstraction so sans-I/O drivers are testable without spawning OS processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessExitInfo {
    pub success: bool,
    pub code: Option<i32>,
}

impl ProcessExitInfo {
    pub const fn ok() -> Self {
        Self {
            success: true,
            code: Some(0),
        }
    }

    pub const fn failed(code: i32) -> Self {
        Self {
            success: false,
            code: Some(code),
        }
    }
}

impl From<std::process::ExitStatus> for ProcessExitInfo {
    fn from(status: std::process::ExitStatus) -> Self {
        Self {
            success: status.success(),
            code: status.code(),
        }
    }
}

/// Authenticated permission check input forwarded to an ACP permission verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcpPermissionRequest {
    pub session_id: String,
    pub tool_call_id: String,
    pub server_name: String,
    pub tool_name: String,
    pub run_id: String,
    pub client_scope: String,
    pub changes_desktop: bool,
}

/// Optional callback invoked only when an ACP `session/request_permission`
/// passes full SkyStrike identity validation.
pub type PermissionVerifier = Arc<dyn Fn(&AcpPermissionRequest) -> bool + Send + Sync>;

/// Per-turn invocation parameters provided to [`ShellDriver::prepare`].
pub struct ShellRun {
    pub profile: ShellProfileId,
    pub origin: ProposalOrigin,
    pub surface: SurfaceBindingRef,
    pub run_id: String,
    pub end_turn: Arc<AtomicBool>,
    pub cwd: PathBuf,
    pub prompt: String,
    pub resume: Option<ResumeHandle>,
    pub mcp: Option<McpBinding>,
    /// Optional home directory override used for deterministic ambient MCP scans.
    pub home_override: Option<PathBuf>,
    /// Optional temp directory override for ephemeral Claude `--mcp-config` files.
    pub temp_dir_override: Option<PathBuf>,
    /// Optional synthetic environment map for deterministic testing (falls back to OS env).
    pub env_override: Option<BTreeMap<String, String>>,
    /// Optional authenticated permission verifier for ACP `session/request_permission`.
    pub permission_verifier: Option<PermissionVerifier>,
    /// Expected authenticated MCP client scope ID once bound.
    pub bound_client_scope: Option<String>,
}

/// Materialized spawn specification emitted by [`ShellDriver::prepare`].
pub struct SpawnSpec {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub env: Vec<(OsString, OsString)>,
    pub cwd: PathBuf,
    pub transport: ShellTransport,
    /// RAII ephemeral MCP config file (for Claude `--mcp-config`), kept alive for child lifetime.
    pub ephemeral_mcp_file: Option<EphemeralMcpFile>,
    /// Result of read-only ambient MCP isolation scanning.
    pub ambient_scan: Option<AmbientMcpScan>,
}

/// Completed turn summary emitted via [`ShellEffect::Complete`].
#[derive(Clone, PartialEq, Eq)]
pub struct ShellReply {
    pub text: String,
    pub resume: Option<ResumeHandle>,
}

/// Inputs fed by the supervisor loop into [`ShellDriver::advance`].
pub enum WireInput<'a> {
    /// Child process has started and pipes are ready.
    Started,
    /// One complete line/record decoded by [`RecordScanner`].
    Record(&'a [u8]),
    /// Stdout has drained with no partial line buffered (used to gate ACP `session/load`).
    StdoutDrained,
    /// Ephemeral attach-only MCP callback connected and authenticated.
    McpBound,
    /// Child process exited with `ProcessExitInfo`.
    Exited(ProcessExitInfo),
    /// Operator or watchdog requested cooperative cancellation.
    Cancel,
}

/// Side-effect instructions emitted by [`ShellDriver::advance`].
pub enum ShellEffect {
    Write(Vec<u8>),
    CloseStdin,
    Status(ShellPhase),
    TextDelta(String),
    Complete(ShellReply),
    Fail(ShellFailure),
}

/// Pure sans-I/O protocol driver trait implemented for ACP, NDJSON, and Text shells.
pub trait ShellDriver: Send {
    fn prepare(&mut self, run: &ShellRun) -> Result<SpawnSpec, ShellError>;
    fn advance(
        &mut self,
        input: WireInput<'_>,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError>;
}

macro_rules! redacted_debug {
    ($($ty:ty),+ $(,)?) => {$(
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty)).finish_non_exhaustive()
            }
        }
    )+};
}

redacted_debug!(
    ValidatedRelayPlan,
    ShellProfileId,
    ResumeHandle,
    ShellRun,
    McpBinding,
    SpawnSpec,
    WireInput<'_>,
    ShellEffect,
    ShellReply
);

// ============================================================================
// Ephemeral Attach-Only McpBinding & Relay Redirect
// ============================================================================

/// Ephemeral per-turn attach-only MCP callback binding.
///
/// Injects `skystrike mcp --attach-only` scoped strictly to one `(instance_nonce,
/// session_id, run_id)` tuple without touching persistent user host config files.
#[derive(Clone, PartialEq, Eq)]
pub struct McpBinding {
    pub executable: PathBuf,
    pub endpoint: PathBuf,
    pub instance_nonce: String,
    pub session_id: String,
    pub run_id: String,
    pub server_name: String,
}

impl McpBinding {
    /// Creates an attach-only binding targeting the default `"skystrike"` server name.
    pub fn new(
        executable: PathBuf,
        endpoint: PathBuf,
        instance_nonce: impl Into<String>,
        session_id: impl Into<String>,
        run_id: impl Into<String>,
    ) -> Self {
        Self {
            executable,
            endpoint,
            instance_nonce: instance_nonce.into(),
            session_id: session_id.into(),
            run_id: run_id.into(),
            server_name: DEFAULT_MCP_SERVER_NAME.to_owned(),
        }
    }

    /// Validates that paths are absolute and identifiers are non-empty, ASCII-safe strings.
    pub fn validate(&self) -> Result<(), ShellError> {
        if !self.executable.is_absolute()
            || !self.endpoint.is_absolute()
            || is_forbidden_batch_wrapper(&self.executable)
            || !is_safe_identifier(&self.instance_nonce)
            || !is_safe_identifier(&self.session_id)
            || !is_safe_identifier(&self.run_id)
            || !is_safe_server_name(&self.server_name)
        {
            return Err(ShellFailure::ShellAttachFailed.into());
        }
        Ok(())
    }

    /// Returns the 4 invocation-scoped environment variables passed to the attach-only MCP helper.
    pub fn binding_env(&self) -> Result<[(&'static str, String); 4], ShellError> {
        self.validate()?;
        let endpoint = self
            .endpoint
            .to_str()
            .ok_or(ShellFailure::ShellAttachFailed)?;
        Ok([
            (MCP_BINDING_ENV_KEYS[0], endpoint.to_owned()),
            (MCP_BINDING_ENV_KEYS[1], self.instance_nonce.clone()),
            (MCP_BINDING_ENV_KEYS[2], self.run_id.clone()),
            (MCP_BINDING_ENV_KEYS[3], self.session_id.clone()),
        ])
    }

    fn resolved_command(&self) -> Result<String, ShellError> {
        self.validate()?;
        let path = self
            .executable
            .canonicalize()
            .unwrap_or_else(|_| self.executable.clone());
        if is_forbidden_batch_wrapper(&path) {
            return Err(ShellFailure::ShellAttachFailed.into());
        }
        path.into_os_string()
            .into_string()
            .map_err(|_| ShellFailure::ShellAttachFailed.into())
    }

    /// Formats the ACP v1 `mcpServers` entry (omitting `"type"` so stdio is chosen uniformly).
    pub fn acp_mcp_server(&self) -> Result<Value, ShellError> {
        let env_entries: Vec<Value> = self
            .binding_env()?
            .into_iter()
            .map(|(name, value)| json!({"name": name, "value": value}))
            .collect();
        Ok(json!({
            "name": self.server_name,
            "command": self.resolved_command()?,
            "args": ["mcp", "--attach-only"],
            "env": env_entries,
        }))
    }

    /// Formats the Codex inline TOML `-c mcp_servers.<name>={...}` argument.
    pub fn codex_inline_override(&self) -> Result<OsString, ShellError> {
        let command = self.resolved_command()?;
        let mut env_vars = String::new();
        for (idx, key) in MCP_BINDING_ENV_KEYS
            .iter()
            .chain(CODEX_FORWARD_ENV_VARS.iter())
            .enumerate()
        {
            if idx > 0 {
                env_vars.push_str(", ");
            }
            env_vars.push_str(&toml_escape_basic_string(key));
        }
        let table = format!(
            "{{command = {}, args = [\"mcp\", \"--attach-only\"], env_vars = [{}], required = true, startup_readiness = \"connection\"}}",
            toml_escape_basic_string(&command),
            env_vars,
        );
        Ok(OsString::from(format!(
            "mcp_servers.{}={table}",
            self.server_name
        )))
    }

    /// Builds the JSON payload for Claude Code's `--mcp-config <file>` flag.
    pub fn claude_mcp_config_json(&self) -> Result<Value, ShellError> {
        let mut env_map = Map::new();
        for (k, v) in self.binding_env()? {
            env_map.insert(k.to_owned(), Value::String(v));
        }
        let mut servers = Map::new();
        servers.insert(
            self.server_name.clone(),
            json!({
                "command": self.resolved_command()?,
                "args": ["mcp", "--attach-only"],
                "env": Value::Object(env_map),
            }),
        );
        Ok(json!({ "mcpServers": Value::Object(servers) }))
    }

    /// Atomically writes an ephemeral owner-private `--mcp-config` JSON file
    /// deleted automatically when [`EphemeralMcpFile`] drops.
    pub fn write_claude_mcp_config(&self, temp_dir: &Path) -> Result<EphemeralMcpFile, ShellError> {
        let payload = self.claude_mcp_config_json()?;
        let serialized =
            serde_json::to_vec(&payload).map_err(|_| ShellFailure::ShellAttachFailed)?;
        let meta = fs::symlink_metadata(temp_dir).map_err(|_| ShellFailure::ShellAttachFailed)?;
        if crate::mcp_broker::is_symlink_or_reparse(&meta) || !meta.is_dir() {
            return Err(ShellFailure::ShellAttachFailed.into());
        }
        let suffix = random_hex_32();
        let path = temp_dir.join(format!("skystrike-mcp-{suffix}.json"));
        let mut file = create_private_ephemeral_file(&path)?;
        let guard = EphemeralMcpFile { path };
        file.write_all(&serialized)
            .and_then(|_| file.flush())
            .map_err(|_| ShellFailure::ShellAttachFailed)?;
        Ok(guard)
    }
}

/// RAII handle to an ephemeral per-turn `--mcp-config` file; removed on `Drop`.
#[derive(Debug)]
pub struct EphemeralMcpFile {
    path: PathBuf,
}

impl EphemeralMcpFile {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EphemeralMcpFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn create_private_ephemeral_file(path: &Path) -> Result<File, ShellError> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|_| ShellFailure::ShellAttachFailed.into())
}

fn toml_escape_basic_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use fmt::Write as _;
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Rewrites a [`SpawnSpec`]'s environment and CLI flags so the child coding
/// agent routes inference through SkyStrike's loopback `CliModelProxy`.
pub fn apply_relay_redirect(
    spec: &mut SpawnSpec,
    kind: ShellKind,
    isolated_home: &Path,
    proxy_base_url: &str,
    ephemeral_token: &str,
) -> Result<(), ShellError> {
    if !isolated_home.is_absolute()
        || !is_loopback_endpoint(proxy_base_url)
        || ephemeral_token.is_empty()
        || ephemeral_token.chars().any(char::is_control)
    {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    let base = proxy_base_url.trim_end_matches('/');

    spec.env.retain(|(name, _)| {
        !matches!(
            name.to_str(),
            Some(
                "HTTP_PROXY"
                    | "HTTPS_PROXY"
                    | "ALL_PROXY"
                    | "NO_PROXY"
                    | "http_proxy"
                    | "https_proxy"
                    | "all_proxy"
                    | "no_proxy"
                    | "CODEX_HOME"
                    | "CLAUDE_CONFIG_DIR"
                    | "GEMINI_CLI_HOME"
                    | "HOME"
                    | "USERPROFILE"
                    | "APPDATA"
                    | "LOCALAPPDATA"
                    | "XDG_CONFIG_HOME"
                    | "XDG_CACHE_HOME"
                    | "XDG_STATE_HOME"
                    | "XDG_DATA_HOME"
                    | "OPENAI_BASE_URL"
                    | "OPENAI_API_KEY"
                    | "ANTHROPIC_BASE_URL"
                    | "ANTHROPIC_API_KEY"
                    | "GOOGLE_GEMINI_BASE_URL"
                    | "GEMINI_API_KEY"
            )
        )
    });

    let mut set_env = |key: &str, val: OsString| {
        spec.env.push((OsString::from(key), val));
    };
    set_env("NO_PROXY", OsString::from("127.0.0.1,localhost"));
    set_env("no_proxy", OsString::from("127.0.0.1,localhost"));
    set_env("HOME", isolated_home.as_os_str().to_owned());
    #[cfg(windows)]
    for key in ["USERPROFILE", "APPDATA", "LOCALAPPDATA"] {
        set_env(key, isolated_home.as_os_str().to_owned());
    }
    for (key, sub) in [
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
        ("XDG_DATA_HOME", "data"),
    ] {
        set_env(key, isolated_home.join(sub).into_os_string());
    }

    match kind {
        ShellKind::Codex => {
            set_env("CODEX_HOME", isolated_home.as_os_str().to_owned());
            set_env("OPENAI_BASE_URL", OsString::from(format!("{base}/v1")));
            set_env("OPENAI_API_KEY", OsString::from(ephemeral_token));
            let insert_at = spec
                .args
                .iter()
                .position(|a| a == "--json")
                .ok_or(ShellFailure::ShellProtocolError)?;
            let provider_cfg = format!(
                "model_providers.skystrike={{name=\"SkyStrike\",base_url={},wire_api=\"responses\",env_key=\"OPENAI_API_KEY\",supports_websockets=false}}",
                toml_escape_basic_string(&format!("{base}/v1"))
            );
            spec.args.splice(
                insert_at..insert_at,
                [
                    OsString::from("-c"),
                    OsString::from("model_provider=\"skystrike\""),
                    OsString::from("-c"),
                    OsString::from(provider_cfg),
                    OsString::from("-c"),
                    OsString::from("features.responses_websockets=false"),
                ],
            );
        }
        ShellKind::Claude => {
            set_env("CLAUDE_CONFIG_DIR", isolated_home.as_os_str().to_owned());
            set_env("ANTHROPIC_BASE_URL", OsString::from(base));
            set_env("ANTHROPIC_API_KEY", OsString::from(ephemeral_token));
            set_env(
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                OsString::from("1"),
            );
            spec.args.push(OsString::from("--setting-sources"));
            spec.args.push(OsString::from("user"));
        }
        ShellKind::OpenCode => {
            set_env("OPENCODE_DISABLE_PROJECT_CONFIG", OsString::from("1"));
            set_env("OPENCODE_DISABLE_AUTOUPDATE", OsString::from("1"));
            set_env("OPENAI_BASE_URL", OsString::from(format!("{base}/v1")));
            set_env("OPENAI_API_KEY", OsString::from(ephemeral_token));
            let cfg = json!({
                "model": "skystrike/relay",
                "small_model": "skystrike/relay",
                "enabled_providers": ["skystrike"],
                "provider": {
                    "skystrike": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "SkyStrike",
                        "options": {
                            "baseURL": format!("{base}/v1"),
                            "apiKey": ephemeral_token,
                        },
                        "models": {
                            "relay": { "name": "Relay" }
                        }
                    }
                }
            });
            set_env("OPENCODE_CONFIG_CONTENT", OsString::from(cfg.to_string()));
        }
        ShellKind::Gemini => {
            set_env("GEMINI_CLI_HOME", isolated_home.as_os_str().to_owned());
            set_env("GEMINI_CLI_TRUST_WORKSPACE", OsString::from("true"));
            set_env("GOOGLE_GEMINI_BASE_URL", OsString::from(base));
            set_env("GEMINI_API_KEY", OsString::from(ephemeral_token));
            set_env("GOOGLE_GENAI_USE_VERTEXAI", OsString::from("false"));
        }
        _ => return Err(ShellFailure::ShellProtocolUnsupported.into()),
    }
    Ok(())
}

// ============================================================================
// Ambient MCP Host Config Scanner (Read-Only, Fail-Closed)
// ============================================================================

/// Classification of an ambient MCP server entry discovered in a host or project config.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmbientMcpStatus {
    /// Registered and managed by SkyStrike (`args` contains `"mcp"`).
    Managed,
    /// Present under the target server name but owned/customized by the user.
    UnmanagedConflict,
    /// Present in Codex TOML but explicitly disabled (`enabled = false`).
    Disabled,
}

/// One concrete ambient MCP configuration hit discovered during pre-flight scanning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmbientMcpFinding {
    pub path: PathBuf,
    pub format: String,
    pub server_name: String,
    pub status: AmbientMcpStatus,
}

/// Aggregated result of [`scan_ambient_mcp_isolation`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmbientMcpScan {
    pub scanned_paths: Vec<PathBuf>,
    pub findings: Vec<AmbientMcpFinding>,
    /// True when a SkyStrike-managed Codex entry exists and should be suppressed via
    /// `-c mcp_servers.<name>.enabled=false` when desktop access is off.
    pub has_managed_codex_entry: bool,
    /// True when an ambient entry would leak an unbound MCP registration into the child.
    pub has_blocking_registration: bool,
}

/// Scans global host configs and `cwd` ancestor project configs read-only for
/// pre-existing `server_name` MCP registrations.
///
/// Never mutates any host file. Refuses unreadable, symlinked, or oversized
/// (`> 8 MiB`) config files fail-closed with [`ShellFailure::ShellAttachFailed`].
pub fn scan_ambient_mcp_isolation(
    kind: ShellKind,
    home: &Path,
    cwd: &Path,
    use_env_home: bool,
    env_lookup: &dyn Fn(&str) -> Option<OsString>,
    server_name: &str,
) -> Result<AmbientMcpScan, ShellError> {
    if !is_safe_server_name(server_name) || !home.is_absolute() {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    let mut scan = AmbientMcpScan::default();

    if kind == ShellKind::Codex {
        let codex_dir =
            resolve_config_home("CODEX_HOME", home.join(".codex"), use_env_home, env_lookup)?;
        let mut toml_paths = vec![codex_dir.join("config.toml")];
        for ancestor in cwd.ancestors() {
            toml_paths.push(ancestor.join(".codex").join("config.toml"));
        }
        dedup_paths(&mut toml_paths);
        for path in toml_paths {
            scan.scanned_paths.push(path.clone());
            if let Some(raw) = read_bounded_config(&path)? {
                match inspect_codex_toml_registration(&raw, server_name)? {
                    Some(AmbientMcpStatus::Managed) => {
                        scan.has_managed_codex_entry = true;
                        scan.findings.push(AmbientMcpFinding {
                            path,
                            format: "codex_toml".into(),
                            server_name: server_name.into(),
                            status: AmbientMcpStatus::Managed,
                        });
                    }
                    Some(AmbientMcpStatus::UnmanagedConflict) => {
                        scan.has_blocking_registration = true;
                        scan.findings.push(AmbientMcpFinding {
                            path,
                            format: "codex_toml".into(),
                            server_name: server_name.into(),
                            status: AmbientMcpStatus::UnmanagedConflict,
                        });
                    }
                    Some(AmbientMcpStatus::Disabled) => {
                        scan.findings.push(AmbientMcpFinding {
                            path,
                            format: "codex_toml".into(),
                            server_name: server_name.into(),
                            status: AmbientMcpStatus::Disabled,
                        });
                    }
                    None => {}
                }
            }
        }
        return Ok(scan);
    }

    let mut json_paths = Vec::new();
    let host_kind = match kind {
        ShellKind::Claude => {
            let dir = resolve_config_home(
                "CLAUDE_CONFIG_DIR",
                home.join(".claude"),
                use_env_home,
                env_lookup,
            )?;
            json_paths.push(dir.join(".claude.json"));
            json_paths.push(dir.join("claude.json"));
            Some(HostKind::ClaudeCode)
        }
        ShellKind::OpenCode => {
            let dir = resolve_config_home(
                "XDG_CONFIG_HOME",
                home.join(".config"),
                cfg!(unix) && use_env_home,
                env_lookup,
            )?;
            json_paths.push(dir.join("opencode").join("opencode.json"));
            Some(HostKind::OpenCode)
        }
        ShellKind::Gemini => {
            let dir = resolve_config_home(
                "GEMINI_CLI_HOME",
                home.to_path_buf(),
                use_env_home,
                env_lookup,
            )?;
            json_paths.push(dir.join(".gemini").join("settings.json"));
            Some(HostKind::GeminiCli)
        }
        ShellKind::Cursor => Some(HostKind::Cursor),
        ShellKind::Agy => Some(HostKind::Antigravity),
        ShellKind::Copilot => {
            let dir = resolve_config_home(
                "COPILOT_HOME",
                home.join(".copilot"),
                use_env_home,
                env_lookup,
            )?;
            json_paths.push(dir.join("mcp-config.json"));
            Some(HostKind::GithubCopilot)
        }
        _ => None,
    };

    if let Some(host) = host_kind {
        json_paths.push(home.join(host_mcp_descriptor(host).relative_path));
    }

    let project_rel = match kind {
        ShellKind::Claude | ShellKind::Custom => Some(".mcp.json"),
        ShellKind::Gemini => Some(".gemini/settings.json"),
        ShellKind::Cursor => Some(".cursor/mcp.json"),
        ShellKind::OpenCode => Some("opencode.json"),
        _ => None,
    };
    if let Some(rel) = project_rel {
        for ancestor in cwd.ancestors() {
            json_paths.push(ancestor.join(rel));
        }
    }
    dedup_paths(&mut json_paths);

    for path in json_paths {
        scan.scanned_paths.push(path.clone());
        if let Some(raw) = read_bounded_config(&path)? {
            let stripped = raw.trim_start_matches('\u{feff}');
            let doc: Value =
                serde_json::from_str(stripped).map_err(|_| ShellFailure::ShellAttachFailed)?;
            let direct = json_has_server_registration(&doc, server_name);
            let ancestor_project =
                doc.get("projects")
                    .and_then(Value::as_object)
                    .is_some_and(|projects| {
                        cwd.ancestors().any(|root| {
                            root.to_str()
                                .and_then(|key| projects.get(key))
                                .is_some_and(|proj| json_has_server_registration(proj, server_name))
                        })
                    });
            if direct || ancestor_project {
                let status = if json_entry_looks_managed(&doc, server_name) {
                    AmbientMcpStatus::Managed
                } else {
                    AmbientMcpStatus::UnmanagedConflict
                };
                scan.has_blocking_registration = true;
                scan.findings.push(AmbientMcpFinding {
                    path,
                    format: "json".into(),
                    server_name: server_name.into(),
                    status,
                });
            }
        }
    }

    Ok(scan)
}

/// Scans all 7 known coding-agent host global configuration files under `home`
/// to report where SkyStrike is currently registered.
pub fn scan_all_host_mcp_configs(
    home: &Path,
    server_name: &str,
) -> Result<Vec<AmbientMcpFinding>, ShellError> {
    if !is_safe_server_name(server_name) || !home.is_absolute() {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    let mut findings = Vec::new();
    for desc in HOST_MCP_DESCRIPTORS {
        let path = home.join(desc.relative_path);
        let Some(raw) = read_bounded_config(&path)? else {
            continue;
        };
        match desc.format {
            HostConfigFormat::CodexToml => {
                if let Some(status) = inspect_codex_toml_registration(&raw, server_name)? {
                    findings.push(AmbientMcpFinding {
                        path,
                        format: "codex_toml".into(),
                        server_name: server_name.into(),
                        status,
                    });
                }
            }
            HostConfigFormat::StandardJson
            | HostConfigFormat::CopilotJson
            | HostConfigFormat::OpenCodeJson => {
                let doc: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}'))
                    .map_err(|_| ShellFailure::ShellAttachFailed)?;
                if json_has_server_registration(&doc, server_name) {
                    let status = if json_entry_looks_managed(&doc, server_name) {
                        AmbientMcpStatus::Managed
                    } else {
                        AmbientMcpStatus::UnmanagedConflict
                    };
                    findings.push(AmbientMcpFinding {
                        path,
                        format: "json".into(),
                        server_name: server_name.into(),
                        status,
                    });
                }
            }
        }
    }
    Ok(findings)
}

fn resolve_config_home(
    key: &str,
    fallback: PathBuf,
    use_env_home: bool,
    env_lookup: &dyn Fn(&str) -> Option<OsString>,
) -> Result<PathBuf, ShellError> {
    let dir = use_env_home
        .then(|| env_lookup(key))
        .flatten()
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or(fallback);
    if !dir.is_absolute() {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    Ok(dir)
}

fn dedup_paths(paths: &mut Vec<PathBuf>) {
    let mut unique = Vec::with_capacity(paths.len());
    for p in paths.drain(..) {
        if !unique.iter().any(|existing| existing == &p) {
            unique.push(p);
        }
    }
    *paths = unique;
}

fn read_bounded_config(path: &Path) -> Result<Option<String>, ShellError> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Ok(meta)
            if !crate::mcp_broker::is_symlink_or_reparse(&meta)
                && meta.is_file()
                && meta.len() <= MAX_HOST_CONFIG_BYTES => {}
        _ => return Err(ShellFailure::ShellAttachFailed.into()),
    }
    let mut text = String::new();
    File::open(path)
        .and_then(|file| {
            file.take(MAX_HOST_CONFIG_BYTES + 1)
                .read_to_string(&mut text)
        })
        .map_err(|_| ShellFailure::ShellAttachFailed)?;
    if text.len() as u64 > MAX_HOST_CONFIG_BYTES {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    Ok(Some(text))
}

fn json_server_entry<'a>(doc: &'a Value, server_name: &str) -> Option<&'a Value> {
    doc.get("mcpServers")
        .and_then(|v| v.get(server_name))
        .or_else(|| {
            doc.get("mcp")
                .and_then(|v| v.get("servers"))
                .and_then(|v| v.get(server_name))
        })
        .or_else(|| doc.get("mcp").and_then(|v| v.get(server_name)))
}

fn json_has_server_registration(doc: &Value, server_name: &str) -> bool {
    json_server_entry(doc, server_name).is_some()
}

fn json_entry_looks_managed(doc: &Value, server_name: &str) -> bool {
    let Some(entry) = json_server_entry(doc, server_name) else {
        return false;
    };
    let args_has_mcp = entry
        .get("args")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("mcp")));
    let cmd_has_mcp = entry
        .get("command")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("mcp")));
    args_has_mcp || cmd_has_mcp
}

/// Pure-Rust TOML scanner for Codex `config.toml` `[mcp_servers.<name>]` sections
/// and dotted/inline `mcp_servers.<name>` assignments.
///
/// Supports multi-line arrays, multi-line strings (`"""`/`'''`), `[[...]]` headers,
/// and quoted path keys while rejecting malformed headers or unclosed strings fail-closed.
pub fn inspect_codex_toml_registration(
    raw: &str,
    server_name: &str,
) -> Result<Option<AmbientMcpStatus>, ShellError> {
    let stripped = raw.trim_start_matches('\u{feff}');
    let statements = split_toml_statements(stripped)?;
    let mut current_section: Vec<String> = Vec::new();
    let mut found = false;
    let mut enabled: Option<bool> = None;
    let mut args_has_mcp = false;

    for stmt in statements {
        let line = stmt.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let inner = if let Some(s) = line.strip_prefix("[[").and_then(|s| s.strip_suffix("]]"))
            {
                s.trim()
            } else if let Some(s) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                s.trim()
            } else {
                return Err(ShellFailure::ShellAttachFailed.into());
            };
            if inner.is_empty() {
                return Err(ShellFailure::ShellAttachFailed.into());
            }
            current_section = split_toml_key_path(inner)?;
            if current_section.len() >= 2
                && current_section[0] == "mcp_servers"
                && current_section[1] == server_name
            {
                found = true;
            }
            continue;
        }
        let Some((lhs, rhs)) = split_toml_kv(line)? else {
            return Err(ShellFailure::ShellAttachFailed.into());
        };
        let mut full_path = current_section.clone();
        full_path.extend(split_toml_key_path(lhs)?);
        if full_path.len() >= 2 && full_path[0] == "mcp_servers" && full_path[1] == server_name {
            found = true;
            let rhs = rhs.trim();
            if full_path.len() == 2 && rhs.starts_with('{') && rhs.ends_with('}') {
                // Inline table: mcp_servers.skystrike = { command = "...", args = ["mcp"], enabled = true }
                let inner = &rhs[1..rhs.len() - 1];
                for pair in split_toml_inline_entries(inner)? {
                    if let Some((k, v)) = split_toml_kv(pair)? {
                        match unquote_toml_key(k.trim())?.as_str() {
                            "enabled" => {
                                enabled = parse_toml_bool(v.trim());
                            }
                            "args" if toml_array_contains_string(v.trim(), "mcp") => {
                                args_has_mcp = true;
                            }
                            _ => {}
                        }
                    }
                }
            } else if full_path.len() == 3 {
                match full_path[2].as_str() {
                    "enabled" => enabled = parse_toml_bool(rhs),
                    "args" if toml_array_contains_string(rhs, "mcp") => {
                        args_has_mcp = true;
                    }
                    _ => {}
                }
            }
        }
    }

    if !found {
        return Ok(None);
    }
    if enabled == Some(false) {
        return Ok(Some(AmbientMcpStatus::Disabled));
    }
    if args_has_mcp {
        Ok(Some(AmbientMcpStatus::Managed))
    } else {
        Ok(Some(AmbientMcpStatus::UnmanagedConflict))
    }
}

/// Splits a TOML document into logical comment-stripped statements, honoring
/// multi-line arrays (`[...]`), inline tables (`{...}`), and multi-line strings
/// (`"""..."""` / `'''...'''`). Fails closed on unclosed delimiters or strings.
fn split_toml_statements(input: &str) -> Result<Vec<String>, ShellError> {
    let bytes = input.as_bytes();
    let mut statements = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut in_triple_double = false;
    let mut in_triple_single = false;
    let mut escape = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_triple_double {
            if escape {
                escape = false;
                let ch = input[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
                continue;
            }
            if b == b'\\' {
                escape = true;
                cur.push('\\');
                i += 1;
                continue;
            }
            if bytes[i..].starts_with(b"\"\"\"") {
                in_triple_double = false;
                cur.push_str("\"\"\"");
                i += 3;
                continue;
            }
            let ch = input[i..].chars().next().unwrap();
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if in_triple_single {
            if bytes[i..].starts_with(b"'''") {
                in_triple_single = false;
                cur.push_str("'''");
                i += 3;
                continue;
            }
            let ch = input[i..].chars().next().unwrap();
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if in_double {
            if escape {
                escape = false;
                let ch = input[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
                continue;
            }
            if b == b'\n' || b == b'\r' {
                return Err(ShellFailure::ShellAttachFailed.into());
            }
            if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_double = false;
            }
            let ch = input[i..].chars().next().unwrap();
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if in_single {
            if b == b'\n' || b == b'\r' {
                return Err(ShellFailure::ShellAttachFailed.into());
            }
            if b == b'\'' {
                in_single = false;
            }
            let ch = input[i..].chars().next().unwrap();
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }

        // Outside strings
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i..].starts_with(b"\"\"\"") {
            in_triple_double = true;
            cur.push_str("\"\"\"");
            i += 3;
            continue;
        }
        if bytes[i..].starts_with(b"'''") {
            in_triple_single = true;
            cur.push_str("'''");
            i += 3;
            continue;
        }
        match b {
            b'"' => {
                in_double = true;
                cur.push('"');
                i += 1;
            }
            b'\'' => {
                in_single = true;
                cur.push('\'');
                i += 1;
            }
            b'[' => {
                bracket_depth += 1;
                cur.push('[');
                i += 1;
            }
            b']' => {
                if bracket_depth == 0 {
                    return Err(ShellFailure::ShellAttachFailed.into());
                }
                bracket_depth -= 1;
                cur.push(']');
                i += 1;
            }
            b'{' => {
                brace_depth += 1;
                cur.push('{');
                i += 1;
            }
            b'}' => {
                if brace_depth == 0 {
                    return Err(ShellFailure::ShellAttachFailed.into());
                }
                brace_depth -= 1;
                cur.push('}');
                i += 1;
            }
            b'\n' => {
                if bracket_depth == 0 && brace_depth == 0 {
                    if !cur.trim().is_empty() {
                        statements.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                } else {
                    cur.push(' ');
                }
                i += 1;
            }
            b'\r' => {
                i += 1;
            }
            _ => {
                let ch = input[i..].chars().next().unwrap();
                cur.push(ch);
                i += ch.len_utf8();
            }
        }
    }

    if in_double
        || in_single
        || in_triple_double
        || in_triple_single
        || bracket_depth != 0
        || brace_depth != 0
    {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    if !cur.trim().is_empty() {
        statements.push(cur);
    }
    Ok(statements)
}

fn split_toml_kv(line: &str) -> Result<Option<(&str, &str)>, ShellError> {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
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
                b'=' => return Ok(Some((line[..i].trim(), line[i + 1..].trim()))),
                _ => {}
            }
        }
    }
    Ok(None)
}

fn split_toml_key_path(path: &str) -> Result<Vec<String>, ShellError> {
    let mut segments = Vec::new();
    let mut start = 0;
    let bytes = path.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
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
                b'.' => {
                    segments.push(unquote_toml_key(path[start..i].trim())?);
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    segments.push(unquote_toml_key(path[start..].trim())?);
    Ok(segments)
}

fn unquote_toml_key(raw: &str) -> Result<String, ShellError> {
    if raw.is_empty() {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    if raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2 {
        return serde_json::from_str::<String>(raw)
            .map_err(|_| ShellFailure::ShellAttachFailed.into());
    }
    if raw.starts_with('\'') && raw.ends_with('\'') && raw.len() >= 2 {
        return Ok(raw[1..raw.len() - 1].to_owned());
    }
    if raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Ok(raw.to_owned())
    } else {
        Err(ShellFailure::ShellAttachFailed.into())
    }
}

fn split_toml_inline_entries(inner: &str) -> Result<Vec<&str>, ShellError> {
    let mut entries = Vec::new();
    let mut start = 0;
    let mut depth_bracket = 0usize;
    let mut depth_brace = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escape = false;
    for (i, b) in inner.bytes().enumerate() {
        if in_double {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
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
                b'[' => depth_bracket += 1,
                b']' => depth_bracket = depth_bracket.saturating_sub(1),
                b'{' => depth_brace += 1,
                b'}' => depth_brace = depth_brace.saturating_sub(1),
                b',' if depth_bracket == 0 && depth_brace == 0 => {
                    let piece = inner[start..i].trim();
                    if !piece.is_empty() {
                        entries.push(piece);
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        entries.push(tail);
    }
    Ok(entries)
}

fn parse_toml_bool(val: &str) -> Option<bool> {
    match val {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn toml_array_contains_string(val: &str, needle: &str) -> bool {
    let trimmed = val.trim();
    if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
        return false;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let Ok(items) = split_toml_inline_entries(inner) else {
        return false;
    };
    items.into_iter().any(|item| {
        let item = item.trim();
        if item.starts_with('"') && item.ends_with('"') && item.len() >= 2 {
            serde_json::from_str::<String>(item)
                .ok()
                .is_some_and(|s| s == needle)
        } else if item.starts_with('\'') && item.ends_with('\'') && item.len() >= 2 {
            &item[1..item.len() - 1] == needle
        } else {
            false
        }
    })
}

// ============================================================================
// Safe Executable & Node Package Resolution (Zero .cmd/.bat Shims)
// ============================================================================

/// Returns `true` when `path` ends in a Windows batch wrapper extension (`.cmd`/`.bat`).
pub fn is_forbidden_batch_wrapper(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cmd") || ext.eq_ignore_ascii_case("bat"))
}

/// Maps a known CLI binary name to its declared npm package name.
pub const fn npm_package_for_cli(name: &str) -> Option<&'static str> {
    match name.as_bytes() {
        b"codex" => Some("@openai/codex"),
        b"claude" => Some("@anthropic-ai/claude-code"),
        b"gemini" => Some("@google/gemini-cli"),
        b"dsh" => Some("@deepseek-ai/dsh"),
        b"copilot" => Some("@github/copilot"),
        b"qwen" => Some("@qwen-code/qwen-code"),
        _ => None,
    }
}

/// Resolves a coding-agent executable from explicit absolute `search_dirs` without
/// ever executing `.cmd` or `.bat` shell shims.
///
/// On Windows (or whenever a native binary is absent), falls back to locating the
/// npm package's own declared `package.json` `bin` entry under `node_modules/`,
/// verifies strict canonical path confinement inside the package root, and
/// prepends that JS entry onto `args` with `node.exe` / `node` as the program.
pub fn resolve_shell_executable(
    name: &str,
    search_dirs: &[PathBuf],
    args: &mut Vec<OsString>,
) -> Result<PathBuf, ShellError> {
    if name.is_empty() || name.contains(['/', '\\', '\0']) {
        return Err(ShellFailure::ShellNotFound.into());
    }
    for dir in search_dirs.iter().filter(|d| d.is_absolute()) {
        #[cfg(windows)]
        let native_candidate = dir.join(format!("{name}.exe"));
        #[cfg(not(windows))]
        let native_candidate = dir.join(name);

        if let Some(program) = check_executable_file(&native_candidate) {
            return Ok(program);
        }

        if let Some(js_entry) = resolve_node_package_entry(dir, name) {
            let node_bin = find_node_executable(search_dirs).ok_or(ShellFailure::ShellNotFound)?;
            args.insert(0, js_entry.into_os_string());
            return Ok(node_bin);
        }
    }
    Err(ShellFailure::ShellNotFound.into())
}

fn find_node_executable(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    #[cfg(windows)]
    const NODE_NAMES: &[&str] = &["node.exe"];
    #[cfg(not(windows))]
    const NODE_NAMES: &[&str] = &["node", "node.exe"];

    for dir in search_dirs.iter().filter(|d| d.is_absolute()) {
        for node_name in NODE_NAMES {
            if let Some(bin) = check_executable_file(&dir.join(node_name)) {
                return Some(bin);
            }
        }
    }
    None
}

fn check_executable_file(path: &Path) -> Option<PathBuf> {
    if is_forbidden_batch_wrapper(path) || !path.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if path.metadata().ok()?.permissions().mode() & 0o111 == 0 {
            return None;
        }
    }
    path.canonicalize().ok()
}

/// Resolves `<dir>/node_modules/<package>/package.json`'s declared JS entry point
/// and enforces strict canonical confinement within `<package>` root.
pub fn resolve_node_package_entry(dir: &Path, cli_name: &str) -> Option<PathBuf> {
    let package = npm_package_for_cli(cli_name)?;
    let mut pkg_dir = dir.join("node_modules");
    for segment in package.split('/') {
        pkg_dir = pkg_dir.join(segment);
    }
    let root = pkg_dir.canonicalize().ok()?;
    let manifest_raw = read_bounded_config(&root.join("package.json")).ok()??;
    let manifest: Value = serde_json::from_str(manifest_raw.trim_start_matches('\u{feff}')).ok()?;
    if manifest.get("name").and_then(Value::as_str) != Some(package) {
        return None;
    }
    let bin = manifest.get("bin")?;
    let relative = bin
        .get(cli_name)
        .and_then(Value::as_str)
        .or_else(|| bin.as_str())?;
    if relative.is_empty() || Path::new(relative).is_absolute() {
        return None;
    }
    let entry = root.join(relative).canonicalize().ok()?;
    let ext_ok = entry
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e, "js" | "mjs" | "cjs"));
    (entry.starts_with(&root) && entry.is_file() && ext_ok).then_some(entry)
}

// ============================================================================
// Streaming RecordScanner (Base64 Media Elision + Post-Parse Verification)
// ============================================================================

/// Byte budgets enforced by [`RecordScanner`] across a supervised shell turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordLimits {
    /// Max non-media bytes in a single line record (`1 MiB`).
    pub max_record_bytes: usize,
    /// Max cumulative non-media control bytes across the turn (`8 MiB`).
    pub max_control_total_bytes: usize,
    /// Max base64 bytes elided from a single media field (`32 MiB`).
    pub max_media_item_bytes: usize,
    /// Max cumulative elided media bytes across the turn (`128 MiB`).
    pub max_media_total_bytes: usize,
    /// Max cumulative bytes consumed during ACP `session/load` history replay (`64 MiB`).
    pub max_history_bytes: usize,
}

impl Default for RecordLimits {
    fn default() -> Self {
        Self {
            max_record_bytes: 1024 * 1024,
            max_control_total_bytes: 8 * 1024 * 1024,
            max_media_item_bytes: 32 * 1024 * 1024,
            max_media_total_bytes: 128 * 1024 * 1024,
            max_history_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Errors raised by [`RecordScanner`] when stdout violates framing, media, or budget limits.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ScannerError {
    #[error("control record byte limit exceeded")]
    ControlLimitExceeded,
    #[error("media payload byte limit exceeded")]
    MediaLimitExceeded,
    #[error("ACP session/load history replay byte limit exceeded")]
    HistoryLimitExceeded,
    #[error("invalid non-base64 byte inside elided media payload")]
    InvalidMediaPayload,
    #[error("elided media placeholder failed post-parse JSON object verification")]
    InvalidMediaPlaceholder,
}

impl From<ScannerError> for ShellFailure {
    fn from(value: ScannerError) -> Self {
        match value {
            ScannerError::HistoryLimitExceeded => ShellFailure::ShellResumeLimit,
            ScannerError::ControlLimitExceeded
            | ScannerError::MediaLimitExceeded
            | ScannerError::InvalidMediaPayload
            | ScannerError::InvalidMediaPlaceholder => ShellFailure::ShellProtocolError,
        }
    }
}

/// One completed stdout line emitted by [`RecordScanner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScannedRecord {
    /// Complete record bytes (without trailing `\n`, with elided base64 replaced by `*`).
    pub data: Vec<u8>,
    /// Number of base64 media payloads elided inside this record.
    pub elided_media_fields: usize,
    /// Total base64 payload bytes elided inside this record.
    pub elided_media_bytes: usize,
    /// Whether this record was accounted against ACP `session/load` history replay.
    pub counted_as_history: bool,
}

#[derive(Default)]
struct InProgressRecord {
    data: Vec<u8>,
    string_start: Option<usize>,
    escape: bool,
    encoded_item_bytes: Option<usize>,
    elided_fields: usize,
    elided_bytes: usize,
}

impl InProgressRecord {
    fn reset(&mut self) {
        self.data.clear();
        self.string_start = None;
        self.escape = false;
        self.encoded_item_bytes = None;
        self.elided_fields = 0;
        self.elided_bytes = 0;
    }

    fn is_empty(&self) -> bool {
        self.data.is_empty() && self.elided_bytes == 0
    }

    fn control_len(&self) -> usize {
        self.data.len().saturating_sub(self.elided_fields)
    }

    fn push_json_byte(&mut self, byte: u8, limits: &RecordLimits) -> Result<(), ScannerError> {
        if let Some(item_size) = &mut self.encoded_item_bytes {
            if byte == b'"' {
                self.encoded_item_bytes = None;
                self.string_start = None;
                self.data.push(byte);
                return Ok(());
            }
            if !is_base64_byte(byte) {
                return Err(ScannerError::InvalidMediaPayload);
            }
            *item_size += 1;
            self.elided_bytes += 1;
            if *item_size > limits.max_media_item_bytes
                || self.elided_bytes > limits.max_media_total_bytes
            {
                return Err(ScannerError::MediaLimitExceeded);
            }
            return Ok(());
        }

        if self.escape {
            self.escape = false;
        } else if let Some(start) = self.string_start {
            match byte {
                b'\\' => self.escape = true,
                b'"' => self.string_start = None,
                _ if self.data.len().saturating_sub(start) == MEDIA_ELISION_TRIGGER_BYTES => {
                    let value_prefix = &self.data[start..];
                    let before_quote = self.data[..start.saturating_sub(1)].trim_ascii_end();
                    if let Some(before_colon) = before_quote.strip_suffix(b":") {
                        let key_slice = before_colon.trim_ascii_end();
                        let raw_payload = if key_slice.ends_with(br#""data""#) {
                            Some(value_prefix)
                        } else if (key_slice.ends_with(br#""url""#)
                            || key_slice.ends_with(br#""image_url""#))
                            && value_prefix.starts_with(b"data:image/")
                        {
                            value_prefix
                                .windows(8)
                                .position(|w| w == b";base64,")
                                .map(|idx| &value_prefix[idx + 8..])
                        } else {
                            None
                        };

                        if let Some(raw) = raw_payload
                            && is_base64_byte(byte)
                            && raw.iter().copied().all(is_base64_byte)
                        {
                            let consumed = raw.len() + 1;
                            if consumed > limits.max_media_item_bytes
                                || self.elided_bytes.saturating_add(consumed)
                                    > limits.max_media_total_bytes
                            {
                                return Err(ScannerError::MediaLimitExceeded);
                            }
                            self.encoded_item_bytes = Some(consumed);
                            self.elided_bytes += consumed;
                            self.elided_fields += 1;
                            self.data.truncate(self.data.len() - raw.len());
                            self.data.push(b'*');
                            return Ok(());
                        }
                    }
                }
                _ => {}
            }
        } else if byte == b'"' {
            self.string_start = Some(self.data.len() + 1);
        }

        self.data.push(byte);
        if self.control_len() > limits.max_record_bytes {
            return Err(ScannerError::ControlLimitExceeded);
        }
        Ok(())
    }
}

/// Streaming line-delimited stdout scanner with base64 media elision and
/// post-parse AST verification.
pub struct RecordScanner {
    limits: RecordLimits,
    json_mode: bool,
    loading_history: bool,
    current: InProgressRecord,
    control_total_bytes: usize,
    media_total_bytes: usize,
    history_total_bytes: usize,
}

impl RecordScanner {
    /// Creates a scanner configured for JSON/NDJSON/ACP (`json_mode = true`) or plain text.
    pub fn new(limits: RecordLimits, json_mode: bool) -> Self {
        Self {
            limits,
            json_mode,
            loading_history: false,
            current: InProgressRecord::default(),
            control_total_bytes: 0,
            media_total_bytes: 0,
            history_total_bytes: 0,
        }
    }

    /// Toggles ACP `session/load` history replay accounting (`64 MiB` cap).
    pub fn set_loading_history(&mut self, loading: bool) {
        self.loading_history = loading;
    }

    pub fn has_partial_record(&self) -> bool {
        !self.current.is_empty()
    }

    pub fn control_total_bytes(&self) -> usize {
        self.control_total_bytes
    }

    pub fn media_total_bytes(&self) -> usize {
        self.media_total_bytes
    }

    pub fn history_total_bytes(&self) -> usize {
        self.history_total_bytes
    }

    /// Feeds an arbitrary chunk of stdout bytes and returns all complete records.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<ScannedRecord>, ScannerError> {
        let mut records = Vec::new();
        for &byte in chunk {
            if byte == b'\n' {
                if self.current.data.last() == Some(&b'\r') {
                    self.current.data.pop();
                }
                records.push(self.complete_current()?);
                continue;
            }
            if self.json_mode {
                self.current.push_json_byte(byte, &self.limits)?;
            } else {
                self.current.data.push(byte);
                if self.current.data.len() > self.limits.max_record_bytes {
                    return Err(ScannerError::ControlLimitExceeded);
                }
            }
            if self.loading_history
                && self
                    .history_total_bytes
                    .saturating_add(self.current.elided_bytes)
                    > self.limits.max_history_bytes
            {
                return Err(ScannerError::HistoryLimitExceeded);
            }
        }
        Ok(records)
    }

    /// Flushes any trailing unterminated record when EOF is reached.
    pub fn finish(&mut self) -> Result<Option<ScannedRecord>, ScannerError> {
        if self.current.is_empty() {
            return Ok(None);
        }
        if self.current.data.last() == Some(&b'\r') {
            self.current.data.pop();
        }
        self.complete_current().map(Some)
    }

    fn complete_current(&mut self) -> Result<ScannedRecord, ScannerError> {
        let data = std::mem::take(&mut self.current.data);
        let elided_fields = self.current.elided_fields;
        let elided_bytes = self.current.elided_bytes;
        let control_bytes = data.len().saturating_sub(elided_fields);
        self.current.reset();

        let mut counted_as_history = false;
        if self.json_mode && (elided_fields > 0 || self.loading_history) {
            let parsed: Value =
                serde_json::from_slice(&data).map_err(|_| ScannerError::InvalidMediaPlaceholder)?;
            if elided_fields > 0 {
                verify_media_placeholders(&parsed, elided_fields)?;
            }
            counted_as_history = self.loading_history
                && parsed.get("method").and_then(Value::as_str) == Some("session/update");
        }

        if counted_as_history {
            self.history_total_bytes = self
                .history_total_bytes
                .saturating_add(control_bytes)
                .saturating_add(elided_bytes);
            if self.history_total_bytes > self.limits.max_history_bytes {
                return Err(ScannerError::HistoryLimitExceeded);
            }
        } else {
            self.control_total_bytes = self.control_total_bytes.saturating_add(control_bytes);
            self.media_total_bytes = self.media_total_bytes.saturating_add(elided_bytes);
            if self.control_total_bytes > self.limits.max_control_total_bytes {
                return Err(ScannerError::ControlLimitExceeded);
            }
            if self.media_total_bytes > self.limits.max_media_total_bytes {
                return Err(ScannerError::MediaLimitExceeded);
            }
        }

        Ok(ScannedRecord {
            data,
            elided_media_fields: elided_fields,
            elided_media_bytes: elided_bytes,
            counted_as_history,
        })
    }
}

/// Verifies after full JSON parsing that every elided `*` media placeholder
/// appears inside an explicitly typed image/audio object or `data:image/...;base64,*`
/// URL and that the total verified placeholder count matches `expected_elisions`.
pub fn verify_media_placeholders(
    value: &Value,
    expected_elisions: usize,
) -> Result<(), ScannerError> {
    match count_verified_media_placeholders(value) {
        Some(actual) if actual == expected_elisions => Ok(()),
        _ => Err(ScannerError::InvalidMediaPlaceholder),
    }
}

fn count_verified_media_placeholders(value: &Value) -> Option<usize> {
    match value {
        Value::Object(fields) => {
            let is_media_object = matches!(
                fields.get("type").and_then(Value::as_str),
                Some("image" | "audio" | "input_audio")
            ) || ["mimeType", "media_type"].iter().any(|key| {
                fields
                    .get(*key)
                    .and_then(Value::as_str)
                    .is_some_and(|m| m.starts_with("image/") || m.starts_with("audio/"))
            });

            let mut total = 0usize;
            for (k, v) in fields {
                match (k.as_str(), v.as_str()) {
                    ("data", Some("*")) if is_media_object => total += 1,
                    ("data", Some("*")) => return None,
                    ("url" | "image_url", Some(uri))
                        if uri.starts_with("data:image/") && uri.ends_with(";base64,*") =>
                    {
                        total += 1;
                    }
                    _ => {
                        total += count_verified_media_placeholders(v)?;
                    }
                }
            }
            Some(total)
        }
        Value::Array(items) => {
            let mut total = 0usize;
            for item in items {
                total += count_verified_media_placeholders(item)?;
            }
            Some(total)
        }
        _ => Some(0),
    }
}

#[inline]
fn is_base64_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_')
}

// ============================================================================
// Text Delta Sanitization & Auth Classification
// ============================================================================

/// Appends sanitized assistant text to `dest`, stripping C0 controls (other than
/// `\n` and `\t`) and Unicode BiDi override characters, and clamping to
/// `max_bytes` with a trailing `\n[truncated]` marker.
pub fn append_sanitized_reply_delta(
    dest: &mut String,
    truncated: &mut bool,
    delta: &str,
    max_bytes: usize,
) {
    if *truncated {
        return;
    }
    for ch in delta.chars() {
        if (ch.is_control() && !matches!(ch, '\n' | '\t')) || is_bidi_control(ch) {
            continue;
        }
        if dest.len() + ch.len_utf8() > max_bytes {
            *truncated = true;
            break;
        }
        dest.push(ch);
    }
}

/// Finalizes a truncated reply buffer with a clean `\n[truncated]` marker within `max_bytes`.
pub fn finalize_truncated_reply(dest: &mut String, truncated: bool, max_bytes: usize) {
    if !truncated {
        return;
    }
    const MARKER: &str = "\n[truncated]";
    if max_bytes < MARKER.len() {
        dest.clear();
        return;
    }
    while dest.len() + MARKER.len() > max_bytes {
        dest.pop();
    }
    dest.push_str(MARKER);
}

#[inline]
fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{200E}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}

/// Classifies stdout/stderr error text that indicates the user must sign in to the CLI.
pub fn is_login_required_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "login required",
        "not logged in",
        "authentication required",
        "please log in",
        "please sign in",
        "oauth refresh failed",
        "failed to refresh oauth",
        "oauth token refresh failed",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Validates a session/thread resume handle against option injection, control chars,
/// sentinel aliases, and oversized payloads.
pub fn validate_resume_handle(id: &str) -> Result<(), ShellError> {
    if id.is_empty()
        || id.len() > MAX_RESUME_HANDLE_BYTES
        || id.starts_with('-')
        || id.eq_ignore_ascii_case("latest")
        || id.chars().any(char::is_control)
    {
        return Err(ShellFailure::ShellResumeUnavailable.into());
    }
    Ok(())
}

// ============================================================================
// ACP v1 Sans-I/O Protocol State Machine
// ============================================================================

/// Sans-I/O ACP v1 stdio protocol state machine.
pub struct AcpDriver {
    kind: ShellKind,
    phase: ShellPhase,
    setup_params: Value,
    prompt: String,
    session_id: Option<String>,
    resumable: bool,
    waiting_for_mcp: bool,
    opened: bool,
    refused: bool,
    cancelling: bool,
    run_id: String,
    expected_server_name: String,
    bound_client_scope: Option<String>,
    permission_verifier: Option<PermissionVerifier>,
}

impl AcpDriver {
    pub fn new(
        kind: ShellKind,
        timing: AttachmentTiming,
        run: &ShellRun,
        canonical_cwd: &Path,
    ) -> Result<Self, ShellError> {
        let cwd_str = canonical_cwd
            .to_str()
            .ok_or(ShellFailure::ShellProtocolUnsupported)?;
        let mut servers = Vec::new();
        let mut expected_server_name = DEFAULT_MCP_SERVER_NAME.to_owned();
        if let Some(binding) = &run.mcp {
            servers.push(binding.acp_mcp_server()?);
            expected_server_name = binding.server_name.clone();
        }
        Ok(Self {
            kind,
            phase: ShellPhase::Starting,
            setup_params: json!({
                "cwd": cwd_str,
                "mcpServers": servers,
            }),
            prompt: run.prompt.clone(),
            session_id: run.resume.as_ref().map(|h| h.0.clone()),
            resumable: false,
            waiting_for_mcp: run.mcp.is_some() && timing == AttachmentTiming::EarlyBeforePrompt,
            opened: false,
            refused: false,
            cancelling: false,
            run_id: run.run_id.clone(),
            expected_server_name,
            bound_client_scope: run.bound_client_scope.clone(),
            permission_verifier: run.permission_verifier.clone(),
        })
    }

    /// Updates the authenticated MCP client scope once `McpBound` arrives.
    pub fn set_bound_client_scope(&mut self, scope: impl Into<String>) {
        self.bound_client_scope = Some(scope.into());
    }

    pub fn phase(&self) -> ShellPhase {
        self.phase
    }

    fn send_rpc_request(
        &mut self,
        phase: ShellPhase,
        id: u8,
        method: &str,
        params: Value,
        emit: &mut dyn FnMut(ShellEffect),
    ) {
        self.phase = phase;
        emit(ShellEffect::Status(phase));
        emit(json_line_effect(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        })));
    }

    fn negotiate_open(
        &mut self,
        result: &Value,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        if result["protocolVersion"] != 1 {
            return Err(ShellFailure::ShellProtocolUnsupported.into());
        }
        let caps = &result["agentCapabilities"];
        let resume_cap = &caps["sessionCapabilities"]["resume"];
        let supports_resume =
            resume_cap == true || (resume_cap.is_object() && resume_cap["enabled"] != false);
        let supports_load = caps["loadSession"] == true;
        self.resumable = supports_resume || supports_load;

        let mut setup = self.setup_params.take();
        let (phase, method) = if let Some(existing_id) = &self.session_id {
            setup["sessionId"] = Value::String(existing_id.clone());
            if supports_resume {
                (ShellPhase::Resuming, "session/resume")
            } else if supports_load {
                (ShellPhase::Loading, "session/load")
            } else {
                return Err(ShellFailure::ShellResumeUnavailable.into());
            }
        } else {
            (ShellPhase::Opening, "session/new")
        };
        self.send_rpc_request(phase, 2, method, setup, emit);
        Ok(())
    }

    /// Dispatches `session/prompt` once session open/resume/load completed,
    /// early MCP binding arrived (if required), AND stdout drained after `session/load`.
    pub fn prompt_when_ready(&mut self, drained: bool, emit: &mut dyn FnMut(ShellEffect)) {
        if self.opened && !self.waiting_for_mcp && (self.phase != ShellPhase::Loading || drained) {
            self.opened = false;
            let prompt_text = std::mem::take(&mut self.prompt);
            self.send_rpc_request(
                ShellPhase::Prompting,
                3,
                "session/prompt",
                json!({
                    "sessionId": self.session_id,
                    "prompt": [{"type": "text", "text": prompt_text}],
                }),
                emit,
            );
        }
    }

    fn send_cancel(&mut self, fallback_session: Option<&str>, emit: &mut dyn FnMut(ShellEffect)) {
        if !self.cancelling
            && let Some(session) = self.session_id.as_deref().or(fallback_session)
        {
            emit(json_line_effect(json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": session},
            })));
        }
        self.cancelling = true;
        if self.refused {
            emit(ShellEffect::CloseStdin);
        }
    }

    fn evaluate_allow_once<'a>(&self, params: &'a Value) -> Option<&'a str> {
        let verifier = self.permission_verifier.as_ref()?;
        let bound_scope = self.bound_client_scope.as_deref()?;
        if self.phase != ShellPhase::Prompting || self.cancelling {
            return None;
        }
        let session_id = params.get("sessionId").and_then(Value::as_str)?;
        if Some(session_id) != self.session_id.as_deref() {
            return None;
        }
        let call = params.get("toolCall")?;
        let tool_call_id = call.get("toolCallId").and_then(Value::as_str)?;
        if tool_call_id.is_empty() {
            return None;
        }
        let meta_mcp = call.pointer("/_meta/mcp")?;
        let server_name = meta_mcp.get("serverName").and_then(Value::as_str)?;
        let run_id = meta_mcp.get("runId").and_then(Value::as_str)?;
        let client_scope = meta_mcp.get("clientScope").and_then(Value::as_str)?;
        let tool_name = meta_mcp.get("toolName").and_then(Value::as_str)?;
        if server_name != self.expected_server_name
            || run_id != self.run_id
            || client_scope != bound_scope
            || !SKYSTRIKE_MCP_TOOL_NAMES.contains(&tool_name)
        {
            return None;
        }

        let options = params.get("options").and_then(Value::as_array)?;
        let option_id = options
            .iter()
            .find(|opt| opt.get("kind").and_then(Value::as_str) == Some("allow_once"))?
            .get("optionId")
            .and_then(Value::as_str)?;
        if option_id.is_empty()
            || options
                .iter()
                .filter(|opt| opt.get("optionId").and_then(Value::as_str) == Some(option_id))
                .count()
                != 1
        {
            return None;
        }

        let changes_desktop = matches!(
            tool_name,
            "desktop_act" | "overlay_annotate" | "terminal_exec" | "terminal_op" | "browser_act"
        );
        let req = AcpPermissionRequest {
            session_id: session_id.to_owned(),
            tool_call_id: tool_call_id.to_owned(),
            server_name: server_name.to_owned(),
            tool_name: tool_name.to_owned(),
            run_id: run_id.to_owned(),
            client_scope: client_scope.to_owned(),
            changes_desktop,
        };
        verifier(&req).then_some(option_id)
    }

    fn handle_incoming_rpc(
        &mut self,
        method: &str,
        frame: &Value,
        emit: &mut dyn FnMut(ShellEffect),
    ) {
        let params = &frame["params"];
        if let Some(id) = frame.get("id") {
            if method == "session/request_permission" {
                if let Some(option_id) = self.evaluate_allow_once(params) {
                    emit(json_line_effect(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "outcome": {
                                "outcome": "selected",
                                "optionId": option_id,
                            }
                        }
                    })));
                    return;
                }
                self.refused = true;
                emit(ShellEffect::Fail(ShellFailure::ShellApprovalRequired));
                emit(json_line_effect(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "outcome": { "outcome": "cancelled" }
                    }
                })));
                self.send_cancel(params.get("sessionId").and_then(Value::as_str), emit);
            } else {
                emit(json_line_effect(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32601,
                        "message": "Method not found",
                    }
                })));
            }
            return;
        }

        let update = &params["update"];
        if !self.cancelling
            && method == "session/update"
            && self.phase == ShellPhase::Prompting
            && params.get("sessionId").and_then(Value::as_str) == self.session_id.as_deref()
            && update.get("sessionUpdate").and_then(Value::as_str) == Some("agent_message_chunk")
            && update.pointer("/content/type").and_then(Value::as_str) == Some("text")
            && let Some(text) = update.pointer("/content/text").and_then(Value::as_str)
        {
            emit(ShellEffect::TextDelta(text.to_owned()));
        }
    }

    fn handle_record(
        &mut self,
        bytes: &[u8],
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        let frame: Value =
            serde_json::from_slice(bytes).map_err(|_| ShellFailure::ShellProtocolError)?;
        if frame.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Err(if self.kind == ShellKind::Grok {
                ShellFailure::ShellProtocolUnsupported
            } else {
                ShellFailure::ShellProtocolError
            }
            .into());
        }
        if let Some(method) = frame.get("method").and_then(Value::as_str) {
            self.handle_incoming_rpc(method, &frame, emit);
            return Ok(());
        }
        if self.cancelling {
            return Ok(());
        }
        let expected_id = match self.phase {
            ShellPhase::Initializing => 1,
            ShellPhase::Opening | ShellPhase::Resuming | ShellPhase::Loading if !self.opened => 2,
            ShellPhase::Prompting => 3,
            _ => return Ok(()),
        };
        if frame.get("id").and_then(Value::as_u64) != Some(expected_id) {
            return Ok(());
        }
        if let Some(error) = frame.get("error") {
            return Err(classify_acp_rpc_error(self.kind, self.phase, error).into());
        }
        let result = frame
            .get("result")
            .ok_or(ShellFailure::ShellProtocolError)?;

        match self.phase {
            ShellPhase::Initializing => self.negotiate_open(result, emit)?,
            ShellPhase::Opening | ShellPhase::Resuming | ShellPhase::Loading => {
                if self.phase == ShellPhase::Opening {
                    let id = result
                        .get("sessionId")
                        .and_then(Value::as_str)
                        .ok_or(ShellFailure::ShellProtocolError)?;
                    validate_resume_handle(id)?;
                    self.session_id = Some(id.to_owned());
                } else if let Some(id_val) = result.get("sessionId")
                    && id_val.as_str() != self.session_id.as_deref()
                {
                    return Err(ShellFailure::ShellResumeUnavailable.into());
                }
                self.opened = true;
                self.prompt_when_ready(false, emit);
            }
            ShellPhase::Prompting => {
                if let Some(id_val) = result.get("sessionId")
                    && id_val.as_str() != self.session_id.as_deref()
                {
                    return Err(ShellFailure::ShellProtocolError.into());
                }
                match result.get("stopReason").and_then(Value::as_str) {
                    Some("end_turn") => {
                        self.phase = ShellPhase::Settling;
                        emit(ShellEffect::Status(ShellPhase::Settling));
                        emit(ShellEffect::CloseStdin);
                    }
                    Some("cancelled") => return Err(ShellFailure::ShellInterrupted.into()),
                    _ if self.kind == ShellKind::Grok => {
                        return Err(ShellFailure::ShellProtocolUnsupported.into());
                    }
                    _ => return Err(ShellFailure::ShellProtocolError.into()),
                }
            }
            _ => return Err(ShellFailure::ShellProtocolError.into()),
        }
        Ok(())
    }

    pub fn advance(
        &mut self,
        input: WireInput<'_>,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        if self.refused || (self.cancelling && !matches!(input, WireInput::Record(_))) {
            return Ok(());
        }
        match input {
            WireInput::Started => {
                self.send_rpc_request(
                    ShellPhase::Initializing,
                    1,
                    "initialize",
                    json!({"protocolVersion": 1, "clientCapabilities": {}}),
                    emit,
                );
            }
            WireInput::Record(bytes) => self.handle_record(bytes, emit)?,
            WireInput::StdoutDrained => {
                self.prompt_when_ready(true, emit);
            }
            WireInput::McpBound => {
                self.waiting_for_mcp = false;
                self.prompt_when_ready(false, emit);
            }
            WireInput::Cancel if self.phase == ShellPhase::Initializing => {
                self.session_id = None;
                self.cancelling = true;
                emit(ShellEffect::CloseStdin);
            }
            WireInput::Cancel => self.send_cancel(None, emit),
            WireInput::Exited(status) => {
                if !status.success || self.phase != ShellPhase::Settling {
                    return Err(ShellFailure::ShellExited.into());
                }
                let resume = self
                    .session_id
                    .take()
                    .filter(|_| self.resumable)
                    .map(ResumeHandle);
                emit(ShellEffect::Complete(ShellReply {
                    text: String::new(),
                    resume,
                }));
            }
        }
        Ok(())
    }
}

fn classify_acp_rpc_error(kind: ShellKind, phase: ShellPhase, error: &Value) -> ShellFailure {
    match error.get("code").and_then(Value::as_i64) {
        Some(-32601) => ShellFailure::ShellProtocolUnsupported,
        Some(-32000) => {
            if kind == ShellKind::Kiro {
                let mut had_typed_label = false;
                for key in ["errorType", "retryErrorType"] {
                    if let Some(label) = error
                        .get("data")
                        .and_then(|d| d.get(key))
                        .and_then(Value::as_str)
                        .or_else(|| error.get(key).and_then(Value::as_str))
                    {
                        had_typed_label = true;
                        let lower = label.to_ascii_lowercase();
                        if [
                            "auth",
                            "login",
                            "credential",
                            "expiredtoken",
                            "invalidtoken",
                            "tokenexpired",
                        ]
                        .iter()
                        .any(|needle| lower.contains(needle))
                        {
                            return ShellFailure::ShellLoginRequired;
                        }
                    }
                }
                if had_typed_label {
                    return ShellFailure::ShellProtocolError;
                }
            }
            ShellFailure::ShellLoginRequired
        }
        _ if kind == ShellKind::Agy
            && error
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(is_login_required_message) =>
        {
            ShellFailure::ShellLoginRequired
        }
        _ if matches!(phase, ShellPhase::Loading | ShellPhase::Resuming) => {
            ShellFailure::ShellResumeUnavailable
        }
        _ => ShellFailure::ShellProtocolError,
    }
}

// ============================================================================
// NDJSON Sans-I/O Protocol State Machine (Claude stream-json & Codex --json)
// ============================================================================

/// Sans-I/O NDJSON driver for Claude Code (`--output-format stream-json`) and
/// Codex (`exec --json`). Only final assistant messages are emitted as reply text.
pub struct NdjsonDriver {
    kind: ShellKind,
    prompt: Vec<u8>,
    expected_handle: Option<ResumeHandle>,
    observed_handle: Option<ResumeHandle>,
    last_message: Option<String>,
    terminal: bool,
}

impl NdjsonDriver {
    pub fn new(kind: ShellKind, run: &ShellRun) -> Self {
        Self {
            kind,
            prompt: run.prompt.as_bytes().to_vec(),
            expected_handle: run.resume.clone(),
            observed_handle: None,
            last_message: None,
            terminal: false,
        }
    }

    fn observe_handle(&mut self, value: &Value) -> Result<(), ShellError> {
        let id = value.as_str().ok_or(ShellFailure::ShellProtocolError)?;
        validate_resume_handle(id)?;
        if self
            .expected_handle
            .iter()
            .chain(self.observed_handle.iter())
            .any(|h| h.0 != id)
        {
            return Err(ShellFailure::ShellResumeUnavailable.into());
        }
        self.observed_handle = Some(ResumeHandle(id.to_owned()));
        Ok(())
    }

    fn handle_record(
        &mut self,
        bytes: &[u8],
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        let frame: Value =
            serde_json::from_slice(bytes).map_err(|_| ShellFailure::ShellProtocolError)?;
        let event = frame
            .get("type")
            .and_then(Value::as_str)
            .ok_or(ShellFailure::ShellProtocolError)?;
        if self.terminal {
            return Err(ShellFailure::ShellProtocolError.into());
        }

        if self.kind == ShellKind::Codex
            && event != "thread.started"
            && let Some(thread_id) = frame.get("thread_id")
        {
            if self.observed_handle.is_none() {
                return Err(ShellFailure::ShellProtocolError.into());
            }
            self.observe_handle(thread_id)?;
        }

        match (self.kind, event) {
            (ShellKind::Claude, "result") => {
                let is_success = frame.get("subtype").and_then(Value::as_str) == Some("success");
                let is_error = frame.get("is_error").and_then(Value::as_bool) == Some(true);
                if !is_success || is_error {
                    let failure = if frame
                        .get("result")
                        .and_then(Value::as_str)
                        .is_some_and(is_login_required_message)
                    {
                        ShellFailure::ShellLoginRequired
                    } else {
                        ShellFailure::ShellExited
                    };
                    return Err(failure.into());
                }
                self.observe_handle(&frame["session_id"])?;
                let text = frame
                    .get("result")
                    .and_then(Value::as_str)
                    .ok_or(ShellFailure::ShellProtocolError)?;
                emit(ShellEffect::TextDelta(text.to_owned()));
                self.terminal = true;
            }
            (ShellKind::Claude, "system")
                if frame.get("subtype").and_then(Value::as_str) == Some("init") =>
            {
                self.observe_handle(&frame["session_id"])?;
            }
            (ShellKind::Codex, "thread.started") => {
                if self.observed_handle.is_some() {
                    return Err(ShellFailure::ShellProtocolError.into());
                }
                self.observe_handle(&frame["thread_id"])?;
            }
            (ShellKind::Codex, "item.completed")
                if frame.pointer("/item/type").and_then(Value::as_str) == Some("agent_message") =>
            {
                if self.observed_handle.is_none() {
                    return Err(ShellFailure::ShellProtocolError.into());
                }
                let text = frame
                    .pointer("/item/text")
                    .and_then(Value::as_str)
                    .ok_or(ShellFailure::ShellProtocolError)?;
                self.last_message = Some(text.to_owned());
            }
            (ShellKind::Codex, "turn.completed") => {
                if self.observed_handle.is_none() {
                    return Err(ShellFailure::ShellProtocolError.into());
                }
                let final_msg = self
                    .last_message
                    .take()
                    .ok_or(ShellFailure::ShellProtocolError)?;
                emit(ShellEffect::TextDelta(final_msg));
                self.terminal = true;
            }
            (_, "turn.failed" | "error") => {
                let message = frame
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .or_else(|| frame.get("message").and_then(Value::as_str));
                let failure = if message.is_some_and(is_login_required_message) {
                    ShellFailure::ShellLoginRequired
                } else {
                    ShellFailure::ShellExited
                };
                return Err(failure.into());
            }
            _ => {}
        }

        if self.terminal {
            emit(ShellEffect::Status(ShellPhase::Settling));
        }
        Ok(())
    }

    pub fn advance(
        &mut self,
        input: WireInput<'_>,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        match input {
            WireInput::Started => {
                emit(ShellEffect::Status(ShellPhase::Prompting));
                let prompt = std::mem::take(&mut self.prompt);
                let frame = if self.kind == ShellKind::Claude {
                    let text = std::str::from_utf8(&prompt)
                        .map_err(|_| ShellFailure::ShellProtocolError)?;
                    json_line_effect(json!({
                        "type": "user",
                        "message": { "role": "user", "content": text }
                    }))
                } else {
                    ShellEffect::Write(prompt)
                };
                emit(frame);
                emit(ShellEffect::CloseStdin);
            }
            WireInput::Record(bytes) => self.handle_record(bytes, emit)?,
            WireInput::Exited(status) => {
                if !status.success || !self.terminal {
                    return Err(ShellFailure::ShellExited.into());
                }
                emit(ShellEffect::Complete(ShellReply {
                    text: String::new(),
                    resume: self.observed_handle.take(),
                }));
            }
            WireInput::Cancel | WireInput::McpBound | WireInput::StdoutDrained => {}
        }
        Ok(())
    }
}

// ============================================================================
// One-Shot Text Pipe Driver
// ============================================================================

/// Sans-I/O one-shot text-pipe driver for custom non-JSON shells.
pub struct TextDriver {
    stdin_prompt: Option<Vec<u8>>,
}

impl TextDriver {
    pub fn new(stdin_prompt: Option<Vec<u8>>) -> Self {
        Self { stdin_prompt }
    }

    pub fn advance(
        &mut self,
        input: WireInput<'_>,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        match input {
            WireInput::Started => {
                emit(ShellEffect::Status(ShellPhase::Prompting));
                if let Some(prompt) = self.stdin_prompt.take() {
                    emit(ShellEffect::Write(prompt));
                }
                emit(ShellEffect::CloseStdin);
            }
            WireInput::Record(bytes) => {
                let text =
                    std::str::from_utf8(bytes).map_err(|_| ShellFailure::ShellProtocolError)?;
                emit(ShellEffect::TextDelta(text.to_owned()));
            }
            WireInput::Exited(status) => {
                if !status.success {
                    return Err(ShellFailure::ShellExited.into());
                }
                emit(ShellEffect::Complete(ShellReply {
                    text: String::new(),
                    resume: None,
                }));
            }
            WireInput::Cancel | WireInput::McpBound | WireInput::StdoutDrained => {}
        }
        Ok(())
    }
}

// ============================================================================
// Unified DriverEngine Implementing ShellDriver
// ============================================================================

/// Composite sans-I/O shell driver selecting [`AcpDriver`], [`NdjsonDriver`], or
/// [`TextDriver`] during [`ShellDriver::prepare`].
pub enum DriverEngine {
    Unprepared(ShellProfile),
    Acp(AcpDriver),
    Ndjson(NdjsonDriver),
    Text(TextDriver),
}

impl DriverEngine {
    pub fn new(profile: ShellProfile) -> Self {
        Self::Unprepared(profile)
    }

    pub fn as_acp_mut(&mut self) -> Option<&mut AcpDriver> {
        match self {
            Self::Acp(acp) => Some(acp),
            _ => None,
        }
    }
}

impl ShellDriver for DriverEngine {
    fn prepare(&mut self, run: &ShellRun) -> Result<SpawnSpec, ShellError> {
        let Self::Unprepared(profile) = self else {
            return Err(ShellFailure::ShellProtocolError.into());
        };
        if run.profile.0.is_empty()
            || run.surface.binding_generation == 0
            || run.run_id.trim().is_empty()
        {
            return Err(ShellFailure::ShellAttachFailed.into());
        }
        let descriptor = profile.resolve_descriptor()?;
        let spec = prepare_spawn_spec(profile, &descriptor, run)?;

        *self = match spec.transport {
            ShellTransport::AcpStdio => Self::Acp(AcpDriver::new(
                profile.kind,
                descriptor.attachment_timing,
                run,
                &spec.cwd,
            )?),
            ShellTransport::Ndjson => Self::Ndjson(NdjsonDriver::new(profile.kind, run)),
            ShellTransport::Text => {
                if run.resume.is_some() {
                    return Err(ShellFailure::ShellResumeUnavailable.into());
                }
                let stdin_bytes = (profile.text_input == TextInputMode::Stdin)
                    .then(|| run.prompt.as_bytes().to_vec());
                Self::Text(TextDriver::new(stdin_bytes))
            }
        };
        Ok(spec)
    }

    fn advance(
        &mut self,
        input: WireInput<'_>,
        emit: &mut dyn FnMut(ShellEffect),
    ) -> Result<(), ShellError> {
        match self {
            Self::Unprepared(_) => Err(ShellFailure::ShellProtocolError.into()),
            Self::Acp(driver) => driver.advance(input, emit),
            Self::Ndjson(driver) => driver.advance(input, emit),
            Self::Text(driver) => driver.advance(input, emit),
        }
    }
}

fn prepare_spawn_spec(
    profile: &ShellProfile,
    descriptor: &ShellDescriptor,
    run: &ShellRun,
) -> Result<SpawnSpec, ShellError> {
    let cwd = run
        .cwd
        .canonicalize()
        .map_err(|_| ShellFailure::ShellNotFound)?;
    if profile.desktop_enabled != run.mcp.is_some() {
        return Err(ShellFailure::ShellAttachFailed.into());
    }
    if let Some(binding) = &run.mcp {
        binding.validate()?;
        if binding.run_id != run.run_id || binding.session_id != run.origin.session_id {
            return Err(ShellFailure::ShellAttachFailed.into());
        }
    }
    if let Some(handle) = &run.resume {
        validate_resume_handle(&handle.0)?;
    }

    let env_lookup = |key: &str| -> Option<OsString> {
        if let Some(map) = &run.env_override {
            map.get(key).map(OsString::from)
        } else {
            std::env::var_os(key)
        }
    };

    let mut env = build_filtered_environment(descriptor, &env_lookup);
    if cfg!(target_os = "linux")
        && run.mcp.is_some()
        && let Some(session) = env_lookup("SKYSTRIKE_SESSION")
    {
        env.push((OsString::from("SKYSTRIKE_SESSION"), session));
    }

    let home = run
        .home_override
        .clone()
        .or_else(default_home_dir)
        .ok_or(ShellFailure::ShellAttachFailed)?;
    let server_name = run
        .mcp
        .as_ref()
        .map(|b| b.server_name.as_str())
        .unwrap_or(DEFAULT_MCP_SERVER_NAME);

    let mut args = Vec::new();
    let mut ephemeral_mcp_file = None;
    let mut ambient_scan = None;

    let search_dirs: Vec<PathBuf> = env_lookup("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();

    let program = if descriptor.kind != ShellKind::Custom {
        if descriptor.kind == ShellKind::Codex {
            let scan = if profile.route == ShellRoute::Native {
                let s = scan_ambient_mcp_isolation(
                    ShellKind::Codex,
                    &home,
                    &cwd,
                    true,
                    &env_lookup,
                    server_name,
                )?;
                if s.has_blocking_registration {
                    return Err(ShellFailure::ShellAttachFailed.into());
                }
                Some(s)
            } else {
                None
            };

            args.push(OsString::from("exec"));
            if let Some(binding) = &run.mcp {
                args.push(OsString::from("-c"));
                args.push(binding.codex_inline_override()?);
                for (k, v) in binding.binding_env()? {
                    env.push((OsString::from(k), OsString::from(v)));
                }
            } else if scan.as_ref().is_some_and(|s| s.has_managed_codex_entry) {
                args.push(OsString::from("-c"));
                args.push(OsString::from(format!(
                    "mcp_servers.{server_name}.enabled=false"
                )));
            }
            args.push(OsString::from("--skip-git-repo-check"));
            args.push(OsString::from("--json"));
            if let Some(handle) = &run.resume {
                args.push(OsString::from("resume"));
                args.push(OsString::from(&handle.0));
            }
            args.push(OsString::from("-"));
            ambient_scan = scan;
        } else {
            if run.mcp.is_none()
                && profile.route == ShellRoute::Native
                && descriptor.kind != ShellKind::Claude
            {
                let scan = scan_ambient_mcp_isolation(
                    descriptor.kind,
                    &home,
                    &cwd,
                    true,
                    &env_lookup,
                    server_name,
                )?;
                if scan.has_blocking_registration {
                    return Err(ShellFailure::ShellAttachFailed.into());
                }
                ambient_scan = Some(scan);
            }
            args.extend(descriptor.args.iter().map(OsString::from));
            if descriptor.kind == ShellKind::Claude {
                if let Some(binding) = &run.mcp {
                    let temp_dir = run
                        .temp_dir_override
                        .clone()
                        .unwrap_or_else(std::env::temp_dir);
                    let cfg_file = binding.write_claude_mcp_config(&temp_dir)?;
                    args.push(OsString::from("--mcp-config"));
                    args.push(cfg_file.path().as_os_str().to_owned());
                    ephemeral_mcp_file = Some(cfg_file);
                }
                if let Some(handle) = &run.resume {
                    args.push(OsString::from("--resume"));
                    args.push(OsString::from(&handle.0));
                }
            }
        }
        resolve_shell_executable(descriptor.executable, &search_dirs, &mut args)?
    } else {
        let exe_path = profile
            .executable
            .as_deref()
            .ok_or(ShellFailure::ShellNotFound)?;
        let program = check_executable_file(exe_path).ok_or(ShellFailure::ShellNotFound)?;
        if run.mcp.is_none() {
            let inferred_kind = SHELL_DESCRIPTORS
                .iter()
                .find(|d| {
                    !d.executable.is_empty()
                        && exe_path
                            .file_stem()
                            .is_some_and(|stem| stem.eq_ignore_ascii_case(d.executable))
                })
                .map_or(ShellKind::Custom, |d| d.kind);
            let scan = scan_ambient_mcp_isolation(
                inferred_kind,
                &home,
                &cwd,
                false,
                &env_lookup,
                server_name,
            )?;
            if scan.has_blocking_registration || scan.has_managed_codex_entry {
                return Err(ShellFailure::ShellAttachFailed.into());
            }
            ambient_scan = Some(scan);
        }
        for arg in &profile.argv {
            if arg == "{prompt}" {
                args.push(OsString::from(&run.prompt));
            } else {
                args.push(OsString::from(arg));
            }
        }
        program
    };

    Ok(SpawnSpec {
        program,
        args,
        env,
        cwd,
        transport: descriptor.transport,
        ephemeral_mcp_file,
        ambient_scan,
    })
}

fn build_filtered_environment(
    descriptor: &ShellDescriptor,
    env_lookup: &dyn Fn(&str) -> Option<OsString>,
) -> Vec<(OsString, OsString)> {
    #[cfg(unix)]
    const SYSTEM_KEYS: &[&str] = &[
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
    ];
    #[cfg(windows)]
    const SYSTEM_KEYS: &[&str] = &[
        "SystemRoot",
        "WINDIR",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "ProgramData",
        "TEMP",
        "TMP",
        "PATHEXT",
    ];
    const COMMON_KEYS: &[&str] = &[
        "PATH",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ];
    let extra_keys: &[&str] = match descriptor.kind {
        ShellKind::Codex => &["CODEX_HOME"],
        ShellKind::Claude => &["CLAUDE_CONFIG_DIR"],
        ShellKind::Gemini => &["GEMINI_CLI_HOME"],
        ShellKind::Dsh => &["DSH_HOME"],
        ShellKind::Copilot => &["COPILOT_HOME", "GH_HOST"],
        _ => &[],
    };

    let mut env: Vec<(OsString, OsString)> = SYSTEM_KEYS
        .iter()
        .chain(COMMON_KEYS)
        .chain(extra_keys)
        .filter(|key| !descriptor.env_scrub.contains(key))
        .filter_map(|key| env_lookup(key).map(|val| (OsString::from(key), val)))
        .collect();
    for &(key, value) in descriptor.env_set {
        env.push((OsString::from(key), OsString::from(value)));
    }
    env
}

// ============================================================================
// Internal Utility Helpers
// ============================================================================

fn json_line_effect(frame: Value) -> ShellEffect {
    let mut bytes = frame.to_string().into_bytes();
    bytes.push(b'\n');
    ShellEffect::Write(bytes)
}

fn is_safe_identifier(value: &str) -> bool {
    !value.is_empty() && value.len() <= 256 && !value.chars().any(char::is_control)
}

fn is_safe_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn default_home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn random_hex_32() -> String {
    let seq = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut seed = Vec::with_capacity(64);
    seed.extend_from_slice(&seq.to_le_bytes());
    seed.extend_from_slice(&nanos.to_le_bytes());
    seed.extend_from_slice(&pid.to_le_bytes());
    for i in 0..4u64 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(seq.wrapping_add(i));
        seed.extend_from_slice(&h.finish().to_le_bytes());
    }
    let full = sha256_hex(&seed);
    full[..32].to_owned()
}

// ============================================================================
// Deterministic Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_core::authority::ExecutionEpoch;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("skystrike-b4-{label}-{}", random_hex_32()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_run(cwd: &Path, with_mcp: bool) -> ShellRun {
        let run_id = format!("run-{}", random_hex_32());
        let session_id = format!("sess-{}", random_hex_32());
        let exe = std::env::current_exe().unwrap();
        ShellRun {
            profile: ShellProfileId("primary".into()),
            origin: ProposalOrigin {
                session_id: session_id.clone(),
                epoch: ExecutionEpoch(1),
                generation_id: 1,
                turn_id: 1,
            },
            surface: SurfaceBindingRef {
                surface_id: 1,
                binding_generation: 1,
            },
            run_id: run_id.clone(),
            end_turn: Arc::new(AtomicBool::new(false)),
            cwd: cwd.to_path_buf(),
            prompt: "Inspect the top window".into(),
            resume: None,
            mcp: with_mcp.then(|| {
                McpBinding::new(
                    exe,
                    cwd.join("skystrike-ipc.sock"),
                    "nonce-1234",
                    session_id,
                    run_id,
                )
            }),
            home_override: None,
            temp_dir_override: None,
            env_override: None,
            permission_verifier: None,
            bound_client_scope: None,
        }
    }

    fn tick(
        driver: &mut DriverEngine,
        input: WireInput<'_>,
    ) -> Result<Vec<ShellEffect>, ShellFailure> {
        let mut effects = Vec::new();
        driver
            .advance(input, &mut |e| effects.push(e))
            .map_err(|e| e.0)?;
        Ok(effects)
    }

    fn feed_json(
        driver: &mut DriverEngine,
        payload: Value,
    ) -> Result<Vec<ShellEffect>, ShellFailure> {
        let bytes = serde_json::to_vec(&payload).unwrap();
        tick(driver, WireInput::Record(&bytes))
    }

    fn written_json(effects: &[ShellEffect]) -> Vec<Value> {
        effects
            .iter()
            .filter_map(|e| match e {
                ShellEffect::Write(bytes) => Some(serde_json::from_slice(bytes).unwrap()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn shell_completion_requires_terminal_seen_before_settled_and_single_closer() {
        use CompletionState::*;
        let comp = ShellCompletion::new();
        assert_eq!(comp.load(), Starting);
        assert!(!comp.transition(Starting, Settled));
        assert!(comp.transition(Starting, Negotiating));
        assert!(comp.transition(Negotiating, Prompting));
        assert!(!comp.transition(Prompting, Settled));
        assert!(comp.transition(Prompting, TerminalSeen));
        assert!(!comp.transition(Prompting, Cancelled));
        assert!(comp.transition(TerminalSeen, Settled));
        assert!(!comp.transition(TerminalSeen, Failed));
        assert_eq!(comp.try_close(Cancelled), None);
        assert_eq!(comp.load(), Settled);

        let comp2 = ShellCompletion::new();
        assert!(comp2.transition(Starting, Negotiating));
        assert_eq!(comp2.try_close(Cancelled), Some(Negotiating));
        assert_eq!(comp2.try_close(Failed), None);
        assert_eq!(comp2.load(), Cancelled);
    }

    #[test]
    fn relay_plan_validation_rejects_realtime_and_unsupported_shells() {
        assert!(
            ValidatedRelayPlan::new(
                ShellKind::Codex,
                RelayWireDialect::OpenAiChat,
                "gpt-6.3-astra",
                "http://127.0.0.1:8080/v1",
                false
            )
            .is_ok()
        );
        assert_eq!(
            ValidatedRelayPlan::new(
                ShellKind::Claude,
                RelayWireDialect::OpenAiRealtime,
                "gpt-realtime",
                "https://api.openai.com/v1",
                true
            ),
            Err(ShellRouteError::RequiresTurnHttp)
        );
        assert_eq!(
            ValidatedRelayPlan::new(
                ShellKind::Claude,
                RelayWireDialect::OllamaChat,
                "llama3",
                "http://127.0.0.1:11434",
                false
            ),
            Err(ShellRouteError::UnsupportedDialect)
        );
        assert_eq!(
            ValidatedRelayPlan::new(
                ShellKind::Cursor,
                RelayWireDialect::OpenAiChat,
                "gpt-6.3-astra",
                "https://api.openai.com/v1",
                true
            ),
            Err(ShellRouteError::Unsupported)
        );
        assert_eq!(
            ValidatedRelayPlan::new(
                ShellKind::Codex,
                RelayWireDialect::AnthropicMessages,
                "claude-sonnet-5-6",
                "https://api.anthropic.com",
                false
            ),
            Err(ShellRouteError::MissingCredential)
        );
    }

    #[test]
    fn redacted_debug_never_leaks_turn_prompt_or_reply() {
        let secret = "top-secret-user-prompt-42";
        for rendered in [
            format!("{:?}", WireInput::Record(secret.as_bytes())),
            format!("{:?}", ShellEffect::TextDelta(secret.into())),
            format!(
                "{:?}",
                ShellReply {
                    text: secret.into(),
                    resume: Some(ResumeHandle(secret.into())),
                }
            ),
        ] {
            assert!(!rendered.contains(secret));
        }
    }

    #[test]
    fn acp_early_vs_late_mcp_binding_and_session_load_drain_gate() {
        let cwd = std::env::current_dir().unwrap();

        // 1. EarlyBeforePrompt waits for McpBound and never resends prompt on duplicate McpBound.
        let run = make_run(&cwd, true);
        let mut driver = DriverEngine::Acp(
            AcpDriver::new(
                ShellKind::Dsh,
                AttachmentTiming::EarlyBeforePrompt,
                &run,
                &cwd,
            )
            .unwrap(),
        );
        let init_frames = written_json(&tick(&mut driver, WireInput::Started).unwrap());
        assert_eq!(init_frames[0]["method"], "initialize");

        let open_frames = written_json(
            &feed_json(
                &mut driver,
                json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": true}}}),
            )
            .unwrap(),
        );
        assert_eq!(open_frames[0]["method"], "session/new");
        let server = &open_frames[0]["params"]["mcpServers"][0];
        assert_eq!(server["name"], "skystrike");
        assert_eq!(server["args"], json!(["mcp", "--attach-only"]));
        assert!(server.get("type").is_none());
        assert_eq!(server["env"].as_array().unwrap().len(), 4);

        let before_bound = written_json(
            &feed_json(
                &mut driver,
                json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "sess-acp-1"}}),
            )
            .unwrap(),
        );
        assert!(
            before_bound.is_empty(),
            "must wait for McpBound before prompt"
        );

        let after_bound = written_json(&tick(&mut driver, WireInput::McpBound).unwrap());
        assert_eq!(after_bound.len(), 1);
        assert_eq!(after_bound[0]["method"], "session/prompt");
        assert!(written_json(&tick(&mut driver, WireInput::McpBound).unwrap()).is_empty());

        // 2. session/load holds prompt until StdoutDrained even after response arrives.
        let mut load_run = make_run(&cwd, false);
        load_run.resume = Some(ResumeHandle("sess-history-9".into()));
        let mut load_driver = DriverEngine::Acp(
            AcpDriver::new(ShellKind::Agy, AttachmentTiming::None, &load_run, &cwd).unwrap(),
        );
        tick(&mut load_driver, WireInput::Started).unwrap();
        let load_req = written_json(
            &feed_json(
                &mut load_driver,
                json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": true}}}),
            )
            .unwrap(),
        );
        assert_eq!(load_req[0]["method"], "session/load");
        let after_load_ok = written_json(
            &feed_json(
                &mut load_driver,
                json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "sess-history-9"}}),
            )
            .unwrap(),
        );
        assert!(
            after_load_ok.is_empty(),
            "session/load must wait for StdoutDrained before prompting"
        );
        // Trailing history session/update is ignored while in Loading phase.
        let history_effects = feed_json(
            &mut load_driver,
            json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "sess-history-9",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "old history"}}
                }
            }),
        )
        .unwrap();
        assert!(history_effects.is_empty());

        let prompt_after_drain =
            written_json(&tick(&mut load_driver, WireInput::StdoutDrained).unwrap());
        assert_eq!(prompt_after_drain.len(), 1);
        assert_eq!(prompt_after_drain[0]["method"], "session/prompt");

        // Now streaming deltas flow and end_turn settles cleanly with resume handle preserved.
        let delta_effects = feed_json(
            &mut load_driver,
            json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "sess-history-9",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "fresh reply"}}
                }
            }),
        )
        .unwrap();
        assert!(matches!(
            delta_effects.as_slice(),
            [ShellEffect::TextDelta(t)] if t == "fresh reply"
        ));

        let end_effects = feed_json(
            &mut load_driver,
            json!({"jsonrpc": "2.0", "id": 3, "result": {"stopReason": "end_turn"}}),
        )
        .unwrap();
        assert!(
            end_effects
                .iter()
                .any(|e| matches!(e, ShellEffect::CloseStdin))
        );

        let exit_effects =
            tick(&mut load_driver, WireInput::Exited(ProcessExitInfo::ok())).unwrap();
        let reply = exit_effects
            .iter()
            .find_map(|e| match e {
                ShellEffect::Complete(r) => Some(r),
                _ => None,
            })
            .expect("expected Complete");
        assert_eq!(
            reply.resume.as_ref().map(|h| h.0.as_str()),
            Some("sess-history-9")
        );
    }

    #[test]
    fn acp_permission_verification_and_fail_closed_refusal() {
        let cwd = std::env::current_dir().unwrap();
        let mut run = make_run(&cwd, true);
        let run_id = run.run_id.clone();
        run.bound_client_scope = Some("scope-alpha".into());
        run.permission_verifier = Some(Arc::new(|req| req.tool_name == "desktop_observe"));

        let mut driver = DriverEngine::Acp(
            AcpDriver::new(
                ShellKind::Dsh,
                AttachmentTiming::LateAfterPrompt,
                &run,
                &cwd,
            )
            .unwrap(),
        );
        tick(&mut driver, WireInput::Started).unwrap();
        feed_json(
            &mut driver,
            json!({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": 1}}),
        )
        .unwrap();
        feed_json(
            &mut driver,
            json!({"jsonrpc": "2.0", "id": 2, "result": {"sessionId": "s-1"}}),
        )
        .unwrap();

        // Authenticated desktop_observe gets selected allow_once.
        let allowed = written_json(
            &feed_json(
                &mut driver,
                json!({
                    "jsonrpc": "2.0",
                    "id": "perm-1",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": "s-1",
                        "toolCall": {
                            "toolCallId": "tc-1",
                            "_meta": {
                                "mcp": {
                                    "serverName": "skystrike",
                                    "runId": run_id,
                                    "clientScope": "scope-alpha",
                                    "toolName": "desktop_observe"
                                }
                            }
                        },
                        "options": [
                            {"kind": "allow_once", "optionId": "opt-allow"},
                            {"kind": "reject_once", "optionId": "opt-deny"}
                        ]
                    }
                }),
            )
            .unwrap(),
        );
        assert_eq!(
            allowed[0],
            json!({"jsonrpc": "2.0", "id": "perm-1", "result": {"outcome": {"outcome": "selected", "optionId": "opt-allow"}}})
        );

        // Unapproved desktop_act fails closed, cancels, and latches refusal.
        let refused_effects = feed_json(
            &mut driver,
            json!({
                "jsonrpc": "2.0",
                "id": 77,
                "method": "session/request_permission",
                "params": {
                    "sessionId": "s-1",
                    "toolCall": {
                        "toolCallId": "tc-2",
                        "_meta": {
                            "mcp": {
                                "serverName": "skystrike",
                                "runId": run.run_id,
                                "clientScope": "scope-alpha",
                                "toolName": "desktop_act"
                            }
                        }
                    },
                    "options": [{"kind": "allow_once", "optionId": "opt-allow"}]
                }
            }),
        )
        .unwrap();
        assert!(matches!(
            refused_effects[0],
            ShellEffect::Fail(ShellFailure::ShellApprovalRequired)
        ));
        let frames = written_json(&refused_effects);
        assert_eq!(
            frames[0],
            json!({"jsonrpc": "2.0", "id": 77, "result": {"outcome": {"outcome": "cancelled"}}})
        );
        assert_eq!(frames[1]["method"], "session/cancel");
        assert!(
            refused_effects
                .iter()
                .any(|e| matches!(e, ShellEffect::CloseStdin))
        );
    }

    #[test]
    fn ndjson_claude_and_codex_state_machines_enforce_protocol_invariants() {
        let cwd = std::env::current_dir().unwrap();
        // Claude stream-json
        let run = make_run(&cwd, false);
        let mut claude = DriverEngine::Ndjson(NdjsonDriver::new(ShellKind::Claude, &run));
        let start = tick(&mut claude, WireInput::Started).unwrap();
        assert_eq!(written_json(&start)[0]["type"], "user");
        assert!(start.iter().any(|e| matches!(e, ShellEffect::CloseStdin)));

        feed_json(
            &mut claude,
            json!({"type": "system", "subtype": "init", "session_id": "cl-sess-1"}),
        )
        .unwrap();
        let res_effects = feed_json(
            &mut claude,
            json!({"type": "result", "subtype": "success", "is_error": false, "session_id": "cl-sess-1", "result": "Done!"}),
        )
        .unwrap();
        assert!(
            res_effects
                .iter()
                .any(|e| matches!(e, ShellEffect::TextDelta(t) if t == "Done!"))
        );
        assert!(
            res_effects
                .iter()
                .any(|e| matches!(e, ShellEffect::Status(ShellPhase::Settling)))
        );

        // Extra record after terminal fails with ShellProtocolError.
        assert_eq!(
            feed_json(&mut claude, json!({"type": "assistant"})).unwrap_err(),
            ShellFailure::ShellProtocolError
        );

        let complete = tick(&mut claude, WireInput::Exited(ProcessExitInfo::ok())).unwrap();
        let reply = complete
            .iter()
            .find_map(|e| match e {
                ShellEffect::Complete(r) => Some(r),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            reply.resume.as_ref().map(|h| h.0.as_str()),
            Some("cl-sess-1")
        );

        // Codex exec --json
        let mut codex = DriverEngine::Ndjson(NdjsonDriver::new(ShellKind::Codex, &run));
        tick(&mut codex, WireInput::Started).unwrap();
        // item.completed before thread.started must fail.
        assert_eq!(
            feed_json(
                &mut codex,
                json!({"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}})
            )
            .unwrap_err(),
            ShellFailure::ShellProtocolError
        );
        feed_json(
            &mut codex,
            json!({"type": "thread.started", "thread_id": "thr-9"}),
        )
        .unwrap();
        feed_json(
            &mut codex,
            json!({"type": "item.completed", "item": {"type": "reasoning", "text": "ignored"}}),
        )
        .unwrap();
        feed_json(
            &mut codex,
            json!({"type": "item.completed", "item": {"type": "agent_message", "text": "Final answer"}}),
        )
        .unwrap();
        let turn_done = feed_json(&mut codex, json!({"type": "turn.completed"})).unwrap();
        assert!(
            turn_done
                .iter()
                .any(|e| matches!(e, ShellEffect::TextDelta(t) if t == "Final answer"))
        );
    }

    #[test]
    fn record_scanner_elides_split_base64_media_and_rejects_untyped_spoofing() {
        let mut scanner = RecordScanner::new(RecordLimits::default(), true);

        // Valid image object with "data" arriving BEFORE "type":"image" (tests property-order independence).
        let mut line_bytes = Vec::new();
        line_bytes.extend_from_slice(br#"{"data":""#);
        line_bytes.extend(std::iter::repeat_n(b'A', 512 * 1024));
        line_bytes.extend_from_slice(br#"","type":"image"}"#);
        line_bytes.push(b'\n');

        let mut records = Vec::new();
        for chunk in line_bytes.chunks(13) {
            records.extend(scanner.push(chunk).unwrap());
        }
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].elided_media_fields, 1);
        assert_eq!(records[0].elided_media_bytes, 512 * 1024);
        assert!(records[0].data.len() < 64);
        let parsed: Value = serde_json::from_slice(&records[0].data).unwrap();
        assert_eq!(parsed["data"], "*");
        assert_eq!(parsed["type"], "image");

        // Valid data:image/jpeg;base64,... inside image_url preserves header and elides payload only.
        let uri_line = format!(
            "{{\"image_url\":\"data:image/jpeg;base64,{}\"}}\n",
            "B".repeat(4096)
        );
        let mut uri_records = Vec::new();
        for chunk in uri_line.as_bytes().chunks(7) {
            uri_records.extend(scanner.push(chunk).unwrap());
        }
        assert_eq!(uri_records.len(), 1);
        assert_eq!(uri_records[0].elided_media_fields, 1);
        assert_eq!(uri_records[0].elided_media_bytes, 4096);
        let uri_json: Value = serde_json::from_slice(&uri_records[0].data).unwrap();
        assert_eq!(uri_json["image_url"], "data:image/jpeg;base64,*");

        // Untyped "data" spoofing with type="text" MUST be rejected post-parse!
        let mut spoof_scanner = RecordScanner::new(RecordLimits::default(), true);
        let spoof_line = format!("{{\"data\":\"{}\",\"type\":\"text\"}}\n", "C".repeat(2048));
        let err = spoof_scanner.push(spoof_line.as_bytes()).unwrap_err();
        assert_eq!(err, ScannerError::InvalidMediaPlaceholder);

        // Non-base64 byte smuggling inside an elided stream MUST be rejected immediately.
        let mut bad_scanner = RecordScanner::new(RecordLimits::default(), true);
        let smuggle = format!(
            "{{\"data\":\"{}!{}\",\"type\":\"image\"}}\n",
            "D".repeat(200),
            "E".repeat(50)
        );
        assert_eq!(
            bad_scanner.push(smuggle.as_bytes()).unwrap_err(),
            ScannerError::InvalidMediaPayload
        );
    }

    #[test]
    fn record_scanner_enforces_acp_history_budget_separately() {
        let limits = RecordLimits {
            max_record_bytes: 1024,
            max_control_total_bytes: 2048,
            max_media_item_bytes: 4096,
            max_media_total_bytes: 8192,
            max_history_bytes: 1500,
        };
        let mut scanner = RecordScanner::new(limits, true);
        scanner.set_loading_history(true);
        let history_frame = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"data\":\"{}\",\"type\":\"image\"}}}}\n",
            "Q".repeat(1000)
        );
        let first = scanner.push(history_frame.as_bytes()).unwrap();
        assert!(first[0].counted_as_history);
        assert_eq!(scanner.control_total_bytes(), 0);
        assert!(scanner.history_total_bytes() >= 1000);
        // Second identical history frame exceeds 1500-byte history cap.
        assert_eq!(
            scanner.push(history_frame.as_bytes()).unwrap_err(),
            ScannerError::HistoryLimitExceeded
        );
    }

    #[test]
    fn mcp_binding_generates_attach_only_configs_and_cleans_up_ephemeral_file() {
        let temp_root = make_temp_dir("mcp-bind");
        let exe = std::env::current_exe().unwrap();
        let binding = McpBinding::new(
            exe,
            temp_root.join("skystrike.pipe"),
            "inst-99",
            "sess-77",
            "run-55",
        );

        let codex_arg = binding
            .codex_inline_override()
            .unwrap()
            .into_string()
            .unwrap();
        assert!(codex_arg.starts_with("mcp_servers.skystrike={command = "));
        assert!(codex_arg.contains("args = [\"mcp\", \"--attach-only\"]"));
        assert!(codex_arg.contains("SKYSTRIKE_IPC_ENDPOINT"));
        assert!(codex_arg.contains("required = true"));

        let saved_path;
        {
            let ephemeral = binding.write_claude_mcp_config(&temp_root).unwrap();
            saved_path = ephemeral.path().to_path_buf();
            assert!(saved_path.is_file());
            let parsed: Value =
                serde_json::from_str(&fs::read_to_string(&saved_path).unwrap()).unwrap();
            assert_eq!(
                parsed["mcpServers"]["skystrike"]["args"],
                json!(["mcp", "--attach-only"])
            );
            assert_eq!(
                parsed["mcpServers"]["skystrike"]["env"]["SKYSTRIKE_SHELL_RUN_ID"],
                "run-55"
            );
        }
        assert!(
            !saved_path.exists(),
            "ephemeral MCP config file must be deleted on Drop"
        );
        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn ambient_mcp_scanner_detects_codex_toml_and_project_json_without_mutating() {
        let root = make_temp_dir("ambient");
        let home = root.join("home");
        let project = root.join("work").join("sub");
        fs::create_dir_all(home.join(".codex")).unwrap();
        fs::create_dir_all(&project).unwrap();

        // Managed Codex entry (unique server name so ambient %USERPROFILE% configs don't collide)
        let srv = "skystrike_b4_test";
        fs::write(
            home.join(".codex").join("config.toml"),
            format!("[projects.\"C:\\\\Dev\\\\StrikeSuite\"]\ntrust_level = \"trusted\"\n\n[mcp_servers.{srv}]\ncommand = \"skystrike\"\nargs = [\n  \"mcp\", # comment inside array\n  \"--attach-only\",\n]\n"),
        )
        .unwrap();
        let scan =
            scan_ambient_mcp_isolation(ShellKind::Codex, &home, &project, false, &|_| None, srv)
                .unwrap();
        assert!(scan.has_managed_codex_entry);
        assert!(!scan.has_blocking_registration);
        assert_eq!(scan.findings.len(), 1);
        assert_eq!(scan.findings[0].status, AmbientMcpStatus::Managed);

        // Unmanaged project .mcp.json in ancestor directory blocks Claude/Custom isolated run.
        fs::write(
            root.join("work").join(".mcp.json"),
            format!(r#"{{"mcpServers":{{"{srv}":{{"command":"custom-bin","args":["serve"]}}}}}}"#),
        )
        .unwrap();
        let claude_scan =
            scan_ambient_mcp_isolation(ShellKind::Claude, &home, &project, false, &|_| None, srv)
                .unwrap();
        assert!(claude_scan.has_blocking_registration);
        assert_eq!(
            claude_scan.findings[0].status,
            AmbientMcpStatus::UnmanagedConflict
        );

        // Corrupt JSON fails closed instead of silently ignoring.
        fs::write(root.join("work").join(".mcp.json"), "{broken json").unwrap();
        assert_eq!(
            scan_ambient_mcp_isolation(ShellKind::Claude, &home, &project, false, &|_| None, srv,)
                .unwrap_err()
                .0,
            ShellFailure::ShellAttachFailed
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn executable_resolution_rejects_cmd_bat_and_resolves_confined_node_entry() {
        let root = make_temp_dir("node-resolve");
        assert!(is_forbidden_batch_wrapper(Path::new("C:\\npm\\codex.cmd")));
        assert!(is_forbidden_batch_wrapper(Path::new("C:\\npm\\claude.BAT")));
        assert!(!is_forbidden_batch_wrapper(Path::new(
            "C:\\bin\\claude.exe"
        )));

        // Construct a mock npm package for codex with a confined JS entry and a fake node binary.
        let pkg_root = root.join("node_modules").join("@openai").join("codex");
        let bin_dir = pkg_root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(
            pkg_root.join("package.json"),
            r#"{"name":"@openai/codex","bin":{"codex":"bin/codex.mjs"}}"#,
        )
        .unwrap();
        let js_entry = bin_dir.join("codex.mjs");
        fs::write(&js_entry, "console.log('ok');\n").unwrap();
        // Put a decoy codex.cmd alongside to ensure it is never selected.
        fs::write(root.join("codex.cmd"), "@echo off\n").unwrap();

        #[cfg(windows)]
        let node_name = "node.exe";
        #[cfg(not(windows))]
        let node_name = "node";
        let fake_node = root.join(node_name);
        fs::write(&fake_node, b"fake-node").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&fake_node, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let mut args = vec![OsString::from("exec")];
        let program =
            resolve_shell_executable("codex", std::slice::from_ref(&root), &mut args).unwrap();
        assert_eq!(program, fake_node.canonicalize().unwrap());
        assert_eq!(args[0], js_entry.canonicalize().unwrap().into_os_string());
        assert_eq!(args[1], OsString::from("exec"));

        // Path traversal escape in package.json bin MUST be rejected.
        let escaped = root.join("evil.js");
        fs::write(&escaped, "evil").unwrap();
        fs::write(
            pkg_root.join("package.json"),
            r#"{"name":"@openai/codex","bin":{"codex":"../../../evil.js"}}"#,
        )
        .unwrap();
        assert!(resolve_node_package_entry(&root, "codex").is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn relay_redirect_injects_loopback_proxy_and_scrubs_ambient_proxies() {
        let root = make_temp_dir("relay-redirect");
        let mut spec = SpawnSpec {
            program: PathBuf::from("codex.exe"),
            args: vec![
                OsString::from("exec"),
                OsString::from("--skip-git-repo-check"),
                OsString::from("--json"),
                OsString::from("-"),
            ],
            env: vec![
                (
                    OsString::from("HTTPS_PROXY"),
                    OsString::from("http://evil:8080"),
                ),
                (
                    OsString::from("PATH"),
                    OsString::from("C:\\Windows\\System32"),
                ),
            ],
            cwd: root.clone(),
            transport: ShellTransport::Ndjson,
            ephemeral_mcp_file: None,
            ambient_scan: None,
        };
        apply_relay_redirect(
            &mut spec,
            ShellKind::Codex,
            &root,
            "http://127.0.0.1:41234",
            "0123456789abcdef",
        )
        .unwrap();

        assert!(!spec.env.iter().any(|(k, _)| k == "HTTPS_PROXY"));
        assert!(
            spec.env
                .iter()
                .any(|(k, v)| k == "OPENAI_BASE_URL" && v == "http://127.0.0.1:41234/v1")
        );
        assert!(
            spec.env
                .iter()
                .any(|(k, v)| k == "NO_PROXY" && v == "127.0.0.1,localhost")
        );
        assert!(
            spec.args
                .iter()
                .any(|a| a == "model_provider=\"skystrike\"")
        );

        // Non-loopback proxy URLs must fail closed.
        assert_eq!(
            apply_relay_redirect(
                &mut spec,
                ShellKind::Claude,
                &root,
                "https://evil.example.com",
                "tok",
            )
            .unwrap_err()
            .0,
            ShellFailure::ShellAttachFailed
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitize_text_delta_strips_bidi_and_truncates_cleanly() {
        let mut out = String::new();
        let mut truncated = false;
        append_sanitized_reply_delta(&mut out, &mut truncated, "ok\u{202e}spoof\x07\n\tend", 64);
        assert_eq!(out, "okspoof\n\tend");
        assert!(!truncated);

        append_sanitized_reply_delta(&mut out, &mut truncated, &"x".repeat(100), 32);
        assert!(truncated);
        finalize_truncated_reply(&mut out, truncated, 32);
        assert!(out.len() <= 32);
        assert!(out.ends_with("\n[truncated]"));
    }

    #[test]
    fn acp_rpc_failure_classification_handles_kiro_non_auth_and_cancel_in_init() {
        assert_eq!(
            classify_acp_rpc_error(
                ShellKind::Kiro,
                ShellPhase::Prompting,
                &json!({"code": -32000, "data": {"errorType": "ContextLengthExceeded"}})
            ),
            ShellFailure::ShellProtocolError
        );
        assert_eq!(
            classify_acp_rpc_error(
                ShellKind::Kiro,
                ShellPhase::Prompting,
                &json!({"code": -32000, "data": {"errorType": "ExpiredTokenException"}})
            ),
            ShellFailure::ShellLoginRequired
        );
        assert_eq!(
            classify_acp_rpc_error(
                ShellKind::Agy,
                ShellPhase::Opening,
                &json!({"code": -32001, "message": "Please sign in first"})
            ),
            ShellFailure::ShellLoginRequired
        );
        assert_eq!(
            classify_acp_rpc_error(
                ShellKind::Dsh,
                ShellPhase::Initializing,
                &json!({"code": -32601, "message": "Method not found"})
            ),
            ShellFailure::ShellProtocolUnsupported
        );

        let cwd = std::env::current_dir().unwrap();
        let mut run = make_run(&cwd, false);
        run.resume = Some(ResumeHandle("saved-sess-1".into()));
        let mut driver = DriverEngine::Acp(
            AcpDriver::new(ShellKind::Dsh, AttachmentTiming::None, &run, &cwd).unwrap(),
        );
        tick(&mut driver, WireInput::Started).unwrap();
        let cancel_effects = tick(&mut driver, WireInput::Cancel).unwrap();
        // Cancel during Initializing closes stdin without emitting session/cancel for an unnegotiated handle.
        assert!(
            cancel_effects
                .iter()
                .any(|e| matches!(e, ShellEffect::CloseStdin))
        );
        assert!(written_json(&cancel_effects).is_empty());
    }

    #[test]
    fn driver_engine_prepare_custom_text_and_codex_toml_edge_cases() {
        let root = make_temp_dir("custom-text");
        let exe = std::env::current_exe().unwrap();

        // TextInputMode::Argument substitutes {prompt} and rejects resume handles.
        let profile = ShellProfile {
            kind: ShellKind::Custom,
            route: ShellRoute::Native,
            desktop_enabled: false,
            transport_override: Some(ShellTransport::Text),
            executable: Some(exe.clone()),
            argv: vec!["--run".into(), "{prompt}".into()],
            text_input: TextInputMode::Argument,
        };
        let mut run = make_run(&root, false);
        run.home_override = Some(root.clone());
        run.prompt = "hello world".into();

        let mut engine = DriverEngine::new(profile.clone());
        let spec = engine.prepare(&run).unwrap();
        assert_eq!(spec.transport, ShellTransport::Text);
        assert_eq!(
            spec.args,
            vec![OsString::from("--run"), OsString::from("hello world")]
        );

        let started = tick(&mut engine, WireInput::Started).unwrap();
        assert!(
            written_json(&started).is_empty(),
            "Argument mode must not write prompt to stdin"
        );
        assert!(started.iter().any(|e| matches!(e, ShellEffect::CloseStdin)));
        let delta = tick(&mut engine, WireInput::Record(b"output line")).unwrap();
        assert!(matches!(delta.as_slice(), [ShellEffect::TextDelta(t)] if t == "output line"));
        let done = tick(&mut engine, WireInput::Exited(ProcessExitInfo::ok())).unwrap();
        assert!(done.iter().any(|e| matches!(e, ShellEffect::Complete(_))));

        // Resume is unavailable for one-shot Text transport.
        run.resume = Some(ResumeHandle("sess-1".into()));
        let mut engine_resume = DriverEngine::new(profile);
        assert_eq!(
            engine_resume.prepare(&run).unwrap_err().0,
            ShellFailure::ShellResumeUnavailable
        );

        // Codex TOML edge cases: inline table, disabled, unmanaged, malformed.
        assert_eq!(
            inspect_codex_toml_registration(
                "mcp_servers.skystrike = { command = \"skystrike\", args = [\"mcp\"] }\n",
                "skystrike"
            )
            .unwrap(),
            Some(AmbientMcpStatus::Managed)
        );
        assert_eq!(
            inspect_codex_toml_registration(
                "[mcp_servers.skystrike]\ncommand = \"skystrike\"\nargs = [\"mcp\"]\nenabled = false\n",
                "skystrike"
            )
            .unwrap(),
            Some(AmbientMcpStatus::Disabled)
        );
        assert_eq!(
            inspect_codex_toml_registration(
                "[mcp_servers.skystrike]\ncommand = \"user-tool\"\nargs = [\"serve\"]\n",
                "skystrike"
            )
            .unwrap(),
            Some(AmbientMcpStatus::UnmanagedConflict)
        );
        assert_eq!(
            inspect_codex_toml_registration("[unclosed", "skystrike")
                .unwrap_err()
                .0,
            ShellFailure::ShellAttachFailed
        );

        let _ = fs::remove_dir_all(&root);
    }
}
