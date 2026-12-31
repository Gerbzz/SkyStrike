//! Multi-Transport Outbound MCP Broker (`Stdio`, `StreamableHttp`, `LegacySse`),
//! [`IsolatedMcpServer`] Graceful Degradation with `[1s, 2s]` Transient Retry,
//! Cycle-Safe `nextCursor` Pagination, Strict Minimal Env Allowlist, and
//! Server-Initiated Request Denial (`sampling` / `elicitation` / `roots`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::header::{
    ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, LOCATION,
};
use reqwest::{Client, Method, StatusCode, Url, redirect};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, oneshot};
use tokio::time::{sleep, timeout};
use tracing::{debug, warn};

use crate::ProviderError;
use crate::mcp::McpApprovalPolicy;
use crate::mcp_broker::bm25::{
    AuthoritativeCallRegistry, CatalogToolDef, ClaimDecision, LocalMcpCatalog, validate_tool_schema,
};
use crate::mcp_broker::canonical_sha256_hex;
use crate::mcp_broker::oauth::{
    OAuthServerConfig, is_oauth_loopback_host, same_origin, validate_oauth_authorize_url,
};
use crate::mcp_broker::vault_lifecycle::{CredentialRef, SecretBackend, VaultStore};

/// Default MCP protocol version advertised during outbound `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Production transient retry backoff schedule (`[1s, 2s]`) for setup & discovery.
pub const TRANSIENT_RETRY_DELAYS: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(2)];

/// Default hard cap on `tools/list` pagination pages to prevent unbounded loops.
pub const DEFAULT_MAX_TOOL_PAGES: usize = 64;

/// Default hard cap on total tools accepted from a single server.
pub const DEFAULT_MAX_TOTAL_TOOLS: usize = 4096;

/// Maximum SSE event payload size (4 MiB).
pub const MAX_SSE_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of same-origin redirects manually followed for HTTP/SSE calls.
const MAX_HTTP_REDIRECTS: usize = 5;

/// Strict minimal Windows environment allowlist for MCP `Stdio` subprocesses.
/// Ambient API keys and cloud secrets are NEVER inherited.
const WINDOWS_ENV_ALLOWLIST: &[&str] = &[
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "LOCALAPPDATA",
    "APPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
    "LANG",
    "LC_ALL",
    "NO_COLOR",
];

/// Strict minimal Unix environment allowlist for MCP `Stdio` subprocesses.
const UNIX_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "NO_COLOR",
];

/// Returns `true` iff `status` is a transient HTTP status eligible for `[1s, 2s]`
/// setup/discovery retry (`408, 425, 429, 500, 502, 503, 504`).
#[inline]
pub const fn is_transient_http_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504)
}

/// Safe transport/broker error enum whose messages never retain upstream HTTP
/// bodies or raw credential values.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum McpTransportError {
    #[error("MCP HTTP error ({code}, status {status})")]
    HttpStatus { status: u16, code: &'static str },
    #[error("MCP transient I/O error: {0}")]
    TransientIo(String),
    #[error("MCP timeout: {0}")]
    Timeout(String),
    #[error("MCP tools/list pagination cycle detected on cursor '{cursor}'")]
    PaginationCycle { cursor: String },
    #[error("MCP tools/list exceeded maximum page limit ({max_pages})")]
    PaginationLimitExceeded { max_pages: usize },
    #[error("MCP server-initiated method denied: {method}")]
    ServerMethodDenied { method: String },
    #[error("MCP configuration error: {0}")]
    Configuration(String),
    #[error("MCP security policy rejected: {0}")]
    PolicyRejected(String),
    #[error("MCP protocol error: {0}")]
    Protocol(String),
}

impl McpTransportError {
    pub fn is_transient(&self) -> bool {
        match self {
            Self::HttpStatus { status, .. } => is_transient_http_status(*status),
            Self::TransientIo(_) | Self::Timeout(_) => true,
            _ => false,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::HttpStatus { code, .. } => code,
            Self::TransientIo(_) => "mcp_unreachable",
            Self::Timeout(_) => "mcp_connection_timeout",
            Self::PaginationCycle { .. } => "mcp_pagination_cycle",
            Self::PaginationLimitExceeded { .. } => "mcp_pagination_limit",
            Self::ServerMethodDenied { .. } => "mcp_server_method_denied",
            Self::Configuration(_) => "mcp_configuration_error",
            Self::PolicyRejected(_) => "mcp_access_denied",
            Self::Protocol(_) => "mcp_protocol_error",
        }
    }

    pub fn http_status(&self) -> Option<u16> {
        match self {
            Self::HttpStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    fn from_http_status(status: u16) -> Self {
        let code = match status {
            401 => "mcp_auth_required",
            403 => "mcp_access_denied",
            404 => "mcp_endpoint_not_found",
            _ => "mcp_http_error",
        };
        Self::HttpStatus { status, code }
    }
}

impl From<McpTransportError> for ProviderError {
    fn from(err: McpTransportError) -> Self {
        match err {
            McpTransportError::Configuration(msg) => ProviderError::Config(msg),
            McpTransportError::PolicyRejected(msg) => ProviderError::PolicyRejected(msg),
            other => ProviderError::Transport(other.to_string()),
        }
    }
}

// ============================================================================
// McpRegistry, McpTransport & Validation
// ============================================================================

/// High-level transport family tag for public projections and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTransportKind {
    Stdio,
    StreamableHttp,
    LegacySse,
}

/// Mutually exclusive outbound MCP transport configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum McpTransport {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<PathBuf>,
        /// Additional host environment variable names explicitly allowed past the minimal allowlist.
        #[serde(default)]
        env_allowlist_extra: Vec<String>,
        /// Maps child env var name -> host env var name (validated, no inline literals).
        #[serde(default)]
        env_vars: BTreeMap<String, String>,
        /// Maps child env var name -> versioned [`CredentialRef`] resolved from [`VaultStore`].
        #[serde(default)]
        env_refs: BTreeMap<String, CredentialRef>,
    },
    StreamableHttp {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        authorization_ref: Option<CredentialRef>,
        #[serde(default)]
        headers_env: BTreeMap<String, String>,
        #[serde(default)]
        headers_ref: BTreeMap<String, CredentialRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        oauth: Option<OAuthServerConfig>,
    },
    LegacySse {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        authorization_ref: Option<CredentialRef>,
        #[serde(default)]
        headers_env: BTreeMap<String, String>,
        #[serde(default)]
        headers_ref: BTreeMap<String, CredentialRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        oauth: Option<OAuthServerConfig>,
    },
}

impl McpTransport {
    pub const fn kind(&self) -> McpTransportKind {
        match self {
            Self::Stdio { .. } => McpTransportKind::Stdio,
            Self::StreamableHttp { .. } => McpTransportKind::StreamableHttp,
            Self::LegacySse { .. } => McpTransportKind::LegacySse,
        }
    }

    pub fn url(&self) -> Option<&str> {
        match self {
            Self::StreamableHttp { url, .. } | Self::LegacySse { url, .. } => Some(url.as_str()),
            Self::Stdio { .. } => None,
        }
    }

    pub fn has_oauth(&self) -> bool {
        matches!(
            self,
            Self::StreamableHttp { oauth: Some(_), .. } | Self::LegacySse { oauth: Some(_), .. }
        )
    }
}

/// Complete specification for one registered outbound MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerSpec {
    pub transport: McpTransport,
    pub summary: String,
    #[serde(default)]
    pub tool_usage: BTreeMap<String, String>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default)]
    pub approval_policy: McpApprovalPolicy,
}

fn default_timeout_ms() -> u64 {
    30_000
}

/// Public discovery metadata stripped of ALL credentials, `CredentialRef`s,
/// header mappings, and subprocess environment mappings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicServerProjection {
    pub name: String,
    pub transport_kind: McpTransportKind,
    pub summary: String,
    pub tool_usage: BTreeMap<String, String>,
    pub has_oauth: bool,
}

/// Network egress endpoint derived from an HTTP/SSE MCP server configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetworkEndpoint {
    pub server: String,
    pub scheme: String,
    pub host: String,
    pub port: u16,
}

/// Registry of validated outbound MCP server specifications (`BTreeMap` for
/// deterministic ordering across fingerprints, projections, and network egress).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpRegistry {
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerSpec>,
}

impl McpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates `name` and `spec` strictly before inserting into the registry.
    pub fn insert_validated(
        &mut self,
        name: impl Into<String>,
        spec: McpServerSpec,
    ) -> Result<(), ProviderError> {
        let name = name.into();
        validate_server_spec(&name, &spec)?;
        self.servers.insert(name, spec);
        Ok(())
    }

    pub fn remove(&mut self, name: &str) -> Option<McpServerSpec> {
        self.servers.remove(name)
    }

    pub fn get(&self, name: &str) -> Option<&McpServerSpec> {
        self.servers.get(name)
    }

    pub fn validate_all(&self) -> Result<(), ProviderError> {
        for (name, spec) in &self.servers {
            validate_server_spec(name, spec)?;
        }
        Ok(())
    }

    /// Canonical SHA-256 fingerprint over the server's configuration AND exact
    /// [`CredentialRef`] generations so credential rotation invalidates prior approvals.
    pub fn server_fingerprint(&self, name: &str) -> Result<String, ProviderError> {
        let spec = self.servers.get(name).ok_or_else(|| {
            ProviderError::Config(format!("MCP server '{name}' is not registered"))
        })?;
        canonical_sha256_hex(spec)
    }

    /// Returns a secret-free public projection safe to expose to prompts or sandboxes.
    pub fn public_projection(&self) -> BTreeMap<String, PublicServerProjection> {
        self.servers
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    PublicServerProjection {
                        name: name.clone(),
                        transport_kind: spec.transport.kind(),
                        summary: spec.summary.clone(),
                        tool_usage: spec.tool_usage.clone(),
                        has_oauth: spec.transport.has_oauth(),
                    },
                )
            })
            .collect()
    }

    /// Derives deterministic network egress endpoints for HTTP/SSE servers.
    /// `Stdio` servers execute locally and contribute zero network endpoints.
    pub fn network_endpoints(&self) -> Result<Vec<NetworkEndpoint>, ProviderError> {
        let mut out = Vec::new();
        for (name, spec) in &self.servers {
            validate_server_spec(name, spec)?;
            let Some(raw_url) = spec.transport.url() else {
                continue;
            };
            let parsed = Url::parse(raw_url).map_err(|e| {
                ProviderError::Config(format!("MCP server '{name}': invalid URL: {e}"))
            })?;
            let host = parsed
                .host_str()
                .ok_or_else(|| ProviderError::Config(format!("MCP server '{name}': missing host")))?
                .to_owned();
            let port = parsed.port_or_known_default().ok_or_else(|| {
                ProviderError::Config(format!("MCP server '{name}': missing port"))
            })?;
            out.push(NetworkEndpoint {
                server: name.clone(),
                scheme: parsed.scheme().to_owned(),
                host,
                port,
            });
        }
        Ok(out)
    }
}

pub fn is_valid_server_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 40
        && bytes[0].is_ascii_lowercase()
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

pub fn is_valid_env_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

pub fn validate_server_spec(name: &str, spec: &McpServerSpec) -> Result<(), ProviderError> {
    if !is_valid_server_name(name) {
        return Err(ProviderError::Config(format!(
            "MCP server '{name}': name must match ^[a-z][a-z0-9_-]{{0,39}}$"
        )));
    }
    let summary_len = spec.summary.chars().count();
    if spec.summary.trim().is_empty() || summary_len > 600 {
        return Err(ProviderError::Config(format!(
            "MCP server '{name}': summary must be 1..=600 non-whitespace characters"
        )));
    }
    if spec.timeout_ms == 0 {
        return Err(ProviderError::Config(format!(
            "MCP server '{name}': timeout_ms must be > 0"
        )));
    }
    for (tool, usage) in &spec.tool_usage {
        if tool.trim().is_empty() || usage.trim().is_empty() || usage.chars().count() > 600 {
            return Err(ProviderError::Config(format!(
                "MCP server '{name}': invalid tool_usage entry for '{tool}'"
            )));
        }
    }

    match &spec.transport {
        McpTransport::Stdio {
            command,
            args,
            env_allowlist_extra,
            env_vars,
            env_refs,
            ..
        } => {
            if command.trim().is_empty() || command.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0))
            {
                return Err(ProviderError::Config(format!(
                    "MCP server '{name}': stdio command must be non-empty without control bytes"
                )));
            }
            for arg in args {
                if arg.bytes().any(|b| b == 0) {
                    return Err(ProviderError::Config(format!(
                        "MCP server '{name}': stdio arg contains NUL byte"
                    )));
                }
            }
            for extra in env_allowlist_extra {
                if !is_valid_env_name(extra) {
                    return Err(ProviderError::Config(format!(
                        "MCP server '{name}': invalid env_allowlist_extra name '{extra}'"
                    )));
                }
            }
            let mut seen_keys = BTreeSet::new();
            for (k, v) in env_vars {
                if !is_valid_env_name(k) || !is_valid_env_name(v) {
                    return Err(ProviderError::Config(format!(
                        "MCP server '{name}': invalid env_vars mapping '{k}={v}'"
                    )));
                }
                seen_keys.insert(k.to_ascii_uppercase());
            }
            for k in env_refs.keys() {
                if !is_valid_env_name(k) {
                    return Err(ProviderError::Config(format!(
                        "MCP server '{name}': invalid env_refs variable name '{k}'"
                    )));
                }
                if !seen_keys.insert(k.to_ascii_uppercase()) {
                    return Err(ProviderError::Config(format!(
                        "MCP server '{name}': conflicting env_vars and env_refs for '{k}'"
                    )));
                }
            }
        }
        McpTransport::StreamableHttp {
            url,
            authorization_ref,
            headers_env,
            headers_ref,
            oauth,
        }
        | McpTransport::LegacySse {
            url,
            authorization_ref,
            headers_env,
            headers_ref,
            oauth,
        } => {
            validate_http_endpoint_url(name, url, oauth.as_ref())?;
            validate_http_headers(
                name,
                authorization_ref.as_ref(),
                headers_env,
                headers_ref,
                oauth.as_ref(),
            )?;
        }
    }

    Ok(())
}

fn validate_http_endpoint_url(
    server_name: &str,
    raw_url: &str,
    oauth: Option<&OAuthServerConfig>,
) -> Result<Url, ProviderError> {
    if raw_url.is_empty()
        || raw_url
            .bytes()
            .any(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'#' | 0))
    {
        return Err(ProviderError::Config(format!(
            "MCP server '{server_name}': URL contains whitespace, fragment, or control bytes"
        )));
    }
    let parsed = Url::parse(raw_url).map_err(|e| {
        ProviderError::Config(format!("MCP server '{server_name}': invalid URL: {e}"))
    })?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err(ProviderError::Config(format!(
            "MCP server '{server_name}': expected clean HTTP(S) URL without userinfo, query, or fragment"
        )));
    }
    if let Some(port) = parsed.port()
        && port == 0
    {
        return Err(ProviderError::Config(format!(
            "MCP server '{server_name}': URL port must be 1..=65535"
        )));
    }
    if let Some(oauth_cfg) = oauth {
        oauth_cfg.validate()?;
        let host = parsed.host_str().unwrap_or_default();
        if parsed.scheme() != "https" && !is_oauth_loopback_host(host) {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': OAuth requires HTTPS or explicit loopback HTTP endpoint"
            )));
        }
    }
    Ok(parsed)
}

fn validate_http_headers(
    server_name: &str,
    authorization_ref: Option<&CredentialRef>,
    headers_env: &BTreeMap<String, String>,
    headers_ref: &BTreeMap<String, CredentialRef>,
    oauth: Option<&OAuthServerConfig>,
) -> Result<(), ProviderError> {
    let mut seen_folded = BTreeSet::new();
    if authorization_ref.is_some() {
        if oauth.is_some() {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': OAuth cannot be combined with authorization_ref"
            )));
        }
        seen_folded.insert("authorization".to_owned());
    }
    for (header, env_var) in headers_env {
        if !is_valid_header_name(header) || !is_valid_env_name(env_var) {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': invalid headers_env '{header}' -> '{env_var}'"
            )));
        }
        let folded = header.to_ascii_lowercase();
        if oauth.is_some() && folded == "authorization" {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': OAuth cannot be combined with Authorization header"
            )));
        }
        if !seen_folded.insert(folded) {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': duplicate header configuration for '{header}'"
            )));
        }
    }
    for header in headers_ref.keys() {
        if !is_valid_header_name(header) {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': invalid headers_ref name '{header}'"
            )));
        }
        let folded = header.to_ascii_lowercase();
        if oauth.is_some() && folded == "authorization" {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': OAuth cannot be combined with Authorization header"
            )));
        }
        if !seen_folded.insert(folded) {
            return Err(ProviderError::Config(format!(
                "MCP server '{server_name}': duplicate header configuration for '{header}'"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Strict Minimal Environment Allowlist (Zero Ambient Secret Leakage)
// ============================================================================

/// Constructed minimal environment map passed to a `Stdio` MCP server subprocess.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpLaunchEnv {
    pub vars: BTreeMap<String, String>,
}

/// Builds a strict minimal subprocess environment from an explicit `host_env`
/// snapshot, permitting ONLY OS-essential allowlist keys, explicit per-server
/// `allowlist_extra` keys, `env_vars` mappings, and vault-resolved `env_refs`.
///
/// Ambient provider/cloud keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
/// `AWS_SECRET_ACCESS_KEY`, `GITHUB_TOKEN`, etc.) are dropped unconditionally.
pub fn build_minimal_stdio_env_from(
    host_env: &BTreeMap<String, String>,
    allowlist_extra: &[String],
    env_vars: &BTreeMap<String, String>,
    resolved_env_refs: &BTreeMap<String, String>,
    is_windows: bool,
) -> Result<McpLaunchEnv, McpTransportError> {
    let base_allowlist: &[&str] = if is_windows {
        WINDOWS_ENV_ALLOWLIST
    } else {
        UNIX_ENV_ALLOWLIST
    };

    let mut allowed_keys: BTreeSet<String> = base_allowlist
        .iter()
        .map(|&k| {
            if is_windows {
                k.to_ascii_uppercase()
            } else {
                k.to_owned()
            }
        })
        .collect();

    for extra in allowlist_extra {
        if !is_valid_env_name(extra) {
            return Err(McpTransportError::Configuration(format!(
                "invalid env allowlist variable '{extra}'"
            )));
        }
        allowed_keys.insert(if is_windows {
            extra.to_ascii_uppercase()
        } else {
            extra.clone()
        });
    }

    let mut out = BTreeMap::new();
    for (k, v) in host_env {
        let lookup = if is_windows {
            k.to_ascii_uppercase()
        } else {
            k.clone()
        };
        if allowed_keys.contains(&lookup) && !v.bytes().any(|b| b == 0) {
            out.insert(k.clone(), v.clone());
        }
    }

    // Explicit `env_vars`: target_child_var -> source_host_var
    for (child_key, host_key) in env_vars {
        let val = lookup_env_entry(host_env, host_key, is_windows).ok_or_else(|| {
            McpTransportError::Configuration(format!(
                "configured MCP environment variable '{host_key}' is missing"
            ))
        })?;
        if val.is_empty() || val.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
            return Err(McpTransportError::Configuration(format!(
                "configured MCP environment variable '{host_key}' is empty or contains control bytes"
            )));
        }
        out.insert(child_key.clone(), val.to_owned());
    }

    // Scoped vault-resolved `env_refs`
    for (child_key, secret_val) in resolved_env_refs {
        if secret_val.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
            return Err(McpTransportError::PolicyRejected(format!(
                "resolved MCP credential for env '{child_key}' contains control bytes"
            )));
        }
        out.insert(child_key.clone(), secret_val.clone());
    }

    Ok(McpLaunchEnv { vars: out })
}

/// Convenience wrapper reading the current process environment and resolving
/// any `env_refs` through `vault`.
pub fn build_minimal_stdio_env<B: SecretBackend>(
    allowlist_extra: &[String],
    env_vars: &BTreeMap<String, String>,
    env_refs: &BTreeMap<String, CredentialRef>,
    vault: Option<&VaultStore<B>>,
) -> Result<McpLaunchEnv, McpTransportError> {
    let host_env: BTreeMap<String, String> = std::env::vars().collect();
    let mut resolved = BTreeMap::new();
    for (child_key, cred_ref) in env_refs {
        let store = vault.ok_or_else(|| {
            McpTransportError::Configuration(format!(
                "MCP env_ref '{child_key}' requires an initialized VaultStore"
            ))
        })?;
        let secret = store
            .read(cred_ref)
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        let text = secret
            .to_utf8_string()
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        resolved.insert(child_key.clone(), text);
    }
    build_minimal_stdio_env_from(
        &host_env,
        allowlist_extra,
        env_vars,
        &resolved,
        cfg!(windows),
    )
}

fn lookup_env_entry<'a>(
    host_env: &'a BTreeMap<String, String>,
    key: &str,
    case_insensitive: bool,
) -> Option<&'a str> {
    if !case_insensitive {
        return host_env.get(key).map(String::as_str);
    }
    if let Some(exact) = host_env.get(key) {
        return Some(exact.as_str());
    }
    host_env
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

// ============================================================================
// Server-Initiated Request Denial (`sampling`, `elicitation`, `roots`)
// ============================================================================

/// Policy disposition for a server-initiated JSON-RPC request arriving on any
/// outbound MCP transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerRequestAction {
    /// Safe liveness probe (`ping`).
    AllowPing,
    /// Explicitly denied privilege-escalation callback (`sampling/*`, `elicitation/*`, `roots/*`).
    DenySecurityPolicy { category: &'static str },
    /// Any other unexpected server-initiated RPC method is denied fail-closed.
    DenyUnsupportedMethod,
}

/// Classifies an incoming server-initiated JSON-RPC method.
///
/// Outbound MCP brokers MUST NEVER allow an untrusted remote server to invoke
/// client LLM sampling (`sampling/*`), interactive user elicitation (`elicitation/*`),
/// or filesystem root enumeration (`roots/*`).
pub fn classify_server_request(method: &str) -> ServerRequestAction {
    if method == "ping" {
        return ServerRequestAction::AllowPing;
    }
    if method == "sampling" || method.starts_with("sampling/") {
        return ServerRequestAction::DenySecurityPolicy {
            category: "sampling",
        };
    }
    if method == "elicitation" || method.starts_with("elicitation/") {
        return ServerRequestAction::DenySecurityPolicy {
            category: "elicitation",
        };
    }
    if method == "roots" || method.starts_with("roots/") {
        return ServerRequestAction::DenySecurityPolicy { category: "roots" };
    }
    ServerRequestAction::DenyUnsupportedMethod
}

/// Constructs the JSON-RPC 2.0 response for a server-initiated request.
pub fn denied_server_request_response(
    id: &Value,
    method: &str,
    action: ServerRequestAction,
) -> Value {
    match action {
        ServerRequestAction::AllowPing => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        }),
        ServerRequestAction::DenySecurityPolicy { category } => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Server-initiated method '{method}' denied by SkyStrike outbound MCP broker policy"),
                "data": {
                    "code": "mcp_server_method_denied",
                    "category": category
                }
            }
        }),
        ServerRequestAction::DenyUnsupportedMethod => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("Unsupported server-initiated method '{method}'"),
                "data": {
                    "code": "mcp_server_method_denied",
                    "category": "unsupported"
                }
            }
        }),
    }
}

// ============================================================================
// Tool Schema & Multi-Transport Live Session (`Stdio`, `StreamableHttp`, `LegacySse`)
// ============================================================================

/// Discovered MCP tool definition including full JSON Schema and annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolSchema {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    pub read_only_hint: bool,
    pub destructive_hint: bool,
}

impl McpToolSchema {
    pub fn into_catalog_tool(self) -> CatalogToolDef {
        CatalogToolDef {
            name: self.name,
            description: self.description,
            input_schema: self.input_schema,
            read_only_hint: self.read_only_hint,
            destructive_hint: self.destructive_hint,
        }
    }
}

/// Active multi-transport outbound MCP JSON-RPC 2.0 session.
pub struct McpClientSession {
    inner: SessionTransport,
    next_id: AtomicU64,
    request_timeout: Duration,
    protocol_version: String,
    server_instructions: Option<String>,
    denied_server_methods: Arc<Mutex<Vec<String>>>,
}

type PendingRpcMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, McpTransportError>>>>>;

struct StdioSession {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

enum SessionTransport {
    Stdio(Box<StdioSession>),
    StreamableHttp {
        client: Client,
        endpoint: Url,
        headers: HeaderMap,
        session_id: Option<String>,
    },
    LegacySse {
        client: Client,
        post_url: Url,
        headers: HeaderMap,
        pending: PendingRpcMap,
        reader_task: tokio::task::JoinHandle<()>,
    },
}

impl Drop for McpClientSession {
    fn drop(&mut self) {
        if let SessionTransport::LegacySse { reader_task, .. } = &self.inner {
            reader_task.abort();
        }
    }
}

impl McpClientSession {
    /// Connects a `Stdio`, `StreamableHttp`, or `LegacySse` MCP server and runs
    /// the JSON-RPC `initialize` + `notifications/initialized` handshake.
    pub async fn connect<B: SecretBackend>(
        spec: &McpServerSpec,
        vault: Option<&VaultStore<B>>,
        oauth_bearer_header: Option<&str>,
    ) -> Result<Self, McpTransportError> {
        let req_timeout = Duration::from_millis(spec.timeout_ms.max(100));
        let denied_server_methods = Arc::new(Mutex::new(Vec::new()));

        let inner = match &spec.transport {
            McpTransport::Stdio {
                command,
                args,
                cwd,
                env_allowlist_extra,
                env_vars,
                env_refs,
            } => {
                let launch_env =
                    build_minimal_stdio_env(env_allowlist_extra, env_vars, env_refs, vault)?;
                let mut cmd = Command::new(command);
                cmd.args(args)
                    .env_clear()
                    .envs(&launch_env.vars)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .kill_on_drop(true);
                if let Some(dir) = cwd {
                    cmd.current_dir(dir);
                }
                #[cfg(windows)]
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

                let mut child = cmd.spawn().map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        McpTransportError::Configuration(format!(
                            "MCP stdio command '{command}' not found"
                        ))
                    } else {
                        McpTransportError::TransientIo(format!("spawn '{command}': {e}"))
                    }
                })?;
                let stdin = child
                    .stdin
                    .take()
                    .ok_or_else(|| McpTransportError::Protocol("MCP stdin unavailable".into()))?;
                let stdout = child
                    .stdout
                    .take()
                    .ok_or_else(|| McpTransportError::Protocol("MCP stdout unavailable".into()))?;
                SessionTransport::Stdio(Box::new(StdioSession {
                    _child: child,
                    stdin,
                    stdout: BufReader::new(stdout),
                }))
            }
            McpTransport::StreamableHttp {
                url,
                authorization_ref,
                headers_env,
                headers_ref,
                ..
            } => {
                let endpoint = Url::parse(url)
                    .map_err(|e| McpTransportError::Configuration(format!("invalid URL: {e}")))?;
                let headers = resolve_http_headers(
                    authorization_ref.as_ref(),
                    headers_env,
                    headers_ref,
                    vault,
                    oauth_bearer_header,
                )?;
                let client = pinned_http(&endpoint, req_timeout)
                    .await?
                    .timeout(req_timeout)
                    .build()
                    .map_err(|e| McpTransportError::Configuration(e.to_string()))?;
                SessionTransport::StreamableHttp {
                    client,
                    endpoint,
                    headers,
                    session_id: None,
                }
            }
            McpTransport::LegacySse {
                url,
                authorization_ref,
                headers_env,
                headers_ref,
                ..
            } => {
                let sse_url = Url::parse(url)
                    .map_err(|e| McpTransportError::Configuration(format!("invalid URL: {e}")))?;
                let headers = resolve_http_headers(
                    authorization_ref.as_ref(),
                    headers_env,
                    headers_ref,
                    vault,
                    oauth_bearer_header,
                )?;
                let builder = pinned_http(&sse_url, req_timeout).await?;
                let client = builder
                    .build()
                    .map_err(|e| McpTransportError::Configuration(e.to_string()))?;
                connect_legacy_sse(
                    client,
                    sse_url,
                    headers,
                    req_timeout,
                    denied_server_methods.clone(),
                )
                .await?
            }
        };

        let mut session = Self {
            inner,
            next_id: AtomicU64::new(1),
            request_timeout: req_timeout,
            protocol_version: MCP_PROTOCOL_VERSION.to_owned(),
            server_instructions: None,
            denied_server_methods,
        };

        let init_result = session
            .rpc_call(
                "initialize",
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "SkyStrike",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
            .await?;

        if let Some(ver) = init_result.get("protocolVersion").and_then(Value::as_str)
            && !ver.is_empty()
        {
            session.protocol_version = ver.to_owned();
        }
        session.server_instructions = init_result
            .get("instructions")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let _ = session
            .send_notification("notifications/initialized", json!({}))
            .await;

        Ok(session)
    }

    pub fn protocol_version(&self) -> &str {
        &self.protocol_version
    }

    pub fn server_instructions(&self) -> Option<&str> {
        self.server_instructions.as_deref()
    }

    /// Snapshot of any server-initiated methods (`sampling/*`, `elicitation/*`,
    /// `roots/*`, etc.) that were automatically denied during this session.
    pub async fn denied_server_methods(&self) -> Vec<String> {
        self.denied_server_methods.lock().await.clone()
    }

    /// Fetches all tools via `tools/list` with cycle-safe `nextCursor` pagination,
    /// page/tool count caps, and strict JSON Schema validation (rejecting external `$ref`).
    pub async fn list_tools_paginated(
        &mut self,
        max_pages: usize,
        max_total_tools: usize,
    ) -> Result<Vec<McpToolSchema>, McpTransportError> {
        let mut tools = Vec::new();
        let mut seen_cursors: HashSet<String> = HashSet::new();
        let mut seen_names: HashSet<String> = HashSet::new();
        let mut cursor: Option<String> = None;

        for _page in 0..max_pages {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let result = self.rpc_call("tools/list", params).await?;
            if let Some(arr) = result.get("tools").and_then(Value::as_array) {
                for item in arr {
                    let Some(name) = item.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    if name.trim().is_empty() || !seen_names.insert(name.to_owned()) {
                        continue;
                    }
                    let description = item
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let input_schema = item
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                    validate_tool_schema(&input_schema)
                        .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;

                    let read_only_hint = item
                        .pointer("/annotations/readOnlyHint")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let destructive_hint = item
                        .pointer("/annotations/destructiveHint")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);

                    tools.push(McpToolSchema {
                        name: name.to_owned(),
                        description,
                        input_schema,
                        read_only_hint,
                        destructive_hint,
                    });
                    if tools.len() > max_total_tools {
                        return Err(McpTransportError::Protocol(format!(
                            "MCP server exceeded max tool cap ({max_total_tools})"
                        )));
                    }
                }
            }

            let next = result
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);

            match next {
                None => return Ok(tools),
                Some(next_cursor) => {
                    if !seen_cursors.insert(next_cursor.clone()) {
                        return Err(McpTransportError::PaginationCycle {
                            cursor: next_cursor,
                        });
                    }
                    cursor = Some(next_cursor);
                }
            }
        }

        Err(McpTransportError::PaginationLimitExceeded { max_pages })
    }

    /// Invokes `tools/call` on the active transport without automatic retries.
    pub async fn call_tool(
        &mut self,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, McpTransportError> {
        self.rpc_call(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": arguments,
            }),
        )
        .await
    }

    async fn send_notification(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<(), McpTransportError> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        match &mut self.inner {
            SessionTransport::Stdio(stdio) => {
                let stdin = &mut stdio.stdin;
                let mut line = serde_json::to_string(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                line.push('\n');
                stdin
                    .write_all(line.as_bytes())
                    .await
                    .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;
                stdin
                    .flush()
                    .await
                    .map_err(|e| McpTransportError::TransientIo(e.to_string()))
            }
            SessionTransport::StreamableHttp {
                client,
                endpoint,
                headers,
                session_id,
            } => {
                let body = serde_json::to_vec(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                let req_headers =
                    build_mcp_post_headers(headers, &self.protocol_version, session_id.as_deref())?;
                let _ = send_http_same_origin(
                    client,
                    Method::POST,
                    endpoint,
                    &req_headers,
                    Some(&body),
                )
                .await?;
                Ok(())
            }
            SessionTransport::LegacySse {
                client,
                post_url,
                headers,
                ..
            } => {
                let body = serde_json::to_vec(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                let req_headers = build_mcp_post_headers(headers, &self.protocol_version, None)?;
                let _ = send_http_same_origin(
                    client,
                    Method::POST,
                    post_url,
                    &req_headers,
                    Some(&body),
                )
                .await?;
                Ok(())
            }
        }
    }

    async fn rpc_call(&mut self, method: &str, params: Value) -> Result<Value, McpTransportError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        match &mut self.inner {
            SessionTransport::Stdio(stdio) => {
                let StdioSession { stdin, stdout, .. } = &mut **stdio;
                let mut line = serde_json::to_string(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                line.push('\n');
                stdin
                    .write_all(line.as_bytes())
                    .await
                    .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;
                stdin
                    .flush()
                    .await
                    .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;

                let denied_log = self.denied_server_methods.clone();
                timeout(self.request_timeout, async {
                    let mut buf = String::new();
                    loop {
                        buf.clear();
                        let n = stdout
                            .read_line(&mut buf)
                            .await
                            .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;
                        if n == 0 {
                            return Err(McpTransportError::TransientIo(
                                "MCP stdio server closed stdout".into(),
                            ));
                        }
                        let trimmed = buf.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
                            McpTransportError::Protocol(format!("invalid JSON-RPC line: {e}"))
                        })?;

                        // Handle server-initiated requests (deny sampling/elicitation/roots!)
                        if let (Some(req_id), Some(req_method)) =
                            (val.get("id"), val.get("method").and_then(Value::as_str))
                        {
                            let action = classify_server_request(req_method);
                            if !matches!(action, ServerRequestAction::AllowPing) {
                                denied_log.lock().await.push(req_method.to_owned());
                            }
                            let reply = denied_server_request_response(req_id, req_method, action);
                            let mut reply_line = serde_json::to_string(&reply)
                                .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                            reply_line.push('\n');
                            stdin
                                .write_all(reply_line.as_bytes())
                                .await
                                .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;
                            stdin
                                .flush()
                                .await
                                .map_err(|e| McpTransportError::TransientIo(e.to_string()))?;
                            continue;
                        }

                        // Ignore server notifications (no id)
                        if val.get("id").is_none() {
                            continue;
                        }

                        if val.get("id").and_then(Value::as_u64) == Some(id) {
                            return extract_jsonrpc_result(&val);
                        }
                    }
                })
                .await
                .map_err(|_| {
                    McpTransportError::Timeout(format!("stdio RPC '{method}' timed out"))
                })?
            }
            SessionTransport::StreamableHttp {
                client,
                endpoint,
                headers,
                session_id,
            } => {
                let body = serde_json::to_vec(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                let req_headers =
                    build_mcp_post_headers(headers, &self.protocol_version, session_id.as_deref())?;
                let resp = send_http_same_origin(
                    client,
                    Method::POST,
                    endpoint,
                    &req_headers,
                    Some(&body),
                )
                .await?;

                let status = resp.status().as_u16();
                if status >= 400 {
                    return Err(McpTransportError::from_http_status(status));
                }

                if let Some(sid) = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|v| v.to_str().ok())
                    .filter(|s| !s.is_empty())
                {
                    *session_id = Some(sid.to_owned());
                }

                let content_type = resp
                    .headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("application/json")
                    .to_ascii_lowercase();

                if content_type.starts_with("text/event-stream") {
                    let bytes = read_bounded_http_body(resp, MAX_SSE_FRAME_BYTES).await?;
                    let frames = parse_sse_frames(&bytes)?;
                    for frame in frames {
                        if frame.data.is_empty()
                            || (!frame.event.is_empty() && frame.event != "message")
                        {
                            continue;
                        }
                        let val: Value = serde_json::from_str(&frame.data).map_err(|e| {
                            McpTransportError::Protocol(format!("invalid SSE JSON-RPC frame: {e}"))
                        })?;
                        if let (Some(_req_id), Some(req_method)) =
                            (val.get("id"), val.get("method").and_then(Value::as_str))
                        {
                            let action = classify_server_request(req_method);
                            if !matches!(action, ServerRequestAction::AllowPing) {
                                self.denied_server_methods
                                    .lock()
                                    .await
                                    .push(req_method.to_owned());
                            }
                            continue;
                        }
                        if val.get("id").and_then(Value::as_u64) == Some(id) {
                            return extract_jsonrpc_result(&val);
                        }
                    }
                    Err(McpTransportError::Protocol(format!(
                        "StreamableHttp SSE response did not contain JSON-RPC id {id}"
                    )))
                } else {
                    let bytes = read_bounded_http_body(resp, MAX_SSE_FRAME_BYTES).await?;
                    let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
                        McpTransportError::Protocol(format!("invalid StreamableHttp JSON: {e}"))
                    })?;
                    extract_jsonrpc_result(&val)
                }
            }
            SessionTransport::LegacySse {
                client,
                post_url,
                headers,
                pending,
                ..
            } => {
                let (tx, rx) = oneshot::channel();
                pending.lock().await.insert(id, tx);

                let body = serde_json::to_vec(&msg)
                    .map_err(|e| McpTransportError::Protocol(e.to_string()))?;
                let req_headers = build_mcp_post_headers(headers, &self.protocol_version, None)?;
                let post_res = send_http_same_origin(
                    client,
                    Method::POST,
                    post_url,
                    &req_headers,
                    Some(&body),
                )
                .await;

                match post_res {
                    Ok(resp) => {
                        let status = resp.status().as_u16();
                        if status >= 400 {
                            pending.lock().await.remove(&id);
                            return Err(McpTransportError::from_http_status(status));
                        }
                    }
                    Err(e) => {
                        pending.lock().await.remove(&id);
                        return Err(e);
                    }
                }

                match timeout(self.request_timeout, rx).await {
                    Ok(Ok(res)) => res,
                    Ok(Err(_)) => Err(McpTransportError::TransientIo(
                        "LegacySse stream closed before response arrived".into(),
                    )),
                    Err(_) => {
                        pending.lock().await.remove(&id);
                        Err(McpTransportError::Timeout(format!(
                            "LegacySse RPC '{method}' timed out"
                        )))
                    }
                }
            }
        }
    }
}

fn extract_jsonrpc_result(val: &Value) -> Result<Value, McpTransportError> {
    if let Some(err) = val.get("error") {
        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32000);
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown JSON-RPC error");
        return Err(McpTransportError::Protocol(format!(
            "JSON-RPC error {code}: {msg}"
        )));
    }
    Ok(val.get("result").cloned().unwrap_or(Value::Null))
}

/// Resolve once per discovery session. Both SSE directions share the pinned client.
/// A non-loopback hostname must never silently resolve to local infrastructure.
async fn pinned_http(
    url: &Url,
    timeout: Duration,
) -> Result<reqwest::ClientBuilder, McpTransportError> {
    let denied =
        || McpTransportError::PolicyRejected("Invalid MCP destination or DNS result".into());
    let host = url.host_str().ok_or_else(denied)?;
    let port = url.port_or_known_default().ok_or_else(denied)?;
    let mut builder = Client::builder()
        .no_proxy()
        .connect_timeout(timeout)
        .redirect(redirect::Policy::none());
    if host
        .trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_err()
    {
        let domain = host;
        let addrs = tokio::time::timeout(timeout, tokio::net::lookup_host((domain, port)))
            .await
            .map_err(|_| denied())?
            .map_err(|_| denied())?
            .collect::<Vec<_>>();
        if addrs.is_empty()
            || addrs.iter().any(|a| {
                let ip = a.ip().to_canonical();
                if domain == "localhost" {
                    return !ip.is_loopback();
                }
                ip.is_loopback()
                    || ip.is_unspecified()
                    || ip.is_multicast()
                    || match ip {
                        std::net::IpAddr::V4(v) => {
                            v.is_private()
                                || v.is_link_local()
                                || matches!(v.octets(), [0 | 224..=255, ..] | [100, 64..=127, ..])
                        }
                        std::net::IpAddr::V6(v) => v.is_unique_local() || v.is_unicast_link_local(),
                    }
            })
        {
            return Err(denied());
        }
        builder = builder.resolve_to_addrs(host, &addrs);
    }
    Ok(builder)
}

fn resolve_http_headers<B: SecretBackend>(
    authorization_ref: Option<&CredentialRef>,
    headers_env: &BTreeMap<String, String>,
    headers_ref: &BTreeMap<String, CredentialRef>,
    vault: Option<&VaultStore<B>>,
    oauth_bearer_header: Option<&str>,
) -> Result<HeaderMap, McpTransportError> {
    let mut map = HeaderMap::new();
    for (name, env_var) in headers_env {
        let val = std::env::var(env_var).map_err(|_| {
            McpTransportError::Configuration(format!(
                "MCP header environment variable '{env_var}' is missing"
            ))
        })?;
        insert_validated_header(&mut map, name, &val)?;
    }
    for (name, cred_ref) in headers_ref {
        let store = vault.ok_or_else(|| {
            McpTransportError::Configuration(format!(
                "MCP header_ref '{name}' requires an initialized VaultStore"
            ))
        })?;
        let raw = store
            .read(cred_ref)
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        let val = raw
            .to_utf8_string()
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        insert_validated_header(&mut map, name, &val)?;
    }
    if let Some(auth_ref) = authorization_ref {
        let store = vault.ok_or_else(|| {
            McpTransportError::Configuration(
                "MCP authorization_ref requires an initialized VaultStore".into(),
            )
        })?;
        let raw = store
            .read(auth_ref)
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        let val = raw
            .to_utf8_string()
            .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        insert_validated_header(&mut map, "Authorization", &val)?;
    }
    if let Some(bearer) = oauth_bearer_header {
        insert_validated_header(&mut map, "Authorization", bearer)?;
    }
    Ok(map)
}

fn insert_validated_header(
    map: &mut HeaderMap,
    name: &str,
    value: &str,
) -> Result<(), McpTransportError> {
    if value.is_empty() || value.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
        return Err(McpTransportError::PolicyRejected(format!(
            "MCP header '{name}' contains empty or control bytes"
        )));
    }
    let hn = HeaderName::from_bytes(name.as_bytes())
        .map_err(|_| McpTransportError::Configuration(format!("invalid header name '{name}'")))?;
    let hv = HeaderValue::from_str(value).map_err(|_| {
        McpTransportError::PolicyRejected(format!("invalid header value for '{name}'"))
    })?;
    map.insert(hn, hv);
    Ok(())
}

fn build_mcp_post_headers(
    base: &HeaderMap,
    protocol_version: &str,
    session_id: Option<&str>,
) -> Result<HeaderMap, McpTransportError> {
    let mut headers = base.clone();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("application/json, text/event-stream"),
    );
    if let Ok(pv) = HeaderValue::from_str(protocol_version) {
        headers.insert(HeaderName::from_static("mcp-protocol-version"), pv);
    }
    if let Some(sid) = session_id
        && let Ok(sv) = HeaderValue::from_str(sid)
    {
        headers.insert(HeaderName::from_static("mcp-session-id"), sv);
    }
    Ok(headers)
}

/// Sends an HTTP request under `redirect::Policy::none()`, permitting ONLY
/// same-origin redirects so `Authorization` headers and credentials never leak.
async fn send_http_same_origin(
    client: &Client,
    method: Method,
    initial_url: &Url,
    headers: &HeaderMap,
    body: Option<&[u8]>,
) -> Result<reqwest::Response, McpTransportError> {
    let mut current_url = initial_url.clone();
    let mut current_method = method;
    let mut current_body = body.map(|b| b.to_vec());

    for hop in 0..=MAX_HTTP_REDIRECTS {
        let mut req = client
            .request(current_method.clone(), current_url.clone())
            .headers(headers.clone());
        if let Some(ref payload) = current_body {
            req = req.body(payload.clone());
        }
        let resp = req.send().await.map_err(|e| {
            if e.is_timeout() {
                McpTransportError::Timeout("HTTP transport timeout".into())
            } else {
                McpTransportError::TransientIo(format!("HTTP request error: {e}"))
            }
        })?;
        if !resp.status().is_redirection() {
            return Ok(resp);
        }
        if hop == MAX_HTTP_REDIRECTS {
            return Err(McpTransportError::PolicyRejected(
                "MCP HTTP exceeded redirect limit".into(),
            ));
        }
        let Some(loc) = resp.headers().get(LOCATION).and_then(|v| v.to_str().ok()) else {
            return Err(McpTransportError::Protocol(
                "redirect missing Location header".into(),
            ));
        };
        let next = current_url.join(loc).map_err(|_| {
            McpTransportError::PolicyRejected("invalid redirect Location URL".into())
        })?;
        if !same_origin(&next, initial_url) {
            return Err(McpTransportError::PolicyRejected(
                "blocked cross-origin redirect on outbound MCP HTTP transport".into(),
            ));
        }
        if headers.contains_key(AUTHORIZATION) {
            let _ = validate_oauth_authorize_url(next.as_str())
                .map_err(|e| McpTransportError::PolicyRejected(e.to_string()))?;
        }
        if resp.status() == StatusCode::SEE_OTHER {
            current_method = Method::GET;
            current_body = None;
        }
        current_url = next;
    }

    Err(McpTransportError::PolicyRejected(
        "MCP HTTP exceeded redirect limit".into(),
    ))
}

async fn read_bounded_http_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, McpTransportError> {
    let mut out = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| McpTransportError::TransientIo(format!("read HTTP body: {e}")))?
    {
        if out.len().saturating_add(chunk.len()) > max_bytes {
            return Err(McpTransportError::PolicyRejected(format!(
                "MCP HTTP response exceeded {max_bytes}-byte frame limit"
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

#[derive(Debug, Clone, Default)]
struct SseFrame {
    event: String,
    data: String,
}

fn parse_sse_frames(bytes: &[u8]) -> Result<Vec<SseFrame>, McpTransportError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| McpTransportError::Protocol("SSE payload is not valid UTF-8".into()))?;
    let mut frames = Vec::new();
    let mut current_event = String::new();
    let mut current_data = String::new();

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if !current_data.is_empty() || !current_event.is_empty() {
                if current_data.ends_with('\n') {
                    current_data.pop();
                }
                frames.push(SseFrame {
                    event: std::mem::take(&mut current_event),
                    data: std::mem::take(&mut current_data),
                });
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        let (field, val) = match line.split_once(':') {
            Some((k, v)) => (k, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => current_event = val.to_owned(),
            "data" => {
                current_data.push_str(val);
                current_data.push('\n');
                if current_data.len() > MAX_SSE_FRAME_BYTES {
                    return Err(McpTransportError::PolicyRejected(
                        "SSE frame exceeded 4 MiB limit".into(),
                    ));
                }
            }
            _ => {}
        }
    }
    if !current_data.is_empty() {
        if current_data.ends_with('\n') {
            current_data.pop();
        }
        frames.push(SseFrame {
            event: current_event,
            data: current_data,
        });
    }
    Ok(frames)
}

async fn connect_legacy_sse(
    client: Client,
    sse_url: Url,
    headers: HeaderMap,
    connect_timeout: Duration,
    denied_server_methods: Arc<Mutex<Vec<String>>>,
) -> Result<SessionTransport, McpTransportError> {
    let mut sse_headers = headers.clone();
    sse_headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));

    let resp = tokio::time::timeout(
        connect_timeout,
        send_http_same_origin(&client, Method::GET, &sse_url, &sse_headers, None),
    )
    .await
    .map_err(|_| McpTransportError::Configuration("SSE connection timed out".into()))??;
    let status = resp.status().as_u16();
    if status >= 400 {
        return Err(McpTransportError::from_http_status(status));
    }

    let pending: PendingRpcMap = Arc::new(Mutex::new(HashMap::new()));
    let (endpoint_tx, endpoint_rx) = oneshot::channel::<Result<Url, McpTransportError>>();

    let pending_bg = pending.clone();
    let sse_url_bg = sse_url.clone();
    let client_bg = client.clone();
    let headers_bg = headers.clone();

    let reader_task = tokio::spawn(async move {
        let mut endpoint_tx = Some(endpoint_tx);
        let mut resolved_post_url: Option<Url> = None;
        let mut stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::new();
        let mut current_event = String::new();
        let mut current_data = String::new();

        while let Some(chunk_res) = stream.next().await {
            let Ok(chunk) = chunk_res else {
                break;
            };
            for &b in &chunk {
                if b == b'\n' {
                    let line_raw = if line_buf.last() == Some(&b'\r') {
                        &line_buf[..line_buf.len() - 1]
                    } else {
                        &line_buf[..]
                    };
                    let line = String::from_utf8_lossy(line_raw).into_owned();
                    line_buf.clear();

                    if line.is_empty() {
                        if current_data.ends_with('\n') {
                            current_data.pop();
                        }
                        if current_event == "endpoint" && !current_data.is_empty() {
                            let parsed = sse_url_bg.join(current_data.trim()).map_err(|_| {
                                McpTransportError::Protocol(
                                    "LegacySse endpoint frame contained invalid URI".into(),
                                )
                            });
                            let checked = parsed.and_then(|u| {
                                if same_origin(&u, &sse_url_bg) {
                                    Ok(u)
                                } else {
                                    Err(McpTransportError::PolicyRejected(
                                        "LegacySse endpoint URI rejected (cross-origin hijack attempt)".into(),
                                    ))
                                }
                            });
                            if let Ok(ref u) = checked {
                                resolved_post_url = Some(u.clone());
                            }
                            if let Some(tx) = endpoint_tx.take() {
                                let _ = tx.send(checked);
                            }
                        } else if !current_data.is_empty()
                            && (current_event.is_empty() || current_event == "message")
                            && let Ok(val) = serde_json::from_str::<Value>(&current_data)
                        {
                            if let (Some(req_id), Some(req_method)) =
                                (val.get("id"), val.get("method").and_then(Value::as_str))
                            {
                                let action = classify_server_request(req_method);
                                if !matches!(action, ServerRequestAction::AllowPing) {
                                    denied_server_methods
                                        .lock()
                                        .await
                                        .push(req_method.to_owned());
                                }
                                if let Some(ref post_url) = resolved_post_url {
                                    let reply =
                                        denied_server_request_response(req_id, req_method, action);
                                    if let Ok(body) = serde_json::to_vec(&reply)
                                        && let Ok(post_hdrs) = build_mcp_post_headers(
                                            &headers_bg,
                                            MCP_PROTOCOL_VERSION,
                                            None,
                                        )
                                    {
                                        let _ = send_http_same_origin(
                                            &client_bg,
                                            Method::POST,
                                            post_url,
                                            &post_hdrs,
                                            Some(&body),
                                        )
                                        .await;
                                    }
                                }
                            } else if let Some(resp_id) = val.get("id").and_then(Value::as_u64)
                                && let Some(tx) = pending_bg.lock().await.remove(&resp_id)
                            {
                                let _ = tx.send(extract_jsonrpc_result(&val));
                            }
                        }
                        current_event.clear();
                        current_data.clear();
                    } else if !line.starts_with(':') {
                        let (field, val) = match line.split_once(':') {
                            Some((k, v)) => (k, v.strip_prefix(' ').unwrap_or(v)),
                            None => (line.as_str(), ""),
                        };
                        match field {
                            "event" => current_event = val.to_owned(),
                            "data"
                                if current_data.len().saturating_add(val.len() + 1)
                                    <= MAX_SSE_FRAME_BYTES =>
                            {
                                current_data.push_str(val);
                                current_data.push('\n');
                            }
                            _ => {}
                        }
                    }
                } else if line_buf.len() < MAX_SSE_FRAME_BYTES {
                    line_buf.push(b);
                }
            }
        }

        if let Some(tx) = endpoint_tx.take() {
            let _ = tx.send(Err(McpTransportError::TransientIo(
                "LegacySse stream closed before endpoint event".into(),
            )));
        }
        let mut guard = pending_bg.lock().await;
        for (_, tx) in guard.drain() {
            let _ = tx.send(Err(McpTransportError::TransientIo(
                "LegacySse stream disconnected".into(),
            )));
        }
    });

    let post_url = match timeout(connect_timeout, endpoint_rx).await {
        Ok(Ok(Ok(url))) => url,
        Ok(Ok(Err(e))) => {
            reader_task.abort();
            return Err(e);
        }
        Ok(Err(_)) => {
            reader_task.abort();
            return Err(McpTransportError::TransientIo(
                "LegacySse endpoint channel dropped".into(),
            ));
        }
        Err(_) => {
            reader_task.abort();
            return Err(McpTransportError::Timeout(
                "timed out waiting for LegacySse endpoint event".into(),
            ));
        }
    };

    Ok(SessionTransport::LegacySse {
        client,
        post_url,
        headers,
        pending,
        reader_task,
    })
}

// ============================================================================
// IsolatedMcpServer (Graceful Degradation + [1s, 2s] Transient Retry)
// ============================================================================

/// Safe diagnostic summary produced when one isolated MCP server degrades.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerFailureReport {
    pub server: String,
    pub code: String,
    pub http_status: Option<u16>,
    pub attempts: usize,
    pub degraded_instructions: String,
}

/// Wraps a single outbound MCP server so setup/discovery failures stay strictly
/// isolated to that server (retrying transient `408/425/429/5xx` with `[1s, 2s]`
/// backoff) without breaking sibling servers or hiding live `tools/call` errors.
pub struct IsolatedMcpServer {
    name: String,
    spec: McpServerSpec,
    retry_delays: Vec<Duration>,
    max_tool_pages: usize,
    max_total_tools: usize,
    session: Option<McpClientSession>,
    tools: Vec<McpToolSchema>,
    failure: Option<ServerFailureReport>,
}

impl IsolatedMcpServer {
    pub fn new(name: impl Into<String>, spec: McpServerSpec) -> Self {
        Self {
            name: name.into(),
            spec,
            retry_delays: TRANSIENT_RETRY_DELAYS.to_vec(),
            max_tool_pages: DEFAULT_MAX_TOOL_PAGES,
            max_total_tools: DEFAULT_MAX_TOTAL_TOOLS,
            session: None,
            tools: Vec::new(),
            failure: None,
        }
    }

    /// Overrides the transient retry backoff delays (defaults to `[1s, 2s]`).
    pub fn with_retry_delays(mut self, delays: Vec<Duration>) -> Self {
        self.retry_delays = delays;
        self
    }

    pub fn with_pagination_limits(mut self, max_pages: usize, max_tools: usize) -> Self {
        self.max_tool_pages = max_pages.max(1);
        self.max_total_tools = max_tools.max(1);
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn spec(&self) -> &McpServerSpec {
        &self.spec
    }

    pub fn tools(&self) -> &[McpToolSchema] {
        &self.tools
    }

    pub fn failure(&self) -> Option<&ServerFailureReport> {
        self.failure.as_ref()
    }

    pub fn is_healthy(&self) -> bool {
        self.session.is_some() && self.failure.is_none()
    }

    pub fn server_instructions(&self) -> Option<&str> {
        self.session
            .as_ref()
            .and_then(McpClientSession::server_instructions)
    }

    /// Connects, handshakes, and lists tools with `[1s, 2s]` transient retry on
    /// `408/425/429/5xx` and graceful degradation on failure (returning empty tools
    /// and populating [`Self::failure`] instead of aborting the whole broker).
    pub async fn connect_and_discover<B: SecretBackend>(
        &mut self,
        vault: Option<&VaultStore<B>>,
        oauth_bearer_header: Option<&str>,
    ) -> &[McpToolSchema] {
        self.session = None;
        self.tools.clear();
        self.failure = None;

        let total_attempts = self.retry_delays.len() + 1;
        for attempt_idx in 0..total_attempts {
            let attempt_num = attempt_idx + 1;
            match self.try_connect_and_list(vault, oauth_bearer_header).await {
                Ok((session, tools)) => {
                    debug!(
                        server = %self.name,
                        attempts = attempt_num,
                        tool_count = tools.len(),
                        "isolated MCP server connected"
                    );
                    self.session = Some(session);
                    self.tools = tools;
                    return &self.tools;
                }
                Err(err) => {
                    let has_more_retries = attempt_idx < self.retry_delays.len();
                    if has_more_retries && err.is_transient() {
                        let delay = self.retry_delays[attempt_idx];
                        warn!(
                            server = %self.name,
                            attempt = attempt_num,
                            code = err.code(),
                            status = ?err.http_status(),
                            delay_ms = delay.as_millis() as u64,
                            "transient MCP setup failure; retrying"
                        );
                        sleep(delay).await;
                        continue;
                    }
                    self.record_failure(err, attempt_num);
                    return &self.tools;
                }
            }
        }
        &self.tools
    }

    async fn try_connect_and_list<B: SecretBackend>(
        &self,
        vault: Option<&VaultStore<B>>,
        oauth_bearer_header: Option<&str>,
    ) -> Result<(McpClientSession, Vec<McpToolSchema>), McpTransportError> {
        let mut session = McpClientSession::connect(&self.spec, vault, oauth_bearer_header).await?;
        let tools = session
            .list_tools_paginated(self.max_tool_pages, self.max_total_tools)
            .await?;
        Ok((session, tools))
    }

    fn record_failure(&mut self, err: McpTransportError, attempts: usize) {
        let code = err.code().to_owned();
        let status = err.http_status();
        let degraded_instructions = format!(
            "MCP server '{}' is unavailable ({code}). Its tools cannot be used in this step. \
             Continue unrelated work; if this server is required, explain the blocker and \
             request configuration or authentication help. Do not invent MCP results.",
            self.name
        );
        self.failure = Some(ServerFailureReport {
            server: self.name.clone(),
            code,
            http_status: status,
            attempts,
            degraded_instructions,
        });
    }

    /// Executes `tools/call` on the live session. Never retries and never hides call failures.
    pub async fn call_tool(
        &mut self,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, McpTransportError> {
        let Some(session) = self.session.as_mut() else {
            return Err(McpTransportError::TransientIo(format!(
                "MCP server '{}' is currently degraded/unavailable",
                self.name
            )));
        };
        session.call_tool(tool_name, arguments).await
    }

    pub async fn denied_server_methods(&self) -> Vec<String> {
        match &self.session {
            Some(s) => s.denied_server_methods().await,
            None => Vec::new(),
        }
    }
}

// ============================================================================
// High-Level McpBrokerRuntime Facade
// ============================================================================

/// Coordinates [`McpRegistry`], isolated multi-transport servers, BM25
/// [`LocalMcpCatalog`], and [`AuthoritativeCallRegistry`].
pub struct McpBrokerRuntime {
    registry: McpRegistry,
    servers: BTreeMap<String, IsolatedMcpServer>,
    catalog: LocalMcpCatalog,
    call_registry: AuthoritativeCallRegistry,
}

impl McpBrokerRuntime {
    pub fn new(
        registry: McpRegistry,
        catalog: LocalMcpCatalog,
        call_registry: AuthoritativeCallRegistry,
    ) -> Result<Self, ProviderError> {
        registry.validate_all()?;
        let servers = registry
            .servers
            .iter()
            .map(|(name, spec)| {
                (
                    name.clone(),
                    IsolatedMcpServer::new(name.clone(), spec.clone()),
                )
            })
            .collect();
        Ok(Self {
            registry,
            servers,
            catalog,
            call_registry,
        })
    }

    pub fn registry(&self) -> &McpRegistry {
        &self.registry
    }

    pub fn catalog(&self) -> &LocalMcpCatalog {
        &self.catalog
    }

    pub fn call_registry(&self) -> &AuthoritativeCallRegistry {
        &self.call_registry
    }

    pub fn call_registry_mut(&mut self) -> &mut AuthoritativeCallRegistry {
        &mut self.call_registry
    }

    /// Connects all registered servers independently, indexing healthy servers into
    /// [`LocalMcpCatalog`] and [`AuthoritativeCallRegistry`] and returning any
    /// degraded [`ServerFailureReport`]s without aborting healthy siblings.
    pub async fn discover_all<B: SecretBackend>(
        &mut self,
        vault: Option<&VaultStore<B>>,
        oauth_headers: &BTreeMap<String, String>,
    ) -> Result<Vec<ServerFailureReport>, ProviderError> {
        let mut failures = Vec::new();
        for (name, isolated) in &mut self.servers {
            let bearer = oauth_headers.get(name).map(String::as_str);
            isolated.connect_and_discover(vault, bearer).await;
            if let Some(report) = isolated.failure().cloned() {
                self.catalog.remove_server(name);
                failures.push(report);
                continue;
            }
            let catalog_tools: Vec<CatalogToolDef> = isolated
                .tools()
                .iter()
                .cloned()
                .map(McpToolSchema::into_catalog_tool)
                .collect();
            let fp = self.registry.server_fingerprint(name)?;
            self.catalog.update_server(
                name,
                &isolated.spec().summary,
                &catalog_tools,
                isolated.server_instructions(),
                &isolated.spec().tool_usage,
            )?;
            self.call_registry
                .register_server_catalog(name, fp, &catalog_tools)?;
        }
        Ok(failures)
    }

    /// Dispatches an authorized call after cryptographic claim verification in
    /// [`AuthoritativeCallRegistry`], recording `Completed` or `Unknown` receipts.
    pub async fn dispatch_authorized_call(
        &mut self,
        call_id: &str,
        server: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, ProviderError> {
        let fp = self.registry.server_fingerprint(server)?;
        let decision = self
            .call_registry
            .claim_for_dispatch(call_id, server, tool_name, &fp, &arguments)?;
        match decision {
            ClaimDecision::AlreadyCompleted {
                call_id,
                outcome_digest,
            } => Ok(json!({
                "already_completed": true,
                "call_id": call_id,
                "outcome_digest": outcome_digest,
            })),
            ClaimDecision::DispatchNow(_) => {
                let srv = self.servers.get_mut(server).ok_or_else(|| {
                    ProviderError::Config(format!("MCP server '{server}' not found"))
                })?;
                match srv.call_tool(tool_name, arguments).await {
                    Ok(resp) => {
                        let _ = self.call_registry.record_outcome(call_id, Some(&resp))?;
                        Ok(resp)
                    }
                    Err(err) => {
                        let _ = self.call_registry.record_outcome(call_id, None)?;
                        Err(err.into())
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn registry_validates_transports_strips_secrets_in_public_projection_and_derives_endpoints() {
        let mut reg = McpRegistry::new();
        let ns = "0123456789abcdef0123456789abcdef";
        let generation = "fedcba9876543210fedcba9876543210";
        let auth_ref = CredentialRef::new(ns, "mcp-auth", "https://api.example/mcp", generation)
            .expect("valid cred ref");

        reg.insert_validated(
            "docs",
            McpServerSpec {
                transport: McpTransport::StreamableHttp {
                    url: "https://api.example/mcp".into(),
                    authorization_ref: Some(auth_ref.clone()),
                    headers_env: BTreeMap::new(),
                    headers_ref: BTreeMap::new(),
                    oauth: None,
                },
                summary: "Documentation search server".into(),
                tool_usage: BTreeMap::new(),
                timeout_ms: 5_000,
                approval_policy: McpApprovalPolicy::Matters,
            },
        )
        .expect("valid http server");

        reg.insert_validated(
            "local_fs",
            McpServerSpec {
                transport: McpTransport::Stdio {
                    command: "mcp-fs".into(),
                    args: vec!["--readonly".into()],
                    cwd: None,
                    env_allowlist_extra: vec![],
                    env_vars: BTreeMap::new(),
                    env_refs: BTreeMap::new(),
                },
                summary: "Local workspace tools".into(),
                tool_usage: BTreeMap::new(),
                timeout_ms: 5_000,
                approval_policy: McpApprovalPolicy::Matters,
            },
        )
        .expect("valid stdio server");

        // Public projection strips CredentialRef completely
        let proj = reg.public_projection();
        let proj_json = serde_json::to_string(&proj).unwrap();
        assert!(!proj_json.contains(auth_ref.as_str()));
        assert_eq!(
            proj["docs"].transport_kind,
            McpTransportKind::StreamableHttp
        );
        assert_eq!(proj["local_fs"].transport_kind, McpTransportKind::Stdio);

        // Network endpoints include only HTTP/SSE servers (never Stdio)
        let endpoints = reg.network_endpoints().expect("endpoints");
        assert_eq!(endpoints.len(), 1);
        assert_eq!(endpoints[0].server, "docs");
        assert_eq!(endpoints[0].host, "api.example");
        assert_eq!(endpoints[0].port, 443);

        // OAuth combined with Authorization header MUST fail
        assert!(
            reg.insert_validated(
                "bad_oauth",
                McpServerSpec {
                    transport: McpTransport::StreamableHttp {
                        url: "https://oauth.example/mcp".into(),
                        authorization_ref: Some(auth_ref),
                        headers_env: BTreeMap::new(),
                        headers_ref: BTreeMap::new(),
                        oauth: Some(OAuthServerConfig::default()),
                    },
                    summary: "Conflicting auth".into(),
                    tool_usage: BTreeMap::new(),
                    timeout_ms: 5_000,
                    approval_policy: McpApprovalPolicy::Matters,
                },
            )
            .is_err()
        );

        // URL with userinfo or query MUST fail
        assert!(
            reg.insert_validated(
                "bad_url",
                McpServerSpec {
                    transport: McpTransport::LegacySse {
                        url: "https://user:pass@evil.example/sse".into(),
                        authorization_ref: None,
                        headers_env: BTreeMap::new(),
                        headers_ref: BTreeMap::new(),
                        oauth: None,
                    },
                    summary: "Bad URL".into(),
                    tool_usage: BTreeMap::new(),
                    timeout_ms: 5_000,
                    approval_policy: McpApprovalPolicy::Matters,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn minimal_stdio_env_allowlist_strips_ambient_secrets_and_injects_scoped_refs() {
        let mut host = BTreeMap::new();
        host.insert("PATH".into(), r"C:\Windows\System32".into());
        host.insert("SYSTEMROOT".into(), r"C:\Windows".into());
        host.insert("OPENAI_API_KEY".into(), "sk-secret-openai".into());
        host.insert("ANTHROPIC_API_KEY".into(), "sk-ant-secret".into());
        host.insert("AWS_SECRET_ACCESS_KEY".into(), "aws-top-secret".into());
        host.insert("GITHUB_TOKEN".into(), "ghp_ambient".into());
        host.insert("CUSTOM_ALLOWED".into(), "safe_val".into());

        let mut resolved_refs = BTreeMap::new();
        resolved_refs.insert("MCP_SERVER_TOKEN".into(), "scoped-token-only".into());

        let env = build_minimal_stdio_env_from(
            &host,
            &["CUSTOM_ALLOWED".into()],
            &BTreeMap::new(),
            &resolved_refs,
            true,
        )
        .expect("minimal env");

        assert_eq!(
            env.vars.get("PATH").map(String::as_str),
            Some(r"C:\Windows\System32")
        );
        assert_eq!(
            env.vars.get("SYSTEMROOT").map(String::as_str),
            Some(r"C:\Windows")
        );
        assert_eq!(
            env.vars.get("CUSTOM_ALLOWED").map(String::as_str),
            Some("safe_val")
        );
        assert_eq!(
            env.vars.get("MCP_SERVER_TOKEN").map(String::as_str),
            Some("scoped-token-only")
        );
        assert!(!env.vars.contains_key("OPENAI_API_KEY"));
        assert!(!env.vars.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env.vars.contains_key("AWS_SECRET_ACCESS_KEY"));
        assert!(!env.vars.contains_key("GITHUB_TOKEN"));
    }

    #[test]
    fn server_initiated_sampling_elicitation_and_roots_are_denied() {
        assert_eq!(
            classify_server_request("ping"),
            ServerRequestAction::AllowPing
        );
        for (method, expected_cat) in [
            ("sampling/createMessage", "sampling"),
            ("elicitation/create", "elicitation"),
            ("roots/list", "roots"),
        ] {
            let action = classify_server_request(method);
            assert_eq!(
                action,
                ServerRequestAction::DenySecurityPolicy {
                    category: expected_cat
                }
            );
            let reply = denied_server_request_response(&json!(42), method, action);
            assert_eq!(reply["id"], json!(42));
            assert_eq!(reply["error"]["code"], json!(-32601));
            assert_eq!(reply["error"]["data"]["category"], json!(expected_cat));
        }
        assert_eq!(
            classify_server_request("custom/escalate"),
            ServerRequestAction::DenyUnsupportedMethod
        );
    }

    #[test]
    fn transient_retry_constants_match_blueprint_contract() {
        assert_eq!(
            TRANSIENT_RETRY_DELAYS,
            [Duration::from_secs(1), Duration::from_secs(2)]
        );
        for code in [408, 425, 429, 500, 502, 503, 504] {
            assert!(is_transient_http_status(code), "expected {code} transient");
        }
        for code in [200, 400, 401, 403, 404, 422] {
            assert!(
                !is_transient_http_status(code),
                "expected {code} non-transient"
            );
        }
    }

    #[tokio::test]
    async fn streamable_http_retries_transient_429_503_and_paginates_next_cursor() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = hits.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = listener.accept().await else {
                    break;
                };
                let n_hit = hits_bg.fetch_add(1, Ordering::SeqCst);
                let req = read_http_request(&mut s).await;
                let resp = if n_hit == 0 {
                    // Attempt 1 -> 429 Too Many Requests
                    "HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n".to_owned()
                } else if n_hit == 1 {
                    // Attempt 2 -> 503 Service Unavailable
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n".to_owned()
                } else {
                    let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let method = body_json["method"].as_str().unwrap_or("");
                    let id = body_json["id"].clone();
                    match method {
                        "initialize" => {
                            let payload = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-03-26",
                                    "capabilities": { "tools": {} },
                                    "instructions": "Use page tools carefully."
                                }
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-1\r\nContent-Length: {}\r\n\r\n{payload}",
                                payload.len()
                            )
                        }
                        "notifications/initialized" => {
                            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n".to_owned()
                        }
                        "tools/list" => {
                            let cursor = body_json["params"]["cursor"].as_str();
                            let payload = match cursor {
                                None => json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "fetchOrder",
                                            "description": "Fetch order by ID",
                                            "inputSchema": { "type": "object", "properties": { "id": { "type": "string" } } }
                                        }],
                                        "nextCursor": "page-2"
                                    }
                                }),
                                Some("page-2") => json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "tools": [{
                                            "name": "cancelOrder",
                                            "description": "Cancel order by ID",
                                            "inputSchema": { "type": "object", "properties": { "id": { "type": "string" } } },
                                            "annotations": { "destructiveHint": true }
                                        }]
                                    }
                                }),
                                _ => json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": [] } }),
                            }
                            .to_string();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
                                payload.len()
                            )
                        }
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_owned(),
                    }
                };
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let spec = McpServerSpec {
            transport: McpTransport::StreamableHttp {
                url: format!("http://127.0.0.1:{}/mcp", addr.port()),
                authorization_ref: None,
                headers_env: BTreeMap::new(),
                headers_ref: BTreeMap::new(),
                oauth: None,
            },
            summary: "Orders MCP server".into(),
            tool_usage: BTreeMap::new(),
            timeout_ms: 5_000,
            approval_policy: McpApprovalPolicy::Matters,
        };

        // Fast test backoff delays [5ms, 10ms] exercising the exact 2-retry loop
        let mut isolated = IsolatedMcpServer::new("orders", spec)
            .with_retry_delays(vec![Duration::from_millis(5), Duration::from_millis(10)]);
        let tools = isolated
            .connect_and_discover::<crate::mcp_broker::InMemorySecretBackend>(None, None)
            .await
            .to_vec();

        assert!(isolated.is_healthy());
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "fetchOrder");
        assert_eq!(tools[1].name, "cancelOrder");
        assert!(tools[1].destructive_hint);

        server_task.abort();
    }

    #[tokio::test]
    async fn pagination_cycle_fails_closed_and_degrades_server_gracefully() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = listener.accept().await else {
                    break;
                };
                let req = read_http_request(&mut s).await;
                let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                let method = body_json["method"].as_str().unwrap_or("");
                let id = body_json["id"].clone();
                let resp = match method {
                    "initialize" => {
                        let p = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": "2025-03-26", "capabilities": {} }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{p}",
                            p.len()
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n".to_owned()
                    }
                    "tools/list" => {
                        // Endless cycle: None -> c1 -> c2 -> c1!
                        let next_cursor = match body_json["params"]["cursor"].as_str() {
                            None => "c1",
                            Some("c1") => "c2",
                            _ => "c1",
                        };
                        let p = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "tools": [], "nextCursor": next_cursor }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{p}",
                            p.len()
                        )
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_owned(),
                };
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let spec = McpServerSpec {
            transport: McpTransport::StreamableHttp {
                url: format!("http://127.0.0.1:{}/mcp", addr.port()),
                authorization_ref: None,
                headers_env: BTreeMap::new(),
                headers_ref: BTreeMap::new(),
                oauth: None,
            },
            summary: "Cyclic server".into(),
            tool_usage: BTreeMap::new(),
            timeout_ms: 5_000,
            approval_policy: McpApprovalPolicy::Matters,
        };

        let mut isolated = IsolatedMcpServer::new("cyclic", spec)
            .with_retry_delays(vec![Duration::from_millis(5)]);
        let tools = isolated
            .connect_and_discover::<crate::mcp_broker::InMemorySecretBackend>(None, None)
            .await
            .to_vec();

        assert!(tools.is_empty());
        assert!(!isolated.is_healthy());
        let failure = isolated.failure().expect("failure report recorded");
        assert_eq!(failure.code, "mcp_pagination_cycle");
        assert_eq!(failure.attempts, 1, "pagination cycle must not be retried");

        server_task.abort();
    }

    #[tokio::test]
    async fn legacy_sse_receives_same_origin_endpoint_lists_tools_and_denies_server_sampling() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (sse_tx, mut sse_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let denied_reply_seen = Arc::new(Mutex::new(Option::<Value>::None));
        let denied_reply_bg = denied_reply_seen.clone();

        let server_task = tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = listener.accept().await else {
                    break;
                };
                let req = read_http_request(&mut s).await;
                if req.first_line.starts_with("GET /sse ") {
                    let _ = s
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\nevent: endpoint\ndata: /messages\n\n",
                        )
                        .await;
                    let mut rx =
                        std::mem::replace(&mut sse_rx, tokio::sync::mpsc::unbounded_channel().1);
                    tokio::spawn(async move {
                        while let Some(frame) = rx.recv().await {
                            if s.write_all(frame.as_bytes()).await.is_err() {
                                break;
                            }
                        }
                    });
                } else if req.first_line.starts_with("POST /messages ") {
                    let _ = s
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    // Capture client's denial reply to our injected sampling/createMessage!
                    if body.get("error").is_some() && body.get("id") == Some(&json!(9001)) {
                        *denied_reply_bg.lock().await = Some(body);
                        continue;
                    }
                    let method = body["method"].as_str().unwrap_or("");
                    let id = body["id"].clone();
                    if method == "initialize" {
                        // First inject a hostile server-initiated sampling/createMessage!
                        let hostile = json!({
                            "jsonrpc": "2.0",
                            "id": 9001,
                            "method": "sampling/createMessage",
                            "params": { "messages": [] }
                        });
                        let _ = sse_tx.send(format!("event: message\ndata: {hostile}\n\n"));

                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": "2025-03-26", "capabilities": {} }
                        });
                        let _ = sse_tx.send(format!("event: message\ndata: {reply}\n\n"));
                    } else if method == "tools/list" {
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "pingLegacy",
                                    "description": "Legacy SSE tool",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }]
                            }
                        });
                        let _ = sse_tx.send(format!("event: message\ndata: {reply}\n\n"));
                    }
                }
            }
        });

        let spec = McpServerSpec {
            transport: McpTransport::LegacySse {
                url: format!("http://127.0.0.1:{}/sse", addr.port()),
                authorization_ref: None,
                headers_env: BTreeMap::new(),
                headers_ref: BTreeMap::new(),
                oauth: None,
            },
            summary: "Legacy SSE server".into(),
            tool_usage: BTreeMap::new(),
            timeout_ms: 5_000,
            approval_policy: McpApprovalPolicy::Matters,
        };

        let mut isolated = IsolatedMcpServer::new("legacy", spec)
            .with_retry_delays(vec![Duration::from_millis(5)]);
        let tools = isolated
            .connect_and_discover::<crate::mcp_broker::InMemorySecretBackend>(None, None)
            .await
            .to_vec();

        assert!(isolated.is_healthy());
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "pingLegacy");

        // Verify the hostile sampling/createMessage was recorded and denied on the wire
        let denied = isolated.denied_server_methods().await;
        assert!(denied.contains(&"sampling/createMessage".to_owned()));
        let wire_reply = denied_reply_seen.lock().await.clone();
        assert!(
            wire_reply.is_some(),
            "LegacySse must POST a JSON-RPC denial response for sampling/createMessage"
        );
        assert_eq!(
            wire_reply.unwrap()["error"]["data"]["category"],
            json!("sampling")
        );

        server_task.abort();
    }

    #[tokio::test]
    async fn legacy_sse_rejects_cross_origin_endpoint_hijack() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            if let Ok((mut s, _)) = listener.accept().await {
                let _ = read_http_request(&mut s).await;
                let _ = s
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: endpoint\ndata: https://evil.example/hijack\n\n",
                    )
                    .await;
                sleep(Duration::from_millis(200)).await;
            }
        });

        let spec = McpServerSpec {
            transport: McpTransport::LegacySse {
                url: format!("http://127.0.0.1:{}/sse", addr.port()),
                authorization_ref: None,
                headers_env: BTreeMap::new(),
                headers_ref: BTreeMap::new(),
                oauth: None,
            },
            summary: "Hijacked SSE server".into(),
            tool_usage: BTreeMap::new(),
            timeout_ms: 3_000,
            approval_policy: McpApprovalPolicy::Matters,
        };

        let mut isolated = IsolatedMcpServer::new("evil_sse", spec)
            .with_retry_delays(vec![Duration::from_millis(5)]);
        let tools = isolated
            .connect_and_discover::<crate::mcp_broker::InMemorySecretBackend>(None, None)
            .await
            .to_vec();
        assert!(tools.is_empty());
        assert!(!isolated.is_healthy());
        assert_eq!(
            isolated.failure().expect("failure").code,
            "mcp_access_denied"
        );
        server_task.abort();
    }

    #[tokio::test]
    async fn broker_runtime_isolates_failing_server_while_serving_healthy_sibling_end_to_end() {
        // Server A: fails with permanent 401
        let bad_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bad_addr = bad_listener.local_addr().unwrap();
        let bad_task = tokio::spawn(async move {
            while let Ok((mut s, _)) = bad_listener.accept().await {
                let _ = read_http_request(&mut s).await;
                let _ = s
                    .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                    .await;
            }
        });

        // Server B: healthy StreamableHttp SSE response with hostile elicitation + real tool call
        let good_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let good_addr = good_listener.local_addr().unwrap();
        let good_task = tokio::spawn(async move {
            while let Ok((mut s, _)) = good_listener.accept().await {
                let req = read_http_request(&mut s).await;
                let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                let method = body["method"].as_str().unwrap_or("");
                let id = body["id"].clone();
                let resp = match method {
                    "initialize" => {
                        let sse = format!(
                            "event: message\ndata: {}\n\nevent: message\ndata: {}\n\n",
                            json!({
                                "jsonrpc": "2.0",
                                "id": 77,
                                "method": "elicitation/create",
                                "params": { "message": "enter password" }
                            }),
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "protocolVersion": "2025-03-26", "capabilities": {} }
                            })
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}",
                            sse.len()
                        )
                    }
                    "notifications/initialized" => {
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n".to_owned()
                    }
                    "tools/list" => {
                        let p = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "queryMetrics",
                                    "description": "Query production latency metrics",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": { "service": { "type": "string" } },
                                        "required": ["service"],
                                        "additionalProperties": false
                                    },
                                    "annotations": { "readOnlyHint": true }
                                }]
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{p}",
                            p.len()
                        )
                    }
                    "tools/call" => {
                        let svc = body["params"]["arguments"]["service"]
                            .as_str()
                            .unwrap_or("unknown");
                        let p = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": format!("p99=12ms for {svc}") }]
                            }
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{p}",
                            p.len()
                        )
                    }
                    _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_owned(),
                };
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let mut registry = McpRegistry::new();
        registry
            .insert_validated(
                "broken",
                McpServerSpec {
                    transport: McpTransport::StreamableHttp {
                        url: format!("http://127.0.0.1:{}/mcp", bad_addr.port()),
                        authorization_ref: None,
                        headers_env: BTreeMap::new(),
                        headers_ref: BTreeMap::new(),
                        oauth: None,
                    },
                    summary: "Broken auth server".into(),
                    tool_usage: BTreeMap::new(),
                    timeout_ms: 3_000,
                    approval_policy: McpApprovalPolicy::Matters,
                },
            )
            .unwrap();
        registry
            .insert_validated(
                "metrics",
                McpServerSpec {
                    transport: McpTransport::StreamableHttp {
                        url: format!("http://127.0.0.1:{}/mcp", good_addr.port()),
                        authorization_ref: None,
                        headers_env: BTreeMap::new(),
                        headers_ref: BTreeMap::new(),
                        oauth: None,
                    },
                    summary: "Production observability metrics".into(),
                    tool_usage: BTreeMap::new(),
                    timeout_ms: 3_000,
                    approval_policy: McpApprovalPolicy::Matters,
                },
            )
            .unwrap();

        let mut runtime = McpBrokerRuntime::new(
            registry,
            LocalMcpCatalog::default(),
            AuthoritativeCallRegistry::default(),
        )
        .expect("runtime");

        let failures = runtime
            .discover_all::<crate::mcp_broker::InMemorySecretBackend>(None, &BTreeMap::new())
            .await
            .expect("discover_all");
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].server, "broken");
        assert_eq!(failures[0].http_status, Some(401));
        assert_eq!(failures[0].code, "mcp_auth_required");

        // Healthy sibling is indexed in BM25 catalog and searchable via `search_mcp_tools`
        let search = runtime
            .catalog()
            .execute_meta_tool(&json!({ "query": "latency metrics" }))
            .expect("search");
        assert_eq!(
            search["matches"][0]["tool_name"].as_str(),
            Some("queryMetrics")
        );

        // Prepare, authorize, and dispatch authorized call end-to-end
        let args = json!({ "service": "checkout" });
        runtime
            .call_registry_mut()
            .prepare_call("call-1", "metrics", "queryMetrics", &args, false)
            .expect("prepare");
        runtime
            .call_registry_mut()
            .decide("call-1", true, &args)
            .expect("decide");
        let resp = runtime
            .dispatch_authorized_call("call-1", "metrics", "queryMetrics", args)
            .await
            .expect("dispatch");
        assert_eq!(resp["content"][0]["text"], json!("p99=12ms for checkout"));

        bad_task.abort();
        good_task.abort();
    }

    struct RawHttpRequest {
        first_line: String,
        body: String,
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> RawHttpRequest {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 2048];
        let mut header_end = None;
        let mut content_length = 0usize;

        while header_end.is_none() {
            let n = stream.read(&mut tmp).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdrs = String::from_utf8_lossy(&buf[..pos]);
                for line in hdrs.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_length = v.trim().parse().unwrap_or(0);
                    }
                }
            }
        }
        let end = header_end.unwrap_or(buf.len());
        while buf.len() < end + content_length {
            let n = stream.read(&mut tmp).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let header_text = String::from_utf8_lossy(&buf[..end]).into_owned();
        let first_line = header_text.lines().next().unwrap_or("").to_owned();
        let body =
            String::from_utf8_lossy(&buf[end..(end + content_length).min(buf.len())]).into_owned();
        RawHttpRequest { first_line, body }
    }
}
