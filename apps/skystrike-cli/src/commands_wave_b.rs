//! Wave B CLI subcommands:
//! - `connect <host>` / `disconnect <host>` (all 7 coding-agent hosts)
//! - `skill install|uninstall|status` (SHA-256 manifest-verified `SKILL.md`)
//! - `credentials doctor|put|delete|inspect|migrate` (versioned DPAPI vault lifecycle)
//! - `doctor --json` (clean stdout JSON / stderr diagnostics split + typed `ExitStatusCode`)

use std::io::{self, Read};
use std::path::{Path, PathBuf};

#[cfg(any(not(windows), feature = "portable-backend"))]
use crate::portable_backend as skystrike_win;
use serde_json::{Value, json};
use skystrike_core::connect::{
    ConnectError, HostClient, SkillTarget, connect, connect_at_path, detect_home_dir, disconnect,
    disconnect_at_path, embedded_skill_sha256, install_skill, skill_status, uninstall_skill,
};
use skystrike_core::file_ops::MAX_FILE_READ_BYTES;
use skystrike_core::mcp_server::{
    MAX_QUEUED_BASE64_BYTES, PRIMARY_TOOL_NAMES, PROTOCOL_LEGACY, PROTOCOL_MODERN,
};
use skystrike_core::region_guard::BoundariesConfig;
use skystrike_providers::mcp_broker::{
    CredentialConsumerIndex, CredentialRef, DpapiVaultBackend, GenerationState, LocalMcpCatalog,
    McpRegistry, SEARCH_MCP_TOOLS_NAME, SecretAuditor, SecretBackend, SecretMigrator,
    VaultLifecycleError, VaultStore, is_oauth_loopback_host,
};
use skystrike_providers::model_proxy::{ProxyDialect, redact_string};
use skystrike_providers::shell_driver::{
    DEFAULT_MCP_SERVER_NAME, ShellKind, scan_all_host_mcp_configs,
};
use skystrike_voice::{
    local_bridge::detect_local_gpu_adapters, wasapi::enumerate_wasapi_endpoints,
};
use skystrike_win::browser_pool::discover_chromium_binaries;
use skystrike_win::contained_process::{ProcessIdentity, TrustedExe};
use skystrike_win::ff_win_displays::list_displays;
use skystrike_win::input::check_uipi_for_hwnd;
use skystrike_win::uia_worker::capture_foreground_window;

use crate::exit_code::{CliOutputSink, ExitStatusCode};

// ============================================================================
// Helpers: Default Vault Root & Error -> ExitStatusCode Mapping
// ============================================================================

/// Returns SkyStrike's default per-user DPAPI vault root (`%APPDATA%\PWDS\SkyStrike\vault`).
pub fn default_vault_dir() -> PathBuf {
    if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(appdata)
            .join("PWDS")
            .join("SkyStrike")
            .join("vault");
    }
    if let Some(home) = detect_home_dir() {
        return home.join(".skystrike").join("vault");
    }
    std::env::temp_dir().join("skystrike-vault")
}

fn connect_error_to_exit(err: &ConnectError) -> ExitStatusCode {
    match err {
        ConnectError::UnknownHost(_) | ConnectError::InvalidPath(_) => ExitStatusCode::Usage,
        ConnectError::SymlinkRefused { .. }
        | ConnectError::HardlinkRefused { .. }
        | ConnectError::NotRegularFile { .. }
        | ConnectError::SkillModifiedLocally { .. }
        | ConnectError::UnmanagedExistingSkill { .. } => ExitStatusCode::Blocked,
        ConnectError::InvalidConfigFormat(_) | ConnectError::CorruptSkillManifest { .. } => {
            ExitStatusCode::Config
        }
        ConnectError::HomeUnavailable => ExitStatusCode::Unavailable,
        ConnectError::Io { .. } => ExitStatusCode::Runtime,
    }
}

fn vault_error_to_exit(err: &VaultLifecycleError) -> ExitStatusCode {
    match err {
        VaultLifecycleError::ConsumerStillActive { .. }
        | VaultLifecycleError::AccessDenied(_)
        | VaultLifecycleError::PolicyRejected(_) => ExitStatusCode::Blocked,
        VaultLifecycleError::BackendUnavailable(_) | VaultLifecycleError::Unsupported(_) => {
            ExitStatusCode::Unavailable
        }
        VaultLifecycleError::Corrupt(_) | VaultLifecycleError::Conflict(_) => {
            ExitStatusCode::Config
        }
        VaultLifecycleError::Missing(_) => ExitStatusCode::Runtime,
    }
}

// ============================================================================
// `connect` / `disconnect`
// ============================================================================

pub fn run_connect(
    host_name: &str,
    binary: Option<&Path>,
    config_override: Option<&Path>,
    json_mode: bool,
) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let host = match host_name.parse::<HostClient>() {
        Ok(h) => h,
        Err(e) => {
            sink.diag(&e.to_string());
            return ExitStatusCode::Usage;
        }
    };
    let bin = match binary {
        Some(p) => p.to_path_buf(),
        None => match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                sink.diag(&format!("could not determine executable path: {e}"));
                return ExitStatusCode::Runtime;
            }
        },
    };
    let res = match config_override {
        Some(cfg) => {
            let Some(bin_str) = bin.to_str() else {
                sink.diag("binary path must be valid UTF-8");
                return ExitStatusCode::Usage;
            };
            connect_at_path(host, bin_str, cfg)
        }
        None => connect(host, &bin, None),
    };
    match res {
        Ok(report) => {
            let payload = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
            let _ = sink.emit(&payload, || {
                format!(
                    "connect {}: {:?} ({})",
                    report.host.cli_name(),
                    report.outcome,
                    report.config_path.display()
                )
            });
            ExitStatusCode::Ok
        }
        Err(e) => {
            sink.diag(&e.to_string());
            connect_error_to_exit(&e)
        }
    }
}

pub fn run_disconnect(
    host_name: &str,
    binary: Option<&Path>,
    config_override: Option<&Path>,
    json_mode: bool,
) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let host = match host_name.parse::<HostClient>() {
        Ok(h) => h,
        Err(e) => {
            sink.diag(&e.to_string());
            return ExitStatusCode::Usage;
        }
    };
    let res = match config_override {
        Some(cfg) => {
            let owned_exe = match binary {
                Some(p) => p.to_path_buf(),
                None => match std::env::current_exe() {
                    Ok(p) => p,
                    Err(e) => {
                        sink.diag(&format!("could not determine executable path: {e}"));
                        return ExitStatusCode::Runtime;
                    }
                },
            };
            let Some(bin_str) = owned_exe.to_str() else {
                sink.diag("binary path must be valid UTF-8");
                return ExitStatusCode::Usage;
            };
            disconnect_at_path(host, bin_str, cfg)
        }
        None => disconnect(host, binary, None),
    };
    match res {
        Ok(report) => {
            let payload = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
            let _ = sink.emit(&payload, || {
                format!(
                    "disconnect {}: {:?} ({})",
                    report.host.cli_name(),
                    report.outcome,
                    report.config_path.display()
                )
            });
            ExitStatusCode::Ok
        }
        Err(e) => {
            sink.diag(&e.to_string());
            connect_error_to_exit(&e)
        }
    }
}

// ============================================================================
// `skill install | uninstall | status`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillAction {
    Install,
    Uninstall,
    Status,
}

fn resolve_skill_dirs(
    action: SkillAction,
    host: Option<&str>,
    all: bool,
    shared: bool,
    dir: Option<&Path>,
) -> Result<Vec<(String, PathBuf)>, (String, ExitStatusCode)> {
    if let Some(custom) = dir {
        return Ok(vec![("custom".to_owned(), custom.to_path_buf())]);
    }
    let home = detect_home_dir().ok_or_else(|| {
        (
            "home directory unavailable".to_owned(),
            ExitStatusCode::Unavailable,
        )
    })?;

    if let Some(h_str) = host {
        let h = h_str
            .parse::<HostClient>()
            .map_err(|e| (e.to_string(), ExitStatusCode::Usage))?;
        return Ok(vec![(
            h.cli_name().to_owned(),
            SkillTarget::Host(h).resolve_dir(&home),
        )]);
    }

    if all || (action == SkillAction::Status && !shared) {
        let mut dirs = Vec::with_capacity(8);
        dirs.push((
            "shared".to_owned(),
            SkillTarget::SharedAgents.resolve_dir(&home),
        ));
        for h in HostClient::all() {
            dirs.push((
                h.cli_name().to_owned(),
                SkillTarget::Host(*h).resolve_dir(&home),
            ));
        }
        return Ok(dirs);
    }

    Ok(vec![(
        "shared".to_owned(),
        SkillTarget::SharedAgents.resolve_dir(&home),
    )])
}

pub fn run_skill(
    action: SkillAction,
    host: Option<&str>,
    all: bool,
    shared: bool,
    dir: Option<&Path>,
    force: bool,
    json_mode: bool,
) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let targets = match resolve_skill_dirs(action, host, all, shared, dir) {
        Ok(t) => t,
        Err((msg, code)) => {
            sink.diag(&msg);
            return code;
        }
    };

    let embedded_sha256 = embedded_skill_sha256();
    let mut results = Vec::with_capacity(targets.len());
    let mut worst_exit = ExitStatusCode::Ok;

    for (label, target_dir) in targets {
        match action {
            SkillAction::Install => match install_skill(&target_dir, force) {
                Ok(outcome) => {
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "outcome": outcome,
                        "embedded_sha256": embedded_sha256,
                    }));
                }
                Err(e) => {
                    sink.diag(&format!("{label}: {e}"));
                    worst_exit = connect_error_to_exit(&e);
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "error": e.to_string(),
                    }));
                }
            },
            SkillAction::Uninstall => match uninstall_skill(&target_dir, force) {
                Ok(outcome) => {
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "outcome": outcome,
                    }));
                }
                Err(e) => {
                    sink.diag(&format!("{label}: {e}"));
                    worst_exit = connect_error_to_exit(&e);
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "error": e.to_string(),
                    }));
                }
            },
            SkillAction::Status => match skill_status(&target_dir) {
                Ok(status) => {
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "status": status,
                    }));
                }
                Err(e) => {
                    sink.diag(&format!("{label}: {e}"));
                    worst_exit = connect_error_to_exit(&e);
                    results.push(json!({
                        "target": label,
                        "dir": target_dir,
                        "error": e.to_string(),
                    }));
                }
            },
        }
    }

    let payload = json!({
        "embedded_sha256": embedded_sha256,
        "targets": results,
    });
    let _ = sink.emit(&payload, || serde_json::to_string_pretty(&payload).unwrap());
    worst_exit
}

// ============================================================================
// `credentials doctor | put | delete | inspect | migrate`
// ============================================================================

/// Opens a live DPAPI-backed [`VaultStore`] at `vault_dir` (or the default per-user path).
pub fn open_live_vault(
    vault_dir: Option<&Path>,
) -> Result<VaultStore<DpapiVaultBackend>, VaultLifecycleError> {
    let root = vault_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_vault_dir);
    let backend = DpapiVaultBackend::new(root.join("dpapi-overflow"));
    VaultStore::open_or_init(&root, backend)
}

pub fn run_credentials_doctor<B: SecretBackend>(
    vault: &VaultStore<B>,
    json_mode: bool,
) -> (Value, ExitStatusCode) {
    let sink = CliOutputSink::new(json_mode);
    let probe_res = vault.probe();
    let records = vault.journal().list();

    let (staging, verified, deleted, journal_err) = match records {
        Ok(list) => {
            let s = list
                .iter()
                .filter(|r| r.state == GenerationState::Staging)
                .count();
            let v = list
                .iter()
                .filter(|r| r.state == GenerationState::Verified)
                .count();
            let d = list
                .iter()
                .filter(|r| r.state == GenerationState::Deleted)
                .count();
            (s, v, d, None)
        }
        Err(e) => (0, 0, 0, Some(e.to_string())),
    };

    let (probe_ok, probe_error, exit_code) = match probe_res {
        Ok(()) => (true, None, ExitStatusCode::Ok),
        Err(e) => {
            let code = vault_error_to_exit(&e);
            (false, Some(e.to_string()), code)
        }
    };

    let report = json!({
        "status": if probe_ok && journal_err.is_none() { "healthy" } else { "degraded" },
        "backend": vault.config().backend,
        "namespace": vault.namespace(),
        "vault_root": vault.root(),
        "probe_ok": probe_ok,
        "probe_error": probe_error,
        "generations": {
            "staging": staging,
            "verified": verified,
            "deleted": deleted,
        },
        "journal_error": journal_err,
    });
    let _ = sink.emit(&report, || {
        format!(
            "vault backend={} namespace={} probe_ok={} generations(staging={}, verified={}, deleted={})",
            vault.config().backend,
            vault.namespace(),
            probe_ok,
            staging,
            verified,
            deleted
        )
    });
    (report, exit_code)
}

pub fn run_credentials_put_bytes<B: SecretBackend>(
    vault: &VaultStore<B>,
    family: &str,
    resource: &str,
    mut secret_bytes: Vec<u8>,
    json_mode: bool,
) -> (Value, ExitStatusCode) {
    let sink = CliOutputSink::new(json_mode);
    // Trim a single trailing CR/LF from piped stdin without touching internal bytes.
    while matches!(secret_bytes.last(), Some(b'\n' | b'\r')) {
        secret_bytes.pop();
    }
    let res = vault.put(family, resource, &secret_bytes);
    // Wipe temporary secret buffer immediately.
    secret_bytes.fill(0);
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);

    match res {
        Ok(reference) => {
            let payload = json!({
                "status": "stored",
                "reference": reference.as_str(),
                "family": reference.family(),
                "namespace": reference.namespace(),
                "generation": reference.generation(),
            });
            let _ = sink.emit(&payload, || reference.as_str().to_owned());
            (payload, ExitStatusCode::Ok)
        }
        Err(e) => {
            sink.diag(&e.to_string());
            let code = vault_error_to_exit(&e);
            (json!({"status": "error", "error": e.to_string()}), code)
        }
    }
}

pub fn run_credentials_put_stdin(
    vault_dir: Option<&Path>,
    family: &str,
    resource: &str,
    json_mode: bool,
) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let vault = match open_live_vault(vault_dir) {
        Ok(v) => v,
        Err(e) => {
            sink.diag(&e.to_string());
            return vault_error_to_exit(&e);
        }
    };
    let mut buf = Vec::new();
    if let Err(e) = io::stdin()
        .take((skystrike_providers::mcp_broker::MAX_VAULT_SECRET_BYTES as u64) + 1)
        .read_to_end(&mut buf)
    {
        sink.diag(&format!("failed to read secret from stdin: {e}"));
        return ExitStatusCode::Runtime;
    }
    let (_, code) = run_credentials_put_bytes(&vault, family, resource, buf, json_mode);
    code
}

pub fn run_credentials_delete<B: SecretBackend>(
    vault: &VaultStore<B>,
    reference_str: &str,
    extra_scan_roots: &[PathBuf],
    json_mode: bool,
) -> (Value, ExitStatusCode) {
    let sink = CliOutputSink::new(json_mode);
    let reference = match CredentialRef::parse(reference_str) {
        Ok(r) => r,
        Err(e) => {
            sink.diag(&e.to_string());
            return (
                json!({"status": "error", "error": e.to_string()}),
                ExitStatusCode::Usage,
            );
        }
    };
    let mut consumers = CredentialConsumerIndex::new();
    for root in extra_scan_roots {
        consumers.add_scan_root(root.clone());
    }
    match vault.delete_guarded(&reference, &consumers) {
        Ok(()) => {
            let payload = json!({
                "status": "deleted",
                "reference": reference.as_str(),
            });
            let _ = sink.emit(&payload, || format!("deleted {}", reference.as_str()));
            (payload, ExitStatusCode::Ok)
        }
        Err(e) => {
            sink.diag(&e.to_string());
            let code = vault_error_to_exit(&e);
            (json!({"status": "error", "error": e.to_string()}), code)
        }
    }
}

pub fn run_credentials_inspect(path: &Path, json_mode: bool) -> (Value, ExitStatusCode) {
    let sink = CliOutputSink::new(json_mode);
    let report = SecretAuditor::audit_file(path);
    let payload = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
    let code = match report.status {
        skystrike_providers::mcp_broker::AuditFindingKind::UnsafeLink => ExitStatusCode::Blocked,
        skystrike_providers::mcp_broker::AuditFindingKind::Corrupt => ExitStatusCode::Config,
        skystrike_providers::mcp_broker::AuditFindingKind::InspectionDenied => {
            ExitStatusCode::Runtime
        }
        _ => ExitStatusCode::Ok,
    };
    let _ = sink.emit(&payload, || {
        format!(
            "{}: {:?} (inline_literals={}, references={})",
            report.path.display(),
            report.status,
            report.inline_literals.len(),
            report.references.len()
        )
    });
    (payload, code)
}

pub fn run_credentials_migrate<B: SecretBackend>(
    vault: &VaultStore<B>,
    path: &Path,
    family: &str,
    json_mode: bool,
) -> (Value, ExitStatusCode) {
    let sink = CliOutputSink::new(json_mode);
    match SecretMigrator::migrate_json_file(vault, path, family) {
        Ok(report) => {
            let payload = json!({
                "status": if report.changed { "migrated" } else { "unchanged" },
                "path": path,
                "changed": report.changed,
                "backup_ref": report.backup_ref.as_ref().map(CredentialRef::as_str),
                "migrated_refs": report
                    .migrated_refs
                    .iter()
                    .map(CredentialRef::as_str)
                    .collect::<Vec<_>>(),
            });
            let _ = sink.emit(&payload, || {
                format!(
                    "migrate {}: changed={} migrated_refs={}",
                    path.display(),
                    report.changed,
                    report.migrated_refs.len()
                )
            });
            (payload, ExitStatusCode::Ok)
        }
        Err(e) => {
            sink.diag(&e.to_string());
            let code = vault_error_to_exit(&e);
            (json!({"status": "error", "error": e.to_string()}), code)
        }
    }
}

// ============================================================================
// `doctor [--json]` (Clean Stdout JSON / Stderr Diagnostics + ExitStatusCode)
// ============================================================================

/// Builds the full Wave A + Wave B live readiness report without printing anything to stdout.
pub fn build_doctor_report(vault_dir: Option<&Path>) -> (Value, ExitStatusCode) {
    let gpus = detect_local_gpu_adapters();
    let displays = list_displays().unwrap_or_default();
    let wasapi = enumerate_wasapi_endpoints().unwrap_or_default();
    let fg_hwnd = capture_foreground_window(std::process::id()).map(|t| t.hwnd);
    let uipi = check_uipi_for_hwnd(fg_hwnd);
    let self_identity = ProcessIdentity::query_pid(std::process::id()).ok();
    let system32 = TrustedExe::system32_dir().ok();
    let powershell_path = system32
        .as_ref()
        .map(|s| s.join(r"WindowsPowerShell\v1.0\powershell.exe"))
        .filter(|p| p.is_file())
        .or_else(|| {
            #[cfg(windows)]
            {
                std::env::var_os("SystemRoot")
                    .map(|r| {
                        PathBuf::from(r).join(r"System32\WindowsPowerShell\v1.0\powershell.exe")
                    })
                    .filter(|p| p.is_file())
            }
            #[cfg(not(windows))]
            {
                ["/bin/sh", "/usr/bin/sh"]
                    .into_iter()
                    .map(PathBuf::from)
                    .find(|p| p.is_file())
            }
        });
    let browsers = discover_chromium_binaries();
    let boundaries = BoundariesConfig::default();

    // Ambient MCP isolation scan across all 7 coding-agent hosts (read-only).
    let ambient_hosts = detect_home_dir().and_then(|home| {
        scan_all_host_mcp_configs(&home, DEFAULT_MCP_SERVER_NAME)
            .ok()
            .map(|findings| {
                findings
                    .into_iter()
                    .map(|f| {
                        json!({
                            "format": format!("{:?}", f.format),
                            "server_name": f.server_name,
                            "path": f.path,
                            "status": format!("{:?}", f.status),
                        })
                    })
                    .collect::<Vec<_>>()
            })
    });

    // Live DPAPI vault probe + generation journal summary.
    let (vault_ok, vault_section) = match open_live_vault(vault_dir) {
        Ok(vault) => {
            let probe_res = vault.probe();
            let gen_count = vault.journal().list().map(|v| v.len()).unwrap_or(0);
            let ok = probe_res.is_ok();
            (
                ok,
                json!({
                    "ready": ok,
                    "backend": vault.config().backend,
                    "namespace": vault.namespace(),
                    "vault_root": vault.root(),
                    "generation_records": gen_count,
                    "error": probe_res.err().map(|e| e.to_string()),
                }),
            )
        }
        Err(e) => (
            false,
            json!({
                "ready": false,
                "error": e.to_string(),
            }),
        ),
    };

    // Outbound MCP broker + BM25 catalog + CliModelProxy redaction self-check.
    let registry_path = default_vault_dir()
        .with_file_name("connections")
        .join("mcp.json");
    let registered = if registry_path.exists() {
        super::read_verified_release_bytes(&registry_path)
            .ok()
            .and_then(|buf| serde_json::from_slice::<McpRegistry>(&buf).ok())
            .filter(|r| r.validate_all().is_ok())
            .map(|r| r.servers.len())
    } else {
        Some(0)
    };
    let catalog = LocalMcpCatalog::default();
    let redaction_probe =
        redact_string("Authorization: Bearer sk-live-secret-token-1234567890", &[]);
    let redaction_ok = !redaction_probe.contains("sk-live-secret-token-1234567890");

    let all_healthy = vault_ok && powershell_path.is_some() && redaction_ok;
    let exit_code = if all_healthy {
        ExitStatusCode::Ok
    } else {
        ExitStatusCode::Unavailable
    };

    let exit_code_contract: serde_json::Map<String, Value> = ExitStatusCode::ALL
        .iter()
        .map(|(code, name)| ((*name).to_owned(), json!(code.as_i32())))
        .collect();

    let report = json!({
        "status": if all_healthy { "ok" } else { "degraded" },
        "exit_code": exit_code.as_i32(),
        "exit_codes": exit_code_contract,
        "version": env!("CARGO_PKG_VERSION"),
        "os_and_safety": {
            "gpu_count": gpus.len(),
            "display_count": displays.len(),
            "wasapi_endpoint_count": wasapi.len(),
            "system32_dir": system32,
            "process_identity": self_identity,
            "protect_password_managers": boundaries.protect_password_managers,
            "uipi": uipi.map(|u| json!({
                "caller_rid": format!("0x{:04X}", u.caller_rid),
                "target_rid": format!("0x{:04X}", u.target_rid),
                "allowed": u.allowed,
            })),
        },
        "inbound_mcp": {
            "protocols": [PROTOCOL_LEGACY, PROTOCOL_MODERN],
            "tools": PRIMARY_TOOL_NAMES,
            "tool_count": PRIMARY_TOOL_NAMES.len(),
            "base64_budget_bytes": MAX_QUEUED_BASE64_BYTES,
            "embedded_skill_sha256": embedded_skill_sha256(),
            "supported_hosts": HostClient::all().iter().map(|h| h.cli_name()).collect::<Vec<_>>(),
            "ambient_host_scan": ambient_hosts,
        },
        "controllers": {
            "conpty_powershell": powershell_path,
            "file_ops_max_read_bytes": MAX_FILE_READ_BYTES,
            "discovered_browsers": browsers.iter().map(|b| json!({
                "kind": b.kind,
                "executable": b.executable,
                "source": b.source,
            })).collect::<Vec<_>>(),
        },
        "outbound_mcp_and_vault": {
            "vault": vault_section,
            "registered_servers": registered,
            "bm25_search_meta_tool": SEARCH_MCP_TOOLS_NAME,
            "catalog_tool_count": catalog.tool_count(),
            "oauth_pkce_s256": is_oauth_loopback_host("127.0.0.1"),
        },
        "model_proxy_and_shell": {
            "supported_dialects": [
                ProxyDialect::OpenAiChat,
                ProxyDialect::OpenAiResponses,
                ProxyDialect::AnthropicMessages,
            ],
            "audit_redaction_verified": redaction_ok,
            "builtin_shells": [
                ShellKind::Claude,
                ShellKind::Codex,
                ShellKind::Agy,
                ShellKind::OpenCode,
                ShellKind::Gemini,
                ShellKind::Cursor,
                ShellKind::Copilot,
            ],
        },
        "wave_c_intelligence": crate::commands_wave_c::wave_c_doctor_section(vault_dir),
        "wave_d_platform_voice_hud": crate::commands_wave_d::wave_d_doctor_section(),
    });

    (report, exit_code)
}

pub fn run_doctor(vault_dir: Option<&Path>, json_mode: bool) -> ExitStatusCode {
    let sink = CliOutputSink::new(json_mode);
    let (report, exit_code) = build_doctor_report(vault_dir);
    if !json_mode {
        sink.diag("SkyStrike v0.5.0 Wave B diagnostic check complete");
    }
    let _ = sink.emit(&report, || {
        format!(
            "SkyStrike doctor: status={} exit_code={} displays={} gpus={} browsers={} vault_ready={}",
            report["status"].as_str().unwrap_or("unknown"),
            exit_code.as_i32(),
            report["os_and_safety"]["display_count"],
            report["os_and_safety"]["gpu_count"],
            report["controllers"]["discovered_browsers"]
                .as_array()
                .map_or(0, Vec::len),
            report["outbound_mcp_and_vault"]["vault"]["ready"],
        )
    });
    exit_code
}

#[cfg(test)]
mod tests {
    use super::*;
    use skystrike_providers::mcp_broker::InMemorySecretBackend;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "skystrike_cli_wave_b_{tag}_{}_{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn connect_and_disconnect_roundtrip_all_7_hosts() {
        let scratch = ScratchDir::new("connect");
        let fake_bin = scratch.0.join("skystrike-cli.exe");
        std::fs::write(&fake_bin, b"stub").unwrap();

        for host in HostClient::all() {
            let ext = if host == &HostClient::Codex {
                "toml"
            } else {
                "json"
            };
            let cfg_path = scratch.0.join(format!("{}.{ext}", host.cli_name()));
            assert_eq!(
                run_connect(host.cli_name(), Some(&fake_bin), Some(&cfg_path), true),
                ExitStatusCode::Ok
            );
            let written = std::fs::read_to_string(&cfg_path).unwrap();
            assert!(written.contains("skystrike"), "missing entry for {host}");

            assert_eq!(
                run_disconnect(host.cli_name(), Some(&fake_bin), Some(&cfg_path), true),
                ExitStatusCode::Ok
            );
        }
    }

    #[test]
    fn skill_install_status_and_uninstall_roundtrip_and_local_edit_block() {
        let scratch = ScratchDir::new("skill");
        let dir = scratch.0.join("skill-target");

        assert_eq!(
            run_skill(
                SkillAction::Status,
                None,
                false,
                false,
                Some(&dir),
                false,
                true
            ),
            ExitStatusCode::Ok
        );
        assert_eq!(
            run_skill(
                SkillAction::Install,
                None,
                false,
                false,
                Some(&dir),
                false,
                true
            ),
            ExitStatusCode::Ok
        );
        assert!(dir.join("SKILL.md").is_file());
        assert!(dir.join(".skystrike-skill-manifest.json").is_file());

        // Local modification blocks uninstall without --force (ExitStatusCode::Blocked = 5).
        std::fs::write(dir.join("SKILL.md"), "# locally customized").unwrap();
        assert_eq!(
            run_skill(
                SkillAction::Uninstall,
                None,
                false,
                false,
                Some(&dir),
                false,
                true
            ),
            ExitStatusCode::Blocked
        );
        assert_eq!(
            run_skill(
                SkillAction::Uninstall,
                None,
                false,
                false,
                Some(&dir),
                true,
                true
            ),
            ExitStatusCode::Ok
        );
        assert!(!dir.join("SKILL.md").exists());
    }

    #[test]
    fn credentials_lifecycle_doctor_put_inspect_migrate_delete() {
        let scratch = ScratchDir::new("creds");
        let vault_root = scratch.0.join("vault");
        let vault = VaultStore::open_or_init(&vault_root, InMemorySecretBackend::new()).unwrap();

        let (doc_val, doc_code) = run_credentials_doctor(&vault, true);
        assert_eq!(doc_code, ExitStatusCode::Ok);
        assert_eq!(doc_val["probe_ok"], true);

        // Put secret via bytes (simulating stdin) -> returns sky1:... ref, never secret text.
        let (put_val, put_code) = run_credentials_put_bytes(
            &vault,
            "mcp-auth",
            "github",
            b"super-secret-token\r\n".to_vec(),
            true,
        );
        assert_eq!(put_code, ExitStatusCode::Ok);
        let cred_ref = put_val["reference"].as_str().unwrap().to_owned();
        assert!(cred_ref.starts_with("sky1:"));
        assert!(!put_val.to_string().contains("super-secret-token"));

        // Write a config file containing an inline secret literal -> inspect + migrate.
        let cfg_file = scratch.0.join("mcp.json");
        std::fs::write(
            &cfg_file,
            r#"{"servers":{"demo":{"api_key":"inline-secret-value"}}}"#,
        )
        .unwrap();
        let (insp_val, insp_code) = run_credentials_inspect(&cfg_file, true);
        assert_eq!(insp_code, ExitStatusCode::Ok);
        assert_eq!(insp_val["status"], "migration_required");

        let (mig_val, mig_code) = run_credentials_migrate(&vault, &cfg_file, "mcp-auth", true);
        assert_eq!(mig_code, ExitStatusCode::Ok);
        assert_eq!(mig_val["changed"], true);

        // Active migrated reference in cfg_file blocks guarded delete with ExitStatusCode::Blocked!
        let migrated_ref = mig_val["migrated_refs"][0].as_str().unwrap();
        let (_, del_blocked) =
            run_credentials_delete(&vault, migrated_ref, std::slice::from_ref(&scratch.0), true);
        assert_eq!(del_blocked, ExitStatusCode::Blocked);

        // Unused reference deletes cleanly.
        let (_, del_ok) =
            run_credentials_delete(&vault, &cred_ref, std::slice::from_ref(&scratch.0), true);
        assert_eq!(del_ok, ExitStatusCode::Ok);
    }

    #[test]
    fn doctor_json_is_valid_structured_json_with_wave_b_sections() {
        let scratch = ScratchDir::new("doctor");
        let (report, _code) = build_doctor_report(Some(&scratch.0.join("vault")));
        assert_eq!(report["inbound_mcp"]["tool_count"], 8);
        assert_eq!(
            report["outbound_mcp_and_vault"]["bm25_search_meta_tool"],
            "search_mcp_tools"
        );
        assert_eq!(
            report["model_proxy_and_shell"]["audit_redaction_verified"],
            true
        );
        let serialized = serde_json::to_string(&report).unwrap();
        let reparsed: Value = serde_json::from_str(&serialized).unwrap();
        assert_eq!(reparsed["inbound_mcp"]["protocols"][0], "2025-11-25");
        assert_eq!(reparsed["inbound_mcp"]["protocols"][1], "2026-07-28");
    }
}
