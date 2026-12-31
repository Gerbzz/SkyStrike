use super::{Win32SecurityOps, commands_wave_b::default_vault_dir, open_live_vault};
use clap::Subcommand;
use serde_json::{Value, json};
use skyproto::pipe::{
    ControlRequest, ControlResponse, DEFAULT_ATTACH_PIPE_NAME, OverlappedPipeClient,
};
use skystrike_core::{
    AgentMode,
    instant::{InstantContext, match_instant},
    ledger::{TaskStatus, TaskStore},
    memory_store::contains_sensitive_memory,
    safety::PermissionMode,
};
use skystrike_providers::mcp_broker::{
    CredentialRef, McpRegistry, McpServerSpec, McpTransport, SecretAuditor,
};
use std::{
    fs::File,
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    time::Duration,
};

type Output = Result<Value, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn storage(name: &str) -> Result<(PathBuf, File), String> {
    let dir = default_vault_dir().with_file_name(name);
    #[cfg(all(windows, not(feature = "portable-backend")))]
    Win32SecurityOps::create_private_dir(&dir).map_err(err)?;
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        Win32SecurityOps::reject_reparse_point(&dir).map_err(err)?;
        std::fs::create_dir_all(&dir).map_err(err)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).map_err(err)?;
        }
    }
    let path = dir.join("operator.lock");
    Win32SecurityOps::reject_reparse_point(&path).map_err(err)?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(err)?;
    lock.try_lock()
        .map_err(|_| "Another operator has a pending edit")?;
    Ok((dir, lock))
}

pub fn credentials(root: Option<&Path>, reference: Option<String>) -> Output {
    let vault = open_live_vault(root).map_err(err)?;
    if let Some(value) = reference {
        if std::io::stdout().is_terminal() {
            return Err("Redirect --raw to a trusted consumer".into());
        }
        let reference = CredentialRef::parse(&value).map_err(err)?;
        let secret = vault.read(&reference).map_err(err)?;
        std::io::stdout()
            .lock()
            .write_all(secret.as_bytes())
            .map_err(err)?;
        return Ok(Value::Null);
    }
    Ok(json!(vault.journal().list().map_err(err)?.into_iter().map(|r|json!({"reference":r.reference.as_str(),"state":r.state,"updated":r.updated_at_epoch_ms})).collect::<Vec<_>>()))
}

#[derive(Debug, Subcommand)]
pub enum Registry {
    /// Add a validated server spec. Secrets must be references.
    Add {
        name: String,
        #[arg(long)]
        spec: PathBuf,
    },
    List,
    Remove {
        name: String,
    },
    Check {
        name: String,
    },
    Audit,
    /// Connect only to the explicitly named server, paginate and rank its tools locally.
    Search {
        name: String,
        query: String,
    },
    /// Review a validated call. Repeat with its exact --approve digest to dispatch once.
    Call {
        name: String,
        tool: String,
        #[arg(long)]
        id: String,
        #[arg(long)]
        arguments: PathBuf,
        #[arg(long)]
        approve: Option<String>,
    },
    /// Initiate OAuth in a loopback listener using a public client and S256.
    Login {
        name: String,
        #[arg(long)]
        authorize_url: String,
        #[arg(long)]
        token_url: String,
    },
    /// Disconnect the active credential reference. No remote revocation is implied.
    Logout {
        name: String,
    },
}
async fn login(
    spec: &McpServerSpec,
    name: &str,
    authorize: &str,
    token: &str,
) -> Result<CredentialRef, String> {
    use skystrike_providers::mcp_broker::oauth::*;
    let (resource, cfg) = match &spec.transport {
        McpTransport::StreamableHttp {
            url,
            oauth: Some(c),
            authorization_ref: None,
            ..
        }
        | McpTransport::LegacySse {
            url,
            oauth: Some(c),
            authorization_ref: None,
            ..
        } => (url, c),
        _ => return Err("Configure OAuth and detach any previous authorization first".into()),
    };
    let a = validate_oauth_authorize_url(authorize).map_err(err)?;
    let t = validate_oauth_authorize_url(token).map_err(err)?;
    if !same_origin(&a, &t) || a.query().is_some() || t.query().is_some() {
        return Err("Use same-origin authorization and token endpoints without parameters".into());
    }
    let client = cfg.client_id.as_deref().ok_or("Set the public client ID")?;
    let listener = OAuthLoopbackListener::bind_for_config(cfg)
        .await
        .map_err(err)?;
    let redirect = listener.redirect_uri();
    let pkce = PkceChallenge::generate().map_err(err)?;
    let state = OAuthState::generate().map_err(err)?;
    let link = build_authorization_url(
        authorize,
        client,
        &redirect,
        resource,
        &cfg.scopes,
        &pkce,
        &state,
    )
    .map_err(err)?;
    eprintln!("Open this authorization link locally\n{link}");
    let OAuthCallbackOutcome::Authorized(response) = listener
        .wait_for_callback(state.as_str(), Duration::from_secs(120))
        .await
        .map_err(|_| "OAuth callback failed")?
    else {
        return Err("Authorization declined".into());
    };
    if let Some(issuer) = response.iss
        && !same_origin(&a, &validate_oauth_authorize_url(&issuer).map_err(err)?)
    {
        return Err("Unexpected issuer".into());
    }
    let result = OAuthHttpClient::new(Duration::from_secs(15))
        .map_err(err)?
        .with_max_redirects(0)
        .exchange_authorization_code(token, client, &response.code, &redirect, &pkce, resource)
        .await
        .map_err(|_| "OAuth code exchange failed")?;
    result
        .save_to_vault(&open_live_vault(None).map_err(err)?, name, resource)
        .map_err(err)
}

use skystrike_providers::mcp_broker::Connections;

struct ReviewedCall<'a> {
    id: &'a str,
    arguments: &'a Path,
    approve: Option<&'a str>,
    receipts: PathBuf,
}
async fn search(
    registry: &McpRegistry,
    refs: &std::collections::BTreeMap<String, CredentialRef>,
    name: &str,
    query: &str,
    call: Option<ReviewedCall<'_>>,
) -> Output {
    use skystrike_providers::mcp_broker::{
        AuthoritativeCallRegistry, LocalMcpCatalog, McpBrokerRuntime, OAuthTokenSet,
    };
    use skystrike_providers::mcp_broker::{CallApprovalState, JsonlReceiptWriter};
    let mut previous = None;
    let mut writer = None;
    if let Some(c) = &call {
        if c.id.is_empty()
            || c.id.len() > 80
            || !c
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err("Invalid call id".into());
        }
        if skystrike_core::connect::ensure_safe_regular_file(&c.receipts)
            .map_err(err)?
            .is_some()
        {
            for row in JsonlReceiptWriter::verify_chain(&c.receipts)
                .map_err(err)?
                .into_iter()
                .filter(|r| r.call_id == c.id)
            {
                if row.state != CallApprovalState::Pending
                    || previous
                        .as_ref()
                        .is_some_and(|p| p != &row.canonical_digest)
                {
                    return Err("Consumed or conflicting call ID. Check the receipt before any further action.".into());
                }
                previous = Some(row.canonical_digest);
            }
        }
        writer = Some(JsonlReceiptWriter::open(&c.receipts).map_err(err)?);
    }
    let mut selected = McpRegistry::new();
    let spec = registry.get(name).ok_or("Unknown server")?.clone();
    let fingerprint = registry.server_fingerprint(name).map_err(err)?;
    let vault = open_live_vault(None).map_err(err)?;
    let mut headers = std::collections::BTreeMap::new();
    if spec.transport.has_oauth() {
        let key = refs
            .get(&fingerprint)
            .ok_or("Use mcp login for this server first")?;
        let token = OAuthTokenSet::load_from_vault(&vault, key)
            .map_err(|_| "Could not load OAuth credential")?;
        if token.is_expired(now() / 1000, 10) {
            return Err("Login expired".into());
        }
        headers.insert(
            name.to_owned(),
            token
                .authorization_header_value()
                .map_err(|_| "Invalid OAuth credential")?,
        );
    }
    selected.insert_validated(name, spec).map_err(err)?;
    let mut broker = McpBrokerRuntime::new(
        selected,
        LocalMcpCatalog::default(),
        AuthoritativeCallRegistry::new(writer),
    )
    .map_err(err)?;
    let failures = broker
        .discover_all(Some(&vault), &headers)
        .await
        .map_err(|_| "Catalog validation failed")?;
    if !failures.is_empty() {
        return Err("Server discovery failed. No tools invoked.".into());
    }
    if let Some(c) = call {
        let read = || -> Result<Value, String> {
            let mut bytes = Vec::new();
            skystrike_core::transfer::hash_copy(c.arguments, 1024 * 1024, &mut bytes)
                .map_err(err)?;
            let value = skystrike_providers::json_repair::parse_json_strict(
                std::str::from_utf8(&bytes).map_err(err)?,
            )
            .map_err(err)?;
            if !value.is_object() {
                return Err("Arguments must be a JSON object".into());
            }
            Ok(value)
        };
        let args = read()?;
        let prepared = broker
            .call_registry_mut()
            .prepare_call(c.id, name, query, &args, false)
            .map_err(|_| "Call failed schema or identity validation")?;
        let digest = prepared.canonical_digest;
        if previous.as_ref().is_some_and(|p| p != &digest) {
            return Err(
                "Server, arguments or schema changed. Review again with a fresh ID.".into(),
            );
        }
        let Some(approval) = c.approve else {
            return Ok(
                json!({"call_id":c.id,"server":name,"tool":query,"fingerprint":fingerprint,"arguments_digest":prepared.arguments_digest,"approval_digest":digest,"destructive":prepared.destructive_overwrite,"state":"needs_review"}),
            );
        };
        if previous.as_deref() != Some(approval) || approval != digest {
            return Err("Run a preview and review the exact call before approval".into());
        }
        broker
            .call_registry_mut()
            .decide(c.id, true, &read()?)
            .map_err(|_| "Call changed during review")?;
        let result = broker
            .dispatch_authorized_call(c.id, name, query, args)
            .await
            .map_err(|_| "Outcome unknown. Check the receipt. No automatic retry.")?;
        return Ok(json!({"call_id":c.id,"state":"completed","untrusted_result":result}));
    }
    let hits = broker.catalog().search(&[query], Some(name), 20);
    Ok(
        json!({"server":name,"tools":hits.into_iter().map(|h|json!({"name":h.tool_name,"score":h.score,"read_only_hint":h.read_only_hint})).collect::<Vec<_>>()}),
    )
}
pub fn registry(action: Registry) -> Output {
    let (dir, _guard) = storage("connections")?;
    let path = dir.join("mcp.json");
    let mut connections = if path.exists() {
        serde_json::from_slice::<Connections>(&super::read_verified_release_bytes(&path)?)
            .map_err(err)?
    } else {
        Connections::default()
    };
    let registry = &mut connections.registry;
    let refs = &mut connections.oauth_tokens;
    registry.validate_all().map_err(err)?;
    match action {
        Registry::Call {
            name,
            tool,
            id,
            arguments,
            approve,
        } => {
            let call = ReviewedCall {
                id: &id,
                arguments: &arguments,
                approve: approve.as_deref(),
                receipts: dir.join("receipts.jsonl"),
            };
            return tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(err)?
                .block_on(search(registry, refs, &name, &tool, Some(call)));
        }
        Registry::Search { name, query } => {
            return tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(err)?
                .block_on(search(registry, refs, &name, &query, None));
        }
        Registry::List => return Ok(json!(registry.public_projection())),
        Registry::Check { name } => {
            return Ok(
                json!({"valid":true,"fingerprint":registry.server_fingerprint(&name).map_err(err)?,"network_tested":false}),
            );
        }
        Registry::Audit => {
            return Ok(
                json!({"network":registry.network_endpoints().map_err(err)?,"inline_findings":SecretAuditor::audit_file(&path).inline_literals.len()}),
            );
        }
        Registry::Add { name, spec } => {
            if registry.get(&name).is_some() {
                return Err("Server name already registered".into());
            }
            if !SecretAuditor::audit_file(&spec).inline_literals.is_empty() {
                return Err("Inline secrets are not accepted".into());
            }
            let server: McpServerSpec =
                serde_json::from_slice(&super::read_verified_release_bytes(&spec)?)
                    .map_err(|_| "Invalid server spec")?;
            registry.insert_validated(name, server).map_err(err)?;
        }
        Registry::Remove { name } => {
            refs.remove(&registry.server_fingerprint(&name).map_err(err)?);
            registry.remove(&name).ok_or("Unknown server")?;
        }
        Registry::Login {
            name,
            authorize_url,
            token_url,
        } => {
            let spec = registry.servers.get_mut(&name).ok_or("Unknown server")?;
            let reference = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(err)?
                .block_on(login(spec, &name, &authorize_url, &token_url))?;
            refs.insert(registry.server_fingerprint(&name).map_err(err)?, reference);
        }
        Registry::Logout { name } => {
            refs.remove(&registry.server_fingerprint(&name).map_err(err)?)
                .ok_or("No active OAuth reference")?;
        }
    }
    registry.validate_all().map_err(err)?;
    let public = registry.public_projection();
    let bytes = serde_json::to_vec_pretty(&connections).map_err(err)?;
    write_json(&path, &bytes)?;
    Ok(json!({"saved":true,"servers":public}))
}

fn write_json(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    #[cfg(all(windows, not(feature = "portable-backend")))]
    skystrike_win::private_fs::safe_atomic_write(path, bytes).map_err(err)?;
    #[cfg(any(not(windows), feature = "portable-backend"))]
    {
        let tmp = path.with_extension(format!("{}.part", now()));
        let mut out = File::create_new(&tmp).map_err(err)?;
        out.write_all(bytes)
            .and_then(|_| out.sync_all())
            .map_err(err)?;
        drop(out);
        std::fs::rename(tmp, path).map_err(err)?;
    }
    Ok(())
}
pub fn save_guardrail(action: super::GuardrailCommand) -> Output {
    use super::GuardrailCommand::*;
    use skystrike_providers::input_rail::{LocalRailProfile, RemoteRailConfig};
    let (dir, _lock) = storage("guardrail")?;
    let path = dir.join("local.json");
    Win32SecurityOps::reject_reparse_point(&path).map_err(err)?;
    let current = LocalRailProfile::read(&path).map_err(err)?;
    let saved = match action {
        Configure {
            remote_url,
            model,
            config_id,
        } => {
            let defaults = RemoteRailConfig::default();
            LocalRailProfile {
                enabled: current.is_some_and(|p| p.enabled),
                base_url: remote_url,
                model: model.unwrap_or(defaults.model),
                config_id: config_id.unwrap_or(defaults.config_id),
            }
        }
        Enable | Disable => {
            let mut saved = current.ok_or("Run guardrail configure first")?;
            saved.enabled = matches!(action, Enable);
            saved
        }
        _ => return Err("Unexpected configuration command".into()),
    };
    saved.config().map_err(err)?;
    let bytes = serde_json::to_vec_pretty(&saved).map_err(err)?;
    if bytes.len() > 8192 {
        return Err("Configuration too large".into());
    }
    write_json(&path, &bytes)?;
    Ok(
        json!({"saved":true,"enabled":saved.enabled,"environment_override":std::env::var_os("SKYSTRIKE_LOCAL_GUARDRAIL_URL").is_some(),"local_screening":true}),
    )
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Plan local tasks. Starting or updating one never injects keystrokes.
    Task {
        #[command(subcommand)]
        action: Task,
    },
    /// Open the interactive operator console attached to the live host.
    Tui {
        /// Print one plain dashboard frame and exit.
        #[arg(long)]
        once: bool,
        #[arg(long,value_parser=["text","json"])]
        output_format: Option<String>,
    },
    /// Query or operate the current local SkyStrike host.
    Services {
        #[command(subcommand)]
        action: Service,
    },
    /// Manage the local SkyStrike desktop host and inspect lifecycle events.
    Daemon {
        #[command(subcommand)]
        action: Service,
    },
}
#[derive(Debug, Subcommand)]
pub enum Service {
    /// Preview the native per-user install and removal steps without changing autostart.
    Plan,
    /// Register this binary as a per-user login service after reviewing services plan.
    Install {
        #[arg(long)]
        confirm_plan: String,
    },
    /// Remove only the managed login service after reviewing services plan.
    Uninstall {
        #[arg(long)]
        confirm_plan: String,
    },
    NativeStatus,
    Status,
    Start,
    Stop,
    Restart,
    Logs,
    Run,
}
#[derive(Debug, Subcommand)]
pub enum Task {
    List,
    Start {
        query: String,
    },
    Status {
        id: String,
    },
    Result {
        id: String,
    },
    Plan {
        id: String,
    },
    Events {
        id: String,
        #[arg(long, default_value_t = 0)]
        after: u64,
    },
    Pause {
        id: String,
    },
    Resume {
        id: String,
    },
    Stop {
        id: String,
    },
    Inject {
        id: String,
        text: String,
    },
    Feedback {
        id: String,
        text: String,
    },
    Respond {
        id: String,
        text: String,
    },
    Destroy {
        id: String,
    },
    Review {
        id: String,
    },
}
/// Windows has one owner-checked instance of the control pipe. A previous
/// client can still be draining while a new one arrives. Retry only the open,
/// before any bytes could have reached the server. Never resend a request.
pub(super) fn connect_host(pipe: &str) -> Result<OverlappedPipeClient, skyproto::ProtoError> {
    let mut opened = OverlappedPipeClient::connect(pipe);
    for delay in [2, 4, 8, 16, 32] {
        if opened.is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(delay));
        opened = OverlappedPipeClient::connect(pipe);
    }
    opened
}
pub(super) fn ipc(request: ControlRequest) -> Result<ControlResponse, String> {
    connect_host(DEFAULT_ATTACH_PIPE_NAME)
        .map_err(err)?
        .exchange(&request, 2000)
        .map_err(err)
}
pub fn health() -> Value {
    health_value(ipc(ControlRequest::Health))
}
fn health_value(reply: Result<ControlResponse, String>) -> Value {
    match reply {
        Ok(ControlResponse::Health {
            pid,
            state,
            mode,
            permission,
            protected,
            voice_ready,
            route,
            model_configured,
            verified,
            actions,
            turns,
            latency_ms,
        }) => {
            json!({"pid":pid,"health":state,"mode":mode,"permission":permission,"protected":protected,"voice_ready":voice_ready,
            "route":route,"model_configured":model_configured,"model_verified":verified,"recent_actions":actions,"recent_turns":turns,"latency_ms":latency_ms})
        }
        _ => json!({"health":"unavailable"}),
    }
}
pub fn model_evidence(route: super::ProviderRoute) -> Value {
    use super::ProviderRoute::*;
    let saved = super::saved_model();
    let selected = saved.route == Some(route);
    let installed = match route {
        AntigravityCli => {
            Some(skystrike_providers::antigravity::find_antigravity_binary().is_some())
        }
        ChatGptCodex => Some(std::env::var_os("PATH").is_some_and(|path| {
            std::env::split_paths(&path)
                .filter(|p| p.is_absolute())
                .any(|dir| {
                    ["codex.exe", "codex.cmd", "codex"]
                        .iter()
                        .any(|n| dir.join(n).is_file())
                })
        })),
        GeminiCli => Some(super::find_gemini_binary().is_some()),
        ClaudeCode => Some(super::find_claude_binary().is_some()),
        _ => None,
    };
    let host = health();
    let verified = host["route"] == route.id() && host["model_verified"] == true;
    let credential = if route.is_subscription() || route.is_local() {
        None
    } else {
        let scope = super::CredentialScope::new(
            route,
            selected.then_some(saved.base_url.as_deref()).flatten(),
            selected.then_some(saved.model_id.as_deref()).flatten(),
        );
        scope.map(|s| {
            s.read()
                .map(zeroize::Zeroizing::new)
                .is_some_and(|v| !v.is_empty())
        })
    };
    json!({"route":route.id(),"installed":installed,"credential_present":credential,"configured":selected&&saved.model_id.is_some(),
        "runtime_identity_verified":verified,"selected":selected,"inference":false,"quota_checked":false})
}
fn service_status(pipe: &str) -> Output {
    let Ok(mut channel) = connect_host(pipe) else {
        return Ok(json!({"state":"unavailable","health":"unavailable"}));
    };
    match channel.exchange(&ControlRequest::Status, 2000) {
        Ok(ControlResponse::StatusReport { state, paused }) => {
            let mut detail =
                health_value(channel.exchange(&ControlRequest::Health, 2000).map_err(err));
            detail["state"] = json!(state);
            detail["paused"] = json!(paused);
            Ok(detail)
        }
        Err(_) => Ok(json!({"state":"unavailable","health":"unavailable"})),
        _ => Err("Unexpected response".into()),
    }
}
fn service(action: Service) -> Output {
    if matches!(
        action,
        Service::Plan | Service::Install { .. } | Service::Uninstall { .. } | Service::NativeStatus
    ) {
        use skystrike_core::os_service::{
            NativeServiceBackend, ServiceBackend, ServiceSpec, UninstallMode,
        };
        let backend = NativeServiceBackend::current();
        let mut spec = ServiceSpec::new("skystrike", std::env::current_exe().map_err(err)?);
        spec.args = vec!["daemon".into(), "run".into()];
        let install = backend.plan_install(&spec).map_err(err)?;
        let remove = backend
            .plan_uninstall("skystrike", UninstallMode::SelfRemovalSafe)
            .map_err(err)?;
        let key = |plan: &skystrike_core::os_service::ServicePlan| {
            skystrike_core::ledger::json_codec::sha256_hex(
                &serde_json::to_vec(plan).expect("validated service plan"),
            )
        };
        let (add, del) = (key(&install), key(&remove));
        if matches!(action, Service::Plan) {
            return Ok(
                json!({"executed":false,"install":install,"remove":remove,"install_digest":add,"remove_digest":del}),
            );
        }
        if matches!(action, Service::NativeStatus) {
            return serde_json::to_value(backend.status("skystrike").map_err(err)?).map_err(err);
        }
        let (dir, _guard) = storage("managed-service")?;
        let receipt = dir.join("ownership.sha256");
        let exists = skystrike_core::connect::ensure_safe_regular_file(&receipt)
            .map_err(err)?
            .is_some();
        match action {
            Service::Install { confirm_plan } if confirm_plan == add && !exists => {
                for step in &install.steps {
                    if let skystrike_core::os_service::ServiceStep::WriteFile { path, .. } = step
                        && skystrike_core::connect::ensure_safe_regular_file(path)
                            .map_err(err)?
                            .is_some()
                    {
                        return Err("Existing service file found. No change made.".into());
                    }
                }
                if backend.status("skystrike").is_ok_and(|s| {
                    !matches!(
                        s.state,
                        skystrike_core::os_service::ServiceState::NotInstalled
                    )
                }) {
                    return Err("Service may already exist".into());
                }
                let status = backend.install(&spec).map_err(err)?;
                let mut f = File::create_new(receipt).map_err(err)?;
                f.write_all(add.as_bytes()).map_err(err)?;
                f.sync_all().map_err(err)?;
                return Ok(json!({"installed":true,"status":status}));
            }
            Service::Uninstall { confirm_plan }
                if confirm_plan == del
                    && exists
                    && std::fs::read_to_string(&receipt).map_err(err)? == add =>
            {
                if ipc(ControlRequest::Ping).is_ok() {
                    return Err("Stop the managed host before removal".into());
                }
                for step in &install.steps {
                    if let skystrike_core::os_service::ServiceStep::WriteFile {
                        path, contents, ..
                    } = step
                        && (skystrike_core::connect::ensure_safe_regular_file(path)
                            .map_err(err)?
                            .is_none()
                            || std::fs::read_to_string(path).map_err(err)? != *contents)
                    {
                        return Err("Service definition changed since installation".into());
                    }
                }
                backend
                    .uninstall("skystrike", UninstallMode::SelfRemovalSafe)
                    .map_err(err)?;
                std::fs::remove_file(receipt).map_err(err)?;
                return Ok(json!({"removed":true}));
            }
            _ => return Err("Missing ownership or plan mismatch. Review services plan.".into()),
        }
    }
    if matches!(action, Service::Logs) {
        let (dir, _g) = storage("host-events")?;
        return Ok(
            json!({"events":std::fs::read_to_string(dir.join("events.jsonl")).unwrap_or_default().lines().rev().take(100).filter_map(|l|serde_json::from_str::<Value>(l).ok()).collect::<Vec<_>>()}),
        );
    }
    if matches!(action, Service::Status) {
        return service_status(DEFAULT_ATTACH_PIPE_NAME);
    }
    let status = ipc(ControlRequest::Status);
    let (dir, _g) = storage("host-events")?;
    let log = dir.join("events.jsonl");
    Win32SecurityOps::reject_reparse_point(&log).map_err(err)?;
    let mut out = File::options()
        .create(true)
        .append(true)
        .open(log)
        .map_err(err)?;
    if matches!(action, Service::Stop | Service::Restart) {
        if !matches!(status,Ok(ControlResponse::StatusReport{ref state,..}) if state!="working") {
            return Err("Host busy or unreachable".into());
        }
        let mut channel = connect_host(DEFAULT_ATTACH_PIPE_NAME).map_err(err)?;
        #[cfg(all(windows, not(feature = "portable-backend")))]
        let process = {
            let ControlResponse::Pong { pid } =
                channel.exchange(&ControlRequest::Ping, 2000).map_err(err)?
            else {
                return Err("Unable to identify desktop host".into());
            };
            skystrike_win::contained_process::ProcessIdentity::query_pid(pid).map_err(err)?
        };
        if !matches!(channel.exchange(&ControlRequest::Status,2000).map_err(err)?,ControlResponse::StatusReport{ref state,..} if state!="working")
        {
            return Err("Host became busy".into());
        }
        if !matches!(
            channel
                .exchange(&ControlRequest::Shutdown, 2000)
                .map_err(err)?,
            ControlResponse::AckShutdown
        ) {
            return Err("Host did not acknowledge shutdown".into());
        }
        writeln!(
            out,
            "{}",
            json!({"time":now(),"event":"shutdown_acknowledged"})
        )
        .map_err(err)?;
        drop(channel);
        #[cfg(all(windows, not(feature = "portable-backend")))]
        {
            let deadline = std::time::Instant::now() + Duration::from_secs(6);
            while process.matches_live() {
                if std::time::Instant::now() >= deadline {
                    return Err("Host acknowledged shutdown but is still running".into());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        #[cfg(any(not(windows), feature = "portable-backend"))]
        std::thread::sleep(Duration::from_millis(600));
        if matches!(action, Service::Stop) {
            return Ok(json!({"shutdown_acknowledged":true}));
        }
    } else if status.is_ok() {
        return Err("SkyStrike is already running".into());
    }
    let binary = std::env::current_exe()
        .map_err(err)?
        .with_file_name(if cfg!(windows) {
            "skystrike.exe"
        } else {
            "skystrike"
        });
    Win32SecurityOps::reject_reparse_point(&binary).map_err(err)?;
    let endpoint = format!(
        r"\\.\pipe\skystrike-bootstrap-{}-{}",
        std::process::id(),
        now()
    );
    let mut bootstrap = skyproto::pipe::OverlappedPipeServer::create(&endpoint).map_err(err)?;
    #[cfg(windows)]
    let mut child =
        ::skystrike_win::contained_process::DesktopHost::start(&endpoint).map_err(err)?;
    #[cfg(not(windows))]
    let mut child = std::process::Command::new(binary)
        .env("SKYSTRIKE_BOOTSTRAP_PIPE", &endpoint)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(err)?;
    let pid = child.id();
    // This private server handle is non-inheritable. The child reconnects by name,
    // acknowledges its own PID, and must also answer on the normal attach channel.
    bootstrap
        .wait_for_client(8000)
        .map_err(|_| "Desktop bootstrap timed out")?;
    let hello = bootstrap.read_message(1000).map_err(err)?;
    if hello.len() < 5
        || u32::from_le_bytes(hello[..4].try_into().unwrap()) as usize != hello.len() - 4
        || !matches!(skyproto::pipe::decode_control_request(&hello[4..]),Ok(ControlRequest::CheckAccess{host_pid,drive:false}) if host_pid==pid)
    {
        return Err("Unexpected child identity during startup".into());
    }
    bootstrap
        .write_message(
            &skyproto::pipe::encode_control_response(&ControlResponse::Pong { pid })
                .map_err(err)?,
            1000,
        )
        .map_err(err)?;
    drop(bootstrap);
    for _ in 0..60 {
        if child.try_wait().map_err(err)?.is_some() {
            return Err("Host exited during startup".into());
        }
        if matches!(ipc(ControlRequest::Ping),Ok(ControlResponse::Pong{pid:actual}) if actual==pid)
        {
            writeln!(out, "{}", json!({"time":now(),"event":"started","pid":pid})).map_err(err)?;
            if matches!(action, Service::Run) {
                // Never hold the lifecycle lock while a supervisor waits on the child.
                drop(_g);
                let exit = child.wait().map_err(err)?;
                writeln!(
                    out,
                    "{}",
                    json!({"time":now(),"event":"exited","pid":pid,"code":exit.code()})
                )
                .map_err(err)?;
                return Ok(json!({"exit":exit.code()}));
            }
            return Ok(json!({"running":true,"pid":pid}));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err("Could not verify the new host. Check SkyStrike before retrying.".into())
}
pub fn run(command: Command, json_mode: bool) -> Output {
    match command {
        Command::Daemon { action } | Command::Services { action } => service(action),
        Command::Task { action } => task(action),
        Command::Tui {
            once,
            output_format,
        } => {
            let structured = json_mode || output_format.as_deref() == Some("json");
            if once && structured {
                return Ok(health());
            }
            if structured
                || (!once && (!std::io::stdin().is_terminal() || !std::io::stdout().is_terminal()))
            {
                return Err("Interactive terminal required. Try tui --once --json".into());
            }
            super::dashboard::run(once)?;
            Ok(Value::Null)
        }
    }
}

fn task(action: Task) -> Output {
    let (dir, _guard) = storage("operator-tasks")?;
    let mut store = TaskStore::open(&dir).map_err(err)?;
    let id = match &action {
        Task::List => {
            return Ok(json!(
                store
                    .list_tasks()
                    .into_iter()
                    .map(|r| json!({"id":r.task_id,"revision":r.revision,"status":r.status}))
                    .collect::<Vec<_>>()
            ));
        }
        Task::Start { query } => {
            if query.len() > 4096
                || query.chars().any(char::is_control)
                || contains_sensitive_memory(query)
            {
                return Err("Sensitive, multiline or oversized request rejected".into());
            }
            let id = format!("draft-{}-{}", now(), std::process::id());
            let row = store
                .create_task(&id, query, "sequential", now())
                .map_err(err)?;
            let row = store
                .edit_draft(
                    &id,
                    row.revision,
                    None,
                    TaskStatus::AwaitingInput,
                    "draft created",
                    now(),
                )
                .map_err(err)?;
            return Ok(
                json!({"id":id,"status":row.status,"executed":false,"next":format!("task review {id}")}),
            );
        }
        Task::Plan { id }
        | Task::Result { id }
        | Task::Status { id }
        | Task::Events { id, .. }
        | Task::Pause { id }
        | Task::Resume { id }
        | Task::Stop { id }
        | Task::Inject { id, .. }
        | Task::Feedback { id, .. }
        | Task::Respond { id, .. }
        | Task::Destroy { id }
        | Task::Review { id } => id.clone(),
    };
    let row = store.get_task(&id).cloned().ok_or("Unknown task")?;
    if row.status == TaskStatus::Running
        && matches!(
            action,
            Task::Pause { .. }
                | Task::Stop { .. }
                | Task::Inject { .. }
                | Task::Respond { .. }
                | Task::Feedback { .. }
        )
    {
        let pause = !matches!(action, Task::Stop { .. });
        drop((store, _guard));
        if !matches!(ipc(ControlRequest::InterruptTask{id:id.clone(),pause})?,ControlResponse::StatusReport{state,..} if state=="interrupt_requested")
        {
            return Err("Task is no longer running on this host".into());
        }
        for _ in 0..60 {
            std::thread::sleep(Duration::from_millis(25));
            if let Ok(status) = task(Task::Status { id: id.clone() })
                && status["status"] == if pause { "paused" } else { "stopped" }
            {
                return if matches!(action, Task::Pause { .. } | Task::Stop { .. }) {
                    Ok(status)
                } else {
                    task(action)
                };
            }
        }
        return Err("Interruption requested. Check task status before retrying.".into());
    }
    let (status, query, reason) = match action {
        Task::Events { after, .. } => return Ok(json!(store.events_after(&id, after))),
        Task::Status { .. } | Task::Result { .. } => {
            return Ok(
                json!({"id":id,"status":row.status,"revision":row.revision,"summary":row.final_summary,"executed_by_cli":false}),
            );
        }
        Task::Plan { .. } => {
            let cmd = match_instant(&row.query, &InstantContext::default())
                .ok_or("Needs interactive planning in SkyStrike")?;
            return Ok(json!(
                super::evaluate_commands([Ok(cmd)], Some(AgentMode::DryRun), PermissionMode::Auto)
                    .0
            ));
        }
        Task::Review { .. } => {
            if row.status != TaskStatus::AwaitingInput {
                return Err("Only active drafts can be offered".into());
            }
            if !matches!(ipc(ControlRequest::ReviewDraft{id:id.clone(),text:row.query})?,ControlResponse::StatusReport{state,..} if state=="draft_offered")
            {
                return Err("SkyStrike declined the draft".into());
            }
            (row.status, None, "draft offered to HUD")
        }
        Task::Destroy { .. } => {
            store.destroy_closed(&id).map_err(err)?;
            return Ok(json!({"destroyed":true}));
        }
        Task::Pause { .. } => (TaskStatus::Paused, None, "pause"),
        Task::Resume { .. } => (TaskStatus::AwaitingInput, None, "resume"),
        Task::Stop { .. } => (TaskStatus::Stopped, None, "stop"),
        Task::Inject { text, .. } => (row.status, Some(text), "replace draft"),
        Task::Respond { text, .. } | Task::Feedback { text, .. } => (
            row.status,
            Some(format!("{} {text}", row.query)),
            "append response",
        ),
        Task::List | Task::Start { .. } => unreachable!(),
    };
    if query
        .as_ref()
        .is_some_and(|q| q.chars().any(char::is_control))
    {
        return Err("Invalid characters".into());
    }
    let updated = store
        .edit_draft(&id, row.revision, query, status, reason, now())
        .map_err(err)?;
    Ok(json!({"id":id,"status":updated.status,"revision":updated.revision,"executed":false}))
}

#[cfg(windows)]
#[test]
fn health_and_status_share_one_verified_pipe_connection() {
    use skyproto::pipe::{OverlappedPipeServer, decode_control_request, encode_control_response};
    let pipe = format!(r"\\.\pipe\skystrike-health-{}", std::process::id());
    let mut server = OverlappedPipeServer::create(&pipe).unwrap();
    let client = std::thread::spawn(move || service_status(&pipe).unwrap());
    server.wait_for_client(2000).unwrap();
    for (expected, reply) in [
        (
            ControlRequest::Status,
            ControlResponse::StatusReport {
                state: "running".into(),
                paused: false,
            },
        ),
        (
            ControlRequest::Health,
            ControlResponse::Health {
                pid: 1234,
                state: "ready".into(),
                mode: "Guide".into(),
                permission: "RequestReview".into(),
                protected: false,
                voice_ready: false,
                route: None,
                model_configured: false,
                verified: false,
                turns: 0,
                actions: 0,
                latency_ms: 0,
            },
        ),
    ] {
        let m = server.read_message(2000).unwrap();
        assert_eq!(decode_control_request(&m[4..]).unwrap(), expected);
        server
            .write_message(&encode_control_response(&reply).unwrap(), 2000)
            .unwrap();
    }
    let status = client.join().unwrap();
    assert_eq!(status["pid"], 1234);
    assert_eq!(status["state"], "running");
    assert_eq!(status["health"], "ready");
    server.disconnect();
}
