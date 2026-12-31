//! Explicit single-turn relay. No account credentials, saved model or fallback chain.
//! Owner-supplied local endpoint. Do not infer a provider from a project config.
use serde_json::{Value, json};
use skystrike_core::authority::{ExecutionEpoch, ProposalOrigin, SurfaceBindingRef};
use skystrike_providers::{model_proxy::*, shell_driver::*};
use std::{io::Read, path::PathBuf, process::Stdio, sync::Arc, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug, clap::Args)]
pub struct Options {
    #[arg(long,value_parser=["codex","claude"])]
    client: String,
    #[arg(long,value_parser=clap::value_parser!(u16).range(1..))]
    port: u16,
    #[arg(long)]
    model: String,
    #[arg(long,default_value="chat",value_parser=["chat","responses","messages"])]
    wire: String,
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u64).range(1..=32))]
    max_requests: u64,
    /// Grant the temporary helper Guide-only access to an existing host.
    #[arg(long)]
    attach_guide: bool,
}
struct PrivateHome(PathBuf);
impl Drop for PrivateHome {
    fn drop(&mut self) {
        if self.0.parent() == Some(std::env::temp_dir().as_path())
            && self
                .0
                .file_name()
                .is_some_and(|v| v.to_string_lossy().starts_with("skystrike-relay-"))
        {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub fn run(opts: Options) -> Result<Value, String> {
    let mut prompt = String::new();
    std::io::stdin()
        .take(65537)
        .read_to_string(&mut prompt)
        .map_err(err)?;
    if prompt.trim().is_empty()
        || prompt.len() > 65536
        || opts.model.len() > 128
        || !opts
            .model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-:/".contains(&b))
    {
        return Err("Expected a model name and a prompt on stdin (1–65536 bytes)".into());
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(err)?
        .block_on(start(opts, prompt))
}
async fn start(opts: Options, prompt: String) -> Result<Value, String> {
    let (wire, dialect) = match opts.wire.as_str() {
        "messages" => (
            RelayWireDialect::AnthropicMessages,
            ProxyDialect::AnthropicMessages,
        ),
        "responses" => (
            RelayWireDialect::OpenAiResponses,
            ProxyDialect::OpenAiResponses,
        ),
        _ => (RelayWireDialect::OpenAiChat, ProxyDialect::OpenAiChat),
    };
    let kind = if opts.client == "codex" {
        ShellKind::Codex
    } else {
        ShellKind::Claude
    };
    let plan = ValidatedRelayPlan::new(
        kind,
        wire,
        opts.model,
        format!("http://127.0.0.1:{}", opts.port),
        false,
    )
    .map_err(err)?;
    let nonce = EphemeralToken::generate();
    let id = nonce.as_str()[..24].to_string();
    let dir = std::env::temp_dir().join(format!("skystrike-relay-{id}"));
    std::fs::create_dir(&dir).map_err(err)?;
    let home = PrivateHome(dir);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&home.0, std::fs::Permissions::from_mode(0o700)).map_err(err)?;
    }
    let mcp = if opts.attach_guide {
        let health = crate::operators::health();
        if health["mode"] != "Guide" || health["health"] != "ready" {
            return Err("Guide attachment needs an idle host in Guide mode".into());
        }
        Some(McpBinding::new(
            std::env::current_exe().map_err(err)?,
            PathBuf::from(skyproto::pipe::DEFAULT_ATTACH_PIPE_NAME),
            nonce.as_str(),
            &id,
            &id,
        ))
    } else {
        None
    };
    let run = ShellRun {
        profile: ShellProfileId("relay".into()),
        origin: ProposalOrigin {
            session_id: id.clone(),
            epoch: ExecutionEpoch(1),
            generation_id: 1,
            turn_id: 1,
        },
        surface: SurfaceBindingRef {
            surface_id: 1,
            binding_generation: 1,
        },
        run_id: id,
        end_turn: Arc::default(),
        cwd: home.0.clone(),
        prompt,
        resume: None,
        mcp,
        home_override: Some(home.0.clone()),
        temp_dir_override: Some(home.0.clone()),
        env_override: None,
        permission_verifier: None,
        bound_client_scope: None,
    };
    let mut profile = ShellProfile::builtin(kind, opts.attach_guide);
    profile.route = ShellRoute::Relay;
    let mut driver = DriverEngine::new(profile);
    let mut spec = driver.prepare(&run).map_err(err)?;
    if spec.transport != ShellTransport::Ndjson {
        return Err("Unsupported relay client".into());
    }
    let budget = Arc::new(BudgetGuard::new(BudgetConfig {
        max_requests: Some(opts.max_requests),
        max_total_tokens: Some(65536),
        ..Default::default()
    }));
    let proxy = CliModelProxy::start(
        ProxyUpstreamConfig::new(plan.endpoint, dialect).with_model_override(&plan.model),
        budget.clone(),
        ProxyKillswitch::new(),
    )
    .await
    .map_err(err)?;
    apply_relay_redirect(
        &mut spec,
        kind,
        &home.0,
        &proxy.base_url(),
        proxy.bearer_token(),
    )
    .map_err(err)?;
    if kind == ShellKind::Codex {
        let pos = spec
            .args
            .iter()
            .position(|s| s == "--json")
            .ok_or("Missing JSON flag")?;
        spec.args.splice(
            pos..pos,
            [
                "--sandbox".into(),
                "read-only".into(),
                "-c".into(),
                "approval_policy=\"never\"".into(),
                "--model".into(),
                plan.model.into(),
            ],
        );
    } else {
        spec.args.extend([
            "--model".into(),
            plan.model.into(),
            "--permission-mode".into(),
            "dontAsk".into(),
            "--tools".into(),
            "".into(),
        ]);
    }
    let result = tokio::time::timeout(Duration::from_secs(120), drive(spec, driver)).await;
    let token = proxy.bearer_token().to_string();
    proxy.shutdown().await;
    let text = result.map_err(|_| "Local relay timed out")??;
    let usage = budget.snapshot();
    if usage.requests_completed == 0
        || usage.requests_rejected > 0
        || usage.requests_started != usage.requests_completed
    {
        return Err("Missing or rejected model request. No fallback was requested.".into());
    }
    Ok(json!({"reply":redact_string(&text,&[token]),"usage":usage,"local":true}))
}
async fn drive(spec: SpawnSpec, mut driver: DriverEngine) -> Result<String, String> {
    let mut command = tokio::process::Command::new(&spec.program);
    command
        .args(&spec.args)
        .env_clear()
        .envs(spec.env)
        .current_dir(&spec.cwd)
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    let mut child = command.spawn().map_err(err)?;
    let mut input = child.stdin.take().ok_or("No stdin")?;
    let mut output = child.stdout.take().ok_or("No stdout")?;
    let mut writes = Vec::new();
    driver
        .advance(WireInput::Started, &mut |e| {
            if let ShellEffect::Write(v) = e {
                writes.extend(v)
            }
        })
        .map_err(err)?;
    let writer = async move {
        input.write_all(&writes).await.map_err(err)?;
        input.shutdown().await.map_err(err)
    };
    let reader = async {
        let mut scan = RecordScanner::new(Default::default(), true);
        let mut answer = String::new();
        let mut emit = |effect| {
            if let ShellEffect::TextDelta(t) = effect {
                answer.push_str(&t)
            }
        };
        let mut buf = [0; 8192];
        loop {
            let n = output.read(&mut buf).await.map_err(err)?;
            if n == 0 {
                break;
            }
            for r in scan.push(&buf[..n]).map_err(err)? {
                driver
                    .advance(WireInput::Record(&r.data), &mut emit)
                    .map_err(err)?;
            }
        }
        if let Some(r) = scan.finish().map_err(err)? {
            driver
                .advance(WireInput::Record(&r.data), &mut emit)
                .map_err(err)?;
        }
        driver
            .advance(WireInput::StdoutDrained, &mut emit)
            .map_err(err)?;
        driver
            .advance(
                WireInput::Exited(child.wait().await.map_err(err)?.into()),
                &mut emit,
            )
            .map_err(err)?;
        Ok::<_, String>(answer)
    };
    let (_, answer) = tokio::try_join!(writer, reader)?;
    Ok(answer)
}
