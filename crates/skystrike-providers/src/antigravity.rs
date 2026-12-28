//! Hardened Google Antigravity CLI (`agy acp`) multimodal JSON-RPC 2.0 stdio transport.
//!
//! Runs `agy acp --stdio` with zero shell/file/web/MCP tools: any server-to-client
//! `session/request_permission` or host tool request is immediately denied while still
//! delivering genuine multimodal JPEG screenshots via ACP `image` content blocks.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command as StdCommand, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
};

use crate::{
    ModelVerificationState as Verification, ProviderError, StreamCompletionResult,
    VisionAttachment, cli_agents::probe_ok, cli_diagnostics::auth_failure, router::ProviderRoute,
    streaming::probe_model_matches,
};

const ACP_TURN_TIMEOUT: Duration = Duration::from_secs(90);
const ACP_VERIFY_TIMEOUT: Duration = Duration::from_secs(30);
const ACP_PREWARM_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_ACP_STDOUT_BYTES: usize = 4 * 1024 * 1024;

/// Preferred model ranking for Antigravity live discovery.
const PRIORITY_MODELS: &[&str] = &[
    "gemini-4-neon-medium",
    "gemini-4-neon-high",
    "gemini-4-carbon-medium",
    "gemini-4-hydrogen-medium",
    "gemini-pro-orchestrator-neon",
];

/// Safe environment variables forwarded to the isolated `agy` child process.
/// API keys (`*_API_KEY`) are never forwarded.
const SAFE_ENV_VARS: &[&str] = &[
    "SystemRoot",
    "WINDIR",
    "USERPROFILE",
    "HOME",
    "LOCALAPPDATA",
    "APPDATA",
    "TEMP",
    "TMP",
    "LANG",
    "PATH",
    "COMSPEC",
    "PATHEXT",
    "PROGRAMFILES",
    "PROGRAMDATA",
    "USERNAME",
];

fn on_path(names: &[&str]) -> Option<PathBuf> {
    env::split_paths(&env::var_os("PATH")?)
        .filter(|d| d.is_absolute())
        .flat_map(|dir| names.iter().map(move |n| dir.join(n)))
        .find(|p| p.is_file())
}

/// Discovers the installed Google Antigravity CLI binary (`agy.exe` / `agy`).
///
/// Search order on Windows:
/// 1. `%LOCALAPPDATA%\agy\bin\agy.exe`
/// 2. `%USERPROFILE%\.local\bin\agy.exe`
/// 3. `PATH` (`agy.exe`, `agy.cmd`)
pub fn find_antigravity_binary() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("agy").join("bin").join("agy.exe"))
            .filter(|p| p.is_file())
            .or_else(|| {
                env::var_os("USERPROFILE")
                    .map(|p| PathBuf::from(p).join(".local").join("bin").join("agy.exe"))
                    .filter(|p| p.is_file())
            })
            .or_else(|| on_path(&["agy.exe", "agy.cmd"]))
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME")
            .map(|p| PathBuf::from(p).join(".local/bin/agy"))
            .filter(|p| p.is_file())
            .or_else(|| on_path(&["agy"]))
    }
}

struct AcpScratch(PathBuf);

impl AcpScratch {
    fn new() -> std::io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = env::temp_dir().join(format!(
            "skystrike-agy-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for AcpScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn validate_antigravity_binary(binary: &Path) -> Result<(), ProviderError> {
    if !binary.is_absolute() {
        return Err(ProviderError::PolicyRejected(
            "Choose an absolute Antigravity CLI path".into(),
        ));
    }
    if !binary.is_file() {
        return Err(ProviderError::Config(
            "Antigravity CLI executable unavailable".into(),
        ));
    }
    #[cfg(windows)]
    if !binary
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
    {
        return Err(ProviderError::PolicyRejected(
            "Expected a native agy.exe executable".into(),
        ));
    }
    Ok(())
}

fn build_tokio_command(binary: &Path) -> Result<Command, ProviderError> {
    validate_antigravity_binary(binary)?;
    let mut cmd = Command::new(binary);
    cmd.env_clear().kill_on_drop(true);
    for name in SAFE_ENV_VARS {
        if let Some(val) = env::var_os(name) {
            cmd.env(name, val);
        }
    }
    #[cfg(windows)]
    cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    Ok(cmd)
}

/// Checks `agy login --status` without making a model request.
///
/// Returns `Some(identity)` (extracting the signed-in email when present, e.g.
/// `"gerbeneil@gmail.com"`) when exit status is 0 and output does not report being signed out.
pub async fn antigravity_auth_status(binary: &Path) -> Option<String> {
    let mut cmd = build_tokio_command(binary).ok()?;
    let work = AcpScratch::new().ok()?;
    cmd.current_dir(&work.0)
        .args(["login", "--status"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(5), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    parse_auth_status_identity(&combined)
}

/// Returns `true` when `agy login --status` confirms an active Google OAuth session.
pub async fn antigravity_signed_in(binary: &Path) -> bool {
    antigravity_auth_status(binary).await.is_some()
}

pub(crate) fn parse_auth_status_identity(output: &str) -> Option<String> {
    let lower = output.to_ascii_lowercase();
    if lower.contains("not signed in")
        || lower.contains("not logged in")
        || lower.contains("logged out")
        || lower.contains("unauthenticated")
    {
        return None;
    }
    for token in output.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | '.' | '"' | '\''));
        if let Some((local, domain)) = trimmed.split_once('@')
            && !local.is_empty()
            && domain.contains('.')
            && !domain.starts_with('.')
            && !domain.ends_with('.')
        {
            return Some(trimmed.to_owned());
        }
    }
    if lower.contains("signed in") || lower.contains("logged in") || lower.contains("oauth") {
        return Some("Google OAuth".into());
    }
    None
}

fn is_excluded_antigravity_model(id: &str, display_name: &str) -> bool {
    let id_l = id.to_ascii_lowercase();
    let name_l = display_name.to_ascii_lowercase();
    id_l.contains("deprecated")
        || name_l.contains("deprecated")
        || id_l.contains("helium")
        || name_l.contains("helium")
        || id_l.contains("opus-5-5")
        || name_l.contains("opus 5.5")
}

/// Parses `agy models` output (`<id>\t<name>`), excluding deprecated / helium / opus-5-5 entries
/// and ranking SkyStrike's recommended Gemini 4 Neon / Carbon / Hydrogen / Orchestrator models first.
pub(crate) fn parse_antigravity_models(stdout: &str) -> Vec<String> {
    let mut parsed = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((raw_id, raw_name)) = trimmed.split_once('\t') else {
            continue;
        };
        let id = raw_id.trim();
        let name = raw_name.trim();
        if id.is_empty()
            || id.len() > 256
            || id.starts_with('-')
            || id.chars().any(|c| c.is_control() || c.is_whitespace())
            || is_excluded_antigravity_model(id, name)
            || parsed.iter().any(|existing| existing == id)
        {
            continue;
        }
        parsed.push(id.to_owned());
    }

    parsed.sort_by_key(|id| {
        PRIORITY_MODELS
            .iter()
            .position(|&prio| prio == id)
            .unwrap_or(PRIORITY_MODELS.len())
    });

    if parsed.is_empty() {
        return ProviderRoute::AntigravityCli
            .curated_models()
            .iter()
            .map(|&s| s.to_owned())
            .collect();
    }
    parsed
}

/// Queries live Antigravity models via `agy models`, falling back to curated defaults if absent.
pub fn discover_antigravity_models() -> Vec<String> {
    let Some(binary) = find_antigravity_binary() else {
        return ProviderRoute::AntigravityCli
            .curated_models()
            .iter()
            .map(|&s| s.to_owned())
            .collect();
    };
    if validate_antigravity_binary(&binary).is_err() {
        return ProviderRoute::AntigravityCli
            .curated_models()
            .iter()
            .map(|&s| s.to_owned())
            .collect();
    }
    let mut cmd = StdCommand::new(&binary);
    cmd.env_clear()
        .arg("models")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for name in SAFE_ENV_VARS {
        if let Some(val) = env::var_os(name) {
            cmd.env(name, val);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let Ok(output) = cmd.output() else {
        return ProviderRoute::AntigravityCli
            .curated_models()
            .iter()
            .map(|&s| s.to_owned())
            .collect();
    };
    if !output.status.success() {
        return ProviderRoute::AntigravityCli
            .curated_models()
            .iter()
            .map(|&s| s.to_owned())
            .collect();
    }
    parse_antigravity_models(&String::from_utf8_lossy(&output.stdout))
}

fn validate_model_id(model: &str) -> Result<(), ProviderError> {
    if model.is_empty()
        || model.starts_with('-')
        || model.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(ProviderError::Config(
            "Choose a model ID without spaces or flags.".into(),
        ));
    }
    Ok(())
}

fn classify_acp_error(err: &Value) -> ProviderError {
    let message = err["message"]
        .as_str()
        .or_else(|| err["data"].as_str())
        .or_else(|| err.as_str())
        .unwrap_or("Antigravity ACP request failed");
    let lower = message.to_ascii_lowercase();
    if auth_failure(&lower) {
        ProviderError::Config("Sign in to Antigravity (agy login), then test again.".into())
    } else if ["not found", "unavailable", "unknown model", "invalid model"]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        ProviderError::Config("Choose a model available on your Antigravity subscription.".into())
    } else {
        ProviderError::Transport("Antigravity CLI failed to complete the turn.".into())
    }
}

fn extract_config_model(config_options: &[Value]) -> (Option<String>, Option<String>) {
    let mut base_model = None;
    let mut thought_level = None;
    for opt in config_options {
        match opt["id"].as_str() {
            Some("model") => {
                if let Some(v) = opt["currentValue"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                {
                    base_model = Some(v.trim().to_owned());
                }
            }
            Some("thought_level") => {
                if let Some(v) = opt["currentValue"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                {
                    thought_level = Some(v.trim().to_owned());
                }
            }
            _ => {}
        }
    }
    (base_model, thought_level)
}

/// Resolves the server-confirmed model identifier from ACP `configOptions` (`model` + `thought_level`).
pub(crate) fn resolve_confirmed_model(
    requested: &str,
    base_model: Option<&str>,
    thought_level: Option<&str>,
) -> Option<String> {
    let base = base_model?.trim();
    if base.is_empty() {
        return None;
    }
    if probe_model_matches(ProviderRoute::AntigravityCli, requested, base) {
        return Some(base.to_owned());
    }
    if let Some(level) = thought_level.map(str::trim).filter(|s| !s.is_empty()) {
        let combined = format!("{base}-{level}");
        if probe_model_matches(ProviderRoute::AntigravityCli, requested, &combined) {
            return Some(combined);
        }
    }
    Some(base.to_owned())
}

/// Returns `true` when `session/new` has already confirmed a serving model matching `requested`,
/// allowing [`WarmAcpClient::run_turn`] to skip the redundant `session/set_model` round-trip.
pub(crate) fn should_skip_set_model(
    requested: &str,
    base_model: Option<&str>,
    thought_level: Option<&str>,
) -> bool {
    resolve_confirmed_model(requested, base_model, thought_level).is_some_and(|served| {
        probe_model_matches(ProviderRoute::AntigravityCli, requested, &served)
    })
}

fn extract_session_confirmed_model(
    session_res: &Value,
    confirmed_base: &mut Option<String>,
    confirmed_level: &mut Option<String>,
) {
    if let Some(opts) = session_res["configOptions"].as_array() {
        let (b, l) = extract_config_model(opts);
        if b.is_some() {
            *confirmed_base = b;
        }
        if l.is_some() {
            *confirmed_level = l;
        }
    }
    if confirmed_base.is_none()
        && let Some(current_id) = session_res
            .pointer("/models/currentModelId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        *confirmed_base = Some(current_id.to_owned());
    }
}

async fn write_json_line(
    stdin: &mut tokio::process::ChildStdin,
    payload: &Value,
) -> Result<(), ProviderError> {
    let mut encoded =
        serde_json::to_vec(payload).map_err(|e| ProviderError::Transport(e.to_string()))?;
    encoded.push(b'\n');
    stdin
        .write_all(&encoded)
        .await
        .map_err(|e| ProviderError::Transport(format!("Antigravity ACP write failed: {e}")))?;
    stdin
        .flush()
        .await
        .map_err(|e| ProviderError::Transport(format!("Antigravity ACP flush failed: {e}")))?;
    Ok(())
}

/// Executes one hardened, zero-tool multimodal turn against `agy acp --stdio`.
///
/// When `image` is `Some(frame)`, sends BOTH a `text` block and a real JPEG `image` block
/// (`{"type": "image", "mimeType": "image/jpeg", "data": "<base64>"}`). Any incoming
/// `session/request_permission` or host tool request is rejected immediately.
pub async fn run_hardened_antigravity_turn(
    binary: &Path,
    model: &str,
    prompt: &str,
    image: Option<&VisionAttachment>,
) -> Result<StreamCompletionResult, ProviderError> {
    run_hardened_antigravity_turn_streaming(binary, model, prompt, image, |_| {}).await
}

struct WarmAcpClient {
    binary: PathBuf,
    stdin: tokio::process::ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    child: tokio::process::Child,
    work: AcpScratch,
    supports_image: bool,
    next_id: u64,
}

impl Drop for WarmAcpClient {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

impl WarmAcpClient {
    async fn spawn(binary: &Path) -> Result<Self, ProviderError> {
        let io_error = |e: std::io::Error| {
            ProviderError::Transport(format!("Antigravity CLI I/O failed: {e}"))
        };
        let work = AcpScratch::new().map_err(io_error)?;
        let mut cmd = build_tokio_command(binary)?;
        cmd.current_dir(&work.0)
            .args([
                "acp",
                "--stdio",
                "--disable-telemetry",
                "--include-default-customizations=false",
            ])
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd.spawn().map_err(io_error)?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProviderError::Transport("Antigravity stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Transport("Antigravity stdout unavailable".into()))?;
        let mut lines = BufReader::new(stdout).lines();

        write_json_line(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": { "name": "skystrike", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
        )
        .await?;

        let mut total_bytes = 0usize;
        let mut confirmed_base = None;
        let mut confirmed_level = None;
        let mut reply_text = String::new();
        let mut noop = |_: &str| {};
        let init_res = wait_for_response(
            &mut lines,
            &mut stdin,
            1,
            &mut total_bytes,
            &mut confirmed_base,
            &mut confirmed_level,
            &mut reply_text,
            &mut noop,
        )
        .await?;

        let supports_image = init_res
            .pointer("/agentCapabilities/promptCapabilities/image")
            .and_then(Value::as_bool)
            == Some(true);

        Ok(Self {
            binary: binary.to_path_buf(),
            work,
            child,
            stdin,
            lines,
            supports_image,
            next_id: 2,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    async fn shutdown(mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }

    async fn run_turn<F>(
        &mut self,
        model: &str,
        prompt: &str,
        image: Option<&VisionAttachment>,
        start: Instant,
        on_delta: &mut F,
    ) -> Result<StreamCompletionResult, ProviderError>
    where
        F: FnMut(&str),
    {
        if image.is_some() && !self.supports_image {
            return Err(ProviderError::Config(
                "Installed Antigravity CLI does not advertise image vision support.".into(),
            ));
        }

        let mut total_bytes: usize = 0;
        let mut confirmed_base: Option<String> = None;
        let mut confirmed_level: Option<String> = None;
        let mut reply_text = String::new();

        // Fresh clean zero-MCP session on the already-warm ACP process.
        let new_id = self.next_id;
        self.next_id += 1;
        write_json_line(
            &mut self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": new_id,
                "method": "session/new",
                "params": {
                    "cwd": self.work.0.to_string_lossy(),
                    "mcpServers": []
                }
            }),
        )
        .await?;

        let session_res = wait_for_response(
            &mut self.lines,
            &mut self.stdin,
            new_id,
            &mut total_bytes,
            &mut confirmed_base,
            &mut confirmed_level,
            &mut reply_text,
            on_delta,
        )
        .await?;

        let session_id = session_res["sessionId"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProviderError::Transport("Antigravity ACP missing sessionId".into()))?
            .to_owned();

        extract_session_confirmed_model(&session_res, &mut confirmed_base, &mut confirmed_level);

        if let Some(available) = session_res
            .pointer("/models/availableModels")
            .and_then(Value::as_array)
            && !available.is_empty()
            && !available
                .iter()
                .filter_map(|m| m["modelId"].as_str())
                .any(|id| probe_model_matches(ProviderRoute::AntigravityCli, model, id))
        {
            return Err(ProviderError::Config(
                "Choose a model available on your Antigravity subscription.".into(),
            ));
        }

        if !should_skip_set_model(model, confirmed_base.as_deref(), confirmed_level.as_deref()) {
            let set_id = self.next_id;
            self.next_id += 1;
            write_json_line(
                &mut self.stdin,
                &json!({
                    "jsonrpc": "2.0",
                    "id": set_id,
                    "method": "session/set_model",
                    "params": {
                        "sessionId": session_id,
                        "modelId": model
                    }
                }),
            )
            .await?;

            let set_res = wait_for_response(
                &mut self.lines,
                &mut self.stdin,
                set_id,
                &mut total_bytes,
                &mut confirmed_base,
                &mut confirmed_level,
                &mut reply_text,
                on_delta,
            )
            .await?;
            extract_session_confirmed_model(&set_res, &mut confirmed_base, &mut confirmed_level);
        }

        let mut blocks = vec![json!({
            "type": "text",
            "text": prompt
        })];
        if let Some(frame) = image {
            blocks.push(json!({
                "type": "image",
                "mimeType": "image/jpeg",
                "data": frame.base64_jpeg()
            }));
        }

        let prompt_id = self.next_id;
        self.next_id += 1;
        write_json_line(
            &mut self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": prompt_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": blocks
                }
            }),
        )
        .await?;

        let prompt_res = wait_for_response(
            &mut self.lines,
            &mut self.stdin,
            prompt_id,
            &mut total_bytes,
            &mut confirmed_base,
            &mut confirmed_level,
            &mut reply_text,
            on_delta,
        )
        .await?;

        let stop_reason = prompt_res["stopReason"].as_str();
        let completed_cleanly = stop_reason == Some("end_turn") && !reply_text.trim().is_empty();

        let served_model =
            resolve_confirmed_model(model, confirmed_base.as_deref(), confirmed_level.as_deref());
        if let Some(ref served) = served_model
            && !probe_model_matches(ProviderRoute::AntigravityCli, model, served)
        {
            return Err(ProviderError::Config(
                "Choose a model matching the serving identity.".into(),
            ));
        }
        if !completed_cleanly {
            return Err(ProviderError::Transport(
                "Incomplete Antigravity ACP response".into(),
            ));
        }

        Ok(StreamCompletionResult {
            text: reply_text,
            completed_cleanly: true,
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
            served_model,
        })
    }
}

struct PrewarmState {
    in_flight: Option<(PathBuf, u64, tokio::task::JoinHandle<()>)>,
    generation: u64,
}

fn prewarm_state() -> &'static std::sync::Mutex<PrewarmState> {
    static STATE: OnceLock<std::sync::Mutex<PrewarmState>> = OnceLock::new();
    STATE.get_or_init(|| {
        std::sync::Mutex::new(PrewarmState {
            in_flight: None,
            generation: 0,
        })
    })
}

struct PrewarmGuard(u64);

impl Drop for PrewarmGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = prewarm_state().lock()
            && state
                .in_flight
                .as_ref()
                .is_some_and(|(_, generation, _)| *generation == self.0)
        {
            state.in_flight = None;
        }
    }
}

fn warm_acp_pool() -> &'static tokio::sync::Mutex<Option<WarmAcpClient>> {
    static POOL: OnceLock<tokio::sync::Mutex<Option<WarmAcpClient>>> = OnceLock::new();
    POOL.get_or_init(|| tokio::sync::Mutex::new(None))
}

/// Spawns a detached background task to start and `initialize` a warm `agy acp --stdio`
/// worker process so Turn #1 avoids cold-start overhead.
///
/// Idempotent: returns immediately if a live warm ACP worker for `binary` is already pooled,
/// if a prewarm for `binary` is already in-flight, if `binary` fails validation, or if no
/// Tokio runtime is currently active.
pub fn prewarm_antigravity_acp_background(binary: PathBuf) {
    if validate_antigravity_binary(&binary).is_err() {
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    if let Ok(mut slot) = warm_acp_pool().try_lock()
        && slot
            .as_mut()
            .is_some_and(|existing| existing.binary == binary && existing.is_alive())
    {
        return;
    }

    let replaced = {
        let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
        if state
            .in_flight
            .as_ref()
            .is_some_and(|(path, _, join)| path == &binary && !join.is_finished())
        {
            return;
        }
        let previous = state.in_flight.take().map(|(_, _, join)| join);
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        let task_binary = binary.clone();
        let join = handle.spawn(async move {
            let _guard = PrewarmGuard(generation);
            let mut slot = warm_acp_pool().lock().await;
            let still_current = prewarm_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .generation
                == generation;
            if !still_current {
                return;
            }
            if let Some(existing) = slot.as_mut() {
                if existing.binary == task_binary && existing.is_alive() {
                    return;
                }
                if let Some(stale) = slot.take() {
                    stale.shutdown().await;
                }
            }
            if let Ok(Ok(client)) =
                tokio::time::timeout(ACP_PREWARM_TIMEOUT, WarmAcpClient::spawn(&task_binary)).await
            {
                let still_current = prewarm_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .generation
                    == generation;
                if still_current {
                    *slot = Some(client);
                } else {
                    client.shutdown().await;
                }
            }
        });
        state.in_flight = Some((binary, generation, join));
        previous
    };

    if let Some(previous) = replaced {
        previous.abort();
    }
}

/// Cleanly terminates any in-flight prewarm task and any cached warm `agy acp --stdio`
/// worker process.
pub async fn shutdown_warm_antigravity_pool() {
    let in_flight = {
        let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        state.in_flight.take().map(|(_, _, join)| join)
    };
    if let Some(join) = in_flight {
        join.abort();
        let _ = join.await;
    }
    let mut slot = warm_acp_pool().lock().await;
    if let Some(client) = slot.take() {
        client.shutdown().await;
    }
}

/// Streaming variant of [`run_hardened_antigravity_turn`] that invokes `on_delta` for each
/// `agent_message_chunk` text fragment as it arrives over ACP stdio.
///
/// Reuses one persistent warm `agy acp --stdio` child process across turns (still opening a
/// fresh zero-MCP `session/new` per turn) to eliminate multi-second cold-start overhead.
pub async fn run_hardened_antigravity_turn_streaming<F>(
    binary: &Path,
    model: &str,
    prompt: &str,
    image: Option<&VisionAttachment>,
    mut on_delta: F,
) -> Result<StreamCompletionResult, ProviderError>
where
    F: FnMut(&str),
{
    validate_model_id(model)?;
    if let Some(frame) = image
        && !frame.is_valid()
    {
        return Err(ProviderError::Config(
            "Empty or invalid screenshot attachment".into(),
        ));
    }

    let start = Instant::now();
    let task = async {
        let mut slot = warm_acp_pool().lock().await;
        let mut reused = false;
        let mut client = match slot.take() {
            Some(mut existing) => {
                if existing.binary == binary && existing.is_alive() {
                    reused = true;
                    existing
                } else {
                    existing.shutdown().await;
                    WarmAcpClient::spawn(binary).await?
                }
            }
            None => WarmAcpClient::spawn(binary).await?,
        };

        let attempt = client
            .run_turn(model, prompt, image, start, &mut on_delta)
            .await;

        match attempt {
            Ok(res) => {
                *slot = Some(client);
                Ok(res)
            }
            Err(first_err) => {
                client.shutdown().await;
                // If a reused persistent process died mid-idle, transparently respawn once.
                if reused && matches!(first_err, ProviderError::Transport(_)) {
                    let mut fresh = WarmAcpClient::spawn(binary).await?;
                    let retry = fresh
                        .run_turn(model, prompt, image, start, &mut on_delta)
                        .await;
                    if retry.is_ok() {
                        *slot = Some(fresh);
                    } else {
                        fresh.shutdown().await;
                    }
                    retry
                } else {
                    Err(first_err)
                }
            }
        }
    };

    match tokio::time::timeout(ACP_TURN_TIMEOUT, task).await {
        Ok(res) => res,
        Err(_) => {
            // Any in-flight client was taken out of `warm_acp_pool()` and killed on drop when
            // `task` was cancelled by timeout; also clear any pooled worker defensively.
            if let Ok(mut slot) = warm_acp_pool().try_lock()
                && let Some(hung) = slot.take()
            {
                hung.shutdown().await;
            }
            Err(ProviderError::Transport("Antigravity CLI timed out".into()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_response<F>(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    stdin: &mut tokio::process::ChildStdin,
    expected_id: u64,
    total_bytes: &mut usize,
    confirmed_base: &mut Option<String>,
    confirmed_level: &mut Option<String>,
    reply_text: &mut String,
    on_delta: &mut F,
) -> Result<Value, ProviderError>
where
    F: FnMut(&str),
{
    loop {
        let Some(line) = lines
            .next_line()
            .await
            .map_err(|e| ProviderError::Transport(format!("Antigravity ACP read failed: {e}")))?
        else {
            return Err(ProviderError::Transport(
                "Antigravity ACP closed before completing the turn".into(),
            ));
        };
        *total_bytes = total_bytes.saturating_add(line.len());
        if *total_bytes > MAX_ACP_STDOUT_BYTES {
            return Err(ProviderError::Transport(
                "Antigravity ACP response too large".into(),
            ));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        // Handle server-to-client requests immediately so tools NEVER run.
        if let Some(method) = msg["method"].as_str() {
            if let Some(req_id) = msg.get("id")
                && !req_id.is_null()
            {
                if method == "session/request_permission" {
                    write_json_line(
                        stdin,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "outcome": {
                                    "outcome": "cancelled"
                                }
                            }
                        }),
                    )
                    .await?;
                } else {
                    write_json_line(
                        stdin,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32601,
                                "message": "Tool execution disabled"
                            }
                        }),
                    )
                    .await?;
                }
                continue;
            }

            if method == "session/update" {
                let update = &msg["params"]["update"];
                match update["sessionUpdate"].as_str() {
                    Some("agent_message_chunk") => {
                        if update["content"]["type"] == "text"
                            && let Some(chunk) = update["content"]["text"].as_str()
                            && !chunk.is_empty()
                        {
                            reply_text.push_str(chunk);
                            on_delta(chunk);
                        }
                    }
                    Some("config_option_update") => {
                        if let Some(opts) = update["configOptions"].as_array() {
                            let (b, l) = extract_config_model(opts);
                            if b.is_some() {
                                *confirmed_base = b;
                            }
                            if l.is_some() {
                                *confirmed_level = l;
                            }
                        }
                    }
                    Some("tool_call" | "tool_call_update") => {
                        if matches!(
                            update["status"].as_str(),
                            Some("completed" | "in_progress" | "running")
                        ) {
                            return Err(ProviderError::PolicyRejected(
                                "Antigravity attempted tool execution during vision-only turn"
                                    .into(),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        if msg["id"].as_u64() == Some(expected_id) {
            if !msg["error"].is_null() {
                return Err(classify_acp_error(&msg["error"]));
            }
            return Ok(msg["result"].clone());
        }
    }
}

/// Verifies Antigravity CLI sign-in status and serving model identity with a live `"Reply with OK."` turn.
pub async fn verify_antigravity_identity(binary: &Path, model: &str) -> Verification {
    if antigravity_auth_status(binary).await.is_none() {
        return Verification::AuthFailed(
            "Sign in to Antigravity (agy login), then test again.".into(),
        );
    }
    let start = Instant::now();
    match tokio::time::timeout(
        ACP_VERIFY_TIMEOUT,
        run_hardened_antigravity_turn(binary, model, "Reply with OK.", None),
    )
    .await
    {
        Ok(Ok(result)) if result.completed_cleanly && probe_ok(&result.text) => {
            Verification::verified(start, result.served_model)
        }
        Ok(Ok(_)) => Verification::Offline("Unexpected Antigravity verification response".into()),
        Ok(Err(ProviderError::Config(msg))) if msg.starts_with("Sign in") => {
            Verification::AuthFailed(msg)
        }
        Ok(Err(ProviderError::Config(msg))) => Verification::ModelUnavailable(msg),
        Ok(Err(err)) => Verification::Offline(err.to_string()),
        Err(_) => Verification::Offline("Antigravity verification timed out".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_ranks_antigravity_models_excluding_deprecated_helium_and_opus_5_5() {
        let sample = "\
Fetching available models...
gemini-4-neon-high\tGemini Neon (High)
gemini-4-neon-xhigh\tGemini Neon (XHigh)
gemini-4-neon-medium\tGemini Neon (Medium)
gemini-4-neon-low\tGemini Neon (Low)
gemini-4-carbon-medium\tGemini Carbon (Medium)
gemini-4-carbon-high\tGemini Carbon (High)
gemini-helium-high\tGemini Helium (High)
gemini-helium-medium\tGemini Helium (Medium)
gemini-4-hydrogen-medium\tGemini Hydrogen (Medium)
gemini-pro-orchestrator-neon\tOrchestrator (Neon)
gemini-old\tLegacy Model (Deprecated)
claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)
claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)
";
        let models = parse_antigravity_models(sample);
        assert_eq!(
            &models[..5],
            &[
                "gemini-4-neon-medium",
                "gemini-4-neon-high",
                "gemini-4-carbon-medium",
                "gemini-4-hydrogen-medium",
                "gemini-pro-orchestrator-neon",
            ]
        );
        assert!(!models.iter().any(|m| m.contains("helium")));
        assert!(!models.iter().any(|m| m.contains("opus-5-5")));
        assert!(!models.iter().any(|m| m == "gemini-old"));
        assert!(models.iter().any(|m| m == "claude-sonnet-5-5-medium"));
    }

    #[test]
    fn extracts_signed_in_email_from_agy_login_status() {
        assert_eq!(
            parse_auth_status_identity("Signed in as gerbeneil@gmail.com (Google OAuth)."),
            Some("gerbeneil@gmail.com".into())
        );
        assert_eq!(
            parse_auth_status_identity("Not signed in. Run `agy login`."),
            None
        );
    }

    #[test]
    fn resolves_confirmed_acp_model_and_thought_level() {
        assert_eq!(
            resolve_confirmed_model(
                "gemini-4-neon-medium",
                Some("gemini-4-neon"),
                Some("medium")
            ),
            Some("gemini-4-neon-medium".into())
        );
        assert_eq!(
            resolve_confirmed_model(
                "gemini-pro-orchestrator-neon",
                Some("gemini-pro-orchestrator-neon"),
                Some("high")
            ),
            Some("gemini-pro-orchestrator-neon".into())
        );
    }

    #[test]
    fn skips_set_model_only_when_session_new_confirms_matching_model() {
        assert!(should_skip_set_model(
            "gemini-4-neon-medium",
            Some("gemini-4-neon"),
            Some("medium"),
        ));
        assert!(should_skip_set_model(
            "gemini-pro-orchestrator-neon",
            Some("gemini-pro-orchestrator-neon"),
            Some("high"),
        ));
        assert!(should_skip_set_model(
            "gemini-4-neon-medium",
            Some("gemini-4-neon-medium"),
            None,
        ));
        assert!(!should_skip_set_model(
            "gemini-4-neon-high",
            Some("gemini-4-neon"),
            Some("medium"),
        ));
        assert!(!should_skip_set_model(
            "gemini-4-carbon-medium",
            Some("gemini-4-neon"),
            Some("medium"),
        ));
        assert!(!should_skip_set_model(
            "gemini-4-neon-medium",
            Some("gemini-4-neon"),
            None,
        ));
        assert!(!should_skip_set_model(
            "gemini-4-neon-medium",
            None,
            Some("medium"),
        ));
        assert!(!should_skip_set_model(
            "gemini-4-neon-medium",
            Some("   "),
            Some("medium"),
        ));
    }

    #[test]
    fn extracts_session_confirmed_model_from_config_options_or_current_model_id() {
        let with_config = json!({
            "sessionId": "sess-1",
            "configOptions": [
                { "id": "model", "currentValue": "gemini-4-neon" },
                { "id": "thought_level", "currentValue": "medium" }
            ],
            "models": {
                "currentModelId": "gemini-4-carbon-high"
            }
        });
        let mut base = None;
        let mut level = None;
        extract_session_confirmed_model(&with_config, &mut base, &mut level);
        assert!(should_skip_set_model(
            "gemini-4-neon-medium",
            base.as_deref(),
            level.as_deref()
        ));
        assert!(!should_skip_set_model(
            "gemini-4-neon-high",
            base.as_deref(),
            level.as_deref()
        ));

        let with_current_id_only = json!({
            "sessionId": "sess-2",
            "models": {
                "currentModelId": "gemini-4-neon-medium"
            }
        });
        let mut base2 = None;
        let mut level2 = None;
        extract_session_confirmed_model(&with_current_id_only, &mut base2, &mut level2);
        assert!(should_skip_set_model(
            "gemini-4-neon-medium",
            base2.as_deref(),
            level2.as_deref()
        ));
        assert!(!should_skip_set_model(
            "gemini-4-carbon-medium",
            base2.as_deref(),
            level2.as_deref()
        ));
    }

    #[test]
    fn prewarm_outside_tokio_runtime_is_a_safe_noop() {
        prewarm_antigravity_acp_background(PathBuf::from("relative-agy.exe"));
        prewarm_antigravity_acp_background(env::temp_dir().join("nonexistent-skystrike-agy.exe"));
    }

    #[tokio::test]
    async fn prewarm_skips_invalid_binary_and_shutdown_handles_idle_pool() {
        prewarm_antigravity_acp_background(PathBuf::from("relative-agy.exe"));
        prewarm_antigravity_acp_background(env::temp_dir().join("nonexistent-skystrike-agy.exe"));
        assert!(
            prewarm_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .in_flight
                .is_none()
        );
        shutdown_warm_antigravity_pool().await;
    }

    #[tokio::test]
    #[ignore = "live test requiring signed-in agy.exe on host"]
    async fn live_antigravity_acp_vision_sees_orange_plus_and_emits_arrow() {
        let bin = find_antigravity_binary().expect("agy.exe should be installed on host");
        let auth = antigravity_auth_status(&bin)
            .await
            .expect("agy.exe should be signed in");
        println!("Antigravity auth: {auth}");
        let models = discover_antigravity_models();
        assert_eq!(
            models.first().map(String::as_str),
            Some("gemini-4-neon-medium")
        );

        let jpg_path =
            env::var("SKYSTRIKE_TEST_VISION_JPEG").expect("set SKYSTRIKE_TEST_VISION_JPEG");
        let jpeg_bytes = fs::read(&jpg_path).expect("read test JPEG");
        let frame = VisionAttachment::new(jpeg_bytes, 400, 400);
        let prompt = format!(
            "{}\n\nUser asks: Do you see an orange plus sign on the dark square? Point to it!",
            crate::SYSTEM_AUTOMATION_PROMPT
        );

        let turn1 =
            run_hardened_antigravity_turn(&bin, "gemini-4-neon-medium", &prompt, Some(&frame))
                .await;
        let turn2 = if turn1.is_ok() {
            Some(
                run_hardened_antigravity_turn(&bin, "gemini-4-neon-medium", "Reply with OK.", None)
                    .await,
            )
        } else {
            None
        };
        shutdown_warm_antigravity_pool().await;

        let res1 = turn1.expect("antigravity Turn 1 vision should succeed");
        println!(
            "Antigravity Turn 1 (cold vision) latency: {} ms\n{}",
            res1.latency_ms, res1.text
        );
        assert!(res1.completed_cleanly);
        assert_eq!(res1.served_model.as_deref(), Some("gemini-4-neon-medium"));
        let parsed = skystrike_core::parser::parse_planner_response_in_space(
            &res1.text,
            skystrike_core::CoordinateSpace::Norm1000,
            400,
            400,
        )
        .expect("Turn 1 reply should parse as valid SkyStrike DSL");
        match parsed {
            skystrike_core::parser::PlannerResponse::Actions(actions) => {
                assert!(
                    actions.iter().any(|a| matches!(
                        a,
                        skystrike_core::ActionCommand::DrawArrow { x, y, .. }
                        if (650..=850).contains(x) && (250..=450).contains(y)
                    )),
                    "expected DrawArrow near (750, 350), got {actions:?}"
                );
            }
            other => panic!("expected Actions, got {other:?}"),
        }

        let res2 = turn2
            .expect("Turn 2 should execute after Turn 1")
            .expect("antigravity Turn 2 warm follow-up should succeed");
        println!(
            "Antigravity Turn 2 (warm reuse) latency: {} ms\n{}",
            res2.latency_ms, res2.text
        );
        assert!(res2.completed_cleanly);
        assert!(
            probe_ok(&res2.text),
            "expected OK in Turn 2, got {}",
            res2.text
        );
        assert_eq!(res2.served_model.as_deref(), Some("gemini-4-neon-medium"));
    }
}
