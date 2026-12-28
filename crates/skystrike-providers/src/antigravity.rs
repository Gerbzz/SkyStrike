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
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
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

const ACP_TURN_TIMEOUT: Duration = Duration::from_secs(45);
const ACP_VERIFY_TIMEOUT: Duration = Duration::from_secs(30);
const ACP_PREWARM_TIMEOUT: Duration = Duration::from_secs(12);
const ACP_STAGE_TIMEOUT: Duration = Duration::from_secs(6);
const ACP_POST_TURN_STAGE_DEBOUNCE: Duration = Duration::from_millis(200);
const ACP_CANCEL_GRACE_TIMEOUT: Duration = Duration::from_millis(500);
const ACP_CONFIG_CONFIRM_WAIT: Duration = Duration::from_millis(150);
const MODEL_DISCOVERY_CACHE_TTL: Duration = Duration::from_secs(60);
const MAX_ACP_STDOUT_BYTES: usize = 4 * 1024 * 1024;

/// Preferred model ranking for Antigravity live discovery (fastest vision-accurate models first).
const PRIORITY_MODELS: &[&str] = &[
    "gemini-helium-low",
    "gemini-4-hydrogen-low",
    "gemini-helium-medium",
    "gemini-4-neon-low",
    "gemini-4-neon-medium",
    "gemini-helium-high",
    "gemini-4-neon-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-carbon-low",
    "gemini-4-carbon-medium",
    "gemini-4-carbon-high",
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
        || id_l.contains("opus")
        || name_l.contains("opus")
        || id_l.contains("astra")
        || name_l.contains("astra")
}

/// Parses `agy models` output (`<id>\t<name>`), excluding deprecated / opus / astra entries
/// and ranking SkyStrike's recommended Gemini Helium / Hydrogen / Neon / Carbon / Orchestrator models first.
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

type ModelDiscoveryCache = Option<(Instant, Vec<String>)>;

fn model_discovery_cache() -> &'static std::sync::Mutex<ModelDiscoveryCache> {
    static CACHE: OnceLock<std::sync::Mutex<ModelDiscoveryCache>> = OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn cached_models_if_fresh(
    entry: Option<&(Instant, Vec<String>)>,
    now: Instant,
) -> Option<Vec<String>> {
    entry.and_then(|(cached_at, models)| {
        now.checked_duration_since(*cached_at)
            .is_some_and(|age| age < MODEL_DISCOVERY_CACHE_TTL)
            .then(|| models.clone())
    })
}

/// Queries live Antigravity models via `agy models` (cached for 60 s), falling back to curated
/// defaults if absent.
pub fn discover_antigravity_models() -> Vec<String> {
    if let Some(cached) = cached_models_if_fresh(
        model_discovery_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref(),
        Instant::now(),
    ) {
        return cached;
    }
    let discovered = discover_antigravity_models_uncached();
    *model_discovery_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), discovered.clone()));
    discovered
}

fn discover_antigravity_models_uncached() -> Vec<String> {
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

fn extract_available_models(session_res: &Value) -> Vec<String> {
    session_res
        .pointer("/models/availableModels")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|m| m["modelId"].as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StagedSession {
    pub(crate) session_id: String,
    pub(crate) confirmed_base: Option<String>,
    pub(crate) confirmed_level: Option<String>,
    pub(crate) available_models: Vec<String>,
}

impl StagedSession {
    pub(crate) fn supports_model(&self, requested: &str) -> bool {
        self.available_models.is_empty()
            || self
                .available_models
                .iter()
                .any(|id| probe_model_matches(ProviderRoute::AntigravityCli, requested, id))
    }

    pub(crate) fn matches_model(&self, requested: &str) -> bool {
        !self.session_id.trim().is_empty()
            && self.supports_model(requested)
            && should_skip_set_model(
                requested,
                self.confirmed_base.as_deref(),
                self.confirmed_level.as_deref(),
            )
    }

    pub(crate) fn apply_config_update(&mut self, base: Option<String>, level: Option<String>) {
        if base.is_some() {
            self.confirmed_base = base;
        }
        if level.is_some() {
            self.confirmed_level = level;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveSessionKey {
    pub(crate) binary: PathBuf,
    pub(crate) model: String,
    pub(crate) session: StagedSession,
}

pub(crate) fn can_reuse_active_session(
    reuse_active_session: bool,
    active: Option<&ActiveSessionKey>,
    binary: &Path,
    model: &str,
    client_alive: bool,
) -> bool {
    if !reuse_active_session || !client_alive {
        return false;
    }
    let Some(active) = active else {
        return false;
    };
    if active.binary != binary || active.session.session_id.trim().is_empty() {
        return false;
    }
    if !probe_model_matches(ProviderRoute::AntigravityCli, model, &active.model) {
        return false;
    }
    if !active.session.supports_model(model) {
        return false;
    }
    if active.session.confirmed_base.is_some() {
        return should_skip_set_model(
            model,
            active.session.confirmed_base.as_deref(),
            active.session.confirmed_level.as_deref(),
        );
    }
    true
}

#[derive(Clone, Copy)]
enum SessionFilter<'a> {
    IgnoreSessionUpdates,
    Session(&'a str),
}

struct ResponseCollector<'a, F> {
    filter: SessionFilter<'a>,
    total_bytes: &'a mut usize,
    confirmed_base: &'a mut Option<String>,
    confirmed_level: &'a mut Option<String>,
    reply_text: &'a mut String,
    other_updates: Vec<(String, Option<String>, Option<String>)>,
    on_delta: &'a mut F,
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
    ready_session: Option<StagedSession>,
    last_session: Option<ActiveSessionKey>,
    stdio_healthy: bool,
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
        let mut stdio_healthy = true;
        let mut collector = ResponseCollector {
            filter: SessionFilter::IgnoreSessionUpdates,
            total_bytes: &mut total_bytes,
            confirmed_base: &mut confirmed_base,
            confirmed_level: &mut confirmed_level,
            reply_text: &mut reply_text,
            other_updates: Vec::new(),
            on_delta: &mut noop,
        };
        let init_res = wait_for_response(
            &mut lines,
            &mut stdin,
            1,
            &mut stdio_healthy,
            &mut collector,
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
            ready_session: None,
            last_session: None,
            stdio_healthy,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn has_ready_session_for(&self, preferred_model: Option<&str>) -> bool {
        let Some(ready) = self.ready_session.as_ref() else {
            return false;
        };
        match preferred_model.map(str::trim).filter(|m| !m.is_empty()) {
            Some(model) => ready.matches_model(model),
            None => !ready.session_id.trim().is_empty(),
        }
    }

    fn apply_deferred_config_updates(
        &mut self,
        updates: Vec<(String, Option<String>, Option<String>)>,
    ) {
        for (sid, base, level) in updates {
            if let Some(ready) = self.ready_session.as_mut()
                && ready.session_id == sid
            {
                ready.apply_config_update(base.clone(), level.clone());
            }
            if let Some(last) = self.last_session.as_mut()
                && last.session.session_id == sid
            {
                last.session.apply_config_update(base, level);
            }
        }
    }

    async fn shutdown(mut self) {
        let _ = self.stdin.shutdown().await;
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }

    /// Detaches child teardown onto a background Tokio task so respawn and error paths never
    /// block the critical turn path waiting for an old worker process to exit.
    fn shutdown_detached(self) {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                self.shutdown().await;
            });
        } else {
            drop(self);
        }
    }

    async fn create_fresh_session(&mut self) -> Result<StagedSession, ProviderError> {
        let new_id = self.next_id;
        self.next_id += 1;
        if let Err(err) = write_json_line(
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
        .await
        {
            self.stdio_healthy = false;
            return Err(err);
        }

        let mut total_bytes = 0usize;
        let mut confirmed_base = None;
        let mut confirmed_level = None;
        let mut reply_text = String::new();
        let mut noop = |_: &str| {};
        let mut collector = ResponseCollector {
            filter: SessionFilter::IgnoreSessionUpdates,
            total_bytes: &mut total_bytes,
            confirmed_base: &mut confirmed_base,
            confirmed_level: &mut confirmed_level,
            reply_text: &mut reply_text,
            other_updates: Vec::new(),
            on_delta: &mut noop,
        };
        let session_res = wait_for_response(
            &mut self.lines,
            &mut self.stdin,
            new_id,
            &mut self.stdio_healthy,
            &mut collector,
        )
        .await;
        let other_updates = collector.other_updates;
        self.apply_deferred_config_updates(other_updates);
        let session_res = session_res?;

        let session_id = session_res["sessionId"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProviderError::Transport("Antigravity ACP missing sessionId".into()))?
            .to_owned();

        extract_session_confirmed_model(&session_res, &mut confirmed_base, &mut confirmed_level);
        let available_models = extract_available_models(&session_res);

        Ok(StagedSession {
            session_id,
            confirmed_base,
            confirmed_level,
            available_models,
        })
    }

    async fn set_session_model<F>(
        &mut self,
        session: &mut StagedSession,
        model: &str,
        total_bytes: &mut usize,
        reply_text: &mut String,
        on_delta: &mut F,
    ) -> Result<(), ProviderError>
    where
        F: FnMut(&str),
    {
        let set_id = self.next_id;
        self.next_id += 1;
        if let Err(err) = write_json_line(
            &mut self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": set_id,
                "method": "session/set_model",
                "params": {
                    "sessionId": session.session_id,
                    "modelId": model
                }
            }),
        )
        .await
        {
            self.stdio_healthy = false;
            return Err(err);
        }

        let mut collector = ResponseCollector {
            filter: SessionFilter::Session(&session.session_id),
            total_bytes,
            confirmed_base: &mut session.confirmed_base,
            confirmed_level: &mut session.confirmed_level,
            reply_text,
            other_updates: Vec::new(),
            on_delta,
        };
        let set_res = wait_for_response(
            &mut self.lines,
            &mut self.stdin,
            set_id,
            &mut self.stdio_healthy,
            &mut collector,
        )
        .await;
        let other_updates = collector.other_updates;
        self.apply_deferred_config_updates(other_updates);
        let set_res = set_res?;

        extract_session_confirmed_model(
            &set_res,
            &mut session.confirmed_base,
            &mut session.confirmed_level,
        );
        Ok(())
    }

    /// Absorbs the asynchronous `config_option_update` notification that `agy acp` emits
    /// shortly after acknowledging `session/set_model`, confirming the staged model identity
    /// while idle so Turn #1 starts `session/prompt` at t = 0 ms.
    async fn await_staged_config_confirmation(
        &mut self,
        session: &mut StagedSession,
        requested_model: &str,
        cancel: &PrewarmCancel,
    ) -> Result<(), ProviderError> {
        let deadline = Instant::now() + ACP_CONFIG_CONFIRM_WAIT;
        let mut total_bytes = 0usize;
        let mut other_updates = Vec::new();

        while !session.matches_model(requested_model) && !cancel.is_cancelled() {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let next = tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                res = tokio::time::timeout(remaining, self.lines.next_line()) => match res {
                    Ok(Ok(Some(line))) => line,
                    Ok(Ok(None)) => {
                        self.stdio_healthy = false;
                        self.apply_deferred_config_updates(other_updates);
                        return Err(ProviderError::Transport(
                            "Antigravity ACP closed while confirming staged model".into(),
                        ));
                    }
                    Ok(Err(e)) => {
                        self.stdio_healthy = false;
                        self.apply_deferred_config_updates(other_updates);
                        return Err(ProviderError::Transport(format!(
                            "Antigravity ACP read failed: {e}"
                        )));
                    }
                    Err(_) => break,
                },
            };
            total_bytes = total_bytes.saturating_add(next.len());
            if total_bytes > MAX_ACP_STDOUT_BYTES {
                self.stdio_healthy = false;
                self.apply_deferred_config_updates(other_updates);
                return Err(ProviderError::Transport(
                    "Antigravity ACP response too large".into(),
                ));
            }
            let trimmed = next.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(method) = msg["method"].as_str() {
                if let Some(req_id) = msg.get("id")
                    && !req_id.is_null()
                {
                    if let Err(err) = deny_server_request(&mut self.stdin, method, req_id).await {
                        self.stdio_healthy = false;
                        self.apply_deferred_config_updates(other_updates);
                        return Err(err);
                    }
                    continue;
                }
                if method == "session/update" {
                    let mut reply_text = String::new();
                    let mut noop = |_: &str| {};
                    if let Err(err) = handle_session_update(
                        &msg,
                        SessionFilter::Session(&session.session_id),
                        &mut session.confirmed_base,
                        &mut session.confirmed_level,
                        &mut reply_text,
                        &mut other_updates,
                        &mut noop,
                    ) {
                        self.stdio_healthy = false;
                        self.apply_deferred_config_updates(other_updates);
                        return Err(err);
                    }
                }
            }
        }

        self.apply_deferred_config_updates(other_updates);
        Ok(())
    }

    async fn stage_ready_session(
        &mut self,
        preferred_model: Option<&str>,
        cancel: &PrewarmCancel,
    ) -> Result<(), ProviderError> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let preferred = preferred_model.map(str::trim).filter(|m| !m.is_empty());

        let mut staged = match self.ready_session.take() {
            Some(existing) if !existing.session_id.trim().is_empty() => existing,
            _ => match await_stage_rpc(
                self.create_fresh_session(),
                cancel,
                ACP_CANCEL_GRACE_TIMEOUT,
            )
            .await
            {
                StageRpcOutcome::Completed(Ok(session)) => session,
                StageRpcOutcome::Completed(Err(err)) => return Err(err),
                StageRpcOutcome::CancelledTimedOut => {
                    self.stdio_healthy = false;
                    self.ready_session = None;
                    return Err(ProviderError::Transport(
                        "Antigravity ACP staging cancelled mid-RPC".into(),
                    ));
                }
            },
        };

        if !cancel.is_cancelled()
            && let Some(target) = preferred
            && validate_model_id(target).is_ok()
            && staged.supports_model(target)
            && !staged.matches_model(target)
        {
            let mut total_bytes = 0usize;
            let mut reply_text = String::new();
            let mut noop = |_: &str| {};
            match await_stage_rpc(
                self.set_session_model(
                    &mut staged,
                    target,
                    &mut total_bytes,
                    &mut reply_text,
                    &mut noop,
                ),
                cancel,
                ACP_CANCEL_GRACE_TIMEOUT,
            )
            .await
            {
                StageRpcOutcome::Completed(Ok(())) => {
                    if !staged.matches_model(target) && !cancel.is_cancelled() {
                        self.await_staged_config_confirmation(&mut staged, target, cancel)
                            .await?;
                    }
                }
                StageRpcOutcome::Completed(Err(ProviderError::Config(_))) if self.stdio_healthy => {
                    // Keep the clean staged session; an actual turn will report Config errors.
                }
                StageRpcOutcome::Completed(Err(err)) => return Err(err),
                StageRpcOutcome::CancelledTimedOut => {
                    self.stdio_healthy = false;
                    self.ready_session = None;
                    return Err(ProviderError::Transport(
                        "Antigravity ACP staging cancelled mid-RPC".into(),
                    ));
                }
            }
        }

        self.ready_session = Some(staged);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn<F>(
        &mut self,
        model: &str,
        full_prompt: &str,
        reuse_delta_prompt: &str,
        image: Option<&VisionAttachment>,
        reuse_active_session: bool,
        start: Instant,
        used_reused_session: &mut bool,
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
        let mut reply_text = String::new();
        let binary = self.binary.clone();
        let alive = self.is_alive();

        let (mut session, reusing_active) = if can_reuse_active_session(
            reuse_active_session,
            self.last_session.as_ref(),
            &binary,
            model,
            alive,
        ) {
            let active = self.last_session.take().expect("checked above");
            (active.session, true)
        } else {
            let staged = match self.ready_session.take() {
                Some(staged) if !staged.session_id.trim().is_empty() => staged,
                _ => self.create_fresh_session().await?,
            };
            (staged, false)
        };
        *used_reused_session = reusing_active;
        let active_prompt = if reusing_active {
            reuse_delta_prompt
        } else {
            full_prompt
        };

        if !session.supports_model(model) {
            if !reusing_active {
                self.ready_session = Some(session);
            }
            return Err(ProviderError::Config(
                "Choose a model available on your Antigravity subscription.".into(),
            ));
        }

        if !reusing_active && !session.matches_model(model) {
            self.set_session_model(
                &mut session,
                model,
                &mut total_bytes,
                &mut reply_text,
                on_delta,
            )
            .await?;
        }

        let mut blocks = vec![json!({
            "type": "text",
            "text": active_prompt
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
        if let Err(err) = write_json_line(
            &mut self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": prompt_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": session.session_id,
                    "prompt": blocks
                }
            }),
        )
        .await
        {
            self.stdio_healthy = false;
            return Err(err);
        }

        let mut collector = ResponseCollector {
            filter: SessionFilter::Session(&session.session_id),
            total_bytes: &mut total_bytes,
            confirmed_base: &mut session.confirmed_base,
            confirmed_level: &mut session.confirmed_level,
            reply_text: &mut reply_text,
            other_updates: Vec::new(),
            on_delta,
        };
        let prompt_res = wait_for_response(
            &mut self.lines,
            &mut self.stdin,
            prompt_id,
            &mut self.stdio_healthy,
            &mut collector,
        )
        .await;
        let other_updates = collector.other_updates;
        self.apply_deferred_config_updates(other_updates);
        let prompt_res = prompt_res?;

        let stop_reason = prompt_res["stopReason"].as_str();
        let completed_cleanly = stop_reason == Some("end_turn") && !reply_text.trim().is_empty();

        let served_model = resolve_confirmed_model(
            model,
            session.confirmed_base.as_deref(),
            session.confirmed_level.as_deref(),
        );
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

        self.last_session = Some(ActiveSessionKey {
            binary: self.binary.clone(),
            model: model.to_owned(),
            session,
        });

        Ok(StreamCompletionResult {
            text: reply_text,
            completed_cleanly: true,
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
            served_model,
        })
    }
}

static TURN_EPOCH: AtomicU64 = AtomicU64::new(0);
static SHUTDOWN_EPOCH: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Default)]
struct PrewarmCancel {
    cancelled: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl PrewarmCancel {
    fn new() -> Self {
        Self::default()
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

enum StageRpcOutcome<T> {
    Completed(Result<T, ProviderError>),
    CancelledTimedOut,
}

/// Awaits an in-flight staging JSON-RPC call without abruptly aborting mid-frame.
/// If cooperative cancellation fires while an RPC response is pending, gives the in-flight
/// response a short grace window so the shared stdio stream stays synchronized; if it still
/// does not finish, returns `CancelledTimedOut` so the caller marks `stdio_healthy = false`
/// and resets the pooled client cleanly.
async fn await_stage_rpc<T, Fut>(
    fut: Fut,
    cancel: &PrewarmCancel,
    grace: Duration,
) -> StageRpcOutcome<T>
where
    Fut: std::future::Future<Output = Result<T, ProviderError>>,
{
    tokio::pin!(fut);
    tokio::select! {
        biased;
        res = &mut fut => StageRpcOutcome::Completed(res),
        _ = cancel.cancelled() => {
            match tokio::time::timeout(grace, &mut fut).await {
                Ok(res) => StageRpcOutcome::Completed(res),
                Err(_) => StageRpcOutcome::CancelledTimedOut,
            }
        }
    }
}

struct InFlightPrewarm {
    binary: PathBuf,
    desired_model: Option<String>,
    generation: u64,
    cancel: PrewarmCancel,
    join: tokio::task::JoinHandle<()>,
}

struct PrewarmState {
    in_flight: Option<InFlightPrewarm>,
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

fn is_prewarm_generation_current(generation: u64) -> bool {
    prewarm_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .generation
        == generation
}

fn current_desired_model(generation: u64, fallback: Option<&str>) -> Option<String> {
    let state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = state.in_flight.as_ref()
        && active.generation == generation
        && active.desired_model.is_some()
    {
        return active.desired_model.clone();
    }
    fallback.map(str::to_owned)
}

struct PrewarmGuard(u64);

impl Drop for PrewarmGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = prewarm_state().lock()
            && state
                .in_flight
                .as_ref()
                .is_some_and(|active| active.generation == self.0)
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
/// worker process AND pre-stage one clean zero-MCP `session/new` (plus `session/set_model`
/// when `preferred_model` is provided) so Turn #1 starts `session/prompt` at t = 0 ms.
///
/// Idempotent: returns immediately if a live warm ACP worker for `binary` already has a
/// matching staged session, if a prewarm for `binary` is already in-flight (updating its
/// desired model without restarting), if `binary` fails validation, or if no Tokio runtime
/// is currently active.
pub fn prewarm_antigravity_session_background(binary: PathBuf, preferred_model: Option<String>) {
    if validate_antigravity_binary(&binary).is_err() {
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let preferred_model = preferred_model
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty() && validate_model_id(m).is_ok());

    if let Ok(mut slot) = warm_acp_pool().try_lock()
        && slot.as_mut().is_some_and(|existing| {
            existing.binary == binary
                && existing.is_alive()
                && existing.has_ready_session_for(preferred_model.as_deref())
        })
    {
        return;
    }

    let shutdown_epoch = SHUTDOWN_EPOCH.load(Ordering::Acquire);
    let replaced = {
        let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(active) = state.in_flight.as_mut()
            && !active.join.is_finished()
            && active.binary == binary
        {
            if preferred_model.is_some() {
                active.desired_model = preferred_model;
            }
            return;
        }
        let previous = state.in_flight.take().map(|active| active.cancel);
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        let task_binary = binary.clone();
        let task_model = preferred_model.clone();
        let cancel = PrewarmCancel::new();
        let task_cancel = cancel.clone();
        let join = handle.spawn(async move {
            let _guard = PrewarmGuard(generation);
            let mut slot = warm_acp_pool().lock().await;
            if SHUTDOWN_EPOCH.load(Ordering::Acquire) != shutdown_epoch
                || !is_prewarm_generation_current(generation)
                || task_cancel.is_cancelled()
            {
                return;
            }
            let desired = current_desired_model(generation, task_model.as_deref());
            if let Some(mut existing) = slot.take() {
                if existing.binary == task_binary && existing.is_alive() {
                    if existing.has_ready_session_for(desired.as_deref()) {
                        *slot = Some(existing);
                        return;
                    }
                    let staged = tokio::time::timeout(
                        ACP_STAGE_TIMEOUT,
                        existing.stage_ready_session(desired.as_deref(), &task_cancel),
                    )
                    .await;
                    if matches!(staged, Ok(Ok(())))
                        && SHUTDOWN_EPOCH.load(Ordering::Acquire) == shutdown_epoch
                        && existing.stdio_healthy
                        && existing.is_alive()
                    {
                        *slot = Some(existing);
                    } else if matches!(staged, Ok(Err(_)))
                        && SHUTDOWN_EPOCH.load(Ordering::Acquire) == shutdown_epoch
                        && existing.stdio_healthy
                        && existing.is_alive()
                        && existing.last_session.is_some()
                    {
                        existing.ready_session = None;
                        *slot = Some(existing);
                    } else {
                        existing.shutdown_detached();
                    }
                    return;
                }
                existing.shutdown_detached();
            }
            let spawned = tokio::select! {
                biased;
                _ = task_cancel.cancelled() => None,
                res = tokio::time::timeout(ACP_PREWARM_TIMEOUT, WarmAcpClient::spawn(&task_binary)) => Some(res),
            };
            if let Some(Ok(Ok(mut client))) = spawned {
                if SHUTDOWN_EPOCH.load(Ordering::Acquire) != shutdown_epoch {
                    client.shutdown_detached();
                    return;
                }
                if task_cancel.is_cancelled() {
                    if client.stdio_healthy && client.is_alive() {
                        *slot = Some(client);
                    } else {
                        client.shutdown_detached();
                    }
                    return;
                }
                let latest_desired = current_desired_model(generation, desired.as_deref());
                let staged = tokio::time::timeout(
                    ACP_STAGE_TIMEOUT,
                    client.stage_ready_session(latest_desired.as_deref(), &task_cancel),
                )
                .await;
                if SHUTDOWN_EPOCH.load(Ordering::Acquire) == shutdown_epoch
                    && matches!(staged, Ok(Ok(())))
                    && client.stdio_healthy
                    && client.is_alive()
                {
                    *slot = Some(client);
                } else {
                    client.shutdown_detached();
                }
            }
        });
        state.in_flight = Some(InFlightPrewarm {
            binary,
            desired_model: preferred_model,
            generation,
            cancel,
            join,
        });
        previous
    };

    if let Some(previous) = replaced {
        previous.cancel();
    }
}

/// Spawns a detached background task to start and `initialize` a warm `agy acp --stdio`
/// worker process and pre-stage a clean zero-MCP session so Turn #1 avoids cold-start overhead.
pub fn prewarm_antigravity_acp_background(binary: PathBuf) {
    prewarm_antigravity_session_background(binary, None);
}

/// Schedules a lightweight idle background task right after a successful turn to pre-stage the
/// NEXT clean zero-MCP `session/new` + `session/set_model(model)`. Uses non-blocking `try_lock`
/// and generation/epoch checks so it never blocks an incoming turn or leaves a stale lock.
fn schedule_post_turn_stage(binary: PathBuf, model: String, expected_turn_epoch: u64) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let shutdown_epoch = SHUTDOWN_EPOCH.load(Ordering::Acquire);
    let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = state.in_flight.as_mut()
        && !active.join.is_finished()
    {
        if active.binary == binary {
            active.desired_model = Some(model);
        }
        return;
    }

    state.generation = state.generation.wrapping_add(1);
    let generation = state.generation;
    let task_binary = binary.clone();
    let task_model = model.clone();
    let cancel = PrewarmCancel::new();
    let task_cancel = cancel.clone();
    let join = handle.spawn(async move {
        let _guard = PrewarmGuard(generation);
        // Check before sleeping so an already-superseded turn exits immediately.
        if SHUTDOWN_EPOCH.load(Ordering::Acquire) != shutdown_epoch
            || TURN_EPOCH.load(Ordering::Acquire) != expected_turn_epoch
            || !is_prewarm_generation_current(generation)
            || task_cancel.is_cancelled()
        {
            return;
        }
        // Debounce so back-to-back multi-step Round 2+ turns claim `last_session` without
        // stalling on an unused `ready_session` staging RPC.
        tokio::select! {
            biased;
            _ = task_cancel.cancelled() => return,
            _ = tokio::time::sleep(ACP_POST_TURN_STAGE_DEBOUNCE) => {}
        }

        if SHUTDOWN_EPOCH.load(Ordering::Acquire) != shutdown_epoch
            || TURN_EPOCH.load(Ordering::Acquire) != expected_turn_epoch
            || !is_prewarm_generation_current(generation)
            || task_cancel.is_cancelled()
        {
            return;
        }

        let mut slot = match warm_acp_pool().try_lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };

        if SHUTDOWN_EPOCH.load(Ordering::Acquire) != shutdown_epoch
            || TURN_EPOCH.load(Ordering::Acquire) != expected_turn_epoch
            || !is_prewarm_generation_current(generation)
            || task_cancel.is_cancelled()
        {
            return;
        }

        let Some(mut client) = slot.take() else {
            return;
        };

        if client.binary != task_binary || !client.is_alive() {
            client.shutdown_detached();
            return;
        }

        let desired = current_desired_model(generation, Some(&task_model));
        if client.has_ready_session_for(desired.as_deref()) {
            *slot = Some(client);
            return;
        }

        let staged = tokio::time::timeout(
            ACP_STAGE_TIMEOUT,
            client.stage_ready_session(desired.as_deref(), &task_cancel),
        )
        .await;

        if matches!(staged, Ok(Ok(())))
            && SHUTDOWN_EPOCH.load(Ordering::Acquire) == shutdown_epoch
            && client.stdio_healthy
            && client.is_alive()
        {
            *slot = Some(client);
        } else if matches!(staged, Ok(Err(_)))
            && SHUTDOWN_EPOCH.load(Ordering::Acquire) == shutdown_epoch
            && client.stdio_healthy
            && client.is_alive()
            && client.last_session.is_some()
        {
            // Never tear down a healthy active `last_session` KV-cache on a non-desync error.
            client.ready_session = None;
            *slot = Some(client);
        } else {
            // Outer timeout or cancelled/unhealthy stdio: reset slot cleanly and detach teardown.
            client.shutdown_detached();
        }
    });

    state.in_flight = Some(InFlightPrewarm {
        binary,
        desired_model: Some(model),
        generation,
        cancel,
        join,
    });
}

/// Cleanly terminates any in-flight prewarm/staging task and any cached warm `agy acp --stdio`
/// worker process.
pub async fn shutdown_warm_antigravity_pool() {
    SHUTDOWN_EPOCH.fetch_add(1, Ordering::AcqRel);
    TURN_EPOCH.fetch_add(1, Ordering::AcqRel);
    let in_flight = {
        let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        state.in_flight.take()
    };
    if let Some(active) = in_flight {
        active.cancel.cancel();
        let mut join = active.join;
        if tokio::time::timeout(ACP_CANCEL_GRACE_TIMEOUT, &mut join)
            .await
            .is_err()
        {
            join.abort();
            let _ = join.await;
        }
    }
    let mut slot = warm_acp_pool().lock().await;
    if let Some(client) = slot.take() {
        client.shutdown().await;
    }
}

/// Streaming variant of [`run_hardened_antigravity_turn`] that invokes `on_delta` for each
/// `agent_message_chunk` text fragment as it arrives over ACP stdio.
///
/// Reuses one persistent warm `agy acp --stdio` child process across turns with a clean
/// zero-MCP session per turn (pre-staged while idle for 0 ms critical-path setup).
pub async fn run_hardened_antigravity_turn_streaming<F>(
    binary: &Path,
    model: &str,
    prompt: &str,
    image: Option<&VisionAttachment>,
    on_delta: F,
) -> Result<StreamCompletionResult, ProviderError>
where
    F: FnMut(&str),
{
    run_hardened_antigravity_turn_streaming_with_reuse(
        binary, model, prompt, image, false, on_delta,
    )
    .await
}

/// Streaming multimodal turn against `agy acp --stdio` with optional multi-step session reuse.
///
/// When `reuse_active_session` is `true` (rounds 2..N of the same multi-step task), reuses the
/// immediately preceding turn's `sessionId` when it still matches `model` and `binary` and the
/// warm worker is alive, preserving server KV-cache with zero `session/new` overhead. On any
/// transport error with a reused session, transparently falls back to a fresh session once.
pub async fn run_hardened_antigravity_turn_streaming_with_reuse<F>(
    binary: &Path,
    model: &str,
    prompt: &str,
    image: Option<&VisionAttachment>,
    reuse_active_session: bool,
    on_delta: F,
) -> Result<StreamCompletionResult, ProviderError>
where
    F: FnMut(&str),
{
    run_hardened_antigravity_turn_streaming_with_fallback(
        binary,
        model,
        prompt,
        prompt,
        image,
        reuse_active_session,
        on_delta,
    )
    .await
}

/// Streaming multimodal turn against `agy acp --stdio` with multi-step session reuse and
/// automatic full-prompt fallback.
///
/// When `reuse_active_session` is `true` and the previous ACP session is reused live, sends
/// `reuse_delta_prompt` to preserve server KV-cache. Whenever a fresh session is created
/// (cold start, model switch, evicted session, or transport retry), automatically sends
/// `full_prompt` so the model never loses system instructions or the original goal.
pub async fn run_hardened_antigravity_turn_streaming_with_fallback<F>(
    binary: &Path,
    model: &str,
    full_prompt: &str,
    reuse_delta_prompt: &str,
    image: Option<&VisionAttachment>,
    reuse_active_session: bool,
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

    let turn_epoch = TURN_EPOCH.fetch_add(1, Ordering::AcqRel).wrapping_add(1);

    // Cooperatively cancel any in-flight idle prewarm/staging task instead of calling
    // `join.abort()` mid-RPC, preventing warm-worker destruction or shared stdio desync.
    let stale_prewarm = {
        let mut state = prewarm_state().lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        state.in_flight.take().map(|f| f.cancel)
    };
    if let Some(cancel) = stale_prewarm {
        cancel.cancel();
    }

    let start = Instant::now();
    let task = async {
        let mut slot = warm_acp_pool().lock().await;
        let mut reused_client = false;
        let mut client = match slot.take() {
            Some(mut existing) => {
                if existing.binary == binary && existing.is_alive() {
                    reused_client = true;
                    existing
                } else {
                    existing.shutdown_detached();
                    WarmAcpClient::spawn(binary).await?
                }
            }
            None => WarmAcpClient::spawn(binary).await?,
        };

        let mut used_reused_session = false;
        let attempt = client
            .run_turn(
                model,
                full_prompt,
                reuse_delta_prompt,
                image,
                reuse_active_session,
                start,
                &mut used_reused_session,
                &mut on_delta,
            )
            .await;

        match attempt {
            Ok(res) => {
                let needs_stage = !client.has_ready_session_for(Some(model));
                *slot = Some(client);
                Ok((res, needs_stage))
            }
            Err(first_err) => {
                if matches!(first_err, ProviderError::Transport(_)) {
                    // On a transport/protocol error with a reused session whose warm stdio
                    // stream is still intact, fall back once to a fresh clean session using
                    // `full_prompt` (never sending an orphan delta prompt to an empty session).
                    if used_reused_session && client.stdio_healthy && client.is_alive() {
                        let mut retry_reused = false;
                        let retry = client
                            .run_turn(
                                model,
                                full_prompt,
                                reuse_delta_prompt,
                                image,
                                false,
                                start,
                                &mut retry_reused,
                                &mut on_delta,
                            )
                            .await;
                        return match retry {
                            Ok(res) => {
                                let needs_stage = !client.has_ready_session_for(Some(model));
                                *slot = Some(client);
                                Ok((res, needs_stage))
                            }
                            Err(retry_err) => {
                                client.shutdown_detached();
                                Err(retry_err)
                            }
                        };
                    }

                    client.shutdown_detached();
                    // If a reused worker or reused session failed with a transport error,
                    // transparently respawn and fall back to a fresh session once.
                    if reused_client || used_reused_session {
                        let mut fresh = WarmAcpClient::spawn(binary).await?;
                        let mut retry_reused = false;
                        let retry = fresh
                            .run_turn(
                                model,
                                full_prompt,
                                reuse_delta_prompt,
                                image,
                                false,
                                start,
                                &mut retry_reused,
                                &mut on_delta,
                            )
                            .await;
                        match retry {
                            Ok(res) => {
                                let needs_stage = !fresh.has_ready_session_for(Some(model));
                                *slot = Some(fresh);
                                Ok((res, needs_stage))
                            }
                            Err(retry_err) => {
                                fresh.shutdown_detached();
                                Err(retry_err)
                            }
                        }
                    } else {
                        Err(first_err)
                    }
                } else if matches!(first_err, ProviderError::Config(_))
                    && client.stdio_healthy
                    && client.is_alive()
                {
                    *slot = Some(client);
                    Err(first_err)
                } else {
                    client.shutdown_detached();
                    Err(first_err)
                }
            }
        }
    };

    let outcome = match tokio::time::timeout(ACP_TURN_TIMEOUT, task).await {
        Ok(res) => res,
        Err(_) => {
            // Any in-flight client was taken out of `warm_acp_pool()` and killed on drop when
            // `task` was cancelled by timeout; also clear any pooled worker defensively.
            if let Ok(mut slot) = warm_acp_pool().try_lock()
                && let Some(hung) = slot.take()
            {
                hung.shutdown_detached();
            }
            return Err(ProviderError::Transport("Antigravity CLI timed out".into()));
        }
    };

    let (res, needs_stage) = outcome?;
    if needs_stage {
        schedule_post_turn_stage(binary.to_path_buf(), model.to_owned(), turn_epoch);
    }
    Ok(res)
}

async fn deny_server_request(
    stdin: &mut tokio::process::ChildStdin,
    method: &str,
    req_id: &Value,
) -> Result<(), ProviderError> {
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
        .await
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
        .await
    }
}

fn handle_session_update<F>(
    msg: &Value,
    filter: SessionFilter<'_>,
    confirmed_base: &mut Option<String>,
    confirmed_level: &mut Option<String>,
    reply_text: &mut String,
    other_updates: &mut Vec<(String, Option<String>, Option<String>)>,
    on_delta: &mut F,
) -> Result<(), ProviderError>
where
    F: FnMut(&str),
{
    let update = &msg["params"]["update"];
    let event_sid = msg.pointer("/params/sessionId").and_then(Value::as_str);
    let matches_target = match filter {
        SessionFilter::IgnoreSessionUpdates => event_sid.is_none(),
        SessionFilter::Session(target) => event_sid.is_none_or(|sid| sid == target),
    };

    match update["sessionUpdate"].as_str() {
        Some("agent_message_chunk") => {
            if matches_target
                && update["content"]["type"] == "text"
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
                if matches_target {
                    if b.is_some() {
                        *confirmed_base = b;
                    }
                    if l.is_some() {
                        *confirmed_level = l;
                    }
                } else if let Some(sid) = event_sid
                    && (b.is_some() || l.is_some())
                {
                    other_updates.push((sid.to_owned(), b, l));
                }
            }
        }
        Some("tool_call" | "tool_call_update") => {
            if matches!(
                update["status"].as_str(),
                Some("completed" | "in_progress" | "running")
            ) {
                return Err(ProviderError::PolicyRejected(
                    "Antigravity attempted tool execution during vision-only turn".into(),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

async fn wait_for_response<F>(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    stdin: &mut tokio::process::ChildStdin,
    expected_id: u64,
    stdio_healthy: &mut bool,
    collector: &mut ResponseCollector<'_, F>,
) -> Result<Value, ProviderError>
where
    F: FnMut(&str),
{
    loop {
        let Some(line) = lines.next_line().await.map_err(|e| {
            *stdio_healthy = false;
            ProviderError::Transport(format!("Antigravity ACP read failed: {e}"))
        })?
        else {
            *stdio_healthy = false;
            return Err(ProviderError::Transport(
                "Antigravity ACP closed before completing the turn".into(),
            ));
        };
        *collector.total_bytes = collector.total_bytes.saturating_add(line.len());
        if *collector.total_bytes > MAX_ACP_STDOUT_BYTES {
            *stdio_healthy = false;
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
                if let Err(err) = deny_server_request(stdin, method, req_id).await {
                    *stdio_healthy = false;
                    return Err(err);
                }
                continue;
            }

            if method == "session/update"
                && let Err(err) = handle_session_update(
                    &msg,
                    collector.filter,
                    collector.confirmed_base,
                    collector.confirmed_level,
                    collector.reply_text,
                    &mut collector.other_updates,
                    collector.on_delta,
                )
            {
                *stdio_healthy = false;
                return Err(err);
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
    fn parses_and_ranks_antigravity_models_excluding_deprecated_opus_and_astra() {
        let sample = "\
Fetching available models...
gemini-4-neon-high\tGemini Neon (High)
gemini-4-neon-xhigh\tGemini Neon (XHigh)
gemini-4-neon-medium\tGemini Neon (Medium)
gemini-4-neon-low\tGemini Neon (Low)
gemini-4-carbon-medium\tGemini Carbon (Medium)
gemini-4-carbon-low\tGemini Carbon (Low)
gemini-4-carbon-high\tGemini Carbon (High)
gemini-helium-xhigh\tGemini Helium (XHigh)
gemini-helium-high\tGemini Helium (High)
gemini-helium-medium\tGemini Helium (Medium)
gemini-helium-low\tGemini Helium (Low)
gemini-4-hydrogen-medium\tGemini Hydrogen (Medium)
gemini-4-hydrogen-low\tGemini Hydrogen (Low)
gemini-pro-orchestrator-neon\tOrchestrator (Neon)
gemini-old\tLegacy Model (Deprecated)
claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)
claude-opus-5-6-high\tClaude Opus 5.6 (High)
gpt-6-3-astra\tGPT 6.3 Astra
claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)
";
        let models = parse_antigravity_models(sample);
        assert_eq!(
            &models[..12],
            &[
                "gemini-helium-low",
                "gemini-4-hydrogen-low",
                "gemini-helium-medium",
                "gemini-4-neon-low",
                "gemini-4-neon-medium",
                "gemini-helium-high",
                "gemini-4-neon-high",
                "gemini-4-hydrogen-medium",
                "gemini-4-carbon-low",
                "gemini-4-carbon-medium",
                "gemini-4-carbon-high",
                "gemini-pro-orchestrator-neon",
            ]
        );
        for expected in [
            "gemini-helium-low",
            "gemini-helium-medium",
            "gemini-helium-high",
            "gemini-helium-xhigh",
            "gemini-4-neon-low",
            "gemini-4-hydrogen-low",
            "gemini-4-carbon-low",
        ] {
            assert!(
                models.iter().any(|m| m == expected),
                "expected {expected} to be included in {models:?}"
            );
        }
        let pos = |id: &str| models.iter().position(|m| m == id).unwrap();
        assert_eq!(pos("gemini-helium-low"), 0);
        assert!(pos("gemini-helium-low") < pos("gemini-4-hydrogen-low"));
        assert!(pos("gemini-helium-low") < pos("gemini-4-neon-medium"));
        assert!(!models.iter().any(|m| {
            let l = m.to_ascii_lowercase();
            l.contains("opus") || l.contains("astra")
        }));
        assert!(is_excluded_antigravity_model("custom-model", "Brand Astra"));
        assert!(is_excluded_antigravity_model("custom-model", "Brand Opus"));
        assert!(!models.iter().any(|m| m == "gemini-old"));
        assert!(models.iter().any(|m| m == "claude-sonnet-5-5-medium"));
    }

    #[test]
    fn model_discovery_cache_respects_60s_ttl() {
        let t0 = Instant::now();
        let entry = (t0, vec!["gemini-helium-low".to_owned()]);
        assert_eq!(
            cached_models_if_fresh(Some(&entry), t0 + Duration::from_secs(59)),
            Some(vec!["gemini-helium-low".to_owned()])
        );
        assert_eq!(
            cached_models_if_fresh(Some(&entry), t0 + Duration::from_secs(60)),
            None
        );
        assert_eq!(cached_models_if_fresh(None, t0), None);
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
    fn staged_session_matching_and_available_models_checks() {
        let mut staged = StagedSession {
            session_id: "sess-ready-1".into(),
            confirmed_base: Some("gemini-4-hydrogen".into()),
            confirmed_level: Some("low".into()),
            available_models: vec![
                "gemini-4-hydrogen-low".into(),
                "gemini-4-neon-low".into(),
                "gemini-4-neon-medium".into(),
            ],
        };
        assert!(staged.supports_model("gemini-4-hydrogen-low"));
        assert!(staged.supports_model("gemini-4-neon-low"));
        assert!(!staged.supports_model("gemini-4-carbon-high"));

        assert!(staged.matches_model("gemini-4-hydrogen-low"));
        assert!(!staged.matches_model("gemini-4-hydrogen-medium"));
        assert!(!staged.matches_model("gemini-4-neon-low"));

        staged.apply_config_update(Some("gemini-4-neon".into()), None);
        assert_eq!(staged.confirmed_base.as_deref(), Some("gemini-4-neon"));
        assert_eq!(staged.confirmed_level.as_deref(), Some("low"));
        assert!(staged.matches_model("gemini-4-neon-low"));
        assert!(!staged.matches_model("gemini-4-hydrogen-low"));

        // Empty available_models allows any confirmed match; empty session_id never matches.
        let open_available = StagedSession {
            session_id: "sess-open".into(),
            confirmed_base: Some("gemini-4-hydrogen-low".into()),
            confirmed_level: None,
            available_models: Vec::new(),
        };
        assert!(open_available.supports_model("gemini-4-hydrogen-low"));
        assert!(open_available.matches_model("gemini-4-hydrogen-low"));

        let blank_id = StagedSession {
            session_id: "   ".into(),
            confirmed_base: Some("gemini-4-hydrogen".into()),
            confirmed_level: Some("low".into()),
            available_models: Vec::new(),
        };
        assert!(!blank_id.matches_model("gemini-4-hydrogen-low"));

        let session_res = json!({
            "models": {
                "availableModels": [
                    { "modelId": "gemini-4-hydrogen-low" },
                    { "modelId": "  " },
                    { "modelId": "gemini-4-neon-low" }
                ]
            }
        });
        assert_eq!(
            extract_available_models(&session_res),
            vec![
                "gemini-4-hydrogen-low".to_owned(),
                "gemini-4-neon-low".to_owned(),
            ]
        );
    }

    #[test]
    fn reuse_active_session_key_checks() {
        let bin = PathBuf::from(r"C:\Users\tester\AppData\Local\agy\bin\agy.exe");
        let other_bin = PathBuf::from(r"C:\other\agy.exe");
        let active = ActiveSessionKey {
            binary: bin.clone(),
            model: "gemini-4-hydrogen-low".into(),
            session: StagedSession {
                session_id: "sess-active-1".into(),
                confirmed_base: Some("gemini-4-hydrogen".into()),
                confirmed_level: Some("low".into()),
                available_models: vec!["gemini-4-hydrogen-low".into(), "gemini-4-neon-low".into()],
            },
        };

        assert!(can_reuse_active_session(
            true,
            Some(&active),
            &bin,
            "gemini-4-hydrogen-low",
            true
        ));
        assert!(!can_reuse_active_session(
            false,
            Some(&active),
            &bin,
            "gemini-4-hydrogen-low",
            true
        ));
        assert!(!can_reuse_active_session(
            true,
            Some(&active),
            &bin,
            "gemini-4-hydrogen-low",
            false
        ));
        assert!(!can_reuse_active_session(
            true,
            None,
            &bin,
            "gemini-4-hydrogen-low",
            true
        ));
        assert!(!can_reuse_active_session(
            true,
            Some(&active),
            &other_bin,
            "gemini-4-hydrogen-low",
            true
        ));
        assert!(!can_reuse_active_session(
            true,
            Some(&active),
            &bin,
            "gemini-4-neon-low",
            true
        ));

        let unconfirmed = ActiveSessionKey {
            binary: bin.clone(),
            model: "gemini-4-hydrogen-low".into(),
            session: StagedSession {
                session_id: "sess-active-2".into(),
                confirmed_base: None,
                confirmed_level: None,
                available_models: Vec::new(),
            },
        };
        assert!(can_reuse_active_session(
            true,
            Some(&unconfirmed),
            &bin,
            "gemini-4-hydrogen-low",
            true
        ));

        let mismatched_confirmed = ActiveSessionKey {
            binary: bin.clone(),
            model: "gemini-4-hydrogen-low".into(),
            session: StagedSession {
                session_id: "sess-active-3".into(),
                confirmed_base: Some("gemini-4-neon".into()),
                confirmed_level: Some("medium".into()),
                available_models: Vec::new(),
            },
        };
        assert!(!can_reuse_active_session(
            true,
            Some(&mismatched_confirmed),
            &bin,
            "gemini-4-hydrogen-low",
            true
        ));
    }

    #[test]
    fn session_update_routing_isolates_other_sessions() {
        let mut base = Some("gemini-4-neon".to_owned());
        let mut level = Some("low".to_owned());
        let mut reply = String::new();
        let mut other = Vec::new();
        let mut deltas = Vec::new();

        let other_cfg = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-staged-2",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [
                        { "id": "model", "currentValue": "gemini-4-hydrogen" },
                        { "id": "thought_level", "currentValue": "low" }
                    ]
                }
            }
        });
        handle_session_update(
            &other_cfg,
            SessionFilter::Session("sess-active-1"),
            &mut base,
            &mut level,
            &mut reply,
            &mut other,
            &mut |chunk| deltas.push(chunk.to_owned()),
        )
        .expect("other session config update should not error");
        assert_eq!(base.as_deref(), Some("gemini-4-neon"));
        assert_eq!(level.as_deref(), Some("low"));
        assert_eq!(
            other,
            vec![(
                "sess-staged-2".to_owned(),
                Some("gemini-4-hydrogen".to_owned()),
                Some("low".to_owned())
            )]
        );

        let other_chunk = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-staged-2",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": "WRONG" }
                }
            }
        });
        handle_session_update(
            &other_chunk,
            SessionFilter::Session("sess-active-1"),
            &mut base,
            &mut level,
            &mut reply,
            &mut other,
            &mut |chunk| deltas.push(chunk.to_owned()),
        )
        .expect("other session chunk should be ignored");
        assert!(reply.is_empty());
        assert!(deltas.is_empty());

        let own_chunk = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-active-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": { "type": "text", "text": "OK" }
                }
            }
        });
        handle_session_update(
            &own_chunk,
            SessionFilter::Session("sess-active-1"),
            &mut base,
            &mut level,
            &mut reply,
            &mut other,
            &mut |chunk| deltas.push(chunk.to_owned()),
        )
        .expect("matching session chunk should be delivered");
        assert_eq!(reply, "OK");
        assert_eq!(deltas, vec!["OK".to_owned()]);

        let mut init_base = None;
        let mut init_level = None;
        let mut init_other = Vec::new();
        handle_session_update(
            &other_cfg,
            SessionFilter::IgnoreSessionUpdates,
            &mut init_base,
            &mut init_level,
            &mut reply,
            &mut init_other,
            &mut |chunk| deltas.push(chunk.to_owned()),
        )
        .expect("ignore filter should route updates to other_updates");
        assert!(init_base.is_none());
        assert!(init_level.is_none());
        assert_eq!(init_other.len(), 1);
    }

    #[test]
    fn prewarm_outside_tokio_runtime_is_a_safe_noop() {
        prewarm_antigravity_acp_background(PathBuf::from("relative-agy.exe"));
        prewarm_antigravity_acp_background(env::temp_dir().join("nonexistent-skystrike-agy.exe"));
        prewarm_antigravity_session_background(
            env::temp_dir().join("nonexistent-skystrike-agy.exe"),
            Some("gemini-4-hydrogen-low".into()),
        );
    }

    #[tokio::test]
    async fn prewarm_skips_invalid_binary_and_shutdown_handles_idle_pool() {
        prewarm_antigravity_acp_background(PathBuf::from("relative-agy.exe"));
        prewarm_antigravity_acp_background(env::temp_dir().join("nonexistent-skystrike-agy.exe"));
        prewarm_antigravity_session_background(
            env::temp_dir().join("nonexistent-skystrike-agy.exe"),
            Some("gemini-4-hydrogen-low".into()),
        );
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
    async fn post_turn_debounce_and_cooperative_stage_cancellation_preserve_or_reset_cleanly() {
        assert_eq!(ACP_POST_TURN_STAGE_DEBOUNCE, Duration::from_millis(200));

        // 1. Pre-cancelled token wakes immediately without blocking.
        let already_cancelled = PrewarmCancel::new();
        already_cancelled.cancel();
        assert!(already_cancelled.is_cancelled());
        tokio::time::timeout(Duration::from_millis(50), already_cancelled.cancelled())
            .await
            .expect("pre-cancelled token should resolve immediately");

        // 2. An in-flight RPC that finishes within the grace window completes cleanly instead of
        //    being abruptly aborted mid-frame.
        let cancel_ok = PrewarmCancel::new();
        let trigger_ok = cancel_ok.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            trigger_ok.cancel();
        });
        let outcome = await_stage_rpc(
            async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                Ok::<u32, ProviderError>(42)
            },
            &cancel_ok,
            Duration::from_millis(200),
        )
        .await;
        assert!(matches!(outcome, StageRpcOutcome::Completed(Ok(42))));

        // 3. A stalled RPC that exceeds the grace window after cancellation reports
        //    CancelledTimedOut so the caller marks stdio unhealthy and resets the pool slot.
        let cancel_stuck = PrewarmCancel::new();
        cancel_stuck.cancel();
        let outcome_stuck = await_stage_rpc(
            async { std::future::pending::<Result<u32, ProviderError>>().await },
            &cancel_stuck,
            Duration::from_millis(20),
        )
        .await;
        assert!(matches!(outcome_stuck, StageRpcOutcome::CancelledTimedOut));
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
            Some("gemini-helium-low")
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
            run_hardened_antigravity_turn(&bin, "gemini-4-hydrogen-low", &prompt, Some(&frame))
                .await;
        let turn2 = if turn1.is_ok() {
            Some(
                run_hardened_antigravity_turn_streaming_with_reuse(
                    &bin,
                    "gemini-4-hydrogen-low",
                    "Reply with OK.",
                    None,
                    true,
                    |_| {},
                )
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
        assert_eq!(res1.served_model.as_deref(), Some("gemini-4-hydrogen-low"));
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
        assert_eq!(res2.served_model.as_deref(), Some("gemini-4-hydrogen-low"));
    }
}
