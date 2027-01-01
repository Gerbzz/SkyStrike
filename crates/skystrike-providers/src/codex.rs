use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::cli_agents::{probe_ok, read_capped};
use crate::cli_diagnostics::{auth_failure, error_diagnostic, process_diagnostic};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

use crate::ProviderError;
use crate::router::{ModelVerificationState, ProviderRoute, identified};

pub const CODEX_TOOL_NAME: &str = "skystrike_commands";
pub const MAX_LINES_PER_CALL: usize = 24;

/// Codex built-in features forcibly disabled so the subscription planner cannot touch shells,
/// files, browsers, or external MCP tools directly (`ownServersOff`).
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
    "js_repl",
    "code_mode",
    "shell_snapshot",
    "in_app_local_automation",
    "plugin_hooks",
];

/// Allowlist for legacy app-server protocol tests. The exec reader accepts text only.
pub const ALLOWED_THREAD_ITEMS: &[&str] = &[
    "userMessage",
    "agentMessage",
    "reasoning",
    "plan",
    "dynamicToolCall",
    "contextCompaction",
];

/// Legacy app-server protocol fixture. Live turns use `codex exec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexLaunchSpec {
    pub binary_path: PathBuf,
    pub args: Vec<String>,
    pub sandbox_mode: String,
    pub network_access: bool,
}

/// Builds a read-only app-server launch spec for protocol guard tests.
pub fn build_hardened_codex_launch(
    binary_path: PathBuf,
    supported_features: &[String],
) -> Result<CodexLaunchSpec, ProviderError> {
    if !binary_path.is_absolute() {
        return Err(ProviderError::PolicyRejected(
            "Codex binary path must be absolute".into(),
        ));
    }
    if !supported_features.is_empty() && !supported_features.iter().any(|f| f == "shell_tool") {
        return Err(ProviderError::PolicyRejected(
            "Refusing Codex CLI that cannot disable shell_tool".into(),
        ));
    }

    let mut args = vec!["app-server".to_string()];
    for &feat in DISABLE_FEATURES {
        if supported_features.is_empty() || supported_features.iter().any(|f| f == feat) {
            args.push("--disable".into());
            args.push(feat.into());
        }
    }
    // app-server accepts configuration overrides, whereas --sandbox is
    // specific to exec. Fail closed even with a configured user profile.
    for setting in [
        "sandbox_mode=\"read-only\"",
        "approval_policy=\"never\"",
        "web_search=\"disabled\"",
        "mcp_servers={}",
        "project_doc_max_bytes=0",
    ] {
        args.extend(["-c".into(), setting.into()]);
    }

    Ok(CodexLaunchSpec {
        binary_path,
        args,
        sandbox_mode: "read-only".into(),
        network_access: false,
    })
}

/// Dynamic tool schema used by the legacy app-server protocol tests.
pub fn codex_dynamic_tool_spec() -> Value {
    json!({
        "type": "function",
        "name": CODEX_TOOL_NAME,
        "description": "Deliver SkyStrike action DSL command lines, one command per string, checked by SafetyGate before execution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": MAX_LINES_PER_CALL
                }
            },
            "required": ["lines"],
            "additionalProperties": false
        }
    })
}

/// Legacy app-server guard for testing that MCP status lists no enabled servers.
pub fn assert_no_enabled_mcp_servers(status_response: &Value) -> Result<(), ProviderError> {
    let result = status_response.get("result").unwrap_or(status_response);
    if !status_response["error"].is_null() || !result["nextCursor"].is_null() {
        return Err(ProviderError::PolicyRejected(
            "Incomplete Codex MCP status".into(),
        ));
    }
    let servers = status_response
        .get("result")
        .and_then(|r| {
            r.get("data")
                .or_else(|| r.get("servers"))
                .or_else(|| r.get("mcpServers"))
        })
        .or_else(|| status_response.get("servers"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            ProviderError::PolicyRejected("Malformed mcpServerStatus/list response".into())
        })?;

    for srv in servers {
        let enabled = srv.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
        let name = srv
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if enabled {
            return Err(ProviderError::PolicyRejected(format!(
                "Codex MCP server '{name}' is still enabled; failing closed"
            )));
        }
    }
    Ok(())
}

/// Validates thread item types in app-server protocol tests.
pub fn validate_thread_item_type(item_type: &str) -> Result<(), ProviderError> {
    if ALLOWED_THREAD_ITEMS.contains(&item_type) {
        Ok(())
    } else {
        Err(ProviderError::PolicyRejected(format!(
            "Disallowed Codex item type: {item_type}"
        )))
    }
}

/// Verifies Windows security descriptor ownership/DACL on a Codex state directory (`GetSecurityInfo`).
pub fn verify_state_dir_security(path: &Path) -> Result<(), ProviderError> {
    if !path.exists() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::Foundation::{CloseHandle, GENERIC_READ, HLOCAL, LocalFree};
        use windows::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
        use windows::Win32::Security::{
            DACL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
        };
        use windows::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
            FILE_SHARE_WRITE, OPEN_EXISTING,
        };
        use windows::core::PCWSTR;

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe {
            CreateFileW(
                PCWSTR(wide.as_ptr()),
                GENERIC_READ.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                None,
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                None,
            )
        }
        .map_err(|e| {
            ProviderError::PolicyRejected(format!("CreateFileW({}): {e}", path.display()))
        })?;

        let mut sd = PSECURITY_DESCRIPTOR::default();
        let err = unsafe {
            GetSecurityInfo(
                handle,
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                None,
                None,
                None,
                None,
                Some(&mut sd),
            )
        };
        unsafe {
            let _ = CloseHandle(handle);
            if !sd.0.is_null() {
                let _ = LocalFree(Some(HLOCAL(sd.0)));
            }
        }
        if err != windows::Win32::Foundation::ERROR_SUCCESS {
            return Err(ProviderError::PolicyRejected(format!(
                "GetSecurityInfo failed: {err:?}"
            )));
        }
    }
    Ok(())
}

// The Windows npm shim is a shell script. Resolve its native executable instead
// of passing untrusted prompt/model text to a command interpreter.
pub(crate) fn native_executable(path: &Path) -> Result<PathBuf, ProviderError> {
    if !path.is_absolute() {
        return Err(ProviderError::PolicyRejected(
            "Choose an absolute Codex path".into(),
        ));
    }
    #[cfg(windows)]
    let path = match path.extension().and_then(|v| v.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("exe") => path.to_owned(),
        ext if ext
            .is_some_and(|v| v.eq_ignore_ascii_case("cmd") || v.eq_ignore_ascii_case("ps1"))
            || path
                .file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("codex")) =>
        {
            let parent = path
                .parent()
                .ok_or_else(|| ProviderError::Config("Invalid Codex shim path".into()))?;
            let modules = parent.join("node_modules");
            let arch = if cfg!(target_arch = "aarch64") {
                "aarch64-pc-windows-msvc"
            } else {
                "x86_64-pc-windows-msvc"
            };
            let package = if cfg!(target_arch = "aarch64") {
                "@openai/codex-win32-arm64"
            } else {
                "@openai/codex-win32-x64"
            };
            [
                modules.join("@openai/codex/node_modules").join(package),
                modules.join(package),
                modules.join("@openai/codex"),
            ]
            .into_iter()
            .map(|root| root.join("vendor").join(arch))
            .flat_map(|vendor| [vendor.join("bin/codex.exe"), vendor.join("codex/codex.exe")])
            .find(|p| p.is_file())
            .ok_or_else(|| ProviderError::Config("Codex native executable unavailable".into()))?
        }
        _ => {
            return Err(ProviderError::PolicyRejected(
                "Expected a native Codex executable".into(),
            ));
        }
    };
    if !path.is_file() {
        return Err(ProviderError::Config("Codex executable unavailable".into()));
    }
    Ok(path.to_path_buf())
}

fn exec_args(model: &str) -> Result<Vec<String>, ProviderError> {
    if model.is_empty()
        || model.starts_with('-')
        || !model
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return Err(ProviderError::Config("Invalid Codex model".into()));
    }
    let mut args = vec![
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--sandbox",
        "read-only",
        "--disable",
        "shell_tool",
        "--disable",
        "unified_exec",
        "-c",
        "approval_policy=\"never\"",
        "-c",
        "web_search=\"disabled\"",
        "-c",
        "mcp_servers={}",
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "features.skip_host_skill_discovery=true",
        "-c",
        "forced_login_method=\"chatgpt\"",
        "-c",
        "model_provider=\"openai\"",
        "--model",
        model,
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    // Config keys also work for features which are absent on older versions.
    for &feature in DISABLE_FEATURES {
        // The modern web_search="disabled" option covers both deprecated
        // web flags. Setting either flag emits an error item before the turn.
        if matches!(
            feature,
            "shell_tool" | "unified_exec" | "web_search_cached" | "web_search_request"
        ) {
            continue;
        }
        args.extend(["-c".into(), format!("features.{feature}=false")]);
    }
    args.push("-".into()); // stdin only, including on Windows
    Ok(args)
}

fn failed_exec(stdout: &[u8], stderr: &[u8]) -> ProviderError {
    codex_failure(&process_diagnostic(stdout, stderr))
}

fn codex_failure(diagnostic: &str) -> ProviderError {
    let lower = diagnostic.to_ascii_lowercase();
    if lower.contains("model")
        && (lower.contains("not supported") || lower.contains("model_not_found"))
    {
        return ProviderError::Config("Choose a model available in this Codex account".into());
    }
    if auth_failure(&lower) {
        ProviderError::Config("Sign in to ChatGPT with Codex".into())
    } else {
        // The CLI can echo the request or credentials. Never forward raw diagnostics.
        ProviderError::Transport("Codex failed to complete the turn".into())
    }
}

#[cfg(test)]
fn parse_exec_output(stdout: &[u8]) -> Result<String, ProviderError> {
    parse_identified_turn(stdout, "test").map(|(answer, _)| answer)
}

fn parse_identified_turn(
    stdout: &[u8],
    requested: &str,
) -> Result<(String, Option<String>), ProviderError> {
    let invalid = || ProviderError::Transport("Incomplete or malformed Codex turn".into());
    let mut answer = None;
    let mut served: Option<String> = None;
    let mut thread_seen = false;
    let mut started = false;
    let mut complete = false;
    for line in std::str::from_utf8(stdout)
        .map_err(|_| invalid())?
        .lines()
        .filter(|s| !s.trim().is_empty())
    {
        let event: Value = serde_json::from_str(line).map_err(|_| invalid())?;
        if let Some(diagnostic) = error_diagnostic(&event) {
            // CLI 0.177 emits one configuration warning as a startup error
            // item. Never let it mask another field such as an HTTP failure.
            let item = &event["item"];
            if thread_seen
                && !started
                && event["type"] == "item.completed"
                && item["type"] == "error"
                && item["message"].as_str().is_some_and(|msg| {
                    msg.starts_with(
                        "Under-development features enabled: skip_host_skill_discovery.",
                    )
                })
                && event
                    .as_object()
                    .is_some_and(|o| o.keys().all(|k| matches!(k.as_str(), "type" | "item")))
                && item.as_object().is_some_and(|o| {
                    o.keys()
                        .all(|k| matches!(k.as_str(), "type" | "id" | "message"))
                })
            {
                continue;
            }
            return Err(codex_failure(&diagnostic));
        }
        let terminal = event["type"] == "turn.completed";
        let mut has_status = false;
        for (index, part) in [
            &event,
            &event["turn"],
            &event["response"],
            &event["item"],
            &event["usage"],
        ]
        .into_iter()
        .enumerate()
        {
            if crate::cli_agents::terminal_conflict(part) {
                return Err(invalid());
            }
            if let Some(status) = part.get("status") {
                if status == "completed" {
                    // Item and usage metadata cannot attest to the whole turn.
                    has_status |= index < 3;
                } else if terminal
                    || event["type"] == "item.completed"
                    || !matches!(status.as_str(), Some("started" | "in_progress"))
                {
                    return Err(invalid());
                }
            }
        }
        // exec 0.177.3 emits usage instead of a status. Explicit conflicting
        // statuses were rejected above, even in the presence of usage.
        if terminal
            && event
                .get("usage")
                .map_or(!has_status, |usage| !usage.is_object())
        {
            return Err(invalid());
        }
        for value in [
            event.get("model"),
            event.pointer("/turn/model"),
            event.pointer("/response/model"),
            event.pointer("/item/model"),
        ]
        .into_iter()
        .flatten()
        {
            let model = value.as_str().ok_or_else(invalid)?.trim();
            if !crate::streaming::probe_model_matches(ProviderRoute::ChatGptCodex, requested, model)
                || served.as_deref().is_some_and(|old| old != model)
            {
                return Err(ProviderError::Transport(
                    "Unexpected serving model in Codex turn".into(),
                ));
            }
            served = Some(model.to_owned());
        }
        match event["type"].as_str() {
            Some("thread.started") if !thread_seen && !started => thread_seen = true,
            Some("turn.started") if !started => started = true,
            Some("item.started" | "item.updated" | "item.completed") if started && !complete => {
                let item = &event["item"];
                match item["type"].as_str() {
                    Some("reasoning") => {}
                    Some("agent_message") => {
                        // Never use an interim explanation when a subsequent
                        // message is interrupted or only commentary arrives.
                        answer = None;
                        if event["type"] == "item.completed"
                            && item
                                .get("phase")
                                .is_none_or(|p| p.is_null() || p == "final_answer")
                            && item.get("status").is_none_or(|s| s == "completed")
                        {
                            answer = item["text"]
                                .as_str()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(String::from);
                        }
                    }
                    _ => {
                        return Err(ProviderError::PolicyRejected(
                            "Codex attempted a non-text operation".into(),
                        ));
                    }
                }
            }
            Some("turn.completed") if started && !complete => complete = true,
            _ => return Err(invalid()),
        }
    }
    if !complete {
        return Err(invalid());
    }
    Ok((answer.ok_or_else(invalid)?, served))
}

// exec 0.177.3 omits the serving ID from stdout. Its WebSocket receive trace
// includes the server's completed Response. Bind that evidence to this child's
// exact final answer. Request settings and warm-up calls cannot prove identity.
fn confirm_codex_model(
    stderr: &[u8],
    requested: &str,
    answer: &str,
    mut served: Option<String>,
) -> Result<Option<String>, ProviderError> {
    let invalid = || ProviderError::Transport("Inconsistent Codex response identity".into());
    let mut seen = false;
    for line in stderr.split(|&b| b == b'\n') {
        let Some((timestamp, trace)) = std::str::from_utf8(line)
            .ok()
            .and_then(|s| s.split_once(' '))
        else {
            continue;
        };
        let Some(payload) = trace.strip_prefix("TRACE tungstenite::protocol: Received message ")
        else {
            continue;
        };
        if !timestamp.ends_with('Z') || !payload.starts_with('{') {
            continue;
        }
        let event: Value = serde_json::from_str(payload).map_err(|_| invalid())?;
        match event["type"].as_str() {
            Some("response.failed" | "response.incomplete" | "error") => return Err(invalid()),
            Some("response.completed") => {}
            _ => continue,
        }
        let response = &event["response"];
        if response["status"] != "completed"
            || crate::cli_agents::terminal_conflict(&event)
            || crate::cli_agents::terminal_conflict(response)
        {
            return Err(invalid());
        }
        let output = response["output"].as_array().ok_or_else(invalid)?;
        if output.is_empty() && response["generate"] == false {
            continue;
        }
        let (message, earlier) = output.split_last().ok_or_else(invalid)?;
        let model = response["model"].as_str().ok_or_else(invalid)?;
        if seen
            || earlier.iter().any(|item| {
                !matches!(item["type"].as_str(), Some("reasoning" | "message"))
                    || crate::cli_agents::terminal_conflict(item)
            })
            || crate::cli_agents::terminal_conflict(message)
            || message["type"] != "message"
            || message["role"] != "assistant"
            || message["status"] != "completed"
            || message
                .get("phase")
                .is_some_and(|p| !p.is_null() && p != "final_answer")
            || message["content"].as_array().is_none_or(|parts| {
                !matches!(parts.as_slice(), [part] if part["type"] == "output_text"
                    && part["text"].as_str().map(str::trim) == Some(answer))
            })
            || !crate::streaming::probe_model_matches(ProviderRoute::ChatGptCodex, requested, model)
            || served.as_deref().is_some_and(|id| id != model)
        {
            return Err(invalid());
        }
        seen = true;
        served = Some(model.to_owned());
    }
    Ok(served)
}

/// One ephemeral text-only planning turn. The result still requires normal
/// DSL parsing and safety review. Dropping this future kills the native child.
pub async fn run_hardened_codex_turn(
    binary_path: &Path,
    model: &str,
    prompt: &str,
) -> Result<String, ProviderError> {
    run_hardened_codex_turn_identified(binary_path, model, prompt)
        .await
        .and_then(|result| {
            result.served_model.map(|_| result.text).ok_or_else(|| {
                ProviderError::Transport("Codex did not identify the serving model".into())
            })
        })
}

/// Preserve any identity the CLI actually reports. A missing CLI model is
/// left unknown, never copied from the requested --model argument.
pub async fn run_hardened_codex_turn_identified(
    binary_path: &Path,
    model: &str,
    prompt: &str,
) -> Result<identified::StreamCompletionResult, ProviderError> {
    run_hardened_codex_turn_with_effort(binary_path, model, prompt, None).await
}

/// Private per-turn temporary JPEG file for `codex exec --image <path>`, cleaned up on drop.
struct TempImageGuard {
    dir: PathBuf,
    file_path: PathBuf,
}

impl TempImageGuard {
    fn write_jpeg(jpeg_bytes: &[u8]) -> Result<Self, ProviderError> {
        let guard = Self::reserve()?;
        guard.fill(jpeg_bytes)?;
        Ok(guard)
    }

    fn reserve() -> Result<Self, ProviderError> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-codex-img-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir)
            .map_err(|e| ProviderError::Transport(format!("Cannot create temp image dir: {e}")))?;
        let file_path = dir.join("frame.jpg");
        Ok(Self { dir, file_path })
    }

    fn fill(&self, jpeg_bytes: &[u8]) -> Result<(), ProviderError> {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&self.file_path)
            .and_then(|mut f| f.write_all(jpeg_bytes))
            .map_err(|e| ProviderError::Transport(format!("Cannot write temp screenshot: {e}")))
    }
}

impl Drop for TempImageGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn exec_args_with_image(
    model: &str,
    image_path: Option<&Path>,
) -> Result<Vec<String>, ProviderError> {
    let mut args = exec_args(model)?;
    if let Some(path) = image_path {
        let insert_at = args.len().saturating_sub(1);
        args.splice(
            insert_at..insert_at,
            ["--image".into(), path.to_string_lossy().into_owned()],
        );
    }
    Ok(args)
}

pub async fn run_hardened_codex_turn_with_effort(
    binary_path: &Path,
    model: &str,
    prompt: &str,
    effort: Option<crate::ReasoningEffort>,
) -> Result<identified::StreamCompletionResult, ProviderError> {
    run_hardened_codex_turn_with_vision(binary_path, model, prompt, effort, None).await
}

/// A single-use worker waiting for stdin. No conversation, image, or instruction is
/// sent during staging. Only a matching, authorized request can claim the worker.
/// Dropping the ticket, cancelling a turn or reaching the deadline kills the child.
pub struct CodexStandby {
    claim: tokio::sync::oneshot::Sender<tokio::sync::oneshot::Sender<PreparedExec>>,
}
struct PreparedExec {
    child: tokio::process::Child,
    image: Option<TempImageGuard>,
    binary: PathBuf,
    model: String,
    effort: Option<crate::ReasoningEffort>,
}

impl PreparedExec {
    fn new(
        binary: PathBuf,
        model: &str,
        effort: Option<crate::ReasoningEffort>,
        image: Option<TempImageGuard>,
    ) -> Result<Self, ProviderError> {
        let mut cmd = tokio::process::Command::new(&binary);
        let mut args = exec_args_with_image(model, image.as_ref().map(|g| g.file_path.as_path()))?;
        if let Some(effort) = effort {
            args.splice(
                1..1,
                [
                    "-c".into(),
                    format!("model_reasoning_effort=\"{}\"", effort.as_str()),
                ],
            );
        }
        cmd.args(args)
            .env_clear()
            .env(
                "RUST_LOG",
                "tungstenite::protocol=trace,tungstenite::protocol::frame=off",
            )
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for key in [
            "SystemRoot",
            "WINDIR",
            "USERPROFILE",
            "HOME",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
            "TMP",
            "CODEX_HOME",
            "LANG",
        ] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
        #[cfg(windows)]
        cmd.creation_flags(0x08000000);
        let child = cmd
            .spawn()
            .map_err(|e| ProviderError::Transport(format!("Cannot launch Codex: {e}")))?;
        Ok(Self {
            child,
            image,
            binary,
            model: model.into(),
            effort,
        })
    }

    fn matches(
        &mut self,
        binary: &Path,
        model: &str,
        effort: Option<crate::ReasoningEffort>,
        vision: bool,
    ) -> bool {
        self.binary == binary
            && self.model == model
            && self.effort == effort
            && self.image.is_some() == vision
            && matches!(self.child.try_wait(), Ok(None))
    }
}

impl CodexStandby {
    const ACTION_IDLE: Duration = Duration::from_secs(5);
    const SPEECH_IDLE: Duration = Duration::from_secs(15);
    const CLAIM_TIMEOUT: Duration = Duration::from_secs(3);

    pub fn prepare(
        binary: PathBuf,
        model: String,
        effort: Option<crate::ReasoningEffort>,
        vision: bool,
    ) -> Self {
        Self::reserve(binary, model, effort, vision, Self::ACTION_IDLE)
    }

    /// Leave room for a longer utterance and local transcription. The longer
    /// idle limit applies only to an empty process, never to a cached frame.
    pub fn prepare_for_speech(
        binary: PathBuf,
        model: String,
        effort: Option<crate::ReasoningEffort>,
        vision: bool,
    ) -> Self {
        Self::reserve(binary, model, effort, vision, Self::SPEECH_IDLE)
    }

    /// A failed or expired reservation no longer blocks a new speech lead-in.
    pub fn is_expired(&self) -> bool {
        self.claim.is_closed()
    }

    fn reserve(
        binary: PathBuf,
        model: String,
        effort: Option<crate::ReasoningEffort>,
        vision: bool,
        idle: Duration,
    ) -> Self {
        let (claim, rx) =
            tokio::sync::oneshot::channel::<tokio::sync::oneshot::Sender<PreparedExec>>();
        tokio::spawn(async move {
            let ready = tokio::task::spawn_blocking(move || {
                let path = native_executable(&binary)?;
                let guard = vision.then(TempImageGuard::reserve).transpose()?;
                PreparedExec::new(path, &model, effort, guard)
            });
            if let Ok(Ok(child)) = ready.await
                && let Ok(Ok(reply)) = tokio::time::timeout(idle, rx).await
            {
                let _ = reply.send(child);
            }
        });
        Self { claim }
    }

    async fn take(self) -> Result<Option<PreparedExec>, ProviderError> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self.claim.send(tx).is_err() {
            return Ok(None);
        }
        // Process creation on Windows can exceed 250 ms. Once claimed, wait
        // for that launch instead of competing with it by starting another.
        // On timeout dropping rx disposes of any late, still-empty child.
        tokio::time::timeout(Self::CLAIM_TIMEOUT, rx)
            .await
            .map(|result| result.ok())
            .map_err(|_| ProviderError::Transport("Codex startup timed out".into()))
    }
}

/// Read the same capped, private diagnostic stream used for identity checks.
/// Surface only assistant output text deltas for speculative parsing. Never emit
/// reasoning, diagnostics, transport logs or a terminal success from this path.
async fn read_codex_trace(
    mut pipe: impl tokio::io::AsyncRead + Unpin,
    mut preview: impl FnMut(&str),
) -> std::io::Result<Vec<u8>> {
    use tokio::io::AsyncReadExt;
    const LIMIT: usize = 2 * 1024 * 1024;
    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    let mut start = 0;
    let mut left = 64 * 1024usize;
    let mut part = None;
    loop {
        let n = pipe.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        if bytes.len() + n > LIMIT {
            return Err(std::io::Error::other("CLI response too large"));
        }
        let offset = bytes.len();
        bytes.extend_from_slice(&buf[..n]);
        for end in (offset..bytes.len()).filter(|&i| bytes[i] == b'\n') {
            let line = &bytes[start..end];
            start = end + 1;
            if left == 0 {
                continue;
            }
            let Some((stamp, trace)) = std::str::from_utf8(line)
                .ok()
                .and_then(|l| l.split_once(' '))
            else {
                continue;
            };
            let Some(payload) =
                trace.strip_prefix("TRACE tungstenite::protocol: Received message ")
            else {
                continue;
            };
            if !stamp.ends_with('Z')
                || !payload.starts_with('{')
                || !payload.contains("response.output_text.delta")
            {
                continue;
            }
            let Ok(evt) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            if evt["type"] != "response.output_text.delta" {
                continue;
            }
            let (Some(id), Some(delta)) = (evt["item_id"].as_str(), evt["delta"].as_str()) else {
                continue;
            };
            if id.is_empty() || id.len() > 256 || delta.is_empty() {
                continue;
            }
            if part.get_or_insert_with(|| id.to_owned()) != id || delta.len() > left {
                left = 0;
                continue;
            }
            left -= delta.len();
            preview(delta);
        }
    }
    Ok(bytes)
}

pub async fn run_hardened_codex_turn_with_vision(
    binary_path: &Path,
    model: &str,
    prompt: &str,
    effort: Option<crate::ReasoningEffort>,
    image: Option<&crate::VisionAttachment>,
) -> Result<identified::StreamCompletionResult, ProviderError> {
    run_codex_pipelined(binary_path, model, prompt, effort, image, None, |_| {}).await
}

/// Staging is optional. There is no automatic retry after any request bytes
/// reach stdin. Model identity, terminal success and clean process exit remain mandatory.
pub async fn run_codex_pipelined(
    binary_path: &Path,
    model: &str,
    prompt: &str,
    effort: Option<crate::ReasoningEffort>,
    image: Option<&crate::VisionAttachment>,
    standby: Option<CodexStandby>,
    preview: impl FnMut(&str),
) -> Result<identified::StreamCompletionResult, ProviderError> {
    run_codex_timed(
        binary_path,
        model,
        prompt,
        effort,
        image,
        standby,
        preview,
        |_| {},
    )
    .await
}

/// Transport boundaries only. Never forward account, prompt or trace contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodexMilestone {
    Started,
    Reused,
    InputWritten,
}

#[allow(clippy::too_many_arguments)]
pub async fn run_codex_timed(
    binary_path: &Path,
    model: &str,
    prompt: &str,
    effort: Option<crate::ReasoningEffort>,
    image: Option<&crate::VisionAttachment>,
    standby: Option<CodexStandby>,
    preview: impl FnMut(&str),
    mut milestone: impl FnMut(CodexMilestone),
) -> Result<identified::StreamCompletionResult, ProviderError> {
    let start = Instant::now();
    let binary = native_executable(binary_path)?;
    if image.is_some_and(|frame| !frame.is_valid()) {
        return Err(ProviderError::Config(
            "Empty or invalid screenshot attachment".into(),
        ));
    }
    let run = async {
        let mut staged = match standby {
            Some(ticket) => ticket.take().await?,
            None => None,
        };
        let mut worker = if let Some(mut warm) = staged.take()
            && warm.matches(&binary, model, effort, image.is_some())
        {
            if let (Some(guard), Some(frame)) = (&warm.image, image) {
                guard.fill(&frame.jpeg_bytes)?;
            }
            milestone(CodexMilestone::Reused);
            warm
        } else {
            let guard = image
                .map(|frame| TempImageGuard::write_jpeg(&frame.jpeg_bytes))
                .transpose()?;
            let worker = PreparedExec::new(binary, model, effort, guard)?;
            milestone(CodexMilestone::Started);
            worker
        };
        let child = &mut worker.child;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| ProviderError::Transport("Codex stdin unavailable".into()))?;
        let write = async move {
            stdin.write_all(prompt.as_bytes()).await?;
            stdin.shutdown().await?;
            milestone(CodexMilestone::InputWritten);
            Ok::<_, std::io::Error>(())
        };
        let out = child
            .stdout
            .take()
            .ok_or_else(|| ProviderError::Transport("Codex stdout unavailable".into()))?;
        let err = child
            .stderr
            .take()
            .ok_or_else(|| ProviderError::Transport("Codex stderr unavailable".into()))?;
        let (_, stdout, stderr, status) = tokio::try_join!(
            write,
            read_capped(out, 2 * 1024 * 1024),
            read_codex_trace(err, preview),
            child.wait()
        )
        .map_err(|_| ProviderError::Transport("Codex process I/O failed".into()))?;
        if !status.success() {
            return Err(failed_exec(&stdout, &stderr));
        }
        let (text, served_model) = parse_identified_turn(&stdout, model)?;
        let served_model = confirm_codex_model(&stderr, model, &text, served_model)?;
        Ok(identified::StreamCompletionResult {
            text,
            completed_cleanly: true,
            latency_ms: start.elapsed().as_millis().min(u32::MAX as u128) as u32,
            served_model,
        })
    };
    tokio::time::timeout(Duration::from_secs(60), run)
        .await
        .map_err(|_| ProviderError::Transport("Codex turn timed out".into()))?
}

/// Presence of a binary or auth file alone can never mark a model verified.
pub async fn verify_codex_connection(binary_path: &Path, model: &str) -> ModelVerificationState {
    verify_codex_identity(binary_path, model).await.into()
}

pub async fn verify_codex_identity(
    binary_path: &Path,
    model: &str,
) -> identified::ModelVerificationState {
    use identified::ModelVerificationState::*;
    let start = Instant::now();
    match tokio::time::timeout(
        Duration::from_secs(25),
        run_hardened_codex_turn_identified(binary_path, model, "Reply with OK."),
    )
    .await
    {
        Ok(Ok(result)) if probe_ok(&result.text) => {
            identified::ModelVerificationState::verified(start, result.served_model)
        }
        Ok(Ok(_)) => Offline("Unexpected Codex verification response".into()),
        Ok(Err(ProviderError::Config(msg))) if msg.starts_with("Sign in") => AuthFailed(msg),
        Ok(Err(ProviderError::Config(msg))) if msg.starts_with("Choose a model") => {
            ModelUnavailable(msg)
        }
        Ok(Err(err)) => Offline(err.to_string()),
        Err(_) => Offline("Codex verification timed out".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standby_reserves_no_pixels_and_writes_exactly_once() {
        let slot = TempImageGuard::reserve().unwrap();
        let p = slot.file_path.clone();
        assert!(!p.exists());
        slot.fill(b"one").unwrap();
        assert!(slot.fill(b"two").is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"one");
        drop(slot);
        assert!(!p.exists());
    }

    #[tokio::test]
    async fn capped_draft_reader_never_previews_diagnostics_or_a_second_item() {
        let prefix = "2026-01-01T00:00:00Z TRACE tungstenite::protocol: Received message ";
        let row = |kind: &str, id: &str| {
            format!(
                "{prefix}{}\n",
                json!({"type":kind,"item_id":id,"delta":"visible"})
            )
        };
        let raw = format!(
            "{}ignored\n{}{}{}{}",
            "x".repeat(8168),
            row("response.reasoning_text.delta", "a"),
            row("response.output_text.delta", "a"),
            row("response.output_text.delta", "b"),
            row("response.output_text.delta", "a")
        );
        let mut observed = String::new();
        let out = read_codex_trace(raw.as_bytes(), |s| observed.push_str(s))
            .await
            .unwrap();
        assert_eq!(out, raw.as_bytes());
        assert_eq!(observed, "visible");
        let too_large = vec![0u8; 2 * 1024 * 1024 + 1];
        assert!(
            read_codex_trace(&too_large[..], |_| panic!())
                .await
                .is_err()
        );
    }

    fn isolated_planner_binary() -> (TempImageGuard, PathBuf) {
        // Compile our own inert fixture. Never discover or invoke an installed provider.
        let dir = TempImageGuard::reserve().unwrap();
        let bin = dir
            .dir
            .join(format!("standin{}", std::env::consts::EXE_SUFFIX));
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/isolated_planner.rs");
        let status = std::process::Command::new("rustc")
            .arg("--edition=2024")
            .arg(src)
            .arg("-o")
            .arg(&bin)
            .status()
            .unwrap();
        assert!(status.success());
        (dir, bin)
    }

    #[tokio::test]
    async fn offline_startup_claim_waits_for_one_worker_without_relaunching() {
        let (_dir, bin) = isolated_planner_binary();
        let staged = CodexStandby::prepare(bin.clone(), "test-gpt".into(), None, true);
        let (claim, rx) =
            tokio::sync::oneshot::channel::<tokio::sync::oneshot::Sender<PreparedExec>>();
        let server = tokio::spawn(async move {
            // Simulate CreateProcess returning after the old 250 ms cutoff.
            let reply = rx.await.unwrap();
            tokio::time::sleep(Duration::from_millis(420)).await;
            let worker = staged.take().await.unwrap().unwrap();
            assert!(!worker.image.as_ref().unwrap().file_path.exists());
            assert!(reply.send(worker).is_ok());
        });
        let frame = crate::VisionAttachment::new(b"synthetic".to_vec(), 1, 1);
        let mut milestones = vec![];
        let result = run_codex_timed(
            &bin,
            "test-gpt",
            "approved",
            None,
            Some(&frame),
            Some(CodexStandby { claim }),
            |_| {},
            |m| milestones.push(m),
        )
        .await
        .unwrap();
        server.await.unwrap();
        assert_eq!(result.served_model.as_deref(), Some("test-gpt"));
        assert_eq!(
            milestones,
            [CodexMilestone::Reused, CodexMilestone::InputWritten]
        );
    }

    #[tokio::test]
    #[ignore = "wall-clock test of empty speech and ordinary reservations across an eight-second utterance"]
    async fn offline_speech_ticket_outlives_ordinary_action_ticket() {
        let (_dir, bin) = isolated_planner_binary();
        let normal = CodexStandby::prepare(bin.clone(), "test-gpt".into(), None, true);
        let speech = CodexStandby::prepare_for_speech(bin.clone(), "test-gpt".into(), None, true);
        // A stalled claim must time out without starting a competing process,
        // delivering bytes or keeping a receiver alive for a late child.
        let (claim, rx) = tokio::sync::oneshot::channel();
        let stalled = run_codex_timed(
            &bin,
            "test-gpt",
            "approved",
            None,
            None,
            Some(CodexStandby { claim }),
            |_| panic!("unexpected output"),
            |_| panic!("unexpected dispatch"),
        );
        let (_, result) = tokio::join!(tokio::time::sleep(Duration::from_secs(8)), stalled);
        assert!(
            matches!(result, Err(ProviderError::Transport(reason)) if reason == "Codex startup timed out")
        );
        assert!(rx.await.unwrap().is_closed());
        assert!(normal.is_expired());
        assert!(normal.take().await.unwrap().is_none());
        assert!(!speech.is_expired());
        let frame = crate::VisionAttachment::new(b"synthetic".to_vec(), 1, 1);
        let mut milestones = vec![];
        let result = run_codex_timed(
            &bin,
            "test-gpt",
            "approved",
            None,
            Some(&frame),
            Some(speech),
            |_| {},
            |m| milestones.push(m),
        )
        .await
        .unwrap();
        assert_eq!(result.served_model.as_deref(), Some("test-gpt"));
        assert_eq!(
            milestones,
            [CodexMilestone::Reused, CodexMilestone::InputWritten]
        );
    }

    #[tokio::test]
    async fn offline_planner_streams_before_exit_and_fails_closed_on_bad_terminal() {
        let (_dir, bin) = isolated_planner_binary();
        let frame = crate::VisionAttachment::new(b"synthetic".to_vec(), 1, 1);
        let stage = || CodexStandby::prepare(bin.clone(), "test-gpt".into(), None, true);
        for (request, warm) in [
            ("approved", false),
            ("approved", true),
            ("mismatch", true),
            ("cut", false),
        ] {
            let ticket = warm.then(stage);
            if warm {
                tokio::time::sleep(Duration::from_millis(350)).await;
            }
            let start = Instant::now();
            let mut text = String::new();
            let mut first = None;
            let mut milestones = vec![];
            let r = run_codex_timed(
                &bin,
                "test-gpt",
                request,
                None,
                Some(&frame),
                ticket,
                |s| {
                    first.get_or_insert(start.elapsed());
                    text.push_str(s);
                },
                |stage| milestones.push(stage),
            )
            .await;
            assert_eq!(
                milestones,
                [
                    if warm {
                        CodexMilestone::Reused
                    } else {
                        CodexMilestone::Started
                    },
                    CodexMilestone::InputWritten
                ]
            );
            let elapsed = start.elapsed();
            eprintln!(
                "offline fixture request={request} staged={warm} first={}ms terminal={}ms",
                first.unwrap().as_millis(),
                elapsed.as_millis()
            );
            assert!(text.starts_with("<actions>") && text.ends_with("</actions>"));
            if request == "approved" {
                let r = r.unwrap();
                assert_eq!(r.served_model.as_deref(), Some("test-gpt"));
                assert_eq!(r.text, text);
            } else {
                assert!(r.is_err())
            }
        }
        let mut claimed = stage().take().await.unwrap().unwrap();
        assert!(!claimed.matches(&bin, "other", None, true));
        assert!(!claimed.matches(&bin, "test-gpt", None, false));
        assert!(!claimed.matches(&bin, "test-gpt", Some(crate::ReasoningEffort::Low), true));
        let name = claimed.image.as_ref().unwrap().file_path.clone();
        assert!(!name.exists());
        claimed.child.kill().await.unwrap();
        drop(claimed);
        assert!(!name.parent().unwrap().exists());
    }

    #[test]
    fn codex_sign_in_needs_an_auth_diagnostic_or_contextual_status() {
        for (message, auth) in crate::cli_diagnostics::AUTH_CASES {
            let json = json!({"type":"turn.failed","error":{"message":message},"text":"HTTP 403 Forbidden"});
            for err in [
                failed_exec(json.to_string().as_bytes(), b""),
                failed_exec(b"", message.as_bytes()),
            ] {
                assert_eq!(
                    matches!(err, ProviderError::Config(msg) if msg.contains("Sign in")),
                    *auth,
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn nonzero_exec_ignores_auth_words_in_websocket_traces_and_agent_content() {
        let trace = br#"2026-12-27T16:10:30.401403Z TRACE tungstenite::protocol: Received message {"type":"response.completed","text":"401 login"}
transport disconnected"#;
        let message =
            br#"{"type":"item.completed","item":{"type":"agent_message","text":"403 login"}}"#;
        assert!(matches!(
            failed_exec(message, trace),
            ProviderError::Transport(_)
        ));
        let failure =
            br#"{"type":"turn.failed","error":{"message":"transport closed"},"text":"401 login"}"#;
        assert!(matches!(
            failed_exec(failure, trace),
            ProviderError::Transport(_)
        ));
        for (out, err) in [
            (
                br#"{"type":"error","message":"login required"}"#.as_slice(),
                trace.as_slice(),
            ),
            (br#"{"type":"turn.failed","error":{"code":403}}"#, trace),
            (message, b"HTTP 401 Unauthorized"),
        ] {
            assert!(
                matches!(failed_exec(out, err), ProviderError::Config(msg) if msg.contains("Sign in"))
            );
        }
    }

    #[test]
    fn exec_01773_usage_completes_a_turn_without_promoting_an_unknown_model() {
        let events = br#"{"type":"thread.started","thread_id":"example"}
{"type":"turn.started"}
{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"OK","phase":"final_answer"}}
{"type":"turn.completed","usage":{"input_tokens":8259,"cached_input_tokens":6656,"cache_write_input_tokens":0,"output_tokens":5,"reasoning_output_tokens":0}}"#;
        let model = "gpt-6.3-astra";
        let (answer, id) = parse_identified_turn(events, model).unwrap();
        assert_eq!(answer, "OK");
        assert_eq!(confirm_codex_model(b"", model, &answer, id).unwrap(), None);
        assert!(parse_exec_output(&events[..events.len() - 1]).is_err());
        let trace = r#"2026-12-27T16:10:30.726495Z TRACE tungstenite::protocol: Received message {"type":"response.completed","response":{"generate":false,"model":"warmup","status":"completed","output":[]}}
2026-12-27T16:10:32.493440Z TRACE tungstenite::protocol: Received message {"type":"response.completed","response":{"model":"gpt-6.3-astra","status":"completed","output":[{"type":"message","role":"assistant","phase":"final_answer","status":"completed","content":[{"type":"output_text","text":"OK"}]}]}}"#;
        let confirm = |trace: &str| confirm_codex_model(trace.as_bytes(), model, &answer, None);
        assert_eq!(confirm(trace).unwrap().as_deref(), Some(model));
        assert!(confirm(&trace.replace("OK", "other answer")).is_err());
        assert!(confirm(&trace.replace(model, "other-model")).is_err());
        assert!(confirm(&trace.replace("\"completed\"", "\"failed\"")).is_err());
        assert!(confirm(&format!("{trace}\n{trace}")).is_err());
        assert!(
            confirm_codex_model(trace.as_bytes(), model, &answer, Some("different".into()))
                .is_err()
        );
    }

    #[test]
    fn identified_turn_rejects_terminal_http_failure_even_with_usage() {
        let events = r#"{"type":"thread.started"}
{"type":"turn.started","model":"test"}
{"type":"item.completed","item":{"type":"agent_message","text":"OK"}}
{"type":"turn.completed","usage":{},"status_code":403}"#;
        assert!(matches!(
            parse_identified_turn(events.as_bytes(), "test"),
            Err(ProviderError::Config(message)) if message.contains("Sign in")
        ));
        let success = events.replace(r#""status_code":403"#, r#""error":false"#);
        assert_eq!(parse_exec_output(success.as_bytes()).unwrap(), "OK");
    }

    #[test]
    fn exec_turn_requires_terminal_success_and_rejects_tools() {
        let events = concat!(
            "{\"type\":\"thread.started\"}\n{\"type\":\"turn.started\"}\n",
            "{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\" OK \"}}\n"
        );
        assert!(parse_exec_output(events.as_bytes()).is_err());
        let complete =
            format!("{events}{{\"type\":\"turn.completed\",\"status\":\"completed\"}}\n");
        for bad in [
            r#"{"type":"turn.completed"}"#,
            r#"{"type":"turn.completed","usage":[]}"#,
            r#"{"type":"turn.completed","usage":null,"status":"completed"}"#,
            r#"{"type":"turn.completed","usage":{"status":"cancelled"}}"#,
            r#"{"type":"turn.completed","usage":{"statusCode":500}}"#,
            r#"{"type":"turn.completed","usage":{},"response":{"http_status":403}}"#,
            r#"{"type":"turn.completed","usage":{},"failed":true}"#,
            r#"{"type":"turn.completed","usage":{},"cancelled":true}"#,
            r#"{"type":"turn.completed","usage":{},"status":"failed"}"#,
            r#"{"type":"turn.completed","usage":{},"turn":{"status":"cancelled"}}"#,
            r#"{"type":"turn.completed","usage":{},"error":{"message":"bad"}}"#,
            r#"{"type":"error","usage":{}}"#,
            r#"{"type":"turn.completed","item":{"status":"completed"}}"#,
            r#"{"type":"turn.completed","status":"completed","response":{"status":"failed"}}"#,
            r#"{"type":"turn.completed","status":"completed","is_error":true}"#,
            r#"{"type":"turn.completed","status":"completed","finish_reason":"max_tokens"}"#,
            r#"{"type":"turn.completed","status":"completed""#,
        ] {
            assert!(parse_exec_output(format!("{events}{bad}").as_bytes()).is_err());
        }
        assert_eq!(parse_exec_output(complete.as_bytes()).unwrap(), "OK");
        assert_eq!(
            parse_identified_turn(complete.as_bytes(), "gpt-5.4")
                .unwrap()
                .1,
            None
        );
        let identified = complete.replace(
            "\"turn.started\"",
            r#""turn.started","model":"gpt-5.4-2026-01-02""#,
        );
        assert_eq!(
            parse_identified_turn(identified.as_bytes(), "gpt-5.4")
                .unwrap()
                .1
                .as_deref(),
            Some("gpt-5.4-2026-01-02")
        );
        assert!(parse_identified_turn(identified.as_bytes(), "gpt-5.4-mini").is_err());
        let notice = r#"{"type":"item.completed","item":{"type":"error","message":"Under-development features enabled: skip_host_skill_discovery."}}"#;
        let with_notice = complete.replacen('\n', &format!("\n{notice}\n"), 1);
        assert_eq!(parse_exec_output(with_notice.as_bytes()).unwrap(), "OK");
        let conflict = with_notice.replacen(r#""item":"#, r#""status_code":403,"item":"#, 1);
        assert!(parse_exec_output(conflict.as_bytes()).is_err());
        assert!(
            parse_exec_output(
                with_notice
                    .replace("skip_host_skill_discovery", "unrelated")
                    .as_bytes()
            )
            .is_err()
        );
        let inside_turn = format!("{events}{notice}\n{{\"type\":\"turn.completed\"}}\n");
        assert!(parse_exec_output(inside_turn.as_bytes()).is_err());
        for field in [r#""phase":"commentary","#, r#""status":"incomplete","#] {
            let interim = complete.replace("\"text\":", &format!("{field}\"text\":"));
            assert!(parse_exec_output(interim.as_bytes()).is_err());
        }
        let failed = complete.replace(
            "\"turn.completed\"",
            r#""turn.completed","error":{"code":401}"#,
        );
        assert!(matches!(
            parse_exec_output(failed.as_bytes()),
            Err(ProviderError::Config(_))
        ));
        for kind in [
            "command_execution",
            "file_change",
            "mcp_tool_call",
            "web_search",
            "unknown",
        ] {
            assert!(matches!(
                parse_exec_output(complete.replace("agent_message", kind).as_bytes()),
                Err(ProviderError::PolicyRejected(_))
            ));
        }
        assert!(
            parse_exec_output(complete.replace("turn.completed", "turn.failed").as_bytes())
                .is_err()
        );
        assert!(parse_exec_output(b"{}").is_err());
        assert!(
            matches!(codex_failure("HTTP 401: secret"),ProviderError::Config(msg) if !msg.contains("secret"))
        );
        assert!(
            matches!(codex_failure("401: secret"),ProviderError::Transport(msg) if !msg.contains("secret"))
        );
    }

    #[tokio::test]
    #[ignore = "requires SKYSTRIKE_TEST_CODEX pointing to a signed-in Codex installation"]
    async fn installed_codex_verifies_a_text_only_turn() {
        let binary = PathBuf::from(std::env::var_os("SKYSTRIKE_TEST_CODEX").unwrap());
        let model = crate::router::ProviderRoute::ChatGptCodex.default_model();
        let result = verify_codex_identity(&binary, model).await;
        println!("Codex verification {result:?}");
        assert!(
            matches!(&result, identified::ModelVerificationState::Verified { served_model: Some(id), .. }
                if crate::streaming::probe_model_matches(ProviderRoute::ChatGptCodex, model, id)),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn hardened_args_and_missing_binary_never_report_connected() {
        let args = exec_args("gpt-5.4").unwrap();
        for required in [
            "--ephemeral",
            "--ignore-user-config",
            "read-only",
            "shell_tool",
            "unified_exec",
            "features.apps=false",
            "mcp_servers={}",
            "web_search=\"disabled\"",
        ] {
            assert!(args.iter().any(|arg| arg == required), "{required}");
        }
        assert_eq!(args.last().unwrap(), "-");
        assert!(exec_args("--config").is_err());
        let missing = std::env::temp_dir().join("skystrike-no-such-codex-123456.exe");
        assert!(matches!(
            verify_codex_connection(&missing, "gpt-5.4").await,
            ModelVerificationState::Offline(_)
        ));
    }

    #[test]
    fn hardens_codex_and_fails_closed_on_enabled_mcp() {
        let bin = std::env::temp_dir().join("codex.exe");
        let spec = build_hardened_codex_launch(bin.clone(), &["shell_tool".into(), "apps".into()])
            .unwrap();
        assert_eq!(spec.sandbox_mode, "read-only");
        assert!(!spec.network_access);
        assert!(spec.args.contains(&"shell_tool".into()));
        assert!(spec.args.contains(&"sandbox_mode=\"read-only\"".into()));

        assert!(build_hardened_codex_launch(bin, &["apps".into()]).is_err());

        let clean = json!({ "result": { "servers": [{ "name": "fs", "enabled": false }] } });
        assert!(assert_no_enabled_mcp_servers(&clean).is_ok());

        let dirty = json!({ "result": { "servers": [{ "name": "shell", "enabled": true }] } });
        assert!(assert_no_enabled_mcp_servers(&dirty).is_err());
        assert!(
            assert_no_enabled_mcp_servers(&json!({"result":{"data":[],"nextCursor":null}})).is_ok()
        );
        assert!(
            assert_no_enabled_mcp_servers(&json!({"result":{"data":[],"nextCursor":"more"}}))
                .is_err()
        );

        assert!(validate_thread_item_type("dynamicToolCall").is_ok());
        assert!(validate_thread_item_type("commandExecution").is_err());
    }

    #[test]
    fn accepts_ok_prefix_but_not_other_words() {
        for reply in ["OK.", " ok! ", "OK\r\n", "ok", "OK, ready."] {
            assert!(probe_ok(reply));
        }
        for reply in ["", "okay", "Not OK", "!OK"] {
            assert!(!probe_ok(reply));
        }
    }

    #[test]
    fn codex_vision_args_pass_image_flag_and_temp_file_cleans_up_on_drop() {
        let dir;
        let file;
        {
            let guard = TempImageGuard::write_jpeg(b"\xff\xd8\xff\xd9").unwrap();
            dir = guard.dir.clone();
            file = guard.file_path.clone();
            assert!(file.is_file());
            let args = exec_args_with_image("gpt-6.3-astra", Some(&file)).unwrap();
            assert_eq!(args.last().map(String::as_str), Some("-"));
            let idx = args.iter().position(|a| a == "--image").unwrap();
            assert_eq!(args[idx + 1], file.to_string_lossy());
        }
        assert!(!file.exists());
        assert!(!dir.exists());
    }
}
