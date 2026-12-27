//! Subscription CLI runners (Claude Code, Gemini CLI, and Antigravity ACP).
//! Never invoke an npm shell shim with model input.
pub use crate::antigravity::{
    antigravity_auth_status, antigravity_signed_in, discover_antigravity_models,
    find_antigravity_binary, run_hardened_antigravity_turn,
    run_hardened_antigravity_turn_streaming, verify_antigravity_identity,
};
use crate::{
    ModelVerificationState as Verification, ProviderError, ReasoningEffort, StreamCompletionResult,
    VisionAttachment,
    cli_diagnostics::{auth_failure, error_diagnostic, process_diagnostic},
    router::ProviderRoute::{self, AntigravityCli, ClaudeCode, GeminiCli},
    streaming::{canonical_cli_model, probe_model_matches},
};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Stdio,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

fn on_path(names: &[&str]) -> Option<PathBuf> {
    env::split_paths(&env::var_os("PATH")?)
        .filter(|d| d.is_absolute())
        .flat_map(|dir| names.iter().map(move |n| dir.join(n)))
        .find(|p| p.is_file())
}

fn version(name: &std::ffi::OsStr) -> Option<Vec<u32>> {
    name.to_str()?
        .trim_start_matches('v')
        .split('.')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()
        .filter(|v| v.len() >= 2)
}

fn newest_claude(dir: &Path) -> Option<PathBuf> {
    // Claude-Data also holds editable projects and scratch workspaces. Only
    // descend into application profiles, version directories and CLI installs.
    let mut dirs = vec![(dir.to_owned(), 0, false)];
    let mut binaries = Vec::new();
    while let Some((folder, depth, install)) = dirs.pop() {
        let Ok(entries) = fs::read_dir(folder) else {
            continue;
        };
        for item in entries.flatten() {
            let Ok(kind) = item.file_type() else { continue };
            let name = item.file_name();
            if kind.is_dir() && depth < 6 {
                let cli =
                    install || name.eq_ignore_ascii_case("claude-code") || version(&name).is_some();
                if cli || depth == 0 && name.to_string_lossy().starts_with("claude_") {
                    dirs.push((item.path(), depth + 1, cli));
                }
            } else if kind.is_file()
                && name.eq_ignore_ascii_case("claude.exe")
                && (depth == 0 || install)
            {
                binaries.push(item.path());
            }
        }
    }
    binaries.into_iter().max_by_key(|p| {
        let version = p.ancestors().find_map(|a| version(a.file_name()?));
        (version, p.metadata().and_then(|m| m.modified()).ok())
    })
}

pub fn find_claude_binary() -> Option<PathBuf> {
    on_path(&["claude.exe", "claude.cmd"])
        .or_else(|| {
            Some(PathBuf::from(env::var_os("USERPROFILE")?).join(".local/bin/claude.exe"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            Some(PathBuf::from(env::var_os("APPDATA")?).join("npm/claude.cmd"))
                .filter(|p| p.is_file())
        })
        .or_else(|| newest_claude(&PathBuf::from(env::var_os("LOCALAPPDATA")?).join("Claude-Data")))
}

pub fn find_gemini_binary() -> Option<PathBuf> {
    on_path(&["gemini.cmd", "gemini.exe"]).or_else(|| {
        Some(PathBuf::from(env::var_os("APPDATA")?).join("npm/gemini.cmd")).filter(|p| p.is_file())
    })
}

fn profile() -> Option<PathBuf> {
    env::var_os("USERPROFILE")
        .or_else(|| env::var_os("HOME"))
        .map(PathBuf::from)
}

fn read_catalog(path: &Path) -> Option<Value> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 16 * 1024 * 1024 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes)).ok()
}

fn push_id(ids: &mut Vec<String>, id: &str) {
    let id = id.trim();
    if !id.is_empty()
        && id.len() <= 256
        && !id.starts_with('-')
        && !id.chars().any(|c| c.is_control() || c.is_whitespace())
        && !ids.iter().any(|s| s == id)
    {
        ids.push(id.into());
    }
}

fn suggestions(route: ProviderRoute) -> Vec<String> {
    route
        .curated_models()
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

pub fn codex_utility(id: &str) -> bool {
    matches!(id, "codex-auto-review" | "gpt-reserve")
}

fn codex_ids(cache: &Value) -> Vec<String> {
    let mut ids = Vec::new();
    for (list, field) in [("models", "slug"), ("data", "id")] {
        for entry in cache[list].as_array().into_iter().flatten() {
            if let Some(id) = entry[field].as_str() {
                push_id(&mut ids, id);
            }
        }
    }
    // Keep utilities searchable, but never recommend them as the first chat model.
    ids.sort_by_key(|id| codex_utility(id));
    if ids.iter().all(|id| codex_utility(id)) {
        let mut fallback = suggestions(ProviderRoute::ChatGptCodex);
        fallback.extend(ids);
        return fallback;
    }
    ids
}

fn codex_catalog(home: Option<&Path>) -> Vec<String> {
    let cache = home.and_then(|p| read_catalog(&p.join(".codex/models_cache.json")));
    codex_ids(&cache.unwrap_or_default())
}

pub fn discover_codex_models() -> Vec<String> {
    codex_catalog(profile().as_deref())
}

fn merge_claude(ids: &mut Vec<String>, cache: &Value) {
    let catalog = &cache["catalog"];
    if catalog["surface"].as_str().is_some_and(|s| s != "cc") {
        return;
    }
    for model in catalog["config"]["models"].as_array().into_iter().flatten() {
        if model["section"] != "deprecated"
            && let Some(id) = model["id"].as_str()
        {
            push_id(ids, id);
        }
    }
}

pub fn discover_claude_models() -> Vec<String> {
    let mut ids = suggestions(ClaudeCode);
    if let Some(entries) =
        profile().and_then(|p| fs::read_dir(p.join(".claude/cache/model-catalog")).ok())
    {
        let mut files: Vec<_> = entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|s| s == "json"))
            .collect();
        files.sort_by_key(|f| std::cmp::Reverse(f.metadata().and_then(|m| m.modified()).ok()));
        for file in files {
            if let Some(cache) = read_catalog(&file.path()) {
                merge_claude(&mut ids, &cache);
            }
        }
    }
    ids
}

// Read literal IDs, never evaluate the bundle. Exclude package names, file
// paths, test placeholders and tools that cannot serve a text conversation.
fn gemini_literals(source: &str, ids: &mut Vec<String>) {
    for (offset, _) in source.match_indices("gemini-") {
        // The API can use a models/ resource prefix. The CLI expects the bare ID.
        let before = &source[..offset];
        let before = before.strip_suffix("models/").unwrap_or(before);
        let Some(&quote @ (b'\'' | b'"' | b'`')) = before.as_bytes().last() else {
            continue;
        };
        let tail = &source[offset..];
        let len = tail
            .bytes()
            .take(128)
            .take_while(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-')
            })
            .count();
        if tail.as_bytes().get(len) != Some(&quote) {
            continue;
        }
        let id = &tail[..len];
        let Some((version, family)) = id[7..].split_once('-') else {
            // Named releases (e.g. gemini-helium) can also be assigned to
            // model constants. Ignore unversioned CLI package and option names.
            let prefix = &before[..before.len() - 1];
            let context = prefix
                .rsplit(['\n', ';', ',', '{'])
                .next()
                .unwrap_or_default()
                .trim_end();
            let model_field = context.strip_suffix(['=', ':']).is_some_and(|key| {
                let key = key
                    .trim_end()
                    .trim_matches(['\'', '"'])
                    .to_ascii_lowercase();
                key.ends_with("model") || key.ends_with("modelid") || key.ends_with("model_id")
            });
            if model_field
                && id != "gemini-cli"
                && id[7..].bytes().all(|b| b.is_ascii_lowercase())
                && id.len() > 8
            {
                push_id(ids, id);
            }
            continue;
        };
        if version.len() <= 6
            && version.matches('.').count() <= 1
            && version
                .split('.')
                .all(|v| !v.is_empty() && v.len() <= 2 && v.bytes().all(|b| b.is_ascii_digit()))
            && !family.is_empty()
            && !family.ends_with("-base")
            && !family.split('-').any(|part| {
                matches!(
                    part,
                    "live" | "image" | "embedding" | "computer" | "customtools" | "audio" | "tts"
                )
            })
        {
            push_id(ids, id);
        }
    }
}

fn gemini_version(id: &str) -> (u32, u32) {
    let mut parts = id[7..].split(['.', '-']);
    (
        parts.next().and_then(|s| s.parse().ok()).unwrap_or(4),
        parts
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or_default(),
    )
}

pub fn discover_gemini_cli_models() -> Vec<String> {
    // A standalone executable can precede the global npm shim on PATH.
    let binary = find_gemini_binary();
    let npm = env::var_os("APPDATA").map(|p| PathBuf::from(p).join("npm"));
    let package = binary
        .as_deref()
        .and_then(Path::parent)
        .into_iter()
        .chain(npm.as_deref())
        .map(|dir| dir.join("node_modules/@google/gemini-cli"))
        .find(|dir| dir.join("bundle").is_dir() || dir.join("dist").is_dir());
    package.map_or_else(Vec::new, |p| gemini_package_ids(&p))
}

fn gemini_package_ids(package: &Path) -> Vec<String> {
    // The picker adds curated suggestions separately from the installed bundle.
    let mut ids = Vec::new();
    for folder in [
        "bundle",
        "bundle/chunks",
        "dist",
        "dist/chunks",
        "dist/src/config",
    ] {
        let Ok(entries) = fs::read_dir(package.join(folder)) else {
            continue;
        };
        // Keep equal-version rows stable across Refresh on different filesystems.
        let mut chunks: Vec<_> = entries.flatten().collect();
        chunks.sort_by_key(|f| f.file_name());
        for entry in chunks {
            let path = entry.path();
            if path
                .extension()
                .is_some_and(|ext| ext == "js" || ext == "mjs" || ext == "cjs")
                && entry
                    .metadata()
                    .is_ok_and(|m| m.is_file() && m.len() <= 64 * 1024 * 1024)
                && let Ok(source) = fs::read_to_string(path)
            {
                gemini_literals(&source, &mut ids);
            }
        }
    }
    ids.sort_by_key(|id| std::cmp::Reverse(gemini_version(id)));
    ids
}

fn command(binary: &Path, route: ProviderRoute) -> Result<Command, ProviderError> {
    if !binary.is_absolute() {
        return Err(ProviderError::PolicyRejected(
            "Choose an absolute CLI path".into(),
        ));
    }
    let mut cmd = if binary
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cmd"))
    {
        let dir = binary
            .parent()
            .ok_or_else(|| ProviderError::Config("Invalid npm installation".into()))?;
        let scripts: &[&str] = match route {
            GeminiCli => &[
                "@google/gemini-cli/bundle/gemini.js",
                "@google/gemini-cli/dist/index.js",
            ],
            ClaudeCode => &["@anthropic-ai/claude-code/cli.js"],
            _ => return Err(ProviderError::Config("Unknown npm installation".into())),
        };
        let script = scripts
            .iter()
            .map(|s| dir.join("node_modules").join(s))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                ProviderError::Config("Missing CLI package. Reinstall the official CLI.".into())
            })?;
        let node = Some(dir.join("node.exe"))
            .filter(|p| p.is_file())
            .or_else(|| {
                on_path(if cfg!(windows) {
                    &["node.exe"]
                } else {
                    &["node"]
                })
            })
            .ok_or_else(|| ProviderError::Config("Install Node.js to use this CLI.".into()))?;
        let mut cmd = Command::new(node);
        cmd.arg(script);
        cmd
    } else {
        #[cfg(windows)]
        if !binary
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            return Err(ProviderError::PolicyRejected(
                "Expected a native CLI or an official npm shim".into(),
            ));
        }
        Command::new(binary)
    };
    cmd.env_clear().kill_on_drop(true);
    for name in [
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
    ] {
        if let Some(v) = env::var_os(name) {
            cmd.env(name, v);
        }
    }
    Ok(cmd)
}

/// Ask the installed CLI about the local account without making a model request.
pub async fn claude_signed_in(binary: &Path) -> bool {
    let Ok(mut cmd) = command(binary, ClaudeCode) else {
        return false;
    };
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let Ok(work) = Scratch::new() else {
        return false;
    };
    cmd.current_dir(&work.0)
        .args(["auth", "status", "--json"])
        .stdin(Stdio::null());
    matches!(tokio::time::timeout(Duration::from_secs(3), cmd.output()).await,
        Ok(Ok(out)) if out.status.success() && serde_json::from_slice::<Value>(&out.stdout).is_ok_and(|value| value["loggedIn"] == true))
}

/// The interactive process owns its console and account sign-in UI.
pub async fn login(binary: &Path, route: ProviderRoute) -> Result<(), String> {
    let native;
    let binary = if route == ProviderRoute::ChatGptCodex {
        native = crate::codex::native_executable(binary).map_err(|e| e.to_string())?;
        native.as_path()
    } else {
        binary
    };
    let mut cmd = command(binary, route).map_err(|e| e.to_string())?;
    match route {
        ClaudeCode => {
            cmd.args(["auth", "login"]);
        }
        GeminiCli => {}
        ProviderRoute::ChatGptCodex => {
            cmd.arg("login");
        }
        AntigravityCli => {
            cmd.arg("login");
        }
        _ => return Err("Unsupported sign-in".into()),
    }
    #[cfg(windows)]
    cmd.creation_flags(0x10); // CREATE_NEW_CONSOLE
    let work = Scratch::new().map_err(|e| e.to_string())?;
    let status = cmd
        .current_dir(&work.0)
        .status()
        .await
        .map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err("Sign-in did not complete.".into())
    }
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> std::io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = env::temp_dir().join(format!(
            "skystrike-cli-{}-{}-{}",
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
    fn restrict_gemini(&self, cmd: &mut Command) -> std::io::Result<()> {
        // Code Assist can require the signed-in user's existing project for
        // OAuth. Keep credentials, endpoint overrides and API keys isolated.
        for key in ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT_ID"] {
            if let Some(project) = env::var_os(key) {
                cmd.env(key, project);
            }
        }
        let policy = self.0.join("deny.toml");
        // The policy schema requires a toolName, even for a catch-all rule.
        fs::write(
            &policy,
            "[[rule]]\ntoolName = \"*\"\ndecision = \"deny\"\npriority = 999\n",
        )?;
        let config = self.0.join(".gemini");
        fs::create_dir(&config)?;
        fs::write(
            config.join("settings.json"),
            r#"{"tools":{"core":[]},"hooksConfig":{"enabled":false},"security":{"auth":{"selectedType":"oauth-personal","enforcedType":"oauth-personal"}},"admin":{"mcp":{"enabled":false},"extensions":{"enabled":false},"skills":{"enabled":false}}}"#,
        )?;
        // 0.74.1 interprets an empty --allowed-mcp-server-names argument
        // as an invalid allow rule. Apply the MCP-off settings and plan mode
        // only in this freshly created workspace, without saving trust.
        cmd.env("GEMINI_CLI_TRUST_WORKSPACE", "true")
            .args(["--extensions", "", "--admin-policy"])
            .arg(policy);
        Ok(())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const GEMINI_UNSUPPORTED: &str = "this client is no longer supported for gemini code assist";

fn failure(msg: &str) -> ProviderError {
    let msg = msg.to_lowercase();
    if msg.contains(GEMINI_UNSUPPORTED) {
        return ProviderError::Config(
            "Gemini CLI no longer supports this account. Choose a supported account or provider."
                .into(),
        );
    }
    if auth_failure(&msg) {
        ProviderError::Config("Sign in to the subscription CLI, then test again.".into())
    } else if ["not found", "unavailable", "model", "404"]
        .iter()
        .any(|s| msg.contains(s))
    {
        ProviderError::Config("Choose a model available on your subscription.".into())
    } else {
        ProviderError::Transport("Subscription CLI failed to complete the turn.".into())
    }
}

pub(crate) fn terminal_conflict(value: &Value) -> bool {
    error_diagnostic(value).is_some()
        || !value["incomplete_details"].is_null()
        || ["failed", "cancelled", "canceled"]
            .iter()
            .any(|key| value.get(key).is_some_and(|flag| flag != false))
        || value.get("is_error").is_some_and(|flag| flag != false)
        || value.get("success").is_some_and(|flag| flag != true)
        || value.get("truncated").is_some_and(|flag| flag != false)
        || ["stop_reason", "finish_reason", "finishReason"]
            .iter()
            .any(|key| {
                value.get(key).is_some_and(|reason| {
                    !matches!(
                        reason.as_str(),
                        Some("end_turn" | "stop" | "STOP" | "stop_sequence")
                    )
                })
            })
}

fn incomplete() -> ProviderError {
    ProviderError::Transport("Incomplete subscription response".into())
}

fn check_event(value: &Value) -> Result<(), ProviderError> {
    if value.get("subtype").is_some_and(|s| s != "success")
        || [&value["stats"], value].into_iter().any(|part| {
            terminal_conflict(part)
                || part
                    .get("status")
                    .is_some_and(|s| !matches!(s.as_str(), Some("success" | "completed")))
        })
    {
        return Err(incomplete());
    }
    if matches!(value["type"].as_str(), Some("tool_use" | "tool_result"))
        || ["/stats/tools/totalCalls", "/stats/tool_calls"]
            .iter()
            .any(|path| value.pointer(path).is_some_and(|n| n.as_u64() != Some(0)))
        || value
            .get("permission_denials")
            .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
    {
        return Err(ProviderError::PolicyRejected(
            "Unexpected tool call during text-only inference".into(),
        ));
    }
    Ok(())
}

pub const GEMINI_STREAM_NOTE: &str = "Gemini CLI 0.74.1 stream-json omits finishReason, retry boundaries and a server-only modelVersion. Chat and Dry-Run previews are available. Live desktop actions are disabled.";

/// Neither init.model nor stats.models is independent serving evidence.
/// The CLI can substitute the requested ID and concatenate retries.
pub fn gemini_stream_verification(latency_ms: u32) -> Verification {
    Verification::ConnectedUnverifiedModel {
        latency_ms,
        verified_at_epoch_s: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        note: GEMINI_STREAM_NOTE.into(),
    }
}

// 0.74.1 emits init.model, echoed user input, assistant deltas and one
// terminal result. StreamStats (including models) is nested in that result.
fn gemini_stream(bytes: &[u8]) -> Result<(String, Value, Value), ProviderError> {
    let mut init = None;
    let mut user_seen = false;
    let mut assistant_seen = false;
    let mut text = String::new();
    let mut result = None;
    for line in std::str::from_utf8(bytes)
        .map_err(|_| incomplete())?
        .lines()
        .filter(|s| !s.trim().is_empty())
    {
        if result.is_some() {
            return Err(incomplete());
        }
        let mut event: Value = serde_json::from_str(line).map_err(|_| incomplete())?;
        if let Some(diagnostic) = error_diagnostic(&event) {
            return Err(failure(&diagnostic));
        }
        check_event(&event)?;
        if event
            .get("tool_calls")
            .is_some_and(|count| count.as_u64() != Some(0))
        {
            return Err(incomplete());
        }
        if let Some(Value::String(selected)) = &init {
            for id in [
                event.get("model"),
                event.get("modelVersion"),
                event.pointer("/stats/model"),
            ]
            .into_iter()
            .flatten()
            {
                if canonical_cli_model(GeminiCli, id.as_str().ok_or_else(incomplete)?)
                    != canonical_cli_model(GeminiCli, selected)
                {
                    return Err(ProviderError::Config(
                        "Conflicting Gemini model identities.".into(),
                    ));
                }
            }
        }
        match event["type"].as_str() {
            Some("init")
                if init.is_none()
                    && event["model"]
                        .as_str()
                        .is_some_and(|id| !id.trim().is_empty()) =>
            {
                init = Some(event["model"].take());
            }
            Some("message") if init.is_some() => {
                let content = event["content"].as_str().ok_or_else(incomplete)?;
                match event["role"].as_str() {
                    Some("user") if !user_seen && !assistant_seen => user_seen = true,
                    Some("assistant") if event["delta"] == true => {
                        assistant_seen = true;
                        text.push_str(content);
                    }
                    _ => return Err(incomplete()),
                }
            }
            Some("result")
                if assistant_seen
                    && event["status"] == "success"
                    && event["stats"]["tool_calls"].as_u64() == Some(0) =>
            {
                result = Some(event["stats"]["models"].take());
            }
            _ => return Err(incomplete()),
        }
    }
    Ok((
        text,
        init.ok_or_else(incomplete)?,
        result.ok_or_else(incomplete)?,
    ))
}

fn parse(
    route: ProviderRoute,
    model: &str,
    bytes: &[u8],
    start: Instant,
) -> Result<StreamCompletionResult, ProviderError> {
    let (text, reported, usage) = if route == GeminiCli {
        gemini_stream(bytes)?
    } else {
        let mut value: Value = serde_json::from_slice(bytes).map_err(|_| incomplete())?;
        if let Some(diagnostic) = error_diagnostic(&value) {
            return Err(failure(&diagnostic));
        }
        check_event(&value)?;
        if value["is_error"] != false
            || value["subtype"] != "success"
            || value.get("type").is_some_and(|kind| kind != "result")
        {
            return Err(incomplete());
        }
        (
            value["result"].as_str().ok_or_else(incomplete)?.to_owned(),
            value["model"].take(),
            value["modelUsage"].take(),
        )
    };
    if text.trim().is_empty()
        || (!reported.is_null() && !reported.is_string())
        || (!usage.is_null() && !usage.is_object())
    {
        return Err(incomplete());
    }
    let mismatch = || ProviderError::Config("Choose a model matching the serving identity.".into());
    let reported = reported.as_str();
    if reported.is_some_and(|id| !probe_model_matches(route, model, id)) {
        return Err(mismatch());
    }
    let mut served = None;
    if let Some(models) = usage.as_object().filter(|m| !m.is_empty()) {
        let key = if route == GeminiCli {
            "output_tokens"
        } else {
            "outputTokens"
        };
        for (id, stats) in models {
            // A failed attempt can appear next to the actual fallback.
            if stats[key].as_u64().ok_or_else(incomplete)? == 0 {
                continue;
            }
            let canonical = canonical_cli_model(route, id);
            if !probe_model_matches(route, model, id)
                || reported.is_some_and(|other| canonical_cli_model(route, other) != canonical)
                || served.is_some_and(|other| other != canonical)
            {
                return Err(mismatch());
            }
            served = Some(canonical);
        }
        if served.is_none() {
            return Err(mismatch());
        }
    } else if route == ClaudeCode {
        served = reported;
    }
    // Successful framing permits a text reply. Even consistent positive usage
    // cannot distinguish STOP from truncation, safety stops or mixed attempts.
    if route == GeminiCli {
        served = None;
    }
    Ok(StreamCompletionResult {
        text,
        served_model: served.map(str::to_owned),
        completed_cleanly: route != GeminiCli,
        latency_ms: start.elapsed().as_millis() as u32,
    })
}

fn claude_vision_stdin_line(prompt: &str, image: &VisionAttachment) -> String {
    let payload = json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image.base64_jpeg(),
                    }
                },
                {
                    "type": "text",
                    "text": prompt,
                }
            ]
        }
    });
    let mut line = payload.to_string();
    line.push('\n');
    line
}

fn parse_claude_stream_json(
    model: &str,
    bytes: &[u8],
    start: Instant,
) -> Result<StreamCompletionResult, ProviderError> {
    let mut terminal_result: Option<Value> = None;
    for line in std::str::from_utf8(bytes)
        .map_err(|_| incomplete())?
        .lines()
        .filter(|s| !s.trim().is_empty())
    {
        let value: Value = serde_json::from_str(line).map_err(|_| incomplete())?;
        if let Some(diagnostic) = error_diagnostic(&value) {
            return Err(failure(&diagnostic));
        }
        if value["type"] == "assistant"
            && value["message"]["content"]
                .as_array()
                .is_some_and(|blocks| {
                    blocks.iter().any(|b| {
                        matches!(
                            b["type"].as_str(),
                            Some("tool_use" | "server_tool_use" | "tool_result")
                        )
                    })
                })
        {
            return Err(ProviderError::PolicyRejected(
                "Unexpected tool call during vision-only Claude turn".into(),
            ));
        }
        if value["type"] == "result" {
            if terminal_result.is_some() {
                return Err(incomplete());
            }
            terminal_result = Some(value);
        }
    }
    let result_val = terminal_result.ok_or_else(incomplete)?;
    let encoded = serde_json::to_vec(&result_val).map_err(|_| incomplete())?;
    parse(ClaudeCode, model, &encoded, start)
}

async fn run(
    binary: &Path,
    route: ProviderRoute,
    model: &str,
    effort: Option<ReasoningEffort>,
    prompt: &str,
    image: Option<&VisionAttachment>,
) -> Result<StreamCompletionResult, ProviderError> {
    if model.is_empty()
        || model.starts_with('-')
        || model.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(ProviderError::Config(
            "Choose a model ID without spaces or flags.".into(),
        ));
    }
    if let Some(frame) = image
        && !frame.is_valid()
    {
        return Err(ProviderError::Config(
            "Empty or invalid screenshot attachment".into(),
        ));
    }
    let start = Instant::now();
    let io_error =
        |e: std::io::Error| ProviderError::Transport(format!("Subscription CLI I/O failed: {e}"));
    let work = Scratch::new().map_err(io_error)?;
    let mut cmd = command(binary, route)?;
    cmd.current_dir(&work.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let claude_multimodal = route == ClaudeCode && image.is_some();
    let stdin_payload: String = if route == ClaudeCode {
        if let Some(frame) = image {
            cmd.args([
                "--print",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--verbose",
                "--no-session-persistence",
                "--restricted",
                "--tools",
                "",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--model",
                model,
            ]);
            if let Some(level) = effort {
                cmd.args(["--effort", level.as_str()]);
            }
            claude_vision_stdin_line(prompt, frame)
        } else {
            cmd.args([
                "--print",
                "--output-format",
                "json",
                "--no-session-persistence",
                "--restricted",
                "--tools",
                "",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--model",
                model,
            ]);
            if let Some(level) = effort {
                cmd.args(["--effort", level.as_str()]);
            }
            prompt.to_owned()
        }
    } else {
        cmd.args([
            // Non-interactive mode appends -p to stdin. Keep the entire
            // prompt out of Windows' command line and process listings.
            "-p",
            "",
            "--output-format",
            "stream-json",
            "--approval-mode",
            "plan",
            "--model",
            model,
        ]);
        work.restrict_gemini(&mut cmd).map_err(io_error)?;
        prompt.to_owned()
    };
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let task = async {
        let mut child = cmd.spawn().map_err(io_error)?;
        let input = child.stdin.take();
        let write = async move {
            if let Some(mut stdin) = input {
                stdin.write_all(stdin_payload.as_bytes()).await?;
                stdin.shutdown().await?;
            }
            Ok::<_, std::io::Error>(())
        };
        let out = child.stdout.take().expect("piped");
        let err = child.stderr.take().expect("piped");
        let (_, stdout, stderr, status) = tokio::try_join!(
            write,
            read_capped(out, 2 * 1024 * 1024),
            read_capped(err, 128 * 1024),
            child.wait()
        )
        .map_err(io_error)?;
        if !status.success() {
            return Err(failure(&process_diagnostic(&stdout, &stderr)));
        }
        if claude_multimodal {
            parse_claude_stream_json(model, &stdout, start)
        } else {
            parse(route, model, &stdout, start)
        }
    };
    tokio::time::timeout(Duration::from_secs(60), task)
        .await
        .map_err(|_| ProviderError::Transport("Subscription CLI timed out".into()))?
}

// Fail as soon as a pipe fills. Waiting for the child first would deadlock
// against its next write and only recover at the overall turn timeout.
pub(crate) async fn read_capped(
    stream: impl tokio::io::AsyncRead + Unpin,
    limit: u64,
) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    stream.take(limit + 1).read_to_end(&mut bytes).await?;
    if bytes.len() as u64 > limit {
        return Err(std::io::Error::other("CLI response too large"));
    }
    Ok(bytes)
}

pub async fn run_hardened_claude_turn(
    binary: &Path,
    model: &str,
    effort: Option<ReasoningEffort>,
    prompt: &str,
) -> Result<StreamCompletionResult, ProviderError> {
    run(binary, ClaudeCode, model, effort, prompt, None).await
}

/// Runs one hardened Claude Code CLI turn with an optional real JPEG screenshot delivered
/// via `--input-format stream-json --output-format stream-json --verbose --tools ""`.
pub async fn run_hardened_claude_turn_with_vision(
    binary: &Path,
    model: &str,
    effort: Option<ReasoningEffort>,
    prompt: &str,
    image: Option<&VisionAttachment>,
) -> Result<StreamCompletionResult, ProviderError> {
    run(binary, ClaudeCode, model, effort, prompt, image).await
}

pub async fn run_hardened_gemini_turn(
    binary: &Path,
    model: &str,
    prompt: &str,
) -> Result<StreamCompletionResult, ProviderError> {
    run(binary, GeminiCli, model, None, prompt, None).await
}
pub(crate) fn probe_ok(text: &str) -> bool {
    let text = text.trim();
    text.get(..2).is_some_and(|s| s.eq_ignore_ascii_case("OK"))
        && text[2..].chars().next().is_none_or(|c| {
            c.is_whitespace() || c.is_ascii_punctuation() || matches!(c, '。' | '！' | '…')
        })
}
async fn verify(binary: &Path, route: ProviderRoute, model: &str) -> Verification {
    let start = Instant::now();
    match tokio::time::timeout(
        Duration::from_secs(25),
        run(binary, route, model, None, "Reply with OK.", None),
    )
    .await
    {
        Ok(Ok(result)) if route == GeminiCli && probe_ok(&result.text) => {
            gemini_stream_verification(result.latency_ms)
        }
        Ok(Ok(result)) if result.completed_cleanly && probe_ok(&result.text) => {
            Verification::verified(start, result.served_model)
        }
        Ok(Ok(_)) => Verification::Offline("Unexpected verification response".into()),
        Ok(Err(ProviderError::Config(e))) if e.starts_with("Sign in") => {
            Verification::AuthFailed(e)
        }
        Ok(Err(ProviderError::Config(e))) => Verification::ModelUnavailable(e),
        Ok(Err(e)) => Verification::Offline(e.to_string()),
        Err(_) => Verification::Offline("Subscription verification timed out".into()),
    }
}
pub async fn verify_claude_identity(binary: &Path, model: &str) -> Verification {
    verify(binary, ClaudeCode, model).await
}
pub async fn verify_gemini_identity(binary: &Path, model: &str) -> Verification {
    verify(binary, GeminiCli, model).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codex_refresh_rereads_the_cache_and_recovers_from_interrupted_writes() {
        let home = Scratch::new().unwrap();
        let cache = home.0.join(".codex/models_cache.json");
        let refresh = || codex_catalog(Some(&home.0));
        fs::create_dir(cache.parent().unwrap()).unwrap();
        let defaults = suggestions(ProviderRoute::ChatGptCodex);
        assert_eq!(refresh(), defaults);
        fs::write(&cache, r#"{"models":[{"slug":"gpt-reserve"}]}"#).unwrap();
        assert_eq!(refresh()[0], "gpt-6.3-astra");
        fs::write(&cache, r#"{"models":[{"slug":"fresh-model"}]}"#).unwrap();
        assert_eq!(refresh(), ["fresh-model"]);
        fs::write(&cache, "{").unwrap();
        assert_eq!(refresh(), defaults);
        fs::write(&cache, "\u{feff}{\"data\":[{\"id\":\"new-id\"}]}").unwrap();
        assert_eq!(refresh(), ["new-id"]);
    }

    #[test]
    fn catalogs_keep_order_and_filter_non_models() {
        let ids = codex_ids(&serde_json::json!({
            "models":[{"slug":"codex-auto-review"},{"slug":"new-model"},{"slug":"new-model"}],
            "data":[{"id":"gpt-reserve"},{"id":"next-model"},{"id":"bad id"}]
        }));
        assert_eq!(
            ids,
            [
                "new-model",
                "next-model",
                "codex-auto-review",
                "gpt-reserve"
            ]
        );
        assert_eq!(codex_ids(&Value::Null)[0], "gpt-6.3-astra");
        let mut ids = vec![];
        merge_claude(
            &mut ids,
            &serde_json::json!({"catalog":{"config":{"models":[
                {"id":"claude-fable-5-2"}, {"id":"old", "section":"deprecated"}
            ]}}}),
        );
        assert_eq!(ids, ["claude-fable-5-2"]);
        let mut ids = suggestions(GeminiCli);
        gemini_literals(
            r#"'gemini-4-neon' "gemini-5.1-pro" "gemini-9001-super-duper" 'gemini-cli' "gemini-3.1-flash-live-preview" "#,
            &mut ids,
        );
        ids.sort_by_key(|id| std::cmp::Reverse(gemini_version(id)));
        assert_eq!(ids.len(), GeminiCli.curated_models().len() + 1);
        assert_eq!(ids[0], "gemini-5.1-pro");
        let mut named = vec![];
        gemini_literals(
            r#"const NEXT_MODEL="gemini-example";{"modelId":"gemini-other", "name":"gemini-cli"};
               const nextModel = "models/gemini-named"; 'gemini-3.2-tts'; 'gemini-3.2.2-test'"#,
            &mut named,
        );
        assert_eq!(named, ["gemini-example", "gemini-other", "gemini-named"]);
    }

    #[test]
    fn gemini_refresh_separates_bundled_models_from_suggestions() {
        let root = Scratch::new().unwrap();
        let bundle = root.0.join("bundle");
        fs::create_dir(&bundle).unwrap();
        let chunk = bundle.join("models.mjs");
        fs::write(&chunk, "'gemini-3.8-flash', 'gemini-5.2-pro'").unwrap();
        fs::write(bundle.join("main.js"), "'gemini-5.2-pro'").unwrap();
        fs::write(bundle.join("main.js.map"), "'gemini-9-ignored'").unwrap();
        let ids = gemini_package_ids(&root.0);
        assert_eq!(ids, ["gemini-5.2-pro", "gemini-3.8-flash"]);
        fs::write(chunk, "'gemini-5.3-flash'").unwrap();
        let updated = gemini_package_ids(&root.0);
        assert_eq!(updated[0], "gemini-5.3-flash");
        assert_eq!(updated[1], "gemini-5.2-pro");
        assert!(!updated.iter().any(|id| id == "gemini-4-neon"));
        fs::create_dir(bundle.join("chunks")).unwrap();
        fs::write(
            bundle.join("chunks/ids.cjs"),
            "'models/gemini-5.10-pro', 'gemini-5.3-flash'",
        )
        .unwrap();
        let updated = gemini_package_ids(&root.0);
        assert_eq!(updated[0], "gemini-5.10-pro");
        assert_eq!(updated.len(), 3);
    }

    #[tokio::test]
    async fn installed_subscription_catalogs() {
        let client = crate::streaming::StreamingProviderClient::new();
        for route in [ProviderRoute::ChatGptCodex, ClaudeCode, GeminiCli] {
            let models = client
                .discover_models_with_locality(route, None, None)
                .await
                .unwrap();
            assert!(!models.is_empty() || route == GeminiCli);
            assert!(
                models
                    .iter()
                    .all(|m| m.route == route && m.locality == crate::ModelLocality::Cloud)
            );
            println!(
                "{route:?} {:?}",
                models.iter().map(|m| &m.model_id).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn subscription_json_requires_success_and_matching_identity() {
        let reply = parse(
            ClaudeCode,
            "sonnet",
            br#"{"result":"OK!","error":false,"is_error":false,"subtype":"success","modelUsage":{"claude-sonnet-5-6":{"outputTokens":3}}}"#,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(reply.served_model.as_deref(), Some("claude-sonnet-5-6"));
        assert!(
            parse(
                ClaudeCode,
                "sonnet",
                br#"{"result":"OK","is_error":true}"#,
                Instant::now()
            )
            .is_err()
        );
    }

    #[test]
    fn a_family_alias_cannot_reconcile_conflicting_serving_models() {
        let reply = r#"{"result":"OK","is_error":false,"subtype":"success","model":"claude-sonnet-5-5","modelUsage":{"claude-sonnet-5-6":{"outputTokens":3}}}"#;
        let read = |s: &str| parse(ClaudeCode, "sonnet", s.as_bytes(), Instant::now());
        assert!(read(reply).is_err());
        assert!(read(&reply.replace("5-5", "5-6").replace(":3", ":0")).is_err());
        let ok = reply.replace("claude-sonnet-5-5", "anthropic/claude-sonnet-5-6");
        assert_eq!(
            read(&ok).unwrap().served_model.as_deref(),
            Some("claude-sonnet-5-6")
        );
    }

    // Verbatim stream-json from the 0.74.1 CLI's built-in response replay.
    const GEMINI: &str = r#"{"type":"init","timestamp":"2026-12-27T16:35:13.013Z","session_id":"cfdaf7eb-3582-41a3-943c-b1b582d70463","model":"gemini-3.8-flash"}
{"type":"message","timestamp":"2026-12-27T16:35:13.014Z","role":"user","content":"Reply with OK."}
{"type":"message","timestamp":"2026-12-27T16:35:13.026Z","role":"assistant","content":"O","delta":true}
{"type":"message","timestamp":"2026-12-27T16:35:13.027Z","role":"assistant","content":"K","delta":true}
{"type":"result","timestamp":"2026-12-27T16:35:13.029Z","status":"success","stats":{"total_tokens":16,"input_tokens":14,"output_tokens":2,"cached":0,"input":14,"duration_ms":16,"tool_calls":0,"models":{"gemini-3.8-flash":{"total_tokens":16,"input_tokens":14,"output_tokens":2,"cached":0,"input":14}}}}"#;

    #[test]
    fn gemini_0741_requires_one_final_success_and_only_assistant_text() {
        let read = |s: &str| {
            parse(
                GeminiCli,
                GeminiCli.default_model(),
                s.as_bytes(),
                Instant::now(),
            )
        };
        let answer = read(GEMINI).unwrap();
        assert_eq!(answer.text, "OK");
        assert!(answer.served_model.is_none() && !answer.completed_cleanly);
        assert!(matches!(gemini_stream_verification(answer.latency_ms),
            Verification::ConnectedUnverifiedModel { note, .. } if note.contains("finishReason")));
        assert!(parse(GeminiCli, "foo", GEMINI.as_bytes(), Instant::now()).is_err());
        let (body, end) = GEMINI.rsplit_once('\n').unwrap();
        assert!(matches!(
            read(&format!("{body}\n{}", r#"{"type":"result","status":"error","error":{"message":"This client is no longer supported for Gemini Code Assist"}}"#)),
            Err(ProviderError::Config(message)) if message.contains("supported account")
        ));
        assert!(read(body).is_err());
        assert!(read(&GEMINI[..GEMINI.len() - 1]).is_err());
        for bad in [
            r#"{"type":"error","severity":"warning","message":"blocked"}"#,
            r#"{"type":"tool_use","tool_name":"run_shell_command"}"#,
            r#"{"type":"tool_result","status":"success"}"#,
            end,
        ] {
            assert!(read(&format!("{body}\n{bad}\n{end}")).is_err());
            assert!(read(&format!("{GEMINI}\n{bad}")).is_err());
        }
        for (key, value) in [
            ("success", "error"),
            ("success", "completed"),
            (r#""status":"success","#, ""),
            (r#""tool_calls":0"#, r#""tool_calls":1"#),
            (r#""type":"result""#, r#""type":"result","model":"other""#),
            (r#""tool_calls":0,"#, ""),
            (r#""model":"gemini-3.8-flash""#, r#""model":null"#),
            (r#""delta":true"#, r#""delta":false"#),
            ("assistant", "user"),
            (r#""output_tokens":2"#, r#""output_tokens":0"#),
            (r#""gemini-3.8-flash":{"#, r#""gemini-4-neon":{"#),
            (
                r#""status":"success""#,
                r#""status":"success","error":{"code":401}"#,
            ),
        ] {
            assert!(
                read(&GEMINI.replace(key, value)).is_err(),
                "{key} => {value}"
            );
        }
    }

    #[test]
    fn claude_and_gemini_only_recommend_sign_in_for_auth_errors() {
        for route in [ClaudeCode, GeminiCli] {
            for (message, auth) in crate::cli_diagnostics::AUTH_CASES {
                let json = serde_json::json!({
                    "type":"result", "status":"error", "is_error":true,
                    "error":{"message":message}, "result":"please sign in", "content":"HTTP 403 Forbidden"
                }).to_string();
                let stream =
                    br#"{"type":"message","role":"assistant","content":"HTTP 401 Unauthorized"}"#;
                for err in [
                    parse(
                        route,
                        route.default_model(),
                        json.as_bytes(),
                        Instant::now(),
                    )
                    .unwrap_err(),
                    failure(&process_diagnostic(json.as_bytes(), b"TRACE auth failed")),
                    failure(&process_diagnostic(stream, message.as_bytes())),
                ] {
                    assert_eq!(
                        matches!(err, ProviderError::Config(msg) if msg.contains("Sign in")),
                        *auth,
                        "{route:?} {message}"
                    );
                }
            }
            for json in [
                r#"{"type":"error","error":{"code":401}}"#,
                r#"{"is_error":true,"status_code":403}"#,
            ] {
                assert!(
                    matches!(parse(route, route.default_model(), json.as_bytes(), Instant::now()),
                    Err(ProviderError::Config(msg)) if msg.contains("Sign in"))
                );
            }
        }
    }

    #[test]
    fn gemini_retry_fragments_and_claimed_stop_cannot_prove_an_action_plan() {
        let mixed = GEMINI
            .replace(r#""content":"O""#, r#""content":"<actions>""#)
            .replace(r#""content":"K""#, r#""content":"say hello</actions>""#)
            .replace(
                r#""status":"success""#,
                r#""status":"success","finishReason":"STOP""#,
            );
        let reply = parse(
            GeminiCli,
            GeminiCli.default_model(),
            mixed.as_bytes(),
            Instant::now(),
        )
        .unwrap();
        assert_eq!(reply.text, "<actions>say hello</actions>");
        assert!(!reply.completed_cleanly && reply.served_model.is_none());
    }

    #[tokio::test]
    #[ignore = "requires SKYSTRIKE_TEST_GEMINI pointing to a signed-in Gemini CLI"]
    async fn installed_gemini_connects_without_verifying_a_serving_model() {
        let binary = PathBuf::from(env::var_os("SKYSTRIKE_TEST_GEMINI").unwrap());
        let model = GeminiCli.default_model();
        let result = verify_gemini_identity(&binary, model).await;
        println!("Gemini verification {result:?}");
        assert!(
            matches!(result, Verification::ConnectedUnverifiedModel { .. }),
            "{result:?}"
        );
    }

    #[test]
    fn partial_tool_or_fallback_answers_cannot_be_plans() {
        for response in [
            r#"{"is_error":false,"result":"OK","stop_reason":"max_tokens"}"#,
            r#"{"is_error":false,"result":"OK","modelUsage":{"sonnet":{"outputTokens":0},"opus":{"outputTokens":42}}}"#,
            r#"{"is_error":false,"result":"OK","permission_denials":[{}]}"#,
        ] {
            assert!(parse(ClaudeCode, "sonnet", response.as_bytes(), Instant::now()).is_err());
        }
        for response in [
            r#"{"response":"OK","finishReason":"MAX_TOKENS"}"#,
            r#"{"response":"OK","stats":{"tools":{"totalCalls":"1"}}}"#,
            r#"{"response":"OK","error":{"code":401}}"#,
        ] {
            assert!(
                parse(
                    GeminiCli,
                    "gemini-4-neon",
                    response.as_bytes(),
                    Instant::now()
                )
                .is_err()
            );
        }
    }

    #[tokio::test]
    async fn response_limit_does_not_wait_for_writer_exit() {
        let (mut writer, reader) = tokio::io::duplex(8);
        writer.write_all(b"12345").await.unwrap();
        let read = tokio::time::timeout(Duration::from_secs(1), read_capped(reader, 4))
            .await
            .unwrap();
        assert!(read.is_err());
        assert_eq!(read_capped(&b"1234"[..], 4).await.unwrap(), b"1234");
    }

    #[test]
    fn verifies_only_an_ok_answer_and_uses_cloud_routes() {
        assert!(probe_ok(" OK! "));
        assert!(probe_ok("Ok."));
        assert!(probe_ok("OK, connected."));
        assert!(!probe_ok("OKAY"));
        for r in [ClaudeCode, GeminiCli] {
            let mut cfg = crate::ActiveModelConfig {
                route: Some(r),
                model_id: Some(r.default_model().into()),
                ..Default::default()
            };
            cfg.apply_verification(if r == GeminiCli {
                gemini_stream_verification(5)
            } else {
                Verification::verified(Instant::now(), Some(r.default_model().into()))
            });
            assert_eq!(cfg.is_verified(), r == ClaudeCode);
            assert_eq!(cfg.effective_locality(), crate::ModelLocality::Cloud);
            assert!(crate::router::http_base(r, None).is_err());
        }
    }

    #[tokio::test]
    #[ignore = "requires Node.js, runs local fixture scripts without account or network access"]
    async fn subscription_processes_preserve_prompt_and_restrict_tools() {
        let temp = Scratch::new().unwrap();
        let npm = temp.0.join("Neil's Room");
        let prompt = &"hello & <actions>\nwait 1\n</actions> \"test\" 🪐".repeat(2048);
        for (route, shim, script) in [
            (ClaudeCode, "claude.cmd", "@anthropic-ai/claude-code/cli.js"),
            (
                GeminiCli,
                "gemini.cmd",
                "@google/gemini-cli/bundle/gemini.js",
            ),
        ] {
            let path = npm.join("node_modules").join(script);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path,r#"
const assert=require('node:assert/strict'),fs=require('node:fs');
const flags=process.argv.slice(2);
assert.ok(flags.every(arg=>!arg.includes('hello') && arg.length < 1024));
const flag=name=>{assert.ok(flags.includes(name));return flags[flags.indexOf(name)+1]};
assert.equal(flag('--output-format'), flags.includes('--print') ? 'json' : 'stream-json');
assert.equal(Object.keys(process.env).filter(k=>k.endsWith('_API_KEY')).length,0);
const model=flag('--model');
if(flags.includes('--print')){
  for (const f of ['--no-session-persistence','--restricted','--strict-mcp-config','--disable-slash-commands']) assert.ok(flags.includes(f));
  assert.equal(flag('--effort'),'high');
  assert.equal(flag('--tools'),'');
  console.log(JSON.stringify({result:fs.readFileSync(0,'utf8'),is_error:false,subtype:"success",modelUsage:{[model]:{outputTokens:1}}}));
} else {
  assert.equal(flag('--approval-mode'),'plan');
  assert.equal(process.env.GEMINI_CLI_TRUST_WORKSPACE,'true');
  assert.ok(!flags.includes('--allowed-mcp-server-names'));
  const rules=fs.readFileSync(flag('--admin-policy'),'utf8');
  assert.ok(rules.includes('toolName = "*"') && rules.includes('decision = "deny"'));
  const settings=JSON.parse(fs.readFileSync('.gemini/settings.json','utf8'));
  assert.deepEqual(settings.tools.core,[]);
  assert.equal(settings.security.auth.enforcedType,'oauth-personal');
  assert.equal(flag('-p'),'');
  assert.equal(settings.admin.mcp.enabled,false);
  assert.equal(settings.admin.extensions.enabled,false);
  const timestamp=new Date().toISOString();
  console.log(JSON.stringify({type:"init",timestamp,session_id:"fixture",model}));
  const input=fs.readFileSync(0,'utf8');
  const content=input==="Reply with OK." ? "OK" : input;
  console.log(JSON.stringify({type:"message",timestamp,role:"assistant",content,delta:true}));
  console.log(JSON.stringify({type:"result",timestamp,status:"success",stats:{tool_calls:0,models:{[model]:{output_tokens:1}}}}));
}
"#).unwrap();
            let answer = run(
                &npm.join(shim),
                route,
                route.default_model(),
                Some(ReasoningEffort::High),
                prompt,
                None,
            )
            .await
            .unwrap();
            assert_eq!(&answer.text, prompt);
            assert_eq!(answer.completed_cleanly, route == ClaudeCode);
            assert_eq!(
                answer.served_model.as_deref(),
                (route == ClaudeCode).then(|| route.default_model())
            );
            if route == GeminiCli {
                assert!(matches!(
                    verify_gemini_identity(&npm.join(shim), route.default_model()).await,
                    Verification::ConnectedUnverifiedModel { .. }
                ));
            }
        }
    }

    #[test]
    fn selects_newest_numeric_version() {
        let temp = Scratch::new().unwrap();
        for version in [
            "claude-code/2.1.9",
            "claude-code/2.1.10",
            "scratch-workspaces/99.9.9",
        ] {
            let dir = temp.0.join("claude_profile").join(version).join("build");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("claude.exe"), []).unwrap();
        }
        assert!(
            newest_claude(&temp.0)
                .unwrap()
                .ends_with("2.1.10/build/claude.exe")
        );
    }

    #[test]
    fn subscription_terminals_must_be_positive_and_consistent() {
        let (body, _) = GEMINI.rsplit_once('\n').unwrap();
        for (route, valid, missing) in [
            (
                ClaudeCode,
                serde_json::json!({"is_error":false,"subtype":"success","result":"OK"}),
                "subtype",
            ),
            (
                GeminiCli,
                serde_json::json!({"type":"result","status":"success","stats":{"tool_calls":0}}),
                "status",
            ),
        ] {
            let read = |bytes: &[u8]| {
                let mut stream = if route == GeminiCli {
                    format!("{body}\n").into_bytes()
                } else {
                    Vec::new()
                };
                stream.extend_from_slice(bytes);
                parse(route, route.default_model(), &stream, Instant::now())
            };
            let bytes = serde_json::to_vec(&valid).unwrap();
            let answer = read(&bytes).unwrap();
            assert!(matches!(
                Verification::verified(Instant::now(), answer.served_model),
                Verification::ConnectedUnverifiedModel { .. }
            ));
            assert!(read(&bytes[..bytes.len() - 1]).is_err());
            let mut absent = valid.clone();
            absent.as_object_mut().unwrap().remove(missing);
            assert!(read(absent.to_string().as_bytes()).is_err());
            for (k, v) in [
                ("is_error", Value::Bool(true)),
                ("stop_reason", "max_tokens".into()),
                ("status", "failed".into()),
                ("finish_reason", "length".into()),
            ] {
                let mut bad = valid.clone();
                bad[k] = v;
                assert!(read(bad.to_string().as_bytes()).is_err());
            }
        }
    }

    #[test]
    fn claude_vision_stream_json_encodes_jpeg_and_rejects_tool_use() {
        let frame = VisionAttachment::new(vec![0xff, 0xd8, 0xff, 0xd9], 400, 300);
        let line = claude_vision_stdin_line("Point to the orange plus.", &frame);
        assert!(line.ends_with('\n'));
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["type"], "user");
        assert_eq!(parsed["message"]["content"][0]["type"], "image");
        assert_eq!(
            parsed["message"]["content"][0]["source"]["media_type"],
            "image/jpeg"
        );
        assert_eq!(
            parsed["message"]["content"][0]["source"]["data"],
            frame.base64_jpeg()
        );
        assert_eq!(
            parsed["message"]["content"][1]["text"],
            "Point to the orange plus."
        );

        let stream_ok = concat!(
            r#"{"type":"system","subtype":"init","session_id":"s1"}"#,
            "\n",
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"<actions>\narrow 500 500 \"You mean this?\"\n</actions>"}]}}"#,
            "\n",
            r#"{"type":"result","subtype":"success","is_error":false,"result":"<actions>\narrow 500 500 \"You mean this?\"\n</actions>","modelUsage":{"claude-sonnet-5-6":{"outputTokens":14}}}"#,
            "\n"
        );
        let res = parse_claude_stream_json("sonnet", stream_ok.as_bytes(), Instant::now()).unwrap();
        assert!(res.completed_cleanly);
        assert_eq!(res.served_model.as_deref(), Some("claude-sonnet-5-6"));
        assert!(res.text.contains("arrow 500 500"));

        let stream_tool = concat!(
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","name":"Bash"}]}}"#,
            "\n",
            r#"{"type":"result","subtype":"success","is_error":false,"result":"done"}"#,
            "\n"
        );
        assert!(matches!(
            parse_claude_stream_json("sonnet", stream_tool.as_bytes(), Instant::now()),
            Err(ProviderError::PolicyRejected(_))
        ));
    }
}
