//! Text-only subscription runners. Never invoke an npm shell shim with model input.
use crate::{
    ModelVerificationState as Verification, ProviderError, ReasoningEffort, StreamCompletionResult,
    router::ProviderRoute::{self, ClaudeCode, GeminiCli},
    streaming::probe_model_matches,
};
use serde_json::Value;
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
        .or_else(|| newest_claude(&PathBuf::from(env::var_os("LOCALAPPDATA")?).join("Claude-Data")))
}

pub fn find_gemini_binary() -> Option<PathBuf> {
    on_path(&["gemini.cmd", "gemini.exe"]).or_else(|| {
        Some(PathBuf::from(env::var_os("APPDATA")?).join("npm/gemini.cmd")).filter(|p| p.is_file())
    })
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
        cmd.args([
            "--allowed-mcp-server-names",
            "",
            "--extensions",
            "",
            "--admin-policy",
        ])
        .arg(policy);
        Ok(())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn failure(msg: &str) -> ProviderError {
    let msg = msg.to_lowercase();
    if [
        "login",
        "log in",
        "sign in",
        "auth",
        "401",
        "403",
        "credentials",
        "api key",
        "api_key",
    ]
    .iter()
    .any(|s| msg.contains(s))
    {
        ProviderError::Config("Sign in to the subscription CLI, then test again.".into())
    } else if ["not found", "unavailable", "model", "404"]
        .iter()
        .any(|s| msg.contains(s))
    {
        ProviderError::Config("Choose a model available on your subscription.".into())
    } else {
        ProviderError::Transport("Subscription CLI failed. Check sign-in and CLI version.".into())
    }
}

fn parse(
    route: ProviderRoute,
    model: &str,
    bytes: &[u8],
    start: Instant,
) -> Result<StreamCompletionResult, ProviderError> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|_| ProviderError::Transport("Invalid CLI JSON".into()))?;
    let claude = route == ClaudeCode;
    if !value["error"].is_null()
        || (claude
            && (value["is_error"] != false
                || value["subtype"].as_str().is_some_and(|s| s != "success")))
    {
        return Err(failure(&value.to_string()));
    }
    if ["stop_reason", "finish_reason", "finishReason"]
        .iter()
        .any(|key| {
            value.get(key).is_some_and(|reason| {
                !matches!(
                    reason.as_str(),
                    Some("end_turn" | "stop" | "STOP" | "stop_sequence")
                )
            })
        })
    {
        return Err(ProviderError::Transport(
            "Incomplete subscription response".into(),
        ));
    }
    if value
        .pointer("/stats/tools/totalCalls")
        .is_some_and(|n| n.as_u64() != Some(0))
        || value
            .get("permission_denials")
            .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
    {
        return Err(ProviderError::PolicyRejected(
            "Unexpected tool call during text-only inference".into(),
        ));
    }
    let text = value[if claude { "result" } else { "response" }]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ProviderError::Transport("Missing CLI answer".into()))?;
    let usage = if claude {
        &value["modelUsage"]
    } else {
        &value["stats"]["models"]
    };
    if (!value["model"].is_null() && !value["model"].is_string())
        || (!usage.is_null() && !usage.is_object())
    {
        return Err(ProviderError::Transport(
            "Invalid model identity in CLI JSON".into(),
        ));
    }
    let served = value["model"].as_str().or_else(|| {
        let models = usage.as_object()?;
        // A failed attempt can appear next to the fallback that generated the
        // answer. Never treat a zero-output entry as evidence for the selection.
        let mut candidates = models
            .iter()
            .filter(|(_, stats)| {
                stats
                    .get("outputTokens")
                    .or_else(|| stats.pointer("/tokens/candidates"))
                    .is_none_or(|n| n.as_u64().is_some_and(|count| count > 0))
            })
            .map(|(id, _)| id.as_str());
        let first = candidates.next()?;
        candidates.next().is_none().then_some(first)
    });
    if served.is_some_and(|s| !probe_model_matches(route, model, s))
        || (served.is_none() && usage.as_object().is_some_and(|m| !m.is_empty()))
    {
        return Err(ProviderError::Config(
            "Choose a model matching the serving identity.".into(),
        ));
    }
    Ok(StreamCompletionResult {
        text: text.into(),
        served_model: served.map(str::to_owned),
        completed_cleanly: true,
        latency_ms: start.elapsed().as_millis() as u32,
    })
}

async fn run(
    binary: &Path,
    route: ProviderRoute,
    model: &str,
    effort: Option<ReasoningEffort>,
    prompt: &str,
) -> Result<StreamCompletionResult, ProviderError> {
    if model.is_empty()
        || model.starts_with('-')
        || model.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(ProviderError::Config(
            "Choose a model ID without spaces or flags.".into(),
        ));
    }
    let start = Instant::now();
    let io_error =
        |e: std::io::Error| ProviderError::Transport(format!("Subscription CLI I/O failed: {e}"));
    let work = Scratch::new().map_err(io_error)?;
    let mut cmd = command(binary, route)?;
    cmd.current_dir(&work.0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if route == ClaudeCode {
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
        ])
        .stdin(Stdio::piped());
        if let Some(level) = effort {
            cmd.args(["--effort", level.as_str()]);
        }
    } else {
        cmd.args([
            "-p",
            prompt,
            "--output-format",
            "json",
            "--approval-mode",
            "plan",
            "--model",
            model,
        ])
        .stdin(Stdio::null());
        work.restrict_gemini(&mut cmd).map_err(io_error)?;
    }
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let task = async {
        let mut child = cmd.spawn().map_err(io_error)?;
        let input = child.stdin.take();
        let write = async move {
            if let Some(mut stdin) = input {
                stdin.write_all(prompt.as_bytes()).await?;
                stdin.shutdown().await?;
            }
            Ok::<_, std::io::Error>(())
        };
        let out = child.stdout.take().expect("piped");
        let err = child.stderr.take().expect("piped");
        let (_, stdout, mut stderr, status) = tokio::try_join!(
            write,
            read_capped(out, 2 * 1024 * 1024),
            read_capped(err, 128 * 1024),
            child.wait()
        )
        .map_err(io_error)?;
        if !status.success() {
            stderr.extend_from_slice(&stdout);
            return Err(failure(&String::from_utf8_lossy(&stderr)));
        }
        parse(route, model, &stdout, start)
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
    run(binary, ClaudeCode, model, effort, prompt).await
}
pub async fn run_hardened_gemini_turn(
    binary: &Path,
    model: &str,
    prompt: &str,
) -> Result<StreamCompletionResult, ProviderError> {
    run(binary, GeminiCli, model, None, prompt).await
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
        run(binary, route, model, None, "Reply with OK."),
    )
    .await
    {
        Ok(Ok(result)) if probe_ok(&result.text) => {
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
    fn subscription_json_requires_success_and_matching_identity() {
        let reply = parse(
            ClaudeCode,
            "sonnet",
            br#"{"result":"OK!","is_error":false,"modelUsage":{"claude-sonnet-4-6":{}}}"#,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(reply.served_model.as_deref(), Some("claude-sonnet-4-6"));
        assert!(
            parse(
                ClaudeCode,
                "sonnet",
                br#"{"result":"OK","is_error":true}"#,
                Instant::now()
            )
            .is_err()
        );
        let gemini = br#"{"response":"OK","stats":{"models":{"gemini-2.5-flash":{}}}}"#;
        assert!(parse(GeminiCli, "foo", gemini, Instant::now()).is_err());
        assert!(parse(GeminiCli, GeminiCli.default_model(), gemini, Instant::now()).is_ok());
        assert!(
            parse(
                GeminiCli,
                "foo",
                br#"{"response":"OK","stats":{"tools":{"totalCalls":1}}}"#,
                Instant::now()
            )
            .is_err()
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
                    "gemini-2.5-flash",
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
            cfg.apply_verification(Verification::verified(
                Instant::now(),
                Some(r.default_model().into()),
            ));
            assert!(cfg.is_verified());
            assert_eq!(cfg.effective_locality(), crate::ModelLocality::Cloud);
            assert!(crate::router::http_base(r, None).is_err());
        }
    }

    #[tokio::test]
    #[ignore = "requires Node.js, runs local fixture scripts without account or network access"]
    async fn subscription_processes_preserve_prompt_and_restrict_tools() {
        let temp = Scratch::new().unwrap();
        let npm = temp.0.join("Neil's Room");
        let prompt = "hello & <actions>\nwait 1\n</actions> \"test\"";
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
const flag=name=>{assert.ok(flags.includes(name));return flags[flags.indexOf(name)+1]};
assert.equal(flag('--output-format'),'json');
assert.equal(Object.keys(process.env).filter(k=>k.endsWith('_API_KEY')).length,0);
const model=flag('--model');
if(flags.includes('--print')){
  for (const f of ['--no-session-persistence','--restricted','--strict-mcp-config','--disable-slash-commands']) assert.ok(flags.includes(f));
  assert.equal(flag('--effort'),'high');
  assert.equal(flag('--tools'),'');
  console.log(JSON.stringify({result:fs.readFileSync(0,'utf8'),is_error:false,modelUsage:{[model]:{}}}));
} else {
  assert.equal(flag('--approval-mode'),'plan');
  assert.equal(flag('--allowed-mcp-server-names'),'');
  const rules=fs.readFileSync(flag('--admin-policy'),'utf8');
  assert.ok(rules.includes('toolName = "*"') && rules.includes('decision = "deny"'));
  const settings=JSON.parse(fs.readFileSync('.gemini/settings.json','utf8'));
  assert.deepEqual(settings.tools.core,[]);
  assert.equal(settings.security.auth.enforcedType,'oauth-personal');
  console.log(JSON.stringify({response:flag('-p'),stats:{models:{[model]:{}}}}));
}
"#).unwrap();
            let answer = run(
                &npm.join(shim),
                route,
                route.default_model(),
                Some(ReasoningEffort::High),
                prompt,
            )
            .await
            .unwrap();
            assert_eq!(answer.text, prompt);
            assert_eq!(answer.served_model.as_deref(), Some(route.default_model()));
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
}
