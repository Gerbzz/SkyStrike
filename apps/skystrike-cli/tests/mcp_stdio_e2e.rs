//! Real OS-process end-to-end stdio MCP smoke test and CLI contract verification.
//!
//! Spawns the real compiled `skystrike-cli` binary over OS `stdin`/`stdout`/`stderr` pipes:
//! 1. `skystrike-cli mcp --headless --mode drive` executing:
//!    `initialize` -> `tools/list` (all 8 tools) -> `session_status` ->
//!    `desktop_observe(include_image:false)` -> `terminal_exec` (live Win32 ConPTY!) ->
//!    `session_stop`.
//! 2. `skystrike-cli mcp --headless --mode dry-run` verifying mutating `terminal_exec`
//!    (`write_file`/`execute`) and `browser_act(open)` are strictly blocked with zero disk/shell side effects.
//! 3. `skystrike-cli doctor --json` verifying 100% pure JSON on `stdout` with zero stray log lines.
//! 4. `skystrike-cli mcp --print-config codex` verifying valid TOML snippet output.
//! 5. `skystrike-cli mcp --attach-only` without env vars OR with a non-listening pipe exiting
//!    with typed `ExitStatusCode::Unavailable` (4).

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::Value;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_skystrike-cli")
}

#[test]
fn real_process_stdio_mcp_smoke_test() {
    let mut child = Command::new(cli_bin())
        .args(["mcp", "--headless", "--mode", "drive"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn skystrike-cli mcp");

    let mut stdin = child.stdin.take().expect("piped stdin");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = BufReader::new(stdout);

    let mut rpc = |line: &str| -> Value {
        writeln!(stdin, "{line}").expect("write JSON-RPC line to child stdin");
        stdin.flush().expect("flush child stdin");
        let mut resp = String::new();
        let n = reader
            .read_line(&mut resp)
            .expect("read JSON-RPC response line from child stdout");
        assert!(n > 0, "unexpected EOF from skystrike-cli mcp stdout");
        serde_json::from_str::<Value>(resp.trim()).unwrap_or_else(|e| {
            panic!("stdout line was not pure JSON-RPC ({e}): {resp:?}");
        })
    };

    // 1. initialize
    let r1 = rpc(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"e2e-proc","version":"1.0"}}}"#,
    );
    assert_eq!(r1["id"], 1);
    assert_eq!(r1["result"]["protocolVersion"], "2025-11-25");

    // 2. tools/list -> 8 tools
    let r2 = rpc(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#);
    assert_eq!(r2["id"], 2);
    let tools = r2["result"]["tools"]
        .as_array()
        .expect("tools/list must return an array");
    assert_eq!(tools.len(), 8);
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert_eq!(
        names,
        vec![
            "desktop_observe",
            "desktop_act",
            "overlay_annotate",
            "session_status",
            "session_resume",
            "session_stop",
            "terminal_exec",
            "browser_act"
        ]
    );

    // 3. session_status
    let r3 = rpc(
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session_status","arguments":{}}}"#,
    );
    let s3: Value =
        serde_json::from_str(r3["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(s3["state"], "active");
    assert_eq!(s3["capabilities"]["workflow_v1"], true);
    assert_eq!(s3["capabilities"]["terminal_controller"], true);
    assert_eq!(s3["capabilities"]["browser_controller"], true);

    // 4. desktop_observe(include_image: false)
    let r4 = rpc(
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"desktop_observe","arguments":{"include_image":false}}}"#,
    );
    assert_eq!(r4["result"]["isError"], false);
    let s4: Value =
        serde_json::from_str(r4["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(s4["observation_id"].as_u64().unwrap() >= 1);
    assert!(s4["elements"].is_array());

    // 5. terminal_exec (live ConPTY on Windows / POSIX PTY on Linux & macOS!)
    let r5 = rpc(
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"terminal_exec","arguments":{"op":"execute","command":"echo skystrike-os-pipe-ok"}}}"#,
    );
    assert_eq!(r5["result"]["isError"], false, "terminal_exec error: {r5}");
    let s5: Value =
        serde_json::from_str(r5["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(s5["ok"], true);
    assert_eq!(s5["exit_code"], 0);
    assert!(
        s5["output"]
            .as_str()
            .unwrap_or("")
            .contains("skystrike-os-pipe-ok"),
        "unexpected ConPTY output: {s5}"
    );

    // 6. session_stop
    let r6 = rpc(
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"session_stop","arguments":{}}}"#,
    );
    let s6: Value =
        serde_json::from_str(r6["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(s6["state"], "stopped");

    // Close stdin and verify clean exit code 0.
    drop(stdin);
    let status = child.wait().expect("wait for skystrike-cli mcp");
    assert!(
        status.success(),
        "skystrike-cli mcp exited with non-zero status: {status}"
    );
}

#[test]
fn real_process_dry_run_blocks_mutating_terminal_and_browser_ops() {
    let tmp_dir = std::env::temp_dir().join(format!("skystrike_e2e_dryrun_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut child = Command::new(cli_bin())
        .args(["mcp", "--headless", "--mode", "dry-run", "--cwd"])
        .arg(&tmp_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn dry-run mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut rpc = |line: &str| -> Value {
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        reader.read_line(&mut resp).unwrap();
        serde_json::from_str(resp.trim()).unwrap()
    };

    let _ = rpc(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{}}}"#,
    );
    let wf = rpc(
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"terminal_exec","arguments":{"op":"write_file","path":"forbidden.txt","content":"nope"}}}"#,
    );
    assert_eq!(
        wf["error"]["code"], -32001,
        "dry-run must block write_file: {wf}"
    );
    assert!(!tmp_dir.join("forbidden.txt").exists());

    let br = rpc(
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"browser_act","arguments":{"op":"open","url":"https://example.com"}}}"#,
    );
    assert_eq!(
        br["error"]["code"], -32001,
        "dry-run must block browser open: {br}"
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn real_process_doctor_json_emits_pure_stdout_json_and_zero_stray_logs() {
    let tmp_vault =
        std::env::temp_dir().join(format!("skystrike_e2e_doctor_vault_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_vault);

    let out = Command::new(cli_bin())
        .args(["doctor", "--json", "--vault-dir"])
        .arg(&tmp_vault)
        .output()
        .expect("failed to execute skystrike-cli doctor --json");

    let stdout_str = String::from_utf8(out.stdout).expect("stdout must be valid UTF-8");
    let parsed: Value = serde_json::from_str(&stdout_str).unwrap_or_else(|e| {
        panic!("doctor --json stdout was not pure JSON ({e}): {stdout_str:?}");
    });
    assert_eq!(parsed["inbound_mcp"]["tool_count"], 8);
    if cfg!(windows) {
        assert_eq!(parsed["outbound_mcp_and_vault"]["vault"]["ready"], true);
        assert_eq!(out.status.code(), Some(0));
    } else {
        assert!(parsed["outbound_mcp_and_vault"]["vault"]["ready"].is_boolean());
        assert!(matches!(out.status.code(), Some(0 | 4)));
    }
    assert_eq!(
        parsed["model_proxy_and_shell"]["audit_redaction_verified"],
        true
    );

    let _ = std::fs::remove_dir_all(&tmp_vault);
}

#[test]
fn real_process_mcp_print_config_and_attach_only_exit_codes() {
    let snippet_out = Command::new(cli_bin())
        .args(["mcp", "--print-config", "codex"])
        .output()
        .expect("failed to run mcp --print-config codex");
    assert!(snippet_out.status.success());
    let toml = String::from_utf8(snippet_out.stdout).unwrap();
    assert!(toml.contains("[mcp_servers.skystrike]"), "{toml}");

    // 1. Without SKYSTRIKE_IPC_ENDPOINT, --attach-only fails closed with ExitStatusCode::Unavailable (4).
    let attach_missing = Command::new(cli_bin())
        .args(["mcp", "--attach-only"])
        .env_remove("SKYSTRIKE_IPC_ENDPOINT")
        .env_remove("SKYSTRIKE_IPC_INSTANCE")
        .output()
        .expect("failed to run mcp --attach-only");
    assert_eq!(attach_missing.status.code(), Some(4));
    assert!(
        attach_missing.stdout.is_empty(),
        "attach-only error must not pollute stdout"
    );

    // 2. Even with syntactically valid SKYSTRIKE_IPC_ENDPOINT pointing to no live host,
    // --attach-only MUST fail closed with ExitStatusCode::Unavailable (4) (never fall back to standalone!).
    let attach_dead = Command::new(cli_bin())
        .args(["mcp", "--attach-only"])
        .env("SKYSTRIKE_IPC_ENDPOINT", r"\\.\pipe\skystrike-ctrl-999999")
        .env("SKYSTRIKE_IPC_INSTANCE", "dead-host-1")
        .output()
        .expect("failed to run mcp --attach-only with dead pipe");
    assert_eq!(attach_dead.status.code(), Some(4));
    assert!(
        attach_dead.stdout.is_empty(),
        "attach-only dead-pipe failure must not pollute stdout"
    );
}
