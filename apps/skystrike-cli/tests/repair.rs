use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(s: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "skystrike-{s}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn cli(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_skystrike-cli"));
        cmd.current_dir(&self.0)
            .env("APPDATA", &self.0)
            .env("LOCALAPPDATA", &self.0)
            .env("SKYSTRIKE_NO_AUTO_SETUP", "1")
            .env_remove("SKYSTRIKE_LOCAL_GUARDRAIL_URL")
            .arg("--json");
        cmd
    }
    fn read(&self, args: &[&str]) -> Value {
        let r = self.cli().args(args).output().unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stdout));
        serde_json::from_slice(&r.stdout).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn tasks_survive_reopen_without_dispatch() {
    let f = Fixture::new("draft");
    let start = f.read(&["task", "start", "Open Discord"]);
    let id = start["id"].as_str().unwrap();
    assert_eq!(start["executed"], false);
    assert_eq!(f.read(&["task", "plan", id])[0]["executed"], false);
    assert_eq!(f.read(&["task", "pause", id])["status"], "paused");
    assert!(
        !f.cli()
            .args(["task", "destroy", id])
            .output()
            .unwrap()
            .status
            .success()
    );
    f.read(&["task", "resume", id]);
    f.read(&["task", "inject", id, "Scroll down"]);
    assert!(
        f.read(&["task", "plan", id])[0]["command"]
            .as_str()
            .unwrap()
            .contains("Scroll")
    );
    assert!(
        !f.read(&["task", "events", id, "--after", "1"])
            .as_array()
            .unwrap()
            .is_empty()
    );
    f.read(&["task", "stop", id]);
    f.read(&["task", "destroy", id]);
    assert!(f.read(&["task", "list"]).as_array().unwrap().is_empty());
}

#[test]
fn detached_fixture_signature_binds_payload_and_artifacts() {
    use skystrike_core::signing::Ed25519SigningKey;
    let f = Fixture::new("manifest");
    let sample = f.0.join("sample.bin");
    fs::write(&sample, b"synthetic").unwrap();
    let manifest = f.0.join("sample.json");
    let mut child = f
        .cli()
        .args(["manifest", "create", "--key-stdin", "--output"])
        .arg(&manifest)
        .arg(&sample)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let fixture = [0x35; 32];
    child
        .stdin
        .take()
        .unwrap()
        .write_all("35".repeat(32).as_bytes())
        .unwrap();
    assert!(child.wait_with_output().unwrap().status.success());
    let pk = Ed25519SigningKey::from_seed(fixture).public_key();
    use std::fmt::Write;
    let mut hex = String::new();
    for byte in pk {
        write!(hex, "{byte:02x}").unwrap();
    }
    let verify = || {
        f.cli()
            .args(["manifest", "verify", "--manifest"])
            .arg(&manifest)
            .arg("--dir")
            .arg(&f.0)
            .args(["--pubkey-hex", &hex])
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(verify());
    fs::write(sample, b"changed").unwrap();
    assert!(!verify());
}

#[test]
fn broker_registry_validates_without_connecting() {
    let f = Fixture::new("catalog");
    fs::write(f.0.join("server.json"),br#"{"transport":{"kind":"streamable_http","url":"http://127.0.0.1:48123/mcp"},"summary":"Local fixture"}"#).unwrap();
    f.read(&["mcp", "add", "demo", "--spec", "server.json"]);
    assert_eq!(f.read(&["mcp", "check", "demo"])["network_tested"], false);
    assert_eq!(f.read(&["mcp", "list"])["demo"]["summary"], "Local fixture");
    f.read(&["mcp", "remove", "demo"]);
    assert!(f.read(&["mcp", "list"]).as_object().unwrap().is_empty());
}

#[test]
fn scroll_wire_roundtrip() {
    let f = Fixture::new("wire");
    let bench = f.read(&["bench", "scroll"]);
    assert_eq!(bench["lossless"], true);
    assert!(bench["ratio"].as_f64().unwrap() >= 5.);
}

#[test]
fn mixed_twenty_step_plan_serializes_desktop_and_co_schedules_independent_resources() {
    use skystrike_core::task_dag::{PlanStep, ResourceLockSet, StepProfile::*, TaskDag};
    use std::collections::BTreeSet;
    let mut steps = Vec::new();
    for group in 0..5 {
        let mut start = PlanStep::new(format!("start{group}"), ComputerUse, "observe");
        if group > 0 {
            start = start.with_dependencies([format!("end{}", group - 1)]);
        }
        steps.push(start);
        steps.push(
            PlanStep::new(format!("browser{group}"), BrowserUse, "inspect")
                .with_dependencies([format!("start{group}")]),
        );
        steps.push(
            PlanStep::new(format!("terminal{group}"), TerminalUse, "measure")
                .with_dependencies([format!("start{group}")]),
        );
        steps.push(
            PlanStep::new(format!("end{group}"), ComputerUse, "verify")
                .with_dependencies([format!("browser{group}"), format!("terminal{group}")]),
        );
    }
    let dag = TaskDag::new(steps, 20).unwrap();
    let mut completed = BTreeSet::new();
    for size in [1, 2, 1].into_iter().cycle().take(15) {
        let batch = dag.select_ready_batch(&completed, &BTreeSet::new(), ResourceLockSet::NONE, 4);
        assert_eq!(batch.len(), size);
        if size == 2 {
            assert!(
                !batch[0]
                    .effective_locks()
                    .intersects(batch[1].effective_locks())
            );
        }
        for step in batch {
            assert!(completed.insert(step.id.clone()));
        }
    }
    assert_eq!(completed.len(), 20);
}

#[test]
fn verifier_settings_are_local_only_and_fail_closed_without_disabling_local_rules() {
    let t = Fixture::new("guardrail");
    let bad = t
        .cli()
        .args([
            "guardrail",
            "configure",
            "--remote-url",
            "https://example.invalid",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert_eq!(
        t.read(&[
            "guardrail",
            "configure",
            "--remote-url",
            "http://127.0.0.1:1"
        ])["enabled"],
        false
    );
    assert_eq!(t.read(&["guardrail", "enable"])["enabled"], true);
    assert_eq!(
        t.read(&["guardrail", "status"])["remote_checks"]["enabled"],
        true
    );
    assert!(
        !t.cli()
            .args(["guardrail", "verify"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert_eq!(t.read(&["guardrail", "disable"])["enabled"], false);
    let s = t.read(&["guardrail", "status"]);
    assert_eq!(s["local_screening"]["enabled"], true);
    assert_eq!(s["remote_checks"]["enabled"], false);
    let path = t.0.join("PWDS/SkyStrike/guardrail/local.json");
    fs::write(path, b"{}").unwrap();
    assert!(
        !t.cli()
            .args(["guardrail", "status"])
            .output()
            .unwrap()
            .status
            .success()
    );
}
