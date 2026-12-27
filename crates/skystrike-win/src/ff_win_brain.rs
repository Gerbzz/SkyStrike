//! Bundled brain lifecycle management for Windows clients.
//!
//! Clean-room Rust 2024 port of Freefall's `clients/windows/src/brain.rs`.
//!
//! An installed layout places the Windows client in `<install>\bin\` and the
//! bundled Python runtime one folder up in `<install>\brain\python\python.exe`.
//! When nothing listens at the requested loopback brain URL and the bundled
//! runtime is present, this module spawns the brain with a fresh owner token,
//! waits until it accepts connections, surfaces startup notes and diagnostics,
//! and stops the child cleanly when the run ends.
//!
//! Core process orchestration is OS-neutral so unit tests run on both Windows
//! and Unix.

use std::collections::VecDeque;
use std::fmt;
use std::io::{BufRead, BufReader, Read};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use skystrike_core::ff_c_owner::{self as owner, Place};
use skystrike_core::ff_c_transport::loopback_addr;

/// Maximum time a freshly launched brain may take to start listening.
/// First launch can be slow while Windows Defender scans the bundled files.
pub const START_WAIT: Duration = Duration::from_secs(60);

/// Maximum number of recent stdout/stderr lines retained for error reports.
const KEEP_LINES: usize = 200;

/// Maximum total time spent stopping the brain: killing the child, waiting for
/// it to exit, and joining the output reader threads.
pub const STOP_WAIT: Duration = Duration::from_secs(5);

/// Maximum time spent probing a single candidate port with [`owner::listener`].
const PROBE_WAIT: Duration = Duration::from_secs(1);

/// TCP connect timeout used by [`listening`] to check whether a port accepts
/// connections.
const LISTEN_PROBE_TIMEOUT: Duration = Duration::from_millis(300);

/// Polling interval while waiting for a newly started brain to listen.
const START_POLL_INTERVAL: Duration = Duration::from_millis(200);

/// Polling interval while waiting for a killed brain process to exit.
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Guidance appended to `"cannot reach the brain"` errors when this client did
/// not start a bundled brain (outside an install, or after an external brain
/// stopped).
pub const START_HINT: &str = "Start the brain first: run freefall-brain.cmd in another terminal and leave it open, \
     or start Freefall from the Start menu. If you pass --brain with another port, give the brain the same port \
     (freefall-brain.cmd --port N).";

/// Resolves the bundled brain's Python executable relative to the client
/// binary at `exe`:
/// `<install>\bin\freefall-windows.exe` -> `<install>\brain\python\python.exe`.
///
/// Returns `None` outside an installed layout (e.g. a `cargo` build or a
/// standalone copied binary).
pub fn bundled_python(exe: &Path) -> Option<PathBuf> {
    let python = exe
        .parent()?
        .parent()?
        .join("brain")
        .join("python")
        .join("python.exe");
    python.is_file().then_some(python)
}

/// Builds the brain server [`Command`] bound to `addr` with the given owner
/// `token`, matching `freefall-brain.cmd`.
pub fn command(python: &Path, addr: SocketAddr, token: &str) -> Command {
    let mut cmd = Command::new(python);
    // -I isolates Python so user site-packages, PYTHONPATH, and PYTHONUSERBASE
    // cannot inject code into the bundled brain.
    cmd.args(["-I", "-B", "-m", "freefall.cli", "serve", "--host"])
        .arg(addr.ip().to_string())
        .arg("--port")
        .arg(addr.port().to_string())
        // Keep shell API keys for the planner, but only enable hosted safety
        // checkers or STT when explicitly configured (config file,
        // FREEFALL_DECIDER / FREEFALL_STT).
        .arg("--only-named-hosted")
        // Instruct the brain to exit when its stdin pipe closes (including if
        // this client crashes), so no orphan brain outlives the run.
        .env("FREEFALL_EXIT_WITH_APP", "1")
        // Restrict the brain to clients proving this owner token; the brain
        // reads it once on startup and removes it from its environment.
        .env(owner::TOKEN_ENV, token);
    cmd
}

/// Returns `true` if a listener accepts a TCP connection at `addr` within
/// [`LISTEN_PROBE_TIMEOUT`].
pub fn listening(addr: SocketAddr) -> bool {
    TcpStream::connect_timeout(&addr, LISTEN_PROBE_TIMEOUT).is_ok()
}

/// A bundled brain child process started by this client.
///
/// Dropping `StartedBrain` stops the child process and bounds waiting for its
/// output pipes to close by [`STOP_WAIT`].
pub struct StartedBrain {
    child: Child,
    output: Arc<Mutex<VecDeque<String>>>,
    readers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for StartedBrain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StartedBrain")
            .field("pid", &self.child.id())
            .field("readers", &self.readers.len())
            .finish()
    }
}

impl StartedBrain {
    /// Spawns `cmd` and waits up to `wait` for a TCP listener to appear on
    /// `addr`.
    ///
    /// If the process fails to spawn, exits early, or does not listen in time,
    /// the child is stopped and the returned error includes up to the last
    /// [`KEEP_LINES`] lines it printed.
    pub fn start(mut cmd: Command, addr: SocketAddr, wait: Duration) -> Result<Self, String> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                format!(
                    "cannot start the bundled brain ({}): {e}",
                    cmd.get_program().to_string_lossy()
                )
            })?;

        let output = Arc::new(Mutex::new(VecDeque::new()));
        let mut readers = Vec::new();
        if let Some(stdout) = child.stdout.take() {
            readers.push(read_lines(stdout, Arc::clone(&output)));
        }
        if let Some(stderr) = child.stderr.take() {
            readers.push(read_lines(stderr, Arc::clone(&output)));
        }

        let mut brain = Self {
            child,
            output,
            readers,
        };
        let started_at = Instant::now();
        loop {
            if let Ok(Some(status)) = brain.child.try_wait() {
                brain.stop();
                return Err(format!(
                    "the brain exited ({}) before it listened on {addr}.{}",
                    describe(status),
                    brain.printed()
                ));
            }
            if listening(addr) {
                return Ok(brain);
            }
            if started_at.elapsed() >= wait {
                brain.stop();
                return Err(format!(
                    "the brain did not listen on {addr} within {} s, so it was stopped.{}",
                    wait.as_secs(),
                    brain.printed()
                ));
            }
            std::thread::sleep(START_POLL_INTERVAL);
        }
    }

    /// Returns the OS process identifier of the launched brain.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Returns all `note:` lines printed by the brain so far (for example,
    /// missing API keys or checker fallback notices).
    pub fn notes(&self) -> Vec<String> {
        let lines = self.output.lock().unwrap_or_else(|e| e.into_inner());
        lines
            .iter()
            .filter(|line| line.starts_with("note:"))
            .cloned()
            .collect()
    }

    /// Checks whether the brain exited unexpectedly during the run; if so,
    /// finishes cleanup and returns a diagnostic string containing its exit
    /// status and captured output.
    pub fn exited(&mut self) -> Option<String> {
        let status = self.child.try_wait().ok().flatten()?;
        self.stop();
        Some(format!(
            "the brain exited ({}) during the run.{}",
            describe(status),
            self.printed()
        ))
    }

    /// Stops the brain and drains remaining output within [`STOP_WAIT`].
    /// Idempotent and safe to call repeatedly.
    fn stop(&mut self) {
        if let Some(why) = self.stop_within(STOP_WAIT) {
            eprintln!("freefall: {why}");
        }
    }

    /// Stops the brain, bounding both process exit and output-pipe closure by
    /// `wait` in total.
    ///
    /// Returns `Some(reason)` when the child does not exit in time (e.g. wedged
    /// in the kernel) or when a descendant process inherits the brain's stdout
    /// or stderr pipes and keeps them open after the brain exits. Bounding both
    /// prevents the client from hanging indefinitely on quit.
    fn stop_within(&mut self, wait: Duration) -> Option<String> {
        let pid = self.child.id();
        drop(self.child.stdin.take());
        let _ = self.child.kill();
        let deadline = Instant::now() + wait;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) if Instant::now() >= deadline => {
                    return Some(format!(
                        "the brain (pid {pid}) did not stop within {} s; it may still be running",
                        wait.as_secs()
                    ));
                }
                Ok(None) => std::thread::sleep(STOP_POLL_INTERVAL),
            }
        }

        // Reader threads exit only when their pipes reach EOF. A subprocess
        // started by the brain can inherit and hold those pipes open after the
        // brain itself is gone, so join them on a helper thread bounded by the
        // remaining deadline.
        let readers = std::mem::take(&mut self.readers);
        if readers.is_empty() {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for reader in readers {
                let _ = reader.join();
            }
            let _ = tx.send(());
        });
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(()) => None,
            Err(_) => Some(format!(
                "the brain's output was still open {} s after it stopped: a process it started is holding it",
                wait.as_secs()
            )),
        }
    }

    /// Formats captured output lines, prefixed with `brain: `, for error
    /// messages.
    fn printed(&self) -> String {
        let lines = self.output.lock().unwrap_or_else(|e| e.into_inner());
        format_printed(lines.iter().map(String::as_str))
    }
}

impl Drop for StartedBrain {
    fn drop(&mut self) {
        self.stop();
    }
}

fn format_printed<'a>(lines: impl Iterator<Item = &'a str>) -> String {
    let mut text = String::new();
    for line in lines {
        if text.is_empty() {
            text.push_str(" Its output:");
        }
        text.push_str("\nbrain: ");
        text.push_str(line);
    }
    if text.is_empty() {
        " It printed nothing.".to_owned()
    } else {
        text
    }
}

fn read_lines(
    stream: impl Read + Send + 'static,
    output: Arc<Mutex<VecDeque<String>>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut buf = Vec::new();
        while matches!(reader.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
            let line = String::from_utf8_lossy(&buf).trim_end().to_owned();
            buf.clear();
            let mut lines = output.lock().unwrap_or_else(|e| e.into_inner());
            if lines.len() >= KEEP_LINES {
                lines.pop_front();
            }
            lines.push_back(line);
        }
    })
}

fn describe(status: ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exit code {code}"),
        None => "stopped by a signal".to_owned(),
    }
}

/// The brain endpoint resolved for a client run.
#[derive(Debug)]
pub struct Ensured {
    /// The bundled brain started by this run; dropping it stops the brain.
    pub started: Option<StartedBrain>,
    /// WebSocket URL to connect to: the requested URL, or the next free port
    /// when another program occupied the requested port.
    pub url: String,
    /// Owner token the brain must prove (`None` for an unverified external
    /// brain).
    pub owner_token: Option<String>,
}

/// Ensures a brain is ready for `url` before a run starts.
///
/// If a launcher (such as the Start menu entry) passed an owner token for `url`
/// in the environment and something still listens there, that brain is used and
/// must prove the token. Otherwise, inside an install layout, the bundled brain
/// is started with a fresh owner token when nothing listens at `url` (or on the
/// next free port when another non-Freefall program holds it). An existing
/// external Freefall brain is used as-is without owner verification. Outside an
/// install, nothing is started.
pub fn ensure(url: &str, exe: &Path, wait: Duration) -> Result<Ensured, String> {
    ensure_with(url, exe, wait, owner::from_env(url))
}

/// [`ensure`] with an explicit launcher owner token for `url` (`None` when no
/// launcher started the brain).
pub fn ensure_with(
    url: &str,
    exe: &Path,
    wait: Duration,
    launcher: Option<String>,
) -> Result<Ensured, String> {
    let unverified = || Ensured {
        started: None,
        url: url.to_owned(),
        owner_token: None,
    };
    let addr = loopback_addr(url)?;
    // Use the launcher's brain while it still listens. If it has exited (e.g.
    // its console window was closed), fall through and start our own bundled
    // brain with a fresh token as if no launcher were involved.
    if let Some(token) = launcher
        && listening(addr)
    {
        return Ok(Ensured {
            owner_token: Some(token),
            ..unverified()
        });
    }
    let Some(python) = bundled_python(exe) else {
        return Ok(unverified());
    };
    match owner::place(addr, &|a| owner::listener(a, PROBE_WAIT))? {
        Place::Use(_) => Ok(unverified()),
        Place::Start { addr, moved } => {
            if let Some(note) = moved {
                eprintln!("{note}");
            }
            eprintln!("Starting the bundled brain on {addr}. It stops when this run ends.");
            let token = owner::random_hex()?;
            let started = StartedBrain::start(command(&python, addr, &token), addr, wait)?;
            Ok(Ensured {
                started: Some(started),
                url: owner::url(addr),
                owner_token: Some(token),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::TcpListener;

    fn free_addr() -> SocketAddr {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
    }

    #[test]
    fn the_bundled_python_is_one_folder_above_bin() {
        let root =
            std::env::temp_dir().join(format!("skystrike-ff-brain-layout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let python = root.join("brain").join("python");
        std::fs::create_dir_all(&python).unwrap();
        std::fs::create_dir_all(root.join("bin")).unwrap();
        let exe = root.join("bin").join("freefall-windows.exe");
        assert_eq!(bundled_python(&exe), None, "no python.exe yet");
        std::fs::write(python.join("python.exe"), b"").unwrap();
        assert_eq!(bundled_python(&exe), Some(python.join("python.exe")));
        assert_eq!(bundled_python(Path::new("freefall-windows.exe")), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_command_is_freefall_brain_cmd_on_the_clients_port() {
        let addr: SocketAddr = "127.0.0.1:8799".parse().unwrap();
        let token = "a".repeat(64);
        let cmd = command(Path::new("python.exe"), addr, &token);
        let args: Vec<_> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "-I",
                "-B",
                "-m",
                "freefall.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8799",
                "--only-named-hosted"
            ]
        );
        let envs: Vec<_> = cmd.get_envs().collect();
        assert!(envs.contains(&("FREEFALL_EXIT_WITH_APP".as_ref(), Some("1".as_ref()))));
        assert!(envs.contains(&(owner::TOKEN_ENV.as_ref(), Some(token.as_ref()))));
    }

    #[test]
    fn nothing_starts_outside_an_install_or_when_a_brain_listens() {
        let exe = Path::new("freefall-windows.exe");
        let addr = free_addr();
        assert!(
            ensure(&format!("ws://{addr}/v1/session"), exe, START_WAIT)
                .unwrap()
                .started
                .is_none()
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}/v1/session", listener.local_addr().unwrap());
        let ensured = ensure(&url, exe, START_WAIT).unwrap();
        assert!(ensured.started.is_none() && ensured.owner_token.is_none());
        assert_eq!(ensured.url, url);
        assert!(ensure("ws://example.com:8765/v1/session", exe, START_WAIT).is_err());
    }

    #[test]
    fn a_launcher_token_is_used_only_while_its_brain_listens() {
        let exe = Path::new("freefall-windows.exe");
        let token = Some("a".repeat(64));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}/v1/session", listener.local_addr().unwrap());
        let ensured = ensure_with(&url, exe, START_WAIT, token.clone()).unwrap();
        assert_eq!(
            ensured.owner_token, token,
            "the launcher's brain proves its token"
        );
        // The launcher's brain is gone: the token is not offered to whatever
        // comes next; outside an install, nothing starts and nothing is
        // verified. (Port 1: nothing listens there.)
        let gone = "ws://127.0.0.1:1/v1/session";
        let ensured = ensure_with(gone, exe, START_WAIT, token).unwrap();
        assert!(ensured.started.is_none() && ensured.owner_token.is_none());
    }

    #[test]
    fn a_missing_brain_program_says_so() {
        let err = StartedBrain::start(
            Command::new("freefall-no-such-python"),
            free_addr(),
            START_WAIT,
        )
        .unwrap_err();
        assert!(
            err.starts_with("cannot start the bundled brain (freefall-no-such-python):"),
            "{err}"
        );
    }

    #[test]
    fn read_lines_keeps_only_the_last_keep_lines() {
        let mut payload = String::new();
        for i in 0..(KEEP_LINES + 25) {
            payload.push_str(&format!("line-{i}\r\n"));
        }
        let output = Arc::new(Mutex::new(VecDeque::new()));
        let handle = read_lines(Cursor::new(payload.into_bytes()), Arc::clone(&output));
        handle.join().unwrap();
        let lines = output.lock().unwrap();
        assert_eq!(lines.len(), KEEP_LINES);
        assert_eq!(lines.front().map(String::as_str), Some("line-25"));
        assert_eq!(
            lines.back().map(String::as_str),
            Some(format!("line-{}", KEEP_LINES + 24).as_str())
        );
    }

    #[test]
    fn format_printed_handles_empty_and_non_empty_output() {
        assert_eq!(format_printed(std::iter::empty()), " It printed nothing.");
        assert_eq!(
            format_printed(["first", "second"].into_iter()),
            " Its output:\nbrain: first\nbrain: second"
        );
    }

    #[test]
    fn start_hint_mentions_launcher_and_port_flag() {
        assert!(START_HINT.contains("freefall-brain.cmd"));
        assert!(START_HINT.contains("--port"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_brain_that_exits_at_once_reports_its_own_output() {
        let mut cmd = Command::new("cmd");
        cmd.args([
            "/C",
            "echo brain python: test& echo ModuleNotFoundError: No module named freefall 1>&2& exit /b 3",
        ]);
        let addr = free_addr();
        let err = StartedBrain::start(cmd, addr, START_WAIT).unwrap_err();
        assert!(
            err.starts_with(&format!(
                "the brain exited (exit code 3) before it listened on {addr}."
            )),
            "{err}"
        );
        assert!(
            err.contains("\nbrain: ModuleNotFoundError: No module named freefall"),
            "{err}"
        );
        assert!(err.contains("\nbrain: brain python: test"), "{err}");
    }

    #[cfg(unix)]
    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        cmd
    }

    #[cfg(unix)]
    #[test]
    fn a_brain_that_exits_at_once_reports_its_own_output() {
        let cmd = sh(
            "echo 'brain python: test'; echo 'ModuleNotFoundError: No module named freefall' >&2; exit 3",
        );
        let addr = free_addr();
        let err = StartedBrain::start(cmd, addr, START_WAIT).unwrap_err();
        assert!(
            err.starts_with(&format!(
                "the brain exited (exit code 3) before it listened on {addr}."
            )),
            "{err}"
        );
        assert!(
            err.contains("\nbrain: ModuleNotFoundError: No module named freefall"),
            "{err}"
        );
        assert!(err.contains("\nbrain: brain python: test"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_silent_brain_that_never_listens_is_stopped() {
        let start = Instant::now();
        let err = StartedBrain::start(sh("exec sleep 30"), free_addr(), Duration::from_millis(500))
            .unwrap_err();
        assert!(err.contains("did not listen"), "{err}");
        assert!(err.ends_with("It printed nothing."), "{err}");
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "stopped, not waited out"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_listening_brain_is_used_and_stopped_on_drop() {
        // A stand-in brain that prints a note and then listens until killed.
        let addr = free_addr();
        let script = format!(
            "echo 'note: model x needs KEY, which is not set'; \
             exec python3 -c 'import socket, time; s = socket.socket(); \
             s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((\"127.0.0.1\", {})); s.listen(); time.sleep(60)'",
            addr.port()
        );
        let mut brain = StartedBrain::start(sh(&script), addr, Duration::from_secs(20)).unwrap();
        assert_eq!(brain.notes(), ["note: model x needs KEY, which is not set"]);
        assert!(brain.exited().is_none(), "still running");
        drop(brain);
        assert!(!listening(addr), "the brain stopped with the run");
    }

    /// A stand-in brain that listens and leaves a child holding its output
    /// open, the way a checker subprocess it started does.
    #[cfg(unix)]
    fn with_a_leftover_child(addr: SocketAddr) -> (Command, PathBuf) {
        let pidfile = std::env::temp_dir().join(format!(
            "freefall-leftover-{}-{}",
            std::process::id(),
            addr.port()
        ));
        let script = format!(
            "sleep 60 & echo $! > {}; exec python3 -c 'import socket, time; s = socket.socket(); \
             s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((\"127.0.0.1\", {})); \
             s.listen(); time.sleep(60)'",
            pidfile.display(),
            addr.port()
        );
        (sh(&script), pidfile)
    }

    #[cfg(unix)]
    fn kill_leftover(pidfile: &Path) {
        let pid = std::fs::read_to_string(pidfile)
            .unwrap_or_default()
            .trim()
            .to_owned();
        if !pid.is_empty() {
            let _ = Command::new("kill").args(["-9", &pid]).status();
        }
        let _ = std::fs::remove_file(pidfile);
    }

    #[cfg(unix)]
    #[test]
    fn dropping_the_brain_does_not_wait_for_a_process_it_left_behind() {
        // The brain's own child inherits its stdout and stderr, so those
        // pipes stay open after the brain is killed. A client that waits for
        // the pipes to close never finishes quitting.
        let addr = free_addr();
        let (cmd, pidfile) = with_a_leftover_child(addr);
        let brain = StartedBrain::start(cmd, addr, Duration::from_secs(20)).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(brain);
            let _ = tx.send(());
        });
        let dropped = rx.recv_timeout(Duration::from_secs(10));
        kill_leftover(&pidfile);
        assert!(
            dropped.is_ok(),
            "dropping the brain never returned: a process it started held its output open"
        );
    }

    #[cfg(unix)]
    #[test]
    fn stopping_says_when_a_process_the_brain_started_still_holds_its_output() {
        let addr = free_addr();
        let (cmd, pidfile) = with_a_leftover_child(addr);
        let mut brain = StartedBrain::start(cmd, addr, Duration::from_secs(20)).unwrap();
        let why = brain.stop_within(Duration::from_secs(2));
        kill_leftover(&pidfile);
        let why = why.expect(
            "a process still held the brain's output open, so stopping had something to say",
        );
        assert!(
            why.contains("output was still open 2 s after it stopped"),
            "{why}"
        );
        // Safe to repeat: nothing left to wait for.
        assert_eq!(brain.stop_within(Duration::from_secs(2)), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_brain_that_dies_during_the_run_says_why() {
        let addr = free_addr();
        let script = format!(
            "exec python3 -c 'import socket, sys, time; s = socket.socket(); \
             s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((\"127.0.0.1\", {})); s.listen(); \
             time.sleep(1); print(\"error: boom\", file=sys.stderr); sys.exit(4)'",
            addr.port()
        );
        let mut brain = StartedBrain::start(sh(&script), addr, Duration::from_secs(20)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        let why = loop {
            if let Some(why) = brain.exited() {
                break why;
            }
            assert!(Instant::now() < deadline, "the stand-in brain should exit");
            std::thread::sleep(Duration::from_millis(100));
        };
        assert_eq!(
            why,
            "the brain exited (exit code 4) during the run. Its output:\nbrain: error: boom"
        );
    }
}
