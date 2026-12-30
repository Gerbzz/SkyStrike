//! Native Win32 ConPTY persistent terminal session ([`OsConPtySession`]) and
//! asynchronous operation lifecycle registry ([`TerminalOpRegistry`]).
//!
//! Architecture & security invariants:
//! - Launches PowerShell (or an explicitly validated `.exe`) inside a native
//!   Windows Pseudo Console (`CreatePseudoConsole` / `ResizePseudoConsole` /
//!   `ClosePseudoConsole`) with `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE`, zero
//!   Python/Docker/VM overhead.
//! - Spawns the child `CREATE_SUSPENDED` and binds it to a kill-on-close Win32
//!   Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) **before** `ResumeThread`
//!   so dropping or cancelling the session guarantees zero orphan grandchildren.
//! - Strips parent secret/credential/injection environment variables via
//!   [`build_sanitized_env`] (`env_clear()` semantics on an explicit safe
//!   Windows baseline allowlist + secret denylist).
//! - Continuous background pipe reader prevents `ClosePseudoConsole` deadlocks
//!   and streams output through [`SentinelFramingParser`] + [`BoundedOutput`]
//!   (`1 MiB` head + `4 KiB` tail UTF-8 bounded, `$PWD.ProviderPath` CWD tracking).
//! - [`TerminalOpRegistry`] serializes commands on the persistent shell while
//!   supporting `execute`, `execute_async`, `poll`, `cancel` (pre-submit queue
//!   cancellation vs in-flight Job-Object termination), and background TTL reaping.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Mutex as AsyncMutex, Notify, oneshot};

use crate::contained_process::{
    ContainedProcessError, DEFAULT_TEARDOWN_GRACE, ProcessIdentity, TrustedExe,
    validate_program_path,
};
use skystrike_core::terminal_output::{
    BoundedOutputSnapshot, DEFAULT_OUTPUT_LIMIT, DEFAULT_TAIL_LIMIT, POWERSHELL_UTF8_BOOTSTRAP,
    SentinelCompletion, SentinelFramingParser, TerminalOutputError, VtFilterMode,
    build_powershell_cd_command, build_powershell_envelope, generate_uuid_hex,
};

/// Default ConPTY console columns (wide enough to avoid wrapping UUID sentinels + paths).
pub const DEFAULT_CONPTY_COLS: u16 = 512;

/// Default ConPTY console rows.
pub const DEFAULT_CONPTY_ROWS: u16 = 40;

/// Default synchronous/asynchronous command timeout (`120 s`).
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(120);

/// Default completed-operation TTL before background reaping (`1 hour`).
pub const DEFAULT_OPERATION_TTL: Duration = Duration::from_secs(3600);

/// Errors returned by [`OsConPtySession`] and [`TerminalOpRegistry`].
#[derive(Debug, Error)]
pub enum TerminalError {
    #[error("ConPTY unavailable or failed: {0}")]
    ConPtyFailed(String),
    #[error("process containment error: {0}")]
    Containment(#[from] ContainedProcessError),
    #[error("output framing error: {0}")]
    Framing(#[from] TerminalOutputError),
    #[error("working directory invalid or inaccessible: {0}")]
    InvalidWorkingDirectory(String),
    #[error("command timed out after {} ms", .0.as_millis())]
    TimedOut(Duration),
    #[error("terminal operation cancelled")]
    Cancelled,
    #[error("terminal session exited unexpectedly (exit_code={exit_code:?})")]
    SessionClosed { exit_code: Option<u32> },
    #[error("operation `{0}` not found")]
    OperationNotFound(String),
    #[error("operation `{0}` has already completed and cannot be cancelled")]
    OperationAlreadyCompleted(String),
    #[error("invalid terminal dimensions: {cols}x{rows}")]
    InvalidSize { cols: u16, rows: u16 },
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("native ConPTY requires Windows")]
    UnsupportedPlatform,
}

// ============================================================================
// Secret-Stripping Environment Builder
// ============================================================================

/// Safe Windows baseline environment keys allowed to pass into child terminals
/// (provided they do not match any secret pattern).
const SAFE_WINDOWS_ENV_ALLOWLIST: &[&str] = &[
    "ALLUSERSPROFILE",
    "APPDATA",
    "COMMONPROGRAMFILES",
    "COMMONPROGRAMFILES(X86)",
    "COMMONPROGRAMW6432",
    "COMPUTERNAME",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
    "LOCALAPPDATA",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "PATH",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "PROCESSOR_LEVEL",
    "PROCESSOR_REVISION",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "PSMODULEPATH",
    "PUBLIC",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERDOMAIN",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
];

/// Returns `true` if `key` matches any known secret, credential, API key, token,
/// password, or loader-injection environment variable pattern.
pub fn is_secret_or_unsafe_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    // Exact loader/shell/bundler injection vectors.
    if matches!(
        upper.as_str(),
        "BASH_ENV"
            | "ENV"
            | "LD_PRELOAD"
            | "LD_LIBRARY_PATH"
            | "DYLD_INSERT_LIBRARIES"
            | "DYLD_LIBRARY_PATH"
            | "PYTHONSTARTUP"
            | "NODE_OPTIONS"
            | "AWS_ACCESS_KEY_ID"
            | "AWS_SECRET_ACCESS_KEY"
            | "AWS_SESSION_TOKEN"
            | "GH_TOKEN"
            | "GITHUB_TOKEN"
            | "NPM_TOKEN"
            | "PYPI_TOKEN"
            | "OPENAI_API_KEY"
            | "ANTHROPIC_API_KEY"
            | "GEMINI_API_KEY"
            | "GOOGLE_API_KEY"
            | "OPENROUTER_API_KEY"
            | "DEEPSEEK_API_KEY"
            | "AZURE_OPENAI_API_KEY"
            | "HF_TOKEN"
            | "HUGGINGFACE_HUB_TOKEN"
    ) {
        return true;
    }

    // Prefix patterns for bundled runtimes and provider credentials.
    if upper.starts_with("_PYI_")
        || upper.starts_with("OPENAI_")
        || upper.starts_with("ANTHROPIC_")
        || upper.starts_with("GEMINI_")
        || upper.starts_with("OPENROUTER_")
        || upper.starts_with("DEEPSEEK_")
        || upper.starts_with("SKYSTRIKE_AUTH")
        || upper.starts_with("SKYSTRIKE_SECRET")
        || upper.starts_with("NOCA_AUTH")
        || upper.starts_with("NOCA_TOKEN")
    {
        return true;
    }

    // General secret substrings.
    const SECRET_SUBSTRINGS: &[&str] = &[
        "API_KEY",
        "APIKEY",
        "SECRET",
        "TOKEN",
        "PASSWORD",
        "PASSWD",
        "CREDENTIAL",
        "PRIVATE_KEY",
        "AUTH_HEADER",
        "BEARER",
        "COOKIE",
    ];
    SECRET_SUBSTRINGS
        .iter()
        .any(|needle| upper.contains(needle))
}

/// Builds a sanitized child environment starting from `env_clear()` semantics:
/// copies only safe Windows baseline keys from `parent_env`, drops all secret or
/// injection keys, sets `TERM=xterm-256color`, and overlays explicit `extra_env`
/// (still rejecting secret keys unless explicitly permitted via `allow_extra_secrets`).
pub fn build_sanitized_env<I, K, V>(
    parent_env: I,
    extra_env: &BTreeMap<OsString, OsString>,
) -> BTreeMap<OsString, OsString>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<OsString>,
    V: Into<OsString>,
{
    let mut out = BTreeMap::new();
    for (k, v) in parent_env {
        let key: OsString = k.into();
        let val: OsString = v.into();
        let key_str = key.to_string_lossy();
        let upper = key_str.to_ascii_uppercase();
        if SAFE_WINDOWS_ENV_ALLOWLIST.contains(&upper.as_str())
            && !is_secret_or_unsafe_env_key(&key_str)
        {
            out.insert(key, val);
        }
    }
    out.insert(OsString::from("TERM"), OsString::from("xterm-256color"));
    for (k, v) in extra_env {
        let key_str = k.to_string_lossy();
        if !is_secret_or_unsafe_env_key(&key_str) {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

// ============================================================================
// ConPTY Configuration & Command Execution Result
// ============================================================================

/// Configuration for spawning an [`OsConPtySession`].
#[derive(Debug, Clone)]
pub struct ConPtyConfig {
    pub cols: u16,
    pub rows: u16,
    pub working_directory: PathBuf,
    pub output_limit: usize,
    pub tail_limit: usize,
    pub extra_env: BTreeMap<OsString, OsString>,
    /// Optional explicit shell executable override (defaults to System32 PowerShell).
    pub shell_exe: Option<PathBuf>,
    pub shell_args: Vec<OsString>,
}

impl Default for ConPtyConfig {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self {
            cols: DEFAULT_CONPTY_COLS,
            rows: DEFAULT_CONPTY_ROWS,
            working_directory: cwd,
            output_limit: DEFAULT_OUTPUT_LIMIT,
            tail_limit: DEFAULT_TAIL_LIMIT,
            extra_env: BTreeMap::new(),
            shell_exe: None,
            shell_args: Vec::new(),
        }
    }
}

/// Completed terminal command output and updated shell state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalExecResult {
    pub success: bool,
    pub exit_code: i32,
    pub output: String,
    pub output_tail: Option<String>,
    pub output_truncated: bool,
    pub total_bytes_observed: u64,
    pub working_directory: PathBuf,
    pub error: Option<String>,
}

impl TerminalExecResult {
    fn from_raw(
        completion: SentinelCompletion,
        snapshot: BoundedOutputSnapshot,
        fallback_cwd: &Path,
    ) -> Self {
        let cwd = completion
            .working_directory
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| fallback_cwd.to_path_buf());
        let success = completion.exit_code == 0;
        let error = if success {
            None
        } else {
            Some(format!(
                "command exited with status {}",
                completion.exit_code
            ))
        };
        Self {
            success,
            exit_code: completion.exit_code,
            output: snapshot.output,
            output_tail: snapshot.output_tail,
            output_truncated: snapshot.truncated,
            total_bytes_observed: snapshot.total_bytes_observed,
            working_directory: cwd,
            error,
        }
    }
}

/// Internal message delivered from the ConPTY reader thread when a command completes.
#[derive(Debug)]
struct CommandRawOutcome {
    completion: SentinelCompletion,
    output: BoundedOutputSnapshot,
}

// ============================================================================
// Native Win32 ConPTY Session (`OsConPtySession`)
// ============================================================================

/// Persistent native Windows ConPTY shell session with Job-Object process tree
/// containment, continuous background output draining, and UUID sentinel framing.
pub struct OsConPtySession {
    #[cfg(windows)]
    inner: win_conpty::WinConPty,
    #[cfg(not(windows))]
    _unsupported: (),
    working_directory: PathBuf,
    output_limit: usize,
    tail_limit: usize,
    cols: u16,
    rows: u16,
}

impl OsConPtySession {
    /// Resolves Windows PowerShell (`%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe`)
    /// strictly without consulting `PATH`.
    pub fn resolve_powershell_exe() -> Result<TrustedExe, TerminalError> {
        let sys32 = TrustedExe::system32_dir()?;
        let ps_dir = sys32.join("WindowsPowerShell").join("v1.0");
        Ok(TrustedExe::resolve_in_dir(&ps_dir, "powershell.exe")?)
    }

    /// Spawns a persistent PowerShell ConPTY session inside a kill-on-close Win32
    /// Job Object with secret-stripped environment variables.
    pub fn spawn_powershell(config: ConPtyConfig) -> Result<Self, TerminalError> {
        if config.cols == 0
            || config.rows == 0
            || config.cols > i16::MAX as u16
            || config.rows > i16::MAX as u16
        {
            return Err(TerminalError::InvalidSize {
                cols: config.cols,
                rows: config.rows,
            });
        }

        let cwd = validate_working_dir(&config.working_directory)?;

        #[cfg(windows)]
        {
            let (program, args) = if let Some(custom) = &config.shell_exe {
                validate_program_path(custom.as_os_str())?;
                (custom.clone(), config.shell_args.clone())
            } else {
                let ps = Self::resolve_powershell_exe()?;
                let default_args = if config.shell_args.is_empty() {
                    vec![
                        OsString::from("-NoLogo"),
                        OsString::from("-NoProfile"),
                        OsString::from("-NoExit"),
                        OsString::from("-Command"),
                        OsString::from(POWERSHELL_UTF8_BOOTSTRAP),
                    ]
                } else {
                    config.shell_args.clone()
                };
                (ps.path().to_path_buf(), default_args)
            };

            let sanitized_env = build_sanitized_env(std::env::vars_os(), &config.extra_env);
            let inner = win_conpty::WinConPty::spawn(
                program.as_os_str(),
                &args,
                &cwd,
                &sanitized_env,
                config.cols,
                config.rows,
            )?;

            Ok(Self {
                inner,
                working_directory: cwd,
                output_limit: config.output_limit,
                tail_limit: config.tail_limit,
                cols: config.cols,
                rows: config.rows,
            })
        }
        #[cfg(not(windows))]
        {
            let _ = cwd;
            Err(TerminalError::UnsupportedPlatform)
        }
    }

    /// Resizes the active pseudo console via `ResizePseudoConsole`.
    pub fn resize(&mut self, cols: u16, rows: u16) -> Result<(), TerminalError> {
        if cols == 0 || rows == 0 || cols > i16::MAX as u16 || rows > i16::MAX as u16 {
            return Err(TerminalError::InvalidSize { cols, rows });
        }
        #[cfg(windows)]
        {
            self.inner.resize(cols, rows)?;
            self.cols = cols;
            self.rows = rows;
            Ok(())
        }
        #[cfg(not(windows))]
        {
            Err(TerminalError::UnsupportedPlatform)
        }
    }

    /// Returns the current `(cols, rows)` dimensions of the pseudo console.
    #[inline]
    pub const fn size(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    /// Returns the leader shell process ID.
    pub fn pid(&self) -> u32 {
        #[cfg(windows)]
        {
            self.inner.pid()
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Returns the PID-reuse-safe [`ProcessIdentity`] of the contained shell leader.
    pub fn identity(&self) -> Option<&ProcessIdentity> {
        #[cfg(windows)]
        {
            Some(self.inner.identity())
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Returns `true` if the shell process and its output reader are still alive.
    pub fn is_alive(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.is_alive()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    /// Returns the shell's latest tracked working directory (`$PWD.ProviderPath`).
    #[inline]
    pub fn working_directory(&self) -> &Path {
        &self.working_directory
    }

    /// Executes one command inside the persistent ConPTY shell, updating
    /// `working_directory` from PowerShell's `$PWD.ProviderPath` on completion.
    pub async fn execute(
        &mut self,
        command: &str,
        timeout: Duration,
        working_directory: Option<&Path>,
    ) -> Result<TerminalExecResult, TerminalError> {
        let mut full_command = String::new();
        if let Some(dir) = working_directory {
            let resolved = resolve_dir_relative(&self.working_directory, dir)?;
            if resolved != self.working_directory {
                full_command.push_str(&build_powershell_cd_command(&resolved.to_string_lossy()));
                full_command.push('\n');
            }
        }
        full_command.push_str(command);

        #[cfg(windows)]
        {
            if !self.inner.is_alive() {
                return Err(TerminalError::SessionClosed {
                    exit_code: self.inner.try_exit_code(),
                });
            }

            let envelope = build_powershell_envelope(&full_command);
            let parser = SentinelFramingParser::with_start_marker(
                &envelope.start_marker,
                &envelope.done_marker,
            )?
            .with_limits(self.output_limit, self.tail_limit)
            .with_vt_filter(VtFilterMode::ConPtyLineAware);

            let rx = self.inner.arm_command(parser)?;

            // Write script (offload large scripts so the Tokio reactor never blocks).
            let script_bytes = envelope.script.into_bytes();
            self.inner.write_stdin(&script_bytes)?;

            let raw_outcome = match tokio::time::timeout(timeout, rx).await {
                Ok(Ok(Ok(outcome))) => outcome,
                Ok(Ok(Err(err))) => {
                    self.terminate();
                    return Err(err);
                }
                Ok(Err(_closed)) => {
                    let exit_code = self.inner.try_exit_code();
                    self.terminate();
                    return Err(TerminalError::SessionClosed { exit_code });
                }
                Err(_elapsed) => {
                    self.terminate();
                    return Err(TerminalError::TimedOut(timeout));
                }
            };

            let result = TerminalExecResult::from_raw(
                raw_outcome.completion,
                raw_outcome.output,
                &self.working_directory,
            );
            self.working_directory = result.working_directory.clone();
            Ok(result)
        }
        #[cfg(not(windows))]
        {
            let _ = (full_command, timeout);
            Err(TerminalError::UnsupportedPlatform)
        }
    }

    /// Immediately terminates the Job Object process tree and closes the ConPTY
    /// cleanly without deadlocking the output reader.
    pub fn terminate(&mut self) {
        #[cfg(windows)]
        {
            self.inner.terminate();
        }
    }
}

fn validate_working_dir(dir: &Path) -> Result<PathBuf, TerminalError> {
    let meta = std::fs::metadata(dir)
        .map_err(|e| TerminalError::InvalidWorkingDirectory(format!("{}: {e}", dir.display())))?;
    if !meta.is_dir() {
        return Err(TerminalError::InvalidWorkingDirectory(format!(
            "{} is not a directory",
            dir.display()
        )));
    }
    Ok(dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf()))
}

fn resolve_dir_relative(base: &Path, target: &Path) -> Result<PathBuf, TerminalError> {
    let candidate = if target.is_absolute() {
        target.to_path_buf()
    } else {
        base.join(target)
    };
    validate_working_dir(&candidate)
}

#[cfg(windows)]
mod win_conpty {
    use super::*;
    use std::ffi::c_void;
    use std::io::{Read, Write};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::thread::JoinHandle;

    use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject,
    };
    use windows::Win32::System::Threading::{
        CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW,
        DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess,
        InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION,
        ResumeThread, STARTF_USESTDHANDLES, STARTUPINFOEXW, TerminateProcess,
        UpdateProcThreadAttribute, WaitForSingleObject,
    };
    use windows::core::{PCWSTR, PWSTR};

    use crate::contained_process::{build_unicode_env_block, build_windows_command_line};

    /// Win32 `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` (`ProcThreadAttributeValue(22, FALSE, TRUE, FALSE)`).
    const PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE: usize = 0x0002_0016;

    /// Win32 `COORD` structure for ConPTY dimensions.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct Coord {
        x: i16,
        y: i16,
    }

    /// Opaque Win32 Pseudo Console handle (`HPCON`).
    type Hpcon = *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreatePseudoConsole(
            size: Coord,
            h_input: HANDLE,
            h_output: HANDLE,
            dw_flags: u32,
            ph_pc: *mut Hpcon,
        ) -> i32;
        fn ResizePseudoConsole(h_pc: Hpcon, size: Coord) -> i32;
        fn ClosePseudoConsole(h_pc: Hpcon);
    }

    struct ActiveCommand {
        parser: SentinelFramingParser,
        tx: Option<oneshot::Sender<Result<CommandRawOutcome, TerminalError>>>,
    }

    #[derive(Default)]
    struct ReaderSlot {
        active: Option<ActiveCommand>,
        closed: bool,
    }

    pub(super) struct WinConPty {
        pid: u32,
        identity: ProcessIdentity,
        child: OwnedHandle,
        job: OwnedHandle,
        hpcon: StdMutex<Option<Hpcon>>,
        pty_in_write: StdMutex<Option<io::PipeWriter>>,
        reader_slot: Arc<StdMutex<ReaderSlot>>,
        reader_thread: StdMutex<Option<JoinHandle<()>>>,
        terminated: AtomicBool,
    }

    // SAFETY: `Hpcon` and Win32 handles are only accessed behind mutex synchronization
    // or thread-safe Win32 kernel calls (`WaitForSingleObject`, `TerminateJobObject`).
    unsafe impl Send for WinConPty {}
    unsafe impl Sync for WinConPty {}

    impl WinConPty {
        pub(super) fn spawn(
            program: &OsStr,
            args: &[OsString],
            cwd: &Path,
            env: &BTreeMap<OsString, OsString>,
            cols: u16,
            rows: u16,
        ) -> Result<Self, TerminalError> {
            let mut cmd_line = build_windows_command_line(program, args)?;
            let env_block = build_unicode_env_block(env)?;

            // Strip Win32 extended `\\?\` prefix if present so PowerShell `$PWD.ProviderPath`
            // stays clean standard `C:\...` syntax.
            let clean_cwd = strip_verbatim_prefix(cwd);
            let mut cwd_wide: Vec<u16> = clean_cwd.as_os_str().encode_wide().collect();
            if cwd_wide.contains(&0) {
                return Err(TerminalError::InvalidWorkingDirectory(
                    "cwd contains interior NUL".into(),
                ));
            }
            cwd_wide.push(0);

            let (pty_in_read, pty_in_write) = io::pipe()?;
            let (pty_out_read, pty_out_write) = io::pipe()?;

            let mut hpcon: Hpcon = std::ptr::null_mut();
            let size = Coord {
                x: cols as i16,
                y: rows as i16,
            };
            // SAFETY: Both pipe ends are valid open handles; `hpcon` receives the created handle.
            let hr = unsafe {
                CreatePseudoConsole(
                    size,
                    HANDLE(pty_in_read.as_raw_handle()),
                    HANDLE(pty_out_write.as_raw_handle()),
                    0,
                    &mut hpcon,
                )
            };
            if hr != 0 || hpcon.is_null() {
                return Err(TerminalError::ConPtyFailed(format!(
                    "CreatePseudoConsole failed with HRESULT 0x{:08x}",
                    hr as u32
                )));
            }

            // ConPTY duplicates the pipe ends internally; close parent copies immediately
            // so EOF propagates cleanly on `ClosePseudoConsole`.
            drop(pty_in_read);
            drop(pty_out_write);

            // Guard `hpcon` until ownership transfers to `WinConPty`.
            struct HpconGuard(Option<Hpcon>);
            impl Drop for HpconGuard {
                fn drop(&mut self) {
                    if let Some(h) = self.0.take() {
                        // SAFETY: `h` was returned by `CreatePseudoConsole`.
                        unsafe { ClosePseudoConsole(h) };
                    }
                }
            }
            let mut hpcon_guard = HpconGuard(Some(hpcon));

            let job = create_kill_on_close_job()?;

            let mut attr_size = 0usize;
            // SAFETY: Query attribute list size for 1 attribute (`PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE`).
            unsafe {
                let _ = InitializeProcThreadAttributeList(None, 1, None, &mut attr_size);
            }
            if attr_size == 0 {
                return Err(TerminalError::ConPtyFailed(
                    "InitializeProcThreadAttributeList returned zero size".into(),
                ));
            }
            let mut attr_storage = vec![0usize; attr_size.div_ceil(std::mem::size_of::<usize>())];
            let attr_list =
                LPPROC_THREAD_ATTRIBUTE_LIST(attr_storage.as_mut_ptr().cast::<c_void>());
            // SAFETY: `attr_storage` is aligned and sized to `attr_size` bytes.
            unsafe { InitializeProcThreadAttributeList(Some(attr_list), 1, None, &mut attr_size) }
                .map_err(|e| {
                    TerminalError::ConPtyFailed(format!("InitializeProcThreadAttributeList: {e}"))
                })?;

            // SAFETY: Per Win32 SDK, `PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE` takes the `HPCON`
            // handle value itself (NOT a pointer to it) with size `size_of::<HPCON>()`.
            let update_res = unsafe {
                UpdateProcThreadAttribute(
                    attr_list,
                    0,
                    PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
                    Some(hpcon),
                    std::mem::size_of::<Hpcon>(),
                    None,
                    None,
                )
            };

            let mut startup = STARTUPINFOEXW::default();
            startup.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
            // Setting STARTF_USESTDHANDLES with NULL std handles guarantees Windows
            // binds child STD_{INPUT,OUTPUT,ERROR}_HANDLE to the ConPTY even when
            // the parent process has redirected stdio pipes (e.g., cargo test or daemon).
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.lpAttributeList = attr_list;

            let mut proc_info = PROCESS_INFORMATION::default();
            let create_res = if update_res.is_ok() {
                // SAFETY: All buffers (`cmd_line`, `env_block`, `cwd_wide`, `attr_list`) outlive call.
                Some(unsafe {
                    CreateProcessW(
                        PCWSTR::null(),
                        Some(PWSTR(cmd_line.as_mut_ptr())),
                        None,
                        None,
                        false,
                        CREATE_SUSPENDED
                            | CREATE_UNICODE_ENVIRONMENT
                            | EXTENDED_STARTUPINFO_PRESENT,
                        Some(env_block.as_ptr().cast::<c_void>()),
                        PCWSTR(cwd_wide.as_ptr()),
                        &startup.StartupInfo,
                        &mut proc_info,
                    )
                })
            } else {
                None
            };

            // SAFETY: `attr_list` was initialized above.
            unsafe { DeleteProcThreadAttributeList(attr_list) };

            if let Err(err) = update_res {
                return Err(TerminalError::ConPtyFailed(format!(
                    "UpdateProcThreadAttribute(PSEUDOCONSOLE): {err}"
                )));
            }
            if let Some(Err(err)) = create_res {
                return Err(TerminalError::ConPtyFailed(format!(
                    "CreateProcessW: {err}"
                )));
            }

            // SAFETY: `proc_info.hProcess` and `proc_info.hThread` are valid newly created handles.
            let child = unsafe { OwnedHandle::from_raw_handle(proc_info.hProcess.0) };
            let main_thread = unsafe { OwnedHandle::from_raw_handle(proc_info.hThread.0) };

            // Bind suspended process to kill-on-close Job Object BEFORE ResumeThread!
            let assigned = unsafe {
                AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle()))
            };
            if let Err(err) = assigned {
                unsafe {
                    let _ = TerminateProcess(HANDLE(child.as_raw_handle()), 1);
                    let _ = WaitForSingleObject(
                        HANDLE(child.as_raw_handle()),
                        DEFAULT_TEARDOWN_GRACE.as_millis() as u32,
                    );
                }
                return Err(TerminalError::Containment(
                    ContainedProcessError::ContainmentUnavailable(format!(
                        "AssignProcessToJobObject: {err}"
                    )),
                ));
            }

            let identity = ProcessIdentity::query_pid(proc_info.dwProcessId)?;

            // Start continuous reader thread BEFORE resuming so output pipe never stalls.
            let reader_slot = Arc::new(StdMutex::new(ReaderSlot::default()));
            let slot_clone = Arc::clone(&reader_slot);
            let reader_thread = std::thread::Builder::new()
                .name(format!("skystrike-conpty-{}", proc_info.dwProcessId))
                .spawn(move || conpty_reader_loop(pty_out_read, slot_clone))
                .map_err(|e| TerminalError::ConPtyFailed(format!("spawn reader thread: {e}")))?;

            let prev_suspend = unsafe { ResumeThread(HANDLE(main_thread.as_raw_handle())) };
            if prev_suspend == u32::MAX {
                unsafe {
                    let _ = TerminateJobObject(HANDLE(job.as_raw_handle()), 1);
                }
                drop(pty_in_write);
                drop(hpcon_guard);
                let _ = reader_thread.join();
                return Err(TerminalError::ConPtyFailed(format!(
                    "ResumeThread failed: {}",
                    io::Error::last_os_error()
                )));
            }

            Ok(Self {
                pid: proc_info.dwProcessId,
                identity,
                child,
                job,
                hpcon: StdMutex::new(hpcon_guard.0.take()),
                pty_in_write: StdMutex::new(Some(pty_in_write)),
                reader_slot,
                reader_thread: StdMutex::new(Some(reader_thread)),
                terminated: AtomicBool::new(false),
            })
        }

        #[inline]
        pub(super) fn pid(&self) -> u32 {
            self.pid
        }

        #[inline]
        pub(super) fn identity(&self) -> &ProcessIdentity {
            &self.identity
        }

        pub(super) fn try_exit_code(&self) -> Option<u32> {
            // SAFETY: `self.child` is a valid owned process handle.
            let wait = unsafe { WaitForSingleObject(HANDLE(self.child.as_raw_handle()), 0) };
            if wait != WAIT_OBJECT_0 {
                return None;
            }
            let mut code = 0u32;
            unsafe {
                let _ = GetExitCodeProcess(HANDLE(self.child.as_raw_handle()), &mut code);
            }
            Some(code)
        }

        pub(super) fn is_alive(&self) -> bool {
            if self.terminated.load(Ordering::Acquire) {
                return false;
            }
            if self.try_exit_code().is_some() {
                return false;
            }
            !self
                .reader_slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .closed
        }

        pub(super) fn resize(&self, cols: u16, rows: u16) -> Result<(), TerminalError> {
            let guard = self.hpcon.lock().unwrap_or_else(|e| e.into_inner());
            let Some(h) = *guard else {
                return Err(TerminalError::SessionClosed {
                    exit_code: self.try_exit_code(),
                });
            };
            let size = Coord {
                x: cols as i16,
                y: rows as i16,
            };
            // SAFETY: `h` is protected by `self.hpcon` mutex and still open.
            let hr = unsafe { ResizePseudoConsole(h, size) };
            if hr != 0 {
                return Err(TerminalError::ConPtyFailed(format!(
                    "ResizePseudoConsole failed with HRESULT 0x{:08x}",
                    hr as u32
                )));
            }
            Ok(())
        }

        pub(super) fn arm_command(
            &self,
            parser: SentinelFramingParser,
        ) -> Result<oneshot::Receiver<Result<CommandRawOutcome, TerminalError>>, TerminalError>
        {
            let (tx, rx) = oneshot::channel();
            let mut guard = self.reader_slot.lock().unwrap_or_else(|e| e.into_inner());
            if guard.closed {
                return Err(TerminalError::SessionClosed {
                    exit_code: self.try_exit_code(),
                });
            }
            guard.active = Some(ActiveCommand {
                parser,
                tx: Some(tx),
            });
            Ok(rx)
        }

        pub(super) fn write_stdin(&self, bytes: &[u8]) -> Result<(), TerminalError> {
            let mut guard = self.pty_in_write.lock().unwrap_or_else(|e| e.into_inner());
            let Some(writer) = guard.as_mut() else {
                return Err(TerminalError::SessionClosed {
                    exit_code: self.try_exit_code(),
                });
            };
            writer.write_all(bytes)?;
            writer.flush()?;
            Ok(())
        }

        pub(super) fn terminate(&self) {
            if self.terminated.swap(true, Ordering::AcqRel) {
                return;
            }
            // Cancel any awaiting command before tearing down pipes.
            {
                let mut guard = self.reader_slot.lock().unwrap_or_else(|e| e.into_inner());
                guard.closed = true;
                if let Some(mut active) = guard.active.take()
                    && let Some(tx) = active.tx.take()
                {
                    let _ = tx.send(Err(TerminalError::Cancelled));
                }
            }
            // 1. Kill entire Job Object (shell + all descendants).
            // SAFETY: `self.job` is a valid owned Job Object handle.
            unsafe {
                let _ = TerminateJobObject(HANDLE(self.job.as_raw_handle()), 1);
            }
            // 2. Drop stdin write handle so ConPTY input sees EOF.
            {
                let _ = self
                    .pty_in_write
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
            }
            // 3. ClosePseudoConsole WHILE reader thread is still draining pty_out_read
            //    to guarantee zero deadlock on ConPTY buffer flush.
            {
                let maybe_hpcon = self.hpcon.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(h) = maybe_hpcon {
                    // SAFETY: `h` was created by `CreatePseudoConsole` and closed exactly once.
                    unsafe { ClosePseudoConsole(h) };
                }
            }
            // 4. Join reader thread (now guaranteed to observe EOF).
            if let Some(handle) = self
                .reader_thread
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = handle.join();
            }
            // 5. Reap leader process handle within bounded teardown grace.
            unsafe {
                let _ = WaitForSingleObject(
                    HANDLE(self.child.as_raw_handle()),
                    DEFAULT_TEARDOWN_GRACE.as_millis() as u32,
                );
            }
        }
    }

    impl Drop for WinConPty {
        fn drop(&mut self) {
            self.terminate();
        }
    }

    fn conpty_reader_loop(mut reader: io::PipeReader, slot: Arc<StdMutex<ReaderSlot>>) {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let chunk = &buf[..n];
                    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(active) = guard.active.as_mut() {
                        match active.parser.feed(chunk) {
                            Ok(Some(completion)) => {
                                if let Some(mut done) = guard.active.take() {
                                    let output = done.parser.finish();
                                    if let Some(tx) = done.tx.take() {
                                        let _ =
                                            tx.send(Ok(CommandRawOutcome { completion, output }));
                                    }
                                }
                            }
                            Ok(None) => {}
                            Err(err) => {
                                if let Some(mut failed) = guard.active.take()
                                    && let Some(tx) = failed.tx.take()
                                {
                                    let _ = tx.send(Err(TerminalError::Framing(err)));
                                }
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        }

        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        if let Some(mut active) = guard.active.take()
            && let Some(tx) = active.tx.take()
        {
            let _ = tx.send(Err(TerminalError::SessionClosed { exit_code: None }));
        }
    }

    fn create_kill_on_close_job() -> Result<OwnedHandle, TerminalError> {
        let raw = unsafe { CreateJobObjectW(None, PCWSTR::null()) }.map_err(|e| {
            TerminalError::Containment(ContainedProcessError::ContainmentUnavailable(format!(
                "CreateJobObjectW: {e}"
            )))
        })?;
        // SAFETY: `raw` was returned by `CreateJobObjectW`.
        let job = unsafe { OwnedHandle::from_raw_handle(raw.0) };

        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        unsafe {
            SetInformationJobObject(
                HANDLE(job.as_raw_handle()),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                std::mem::size_of_val(&limits) as u32,
            )
        }
        .map_err(|e| {
            TerminalError::Containment(ContainedProcessError::ContainmentUnavailable(format!(
                "SetInformationJobObject: {e}"
            )))
        })?;
        Ok(job)
    }

    fn strip_verbatim_prefix(path: &Path) -> PathBuf {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            PathBuf::from(format!(r"\\{rest}"))
        } else if let Some(rest) = s.strip_prefix(r"\\?\") {
            PathBuf::from(rest)
        } else {
            path.to_path_buf()
        }
    }
}

// ============================================================================
// TerminalOpRegistry (`execute`, `execute_async`, `poll`, `cancel`, TTL reaper)
// ============================================================================

/// Lifecycle state of an asynchronous terminal operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalOpStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl TerminalOpStatus {
    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Phase reported by [`TerminalOpRegistry::cancel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// Operation was cancelled while queued before touching the persistent shell.
    CancelledBeforeSubmit,
    /// Operation was already running; the active ConPTY Job Object was terminated
    /// (zero orphan processes) and the shell will reinitialize cleanly on next command.
    TerminatedInFlight,
}

/// Read-only snapshot returned by [`TerminalOpRegistry::poll`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperationSnapshot {
    pub operation_id: String,
    pub command: String,
    pub status: TerminalOpStatus,
    pub submitted: bool,
    pub started_epoch_ms: u64,
    pub completed_epoch_ms: Option<u64>,
    pub elapsed_ms: u64,
    pub working_directory: PathBuf,
    pub result: Option<TerminalExecResult>,
}

struct OperationEntry {
    operation_id: String,
    command: String,
    status: TerminalOpStatus,
    submitted: bool,
    started_at: Instant,
    started_epoch_ms: u64,
    completed_at: Option<Instant>,
    completed_epoch_ms: Option<u64>,
    working_directory: PathBuf,
    result: Option<TerminalExecResult>,
    cancelled: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    task_handle: Option<tokio::task::JoinHandle<()>>,
}

impl OperationEntry {
    fn snapshot(&self) -> OperationSnapshot {
        let elapsed_ms = match self.completed_at {
            Some(done) => done.saturating_duration_since(self.started_at).as_millis(),
            None => self.started_at.elapsed().as_millis(),
        }
        .min(u64::MAX as u128) as u64;
        OperationSnapshot {
            operation_id: self.operation_id.clone(),
            command: self.command.clone(),
            status: self.status,
            submitted: self.submitted,
            started_epoch_ms: self.started_epoch_ms,
            completed_epoch_ms: self.completed_epoch_ms,
            elapsed_ms,
            working_directory: self.working_directory.clone(),
            result: self.result.clone(),
        }
    }
}

/// Serialized persistent ConPTY session + async operation tracker + TTL reaper.
pub struct TerminalOpRegistry {
    config: ConPtyConfig,
    session: Arc<AsyncMutex<Option<OsConPtySession>>>,
    working_directory: Arc<StdMutex<PathBuf>>,
    cwd_stale: Arc<AtomicBool>,
    last_output: Arc<StdMutex<Option<TerminalExecResult>>>,
    operations: Arc<StdMutex<BTreeMap<String, OperationEntry>>>,
    op_counter: AtomicU64,
}

/// RAII handle returned by [`TerminalOpRegistry::start_ttl_reaper`]; aborts the
/// periodic background cleanup task automatically on drop.
pub struct ReaperHandle {
    task: tokio::task::JoinHandle<()>,
}

impl Drop for ReaperHandle {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl TerminalOpRegistry {
    /// Creates a new registry (lazily spawning the persistent ConPTY session on
    /// first command so construction is lightweight and failure-free).
    pub fn new(config: ConPtyConfig) -> Self {
        let cwd = config.working_directory.clone();
        Self {
            config,
            session: Arc::new(AsyncMutex::new(None)),
            working_directory: Arc::new(StdMutex::new(cwd)),
            cwd_stale: Arc::new(AtomicBool::new(false)),
            last_output: Arc::new(StdMutex::new(None)),
            operations: Arc::new(StdMutex::new(BTreeMap::new())),
            op_counter: AtomicU64::new(1),
        }
    }

    /// Returns the registry's latest tracked working directory.
    pub fn working_directory(&self) -> PathBuf {
        self.working_directory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Updates the working directory; the persistent shell switches there before
    /// executing the next command.
    pub fn set_working_directory(&self, dir: impl AsRef<Path>) -> Result<(), TerminalError> {
        let valid = validate_working_dir(dir.as_ref())?;
        *self
            .working_directory
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = valid;
        self.cwd_stale.store(true, Ordering::Release);
        Ok(())
    }

    /// Returns the most recent completed [`TerminalExecResult`], if any.
    pub fn last_output(&self) -> Option<TerminalExecResult> {
        self.last_output
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the live shell leader [`ProcessIdentity`] if a session is currently running.
    pub async fn active_process_identity(&self) -> Option<ProcessIdentity> {
        let guard = self.session.lock().await;
        guard.as_ref().and_then(|s| s.identity().cloned())
    }

    /// Executes a command synchronously on the serialized persistent ConPTY shell.
    pub async fn execute(
        &self,
        command: &str,
        timeout: Option<Duration>,
        working_directory: Option<&Path>,
    ) -> Result<TerminalExecResult, TerminalError> {
        let effective_timeout = timeout.unwrap_or(DEFAULT_COMMAND_TIMEOUT);
        self.execute_inner(command, effective_timeout, working_directory, None)
            .await
    }

    /// Enqueues an asynchronous command and immediately returns its unique `operation_id`.
    pub fn execute_async(
        self: &Arc<Self>,
        command: impl Into<String>,
        timeout: Option<Duration>,
        working_directory: Option<PathBuf>,
    ) -> String {
        let cmd_str = command.into();
        let seq = self.op_counter.fetch_add(1, Ordering::Relaxed);
        let op_id = format!("termop-{seq}-{}", &generate_uuid_hex()[..12]);
        let cwd = working_directory
            .clone()
            .unwrap_or_else(|| self.working_directory());
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());

        let entry = OperationEntry {
            operation_id: op_id.clone(),
            command: cmd_str.clone(),
            status: TerminalOpStatus::Pending,
            submitted: false,
            started_at: Instant::now(),
            started_epoch_ms: now_epoch_ms(),
            completed_at: None,
            completed_epoch_ms: None,
            working_directory: cwd,
            result: None,
            cancelled: Arc::clone(&cancelled),
            cancel_notify: Arc::clone(&cancel_notify),
            task_handle: None,
        };

        {
            let mut ops = self.operations.lock().unwrap_or_else(|e| e.into_inner());
            ops.insert(op_id.clone(), entry);
        }

        let this = Arc::clone(self);
        let op_id_task = op_id.clone();
        let effective_timeout = timeout.unwrap_or(DEFAULT_COMMAND_TIMEOUT);

        let handle = tokio::spawn(async move {
            let outcome = this
                .execute_inner(
                    &cmd_str,
                    effective_timeout,
                    working_directory.as_deref(),
                    Some((&op_id_task, cancelled, cancel_notify)),
                )
                .await;

            let mut ops = this.operations.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(op) = ops.get_mut(&op_id_task) {
                op.task_handle = None;
                if op.status == TerminalOpStatus::Cancelled {
                    return;
                }
                match outcome {
                    Ok(res) => {
                        op.status = if res.success {
                            TerminalOpStatus::Completed
                        } else {
                            TerminalOpStatus::Failed
                        };
                        op.working_directory = res.working_directory.clone();
                        op.result = Some(res);
                    }
                    Err(TerminalError::Cancelled) => {
                        op.status = TerminalOpStatus::Cancelled;
                        op.result = Some(TerminalExecResult {
                            success: false,
                            exit_code: -1,
                            output: String::new(),
                            output_tail: None,
                            output_truncated: false,
                            total_bytes_observed: 0,
                            working_directory: op.working_directory.clone(),
                            error: Some("operation cancelled".into()),
                        });
                    }
                    Err(err) => {
                        op.status = TerminalOpStatus::Failed;
                        op.result = Some(TerminalExecResult {
                            success: false,
                            exit_code: 1,
                            output: String::new(),
                            output_tail: None,
                            output_truncated: false,
                            total_bytes_observed: 0,
                            working_directory: op.working_directory.clone(),
                            error: Some(err.to_string()),
                        });
                    }
                }
                op.completed_at = Some(Instant::now());
                op.completed_epoch_ms = Some(now_epoch_ms());
            }
        });

        if let Some(op) = self
            .operations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&op_id)
        {
            op.task_handle = Some(handle);
        }

        op_id
    }

    /// Polls the status and output of an asynchronous operation.
    pub fn poll(&self, operation_id: &str) -> Option<OperationSnapshot> {
        self.operations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(operation_id)
            .map(OperationEntry::snapshot)
    }

    /// Lists snapshots of all tracked operations (active and unreaped completed).
    pub fn list_operations(&self) -> Vec<OperationSnapshot> {
        self.operations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(OperationEntry::snapshot)
            .collect()
    }

    /// Cancels an asynchronous operation:
    /// - If still queued (`submitted == false`), aborts its task immediately
    ///   without disturbing the active ConPTY shell.
    /// - If already running (`submitted == true`), triggers immediate ConPTY
    ///   Job-Object termination so zero orphan grandchildren survive.
    pub fn cancel(&self, operation_id: &str) -> Result<CancelOutcome, TerminalError> {
        let mut ops = self.operations.lock().unwrap_or_else(|e| e.into_inner());
        let Some(op) = ops.get_mut(operation_id) else {
            return Err(TerminalError::OperationNotFound(operation_id.to_owned()));
        };
        if op.status.is_terminal() {
            return Err(TerminalError::OperationAlreadyCompleted(
                operation_id.to_owned(),
            ));
        }

        let was_submitted = op.submitted;
        op.cancelled.store(true, Ordering::SeqCst);
        op.status = TerminalOpStatus::Cancelled;
        op.completed_at = Some(Instant::now());
        op.completed_epoch_ms = Some(now_epoch_ms());
        op.result = Some(TerminalExecResult {
            success: false,
            exit_code: -1,
            output: String::new(),
            output_tail: None,
            output_truncated: false,
            total_bytes_observed: 0,
            working_directory: op.working_directory.clone(),
            error: Some("operation cancelled".into()),
        });

        if !was_submitted {
            if let Some(handle) = op.task_handle.take() {
                handle.abort();
            }
            Ok(CancelOutcome::CancelledBeforeSubmit)
        } else {
            // `notify_one()` stores a permit even if the worker hasn't entered `tokio::select!`
            // yet, eliminating the lost-wakeup race alongside `op.cancelled`.
            op.cancel_notify.notify_one();
            Ok(CancelOutcome::TerminatedInFlight)
        }
    }

    /// Reaps completed/failed/cancelled operations whose completion age exceeds `max_age`.
    pub fn reap_expired(&self, max_age: Duration) -> usize {
        let now = Instant::now();
        let mut ops = self.operations.lock().unwrap_or_else(|e| e.into_inner());
        let before = ops.len();
        ops.retain(|_, entry| match entry.completed_at {
            Some(done) => now.saturating_duration_since(done) < max_age,
            None => true,
        });
        before.saturating_sub(ops.len())
    }

    /// Spawns a periodic background TTL reaper task tied to the returned [`ReaperHandle`].
    pub fn start_ttl_reaper(
        self: &Arc<Self>,
        interval: Duration,
        max_age: Duration,
    ) -> ReaperHandle {
        let this = Arc::clone(self);
        let period = interval.max(Duration::from_millis(25));
        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let removed = this.reap_expired(max_age);
                if removed > 0 {
                    tracing::debug!(removed, "reaped expired terminal operations");
                }
            }
        });
        ReaperHandle { task }
    }

    /// Terminates the active ConPTY session and cancels all pending/running operations.
    pub async fn shutdown(&self) {
        let ids: Vec<String> = {
            self.operations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|(_, e)| !e.status.is_terminal())
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in ids {
            let _ = self.cancel(&id);
        }
        let mut guard = self.session.lock().await;
        if let Some(mut sess) = guard.take() {
            sess.terminate();
        }
    }

    async fn execute_inner(
        &self,
        command: &str,
        timeout: Duration,
        working_directory: Option<&Path>,
        async_op: Option<(&str, Arc<AtomicBool>, Arc<Notify>)>,
    ) -> Result<TerminalExecResult, TerminalError> {
        let mut session_guard = self.session.lock().await;

        // Check if queued async operation was cancelled while waiting for the session lock.
        if let Some((op_id, cancel_flag, _)) = &async_op {
            let mut ops = self.operations.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(op) = ops.get_mut(*op_id) {
                if op.status == TerminalOpStatus::Cancelled || cancel_flag.load(Ordering::Acquire) {
                    return Err(TerminalError::Cancelled);
                }
                op.submitted = true;
                op.status = TerminalOpStatus::Running;
            }
        }

        // Check cancellation again before spawning/touching ConPTY so an early cancel never races.
        if let Some((_, cancel_flag, _)) = &async_op
            && cancel_flag.load(Ordering::Acquire)
        {
            return Err(TerminalError::Cancelled);
        }

        // Ensure persistent ConPTY session is alive (reinitializing if previously exited/killed).
        let needs_spawn = session_guard.as_ref().is_none_or(|s| !s.is_alive());
        if needs_spawn {
            if let Some(mut dead) = session_guard.take() {
                dead.terminate();
            }
            let mut cfg = self.config.clone();
            let tracked_cwd = self.working_directory();
            cfg.working_directory = if tracked_cwd.is_dir() {
                tracked_cwd
            } else {
                std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
            };
            let fresh = OsConPtySession::spawn_powershell(cfg)?;
            self.cwd_stale.store(false, Ordering::Release);
            *session_guard = Some(fresh);
        }

        let effective_cwd: Option<PathBuf> = if let Some(dir) = working_directory {
            Some(dir.to_path_buf())
        } else if self.cwd_stale.swap(false, Ordering::AcqRel) {
            Some(self.working_directory())
        } else {
            None
        };

        let sess = session_guard.as_mut().expect("session initialized above");

        let exec_res = if let Some((_, cancel_flag, cancel_notify)) = async_op {
            if cancel_flag.load(Ordering::Acquire) {
                sess.terminate();
                *session_guard = None;
                return Err(TerminalError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = cancel_notify.notified() => {
                    // Kill the Job Object immediately so zero grandchildren survive!
                    sess.terminate();
                    *session_guard = None;
                    return Err(TerminalError::Cancelled);
                }
                res = sess.execute(command, timeout, effective_cwd.as_deref()) => res,
            }
        } else {
            sess.execute(command, timeout, effective_cwd.as_deref())
                .await
        };

        match exec_res {
            Ok(res) => {
                *self
                    .working_directory
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = res.working_directory.clone();
                *self.last_output.lock().unwrap_or_else(|e| e.into_inner()) = Some(res.clone());
                Ok(res)
            }
            Err(err) => {
                if let Some(mut dead) = session_guard.take() {
                    dead.terminate();
                }
                Err(err)
            }
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitized_env_strips_secrets_and_preserves_windows_baseline() {
        let fake_parent = vec![
            ("SystemRoot", r"C:\Windows"),
            ("PATH", r"C:\Windows\System32"),
            ("OPENAI_API_KEY", "sk-secret-123"),
            ("ANTHROPIC_API_KEY", "sk-ant-secret"),
            ("GITHUB_TOKEN", "ghp_supersecret"),
            ("MY_CUSTOM_PASSWORD", "hunter2"),
            ("AWS_SECRET_ACCESS_KEY", "aws-secret"),
            ("LD_PRELOAD", "/tmp/evil.so"),
            ("_PYI_ARCHIVE_FILE", "bundle.exe"),
            ("RANDOM_UNLISTED_VAR", "drop-me"),
        ];
        let mut extra = BTreeMap::new();
        extra.insert(OsString::from("SKYSTRIKE_TEST_OK"), OsString::from("yes"));
        extra.insert(OsString::from("SNEAKY_TOKEN"), OsString::from("blocked"));

        let env = build_sanitized_env(fake_parent, &extra);
        assert_eq!(
            env.get(OsStr::new("SystemRoot")),
            Some(&OsString::from(r"C:\Windows"))
        );
        assert_eq!(
            env.get(OsStr::new("TERM")),
            Some(&OsString::from("xterm-256color"))
        );
        assert_eq!(
            env.get(OsStr::new("SKYSTRIKE_TEST_OK")),
            Some(&OsString::from("yes"))
        );
        for stripped in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GITHUB_TOKEN",
            "MY_CUSTOM_PASSWORD",
            "AWS_SECRET_ACCESS_KEY",
            "LD_PRELOAD",
            "_PYI_ARCHIVE_FILE",
            "RANDOM_UNLISTED_VAR",
            "SNEAKY_TOKEN",
        ] {
            assert!(
                !env.contains_key(OsStr::new(stripped)),
                "expected {stripped} to be stripped"
            );
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn conpty_runs_sequential_commands_tracks_pwd_and_resizes() {
        let base_dir =
            std::env::temp_dir().join(format!("skystrike_conpty_seq_{}", std::process::id()));
        let sub_dir = base_dir.join("nested_pwd");
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&sub_dir).expect("create temp sub dir");

        let mut cfg = ConPtyConfig {
            working_directory: base_dir.clone(),
            ..ConPtyConfig::default()
        };
        cfg.extra_env.insert(
            OsString::from("SKYSTRIKE_CONPTY_TAG"),
            OsString::from("ok42"),
        );

        let mut sess = OsConPtySession::spawn_powershell(cfg).expect("spawn ConPTY");
        assert!(sess.pid() > 0);
        assert!(sess.is_alive());
        sess.resize(600, 48).expect("resize ConPTY");
        assert_eq!(sess.size(), (600, 48));

        // 1. Set persistent shell variable and verify secret stripping.
        let r0 = sess
            .execute(
                "$savedVar = 'persistent'; Write-Output $env:SKYSTRIKE_CONPTY_TAG",
                Duration::from_secs(30),
                None,
            )
            .await
            .expect("first command");
        assert!(r0.success, "{r0:?}");
        assert_eq!(r0.output.trim(), "ok42");

        // 2. Change directory via PowerShell `Set-Location` and verify `$PWD.ProviderPath` updates!
        let cd_cmd = format!(
            "Set-Location -LiteralPath '{}'",
            sub_dir.to_string_lossy().replace('\'', "''")
        );
        let r_cd = sess
            .execute(&cd_cmd, Duration::from_secs(30), None)
            .await
            .expect("cd command");
        assert!(r_cd.success, "{r_cd:?}");
        assert!(
            r_cd.working_directory
                .to_string_lossy()
                .to_ascii_lowercase()
                .ends_with("nested_pwd"),
            "expected working_directory to track Set-Location, got {:?}",
            r_cd.working_directory
        );

        // 3. Run 50 sequential commands verifying state & `$PWD` persist across every turn.
        for i in 0..50 {
            let cmd = format!("Write-Output \"$savedVar-{i}\"");
            let r = sess
                .execute(&cmd, Duration::from_secs(30), None)
                .await
                .expect("sequential command");
            assert!(r.success, "iter {i}: {r:?}");
            assert_eq!(r.output.trim(), format!("persistent-{i}"));
            assert!(
                r.working_directory
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .ends_with("nested_pwd")
            );
        }

        // 4. Non-zero native exit code propagates cleanly via `$LASTEXITCODE`.
        let r_fail = sess
            .execute("cmd /c exit 7", Duration::from_secs(30), None)
            .await
            .expect("exit 7");
        assert!(!r_fail.success);
        assert_eq!(r_fail.exit_code, 7);

        // 5. Clamp a > 5 MiB multi-byte UTF-8 dump through live ConPTY into 1 MiB head + 4 KiB tail.
        let dump_cmd = concat!(
            "$chunk = ([string][char]0x2713 + 'ABCDEFG') * 512; ",
            "[Console]::Out.WriteLine('HEAD_MARK'); ",
            "for ($k = 0; $k -lt 1050; $k++) { [Console]::Out.WriteLine($chunk) }; ",
            "[Console]::Out.WriteLine('TAIL_MARK_OK')"
        );
        let r_big = sess
            .execute(dump_cmd, Duration::from_secs(45), None)
            .await
            .expect("5 MiB dump");
        assert!(r_big.success, "{r_big:?}");
        assert!(
            r_big.output_truncated,
            "expected >5 MiB dump to be truncated"
        );
        let tail = r_big.output_tail.as_deref().expect("tail present");
        assert!(r_big.output.contains("HEAD_MARK"));
        assert!(tail.contains("TAIL_MARK_OK"));
        assert!(tail.len() <= DEFAULT_TAIL_LIMIT);
        assert!(r_big.output.len() + tail.len() <= DEFAULT_OUTPUT_LIMIT);
        assert!(!r_big.output.contains('\u{FFFD}'));
        assert!(!tail.contains('\u{FFFD}'));

        let id = sess.identity().cloned().expect("identity");
        sess.terminate();
        assert!(!id.matches_live(), "shell leader survived terminate()");
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn registry_async_cancel_kills_grandchild_and_reaper_cleans_ttl() {
        let cfg = ConPtyConfig {
            working_directory: std::env::temp_dir(),
            ..ConPtyConfig::default()
        };
        let registry = Arc::new(TerminalOpRegistry::new(cfg));

        // Warm up the session with a fast command first.
        let warm = registry
            .execute("Write-Output 'ready'", Some(Duration::from_secs(30)), None)
            .await
            .expect("warmup");
        assert!(warm.success);
        assert_eq!(warm.output.trim(), "ready");

        // Launch a long-running async command that spawns a grandchild cmd/ping process
        // and writes its PID to a temp marker file so we can verify zero orphans on cancel!
        let pid_file = std::env::temp_dir().join(format!(
            "skystrike_conpty_gc_pid_{}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&pid_file);
        let cmd_exe = TrustedExe::resolve_system32("cmd.exe").expect("cmd.exe");
        let long_cmd = format!(
            "$p = Start-Process -FilePath '{}' -ArgumentList '/C','ping -n 60 127.0.0.1 >nul' -WindowStyle Hidden -PassThru; \
             Set-Content -LiteralPath '{}' -Value $p.Id; Start-Sleep -Seconds 60",
            cmd_exe.path().to_string_lossy().replace('\'', "''"),
            pid_file.to_string_lossy().replace('\'', "''")
        );

        let running_id = registry.execute_async(long_cmd, Some(Duration::from_secs(60)), None);

        // Wait until grandchild PID file appears (deterministically proving `running_id`
        // holds the session lock and is actively in-flight).
        let deadline = Instant::now() + Duration::from_secs(15);
        let gc_pid: u32 = loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for grandchild PID"
            );
            if let Ok(text) = std::fs::read_to_string(&pid_file)
                && let Ok(pid) = text.trim().parse::<u32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        let gc_identity = ProcessIdentity::query_pid(gc_pid).expect("grandchild alive");
        assert!(gc_identity.matches_live());

        // Now queue a second command behind `running_id` to verify pre-submit cancellation.
        let queued_id = registry.execute_async(
            "Write-Output 'never-runs'",
            Some(Duration::from_secs(30)),
            None,
        );
        tokio::task::yield_now().await;

        // Cancel queued command first (pre-submit).
        assert_eq!(
            registry.cancel(&queued_id).expect("cancel queued"),
            CancelOutcome::CancelledBeforeSubmit
        );
        assert_eq!(
            registry.poll(&queued_id).unwrap().status,
            TerminalOpStatus::Cancelled
        );

        // Cancel in-flight command -> terminates Job Object tree immediately!
        assert_eq!(
            registry.cancel(&running_id).expect("cancel running"),
            CancelOutcome::TerminatedInFlight
        );

        // Wait briefly and verify grandchild is completely gone (zero orphans!).
        let kill_deadline = Instant::now() + Duration::from_secs(3);
        while gc_identity.matches_live() && Instant::now() < kill_deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !gc_identity.matches_live(),
            "grandchild survived ConPTY async cancel!"
        );

        // Subsequent command recovers cleanly in a fresh persistent shell!
        let recovered = registry
            .execute(
                "Write-Output 'recovered'",
                Some(Duration::from_secs(30)),
                None,
            )
            .await
            .expect("recovered after cancel");
        assert!(recovered.success);
        assert_eq!(recovered.output.trim(), "recovered");

        // Reap expired operations with 0s TTL.
        tokio::time::sleep(Duration::from_millis(10)).await;
        let reaped = registry.reap_expired(Duration::from_millis(1));
        assert_eq!(reaped, 2);
        assert!(registry.poll(&running_id).is_none());
        assert!(registry.poll(&queued_id).is_none());

        registry.shutdown().await;
        let _ = std::fs::remove_file(&pid_file);
    }
}
