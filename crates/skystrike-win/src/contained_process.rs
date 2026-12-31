//! Win32 Job-Object process containment, PID-reuse-safe [`ProcessIdentity`],
//! and PATH-free System32 [`TrustedExe`] resolution.
//!
//! Security invariants:
//! - Every child spawns via `CreateProcessW` with `CREATE_SUSPENDED | CREATE_NO_WINDOW |
//!   CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT` and an explicit
//!   `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` restricted strictly to `[stdin, stdout, stderr]`.
//! - `.bat` and `.cmd` scripts are unconditionally refused (never implicitly
//!   delegated to `cmd.exe` shell parsing).
//! - The suspended child is assigned to a kill-on-close Win32 Job Object
//!   (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) **before** `ResumeThread`. If job
//!   assignment or resume fails, the child is immediately terminated and reaped.
//! - Dropping [`ContainedProcess`] invokes `TerminateJobObject` so the entire
//!   process tree (including any spawned grandchildren) is eliminated.
//! - [`TrustedExe`] anchors Windows system tools directly inside the OS-reported
//!   System32 directory (`GetSystemDirectoryW`), ignoring `PATH` and `CWD`.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default bounded wait when terminating a Job Object on Drop.
pub const DEFAULT_TEARDOWN_GRACE: Duration = Duration::from_millis(250);

/// Errors produced by [`ContainedProcess`], [`ProcessIdentity`], or [`TrustedExe`].
#[derive(Debug, Error)]
pub enum ContainedProcessError {
    #[error("rejected disallowed batch/shell script executable: {0}")]
    BatchScriptRejected(String),
    #[error("invalid executable or command-line argument: {0}")]
    InvalidCommand(String),
    #[error("trusted executable resolution rejected: {0}")]
    UntrustedExecutable(String),
    #[error("OS Job Object containment unavailable: {0}")]
    ContainmentUnavailable(String),
    #[error("process spawn failed: {0}")]
    SpawnFailed(String),
    #[error("process identity lookup failed: {0}")]
    IdentityLookupFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("contained process execution requires Windows")]
    UnsupportedPlatform,
}

/// PID-reuse-safe identity tuple for a live OS process.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub creation_time_100ns: u64,
    pub exe_path: PathBuf,
}

impl ProcessIdentity {
    /// Queries the live OS for `pid`'s creation timestamp and full executable image path.
    pub fn query_pid(pid: u32) -> Result<Self, ContainedProcessError> {
        if pid == 0 {
            return Err(ContainedProcessError::IdentityLookupFailed(
                "PID 0 is not a valid user process".into(),
            ));
        }
        #[cfg(windows)]
        {
            win_proc::query_pid_identity(pid)
        }
        #[cfg(not(windows))]
        {
            let _ = pid;
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// Returns `true` iff `self.pid` is still alive AND has the exact same
    /// `creation_time_100ns` and `exe_path` (guarding against PID recycling).
    pub fn matches_live(&self) -> bool {
        Self::query_pid(self.pid).is_ok_and(|live| live == *self)
    }
}

/// Validates that a program path is non-empty, contains no embedded quotes or
/// NUL characters, and is NOT a `.bat` or `.cmd` batch script.
pub fn validate_program_path(program: &OsStr) -> Result<(), ContainedProcessError> {
    if program.is_empty() {
        return Err(ContainedProcessError::InvalidCommand(
            "program path cannot be empty".into(),
        ));
    }
    let lossy = program.to_string_lossy();
    if lossy.contains('\0') || lossy.contains('"') {
        return Err(ContainedProcessError::InvalidCommand(
            "program path contains NUL or quote characters".into(),
        ));
    }
    if let Some(ext) = Path::new(program).extension()
        && (ext.eq_ignore_ascii_case("bat") || ext.eq_ignore_ascii_case("cmd"))
    {
        return Err(ContainedProcessError::BatchScriptRejected(
            lossy.into_owned(),
        ));
    }
    Ok(())
}

/// Quotes one UTF-16 argument according to Windows `CommandLineToArgvW` rules.
///
/// The program name is always quoted; subsequent arguments are quoted only when
/// empty or containing spaces, tabs, or double quotes so switches like `/D` and
/// `/C` remain unquoted.
#[cfg(windows)]
pub fn quote_windows_arg(line: &mut Vec<u16>, arg: &OsStr, always_quote: bool) {
    use std::os::windows::ffi::OsStrExt;

    const SPACE: u16 = b' ' as u16;
    const TAB: u16 = b'\t' as u16;
    const SLASH: u16 = b'\\' as u16;
    const QUOTE: u16 = b'"' as u16;

    let needs_quotes = always_quote
        || arg.is_empty()
        || arg
            .encode_wide()
            .any(|unit| unit == SPACE || unit == TAB || unit == QUOTE);
    if !needs_quotes {
        line.extend(arg.encode_wide());
        return;
    }
    line.push(QUOTE);
    let mut slashes = 0usize;
    for unit in arg.encode_wide() {
        if unit == SLASH {
            slashes += 1;
        } else {
            if unit == QUOTE {
                line.extend(std::iter::repeat_n(SLASH, slashes + 1));
            }
            slashes = 0;
        }
        line.push(unit);
    }
    line.extend(std::iter::repeat_n(SLASH, slashes));
    line.push(QUOTE);
}

/// Builds a NUL-terminated UTF-16 `CreateProcessW` command line, rejecting
/// `.bat`/`.cmd` programs and interior NUL characters.
#[cfg(windows)]
pub fn build_windows_command_line(
    program: &OsStr,
    args: &[OsString],
) -> Result<Vec<u16>, ContainedProcessError> {
    validate_program_path(program)?;
    let mut line = Vec::new();
    quote_windows_arg(&mut line, program, true);
    for arg in args {
        line.push(b' ' as u16);
        quote_windows_arg(&mut line, arg, false);
    }
    if line.contains(&0) {
        return Err(ContainedProcessError::InvalidCommand(
            "command line contains interior NUL".into(),
        ));
    }
    line.push(0);
    Ok(line)
}

/// Builds a double-NUL-terminated UTF-16 environment block sorted case-insensitively
/// as required for `CREATE_UNICODE_ENVIRONMENT`.
#[cfg(windows)]
pub fn build_unicode_env_block(
    envs: &BTreeMap<OsString, OsString>,
) -> Result<Vec<u16>, ContainedProcessError> {
    use std::os::windows::ffi::OsStrExt;

    let mut entries: Vec<(&OsString, &OsString)> = envs.iter().collect();
    entries.sort_by(|(k1, _), (k2, _)| {
        k1.to_string_lossy()
            .to_ascii_uppercase()
            .cmp(&k2.to_string_lossy().to_ascii_uppercase())
    });

    let mut block = Vec::new();
    for (key, value) in entries {
        if key.is_empty()
            || key.encode_wide().any(|u| u == 0 || u == b'=' as u16)
            || value.encode_wide().any(|u| u == 0)
        {
            return Err(ContainedProcessError::InvalidCommand(
                "invalid environment variable key or value".into(),
            ));
        }
        block.extend(key.encode_wide());
        block.push(b'=' as u16);
        block.extend(value.encode_wide());
        block.push(0);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    Ok(block)
}

// ============================================================================
// TrustedExe: PATH-Free System32 Resolver
// ============================================================================

/// PATH-free executable resolver strictly anchored to the OS System32 directory
/// (or an explicit verified directory in tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedExe {
    path: PathBuf,
}

impl TrustedExe {
    /// Validates a bare Windows `.exe` basename (no slashes, drive letters,
    /// traversal, NULs, or `.bat`/`.cmd` extensions).
    pub fn validate_bare_exe_name(name: &str) -> Result<(), ContainedProcessError> {
        if name.is_empty()
            || name.contains('\0')
            || name.contains('\\')
            || name.contains('/')
            || name.contains(':')
            || name.contains("..")
            || name.trim() != name
        {
            return Err(ContainedProcessError::UntrustedExecutable(format!(
                "executable name must be a bare filename: {name:?}"
            )));
        }
        let ext = Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        if ext.eq_ignore_ascii_case("bat") || ext.eq_ignore_ascii_case("cmd") {
            return Err(ContainedProcessError::BatchScriptRejected(name.to_owned()));
        }
        if !ext.eq_ignore_ascii_case("exe") {
            return Err(ContainedProcessError::UntrustedExecutable(format!(
                "trusted executable must have .exe extension: {name:?}"
            )));
        }
        Ok(())
    }

    /// Queries the Windows System32 directory via `GetSystemDirectoryW` (never
    /// consulting `PATH` or user environment variables).
    pub fn system32_dir() -> Result<PathBuf, ContainedProcessError> {
        #[cfg(windows)]
        {
            win_proc::get_system32_dir()
        }
        #[cfg(not(windows))]
        {
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// Resolves a system executable strictly inside `%SystemRoot%\System32`
    /// without consulting `PATH`, `PATHEXT`, or the current working directory.
    pub fn resolve_system32(exe_name: &str) -> Result<Self, ContainedProcessError> {
        let dir = Self::system32_dir()?;
        Self::resolve_in_dir(&dir, exe_name)
    }

    /// Resolves `exe_name` strictly inside `anchor_dir`, rejecting symlinks,
    /// reparse points, directories, and non-`.exe` targets.
    pub fn resolve_in_dir(
        anchor_dir: &Path,
        exe_name: &str,
    ) -> Result<Self, ContainedProcessError> {
        Self::validate_bare_exe_name(exe_name)?;
        if !anchor_dir.is_absolute() {
            return Err(ContainedProcessError::UntrustedExecutable(
                "anchor directory must be absolute".into(),
            ));
        }
        let candidate = anchor_dir.join(exe_name);
        let meta = std::fs::symlink_metadata(&candidate).map_err(|e| {
            ContainedProcessError::UntrustedExecutable(format!(
                "cannot stat {}: {e}",
                candidate.display()
            ))
        })?;
        if meta.is_symlink() || !meta.is_file() {
            return Err(ContainedProcessError::UntrustedExecutable(format!(
                "candidate is not a regular file: {}",
                candidate.display()
            )));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return Err(ContainedProcessError::UntrustedExecutable(format!(
                    "candidate is a reparse point: {}",
                    candidate.display()
                )));
            }
        }
        Ok(Self { path: candidate })
    }

    /// Returns the verified absolute path to the resolved executable.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

// ============================================================================
// ContainedCommand & ContainedProcess
// ============================================================================

/// Builder describing a child process to launch under Job-Object containment.
#[derive(Debug, Clone)]
pub struct ContainedCommand {
    program: OsString,
    args: Vec<OsString>,
    cwd: Option<PathBuf>,
    envs: BTreeMap<OsString, OsString>,
    clear_env: bool,
    capture_stderr: bool,
    eof_grace: Duration,
}

impl ContainedCommand {
    /// Starts a command targeting `program` (inheriting current env unless [`Self::env_clear`] is called).
    pub fn new(program: impl AsRef<OsStr>) -> Self {
        Self {
            program: program.as_ref().to_os_string(),
            args: Vec::new(),
            cwd: None,
            envs: BTreeMap::new(),
            clear_env: false,
            capture_stderr: true,
            eof_grace: DEFAULT_TEARDOWN_GRACE,
        }
    }

    /// Starts a command targeting an already verified [`TrustedExe`].
    pub fn from_trusted(exe: &TrustedExe) -> Self {
        Self::new(exe.path().as_os_str())
    }

    pub fn arg(&mut self, arg: impl AsRef<OsStr>) -> &mut Self {
        self.args.push(arg.as_ref().to_os_string());
        self
    }

    pub fn args<I, S>(&mut self, args: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        for a in args {
            self.args.push(a.as_ref().to_os_string());
        }
        self
    }

    pub fn current_dir(&mut self, dir: impl AsRef<Path>) -> &mut Self {
        self.cwd = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Clears the inherited environment; only explicitly added variables are passed.
    pub fn env_clear(&mut self) -> &mut Self {
        self.clear_env = true;
        self.envs.clear();
        self
    }

    pub fn env(&mut self, key: impl AsRef<OsStr>, val: impl AsRef<OsStr>) -> &mut Self {
        self.envs
            .insert(key.as_ref().to_os_string(), val.as_ref().to_os_string());
        self
    }

    pub fn capture_stderr(&mut self, capture: bool) -> &mut Self {
        self.capture_stderr = capture;
        self
    }

    pub fn eof_grace(&mut self, grace: Duration) -> &mut Self {
        self.eof_grace = grace;
        self
    }

    fn inherited_env(
        vars: impl Iterator<Item = (OsString, OsString)>,
    ) -> BTreeMap<OsString, OsString> {
        // Windows can add hidden drive-directory entries (=C:, =D:) and
        // other shell bookkeeping. They are not caller-settable variables.
        vars.filter(|(k, _)| !k.is_empty() && !k.to_string_lossy().contains('='))
            .collect()
    }

    fn effective_env(&self) -> BTreeMap<OsString, OsString> {
        let mut map = if self.clear_env {
            BTreeMap::new()
        } else {
            Self::inherited_env(std::env::vars_os())
        };
        for (k, v) in &self.envs {
            map.insert(k.clone(), v.clone());
        }
        map
    }
}

/// Exit outcome returned by [`ContainedProcess::try_wait`] / [`ContainedProcess::wait_timeout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContainedExit {
    pub exit_code: u32,
}

impl ContainedExit {
    #[inline]
    pub const fn success(self) -> bool {
        self.exit_code == 0
    }
}

/// A child process contained inside a kill-on-close Win32 Job Object.
///
/// Dropping this handle calls `TerminateJobObject` to eliminate the leader and
/// all descendants before closing handles.
pub struct ContainedProcess {
    #[cfg(windows)]
    inner: win_proc::WinContainedProcess,
    #[cfg(not(windows))]
    _unsupported: (),
}

impl ContainedProcess {
    /// Spawns `command` suspended inside a fresh kill-on-close Job Object with
    /// explicit `[stdin, stdout, stderr]` handle inheritance, then resumes it.
    pub fn spawn(command: &ContainedCommand) -> Result<Self, ContainedProcessError> {
        validate_program_path(&command.program)?;
        #[cfg(windows)]
        {
            let inner = win_proc::spawn(command)?;
            Ok(Self { inner })
        }
        #[cfg(not(windows))]
        {
            let _ = command;
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// OS process identifier of the contained leader process.
    pub fn pid(&self) -> u32 {
        #[cfg(windows)]
        {
            self.inner.pid
        }
        #[cfg(not(windows))]
        {
            0
        }
    }

    /// Captures the PID-reuse-safe [`ProcessIdentity`] of the contained leader.
    pub fn identity(&self) -> &ProcessIdentity {
        #[cfg(windows)]
        {
            &self.inner.identity
        }
        #[cfg(not(windows))]
        {
            unreachable!("ContainedProcess cannot exist on non-Windows")
        }
    }

    /// Takes the parent write-end of child's stdin pipe.
    pub fn take_stdin(&mut self) -> Option<io::PipeWriter> {
        #[cfg(windows)]
        {
            self.inner.stdin.take()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Takes the parent read-end of child's stdout pipe.
    pub fn take_stdout(&mut self) -> Option<io::PipeReader> {
        #[cfg(windows)]
        {
            self.inner.stdout.take()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Takes the parent read-end of child's stderr pipe (if `capture_stderr` was enabled).
    pub fn take_stderr(&mut self) -> Option<io::PipeReader> {
        #[cfg(windows)]
        {
            self.inner.stderr.take()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Checks non-blockingly whether the leader process has exited.
    pub fn try_wait(&self) -> Result<Option<ContainedExit>, ContainedProcessError> {
        #[cfg(windows)]
        {
            self.inner.try_wait()
        }
        #[cfg(not(windows))]
        {
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// Waits up to `timeout` for the leader process to exit.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Option<ContainedExit>, ContainedProcessError> {
        #[cfg(windows)]
        {
            self.inner.wait_timeout(timeout)
        }
        #[cfg(not(windows))]
        {
            let _ = timeout;
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// Explicitly terminates the entire Job Object tree immediately.
    pub fn terminate_tree(&self) -> Result<(), ContainedProcessError> {
        #[cfg(windows)]
        {
            self.inner.terminate_tree()
        }
        #[cfg(not(windows))]
        {
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }

    /// Reads currently buffered bytes from `pipe` using `PeekNamedPipe` without
    /// blocking on a grandchild that still holds an inherited write handle after
    /// the leader has exited.
    pub fn drain_pipe_nonblocking(
        &mut self,
        pipe: &mut io::PipeReader,
        out: &mut Vec<u8>,
    ) -> Result<bool, ContainedProcessError> {
        #[cfg(windows)]
        {
            self.inner.drain_pipe_nonblocking(pipe, out)
        }
        #[cfg(not(windows))]
        {
            let _ = (pipe, out);
            Err(ContainedProcessError::UnsupportedPlatform)
        }
    }
}

#[cfg(windows)]
pub use win_proc::DesktopHost;

#[cfg(windows)]
mod win_proc {
    use super::*;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io::Read;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::ptr::{null, null_mut};

    use windows::Win32::Foundation::{
        CloseHandle, FILETIME, HANDLE, HANDLE_FLAG_INHERIT, SetHandleInformation, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    };
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject,
    };
    use windows::Win32::System::Pipes::PeekNamedPipe;
    use windows::Win32::System::Threading::{
        CREATE_NO_WINDOW, CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW,
        DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess,
        GetProcessTimes, InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST,
        OpenProcess, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROCESS_INFORMATION, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW, ResumeThread,
        STARTF_USESTDHANDLES, STARTUPINFOEXW, TerminateProcess, UpdateProcThreadAttribute,
        WaitForSingleObject,
    };
    use windows::core::{PCWSTR, PWSTR};

    /// Long-lived SkyStrike UI companion. Unlike a disposable tool process,
    /// it may outlive the service command. In particular it must never keep
    /// a PowerShell capture pipe or supervisor lock alive in the child.
    pub struct DesktopHost {
        pid: u32,
        process: OwnedHandle,
    }
    impl DesktopHost {
        pub fn start(bootstrap: &str) -> Result<Self, ContainedProcessError> {
            use windows::Win32::System::Threading::STARTUPINFOW;
            let binary = std::env::current_exe()?.with_file_name("skystrike.exe");
            crate::private_fs::Win32SecurityOps::reject_reparse_point(&binary)
                .map_err(|e| ContainedProcessError::UntrustedExecutable(e.to_string()))?;
            let mut cmd = build_windows_command_line(binary.as_os_str(), &[])?;
            let exe: Vec<u16> = binary
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let mut variables: BTreeMap<OsString, OsString> = std::env::vars_os()
                .filter(|(k, _)| {
                    !k.to_string_lossy()
                        .eq_ignore_ascii_case("SKYSTRIKE_BOOTSTRAP_PIPE")
                        && !k.to_string_lossy().starts_with('=')
                })
                .collect();
            variables.insert("SKYSTRIKE_BOOTSTRAP_PIPE".into(), bootstrap.into());
            let env = build_unicode_env_block(&variables)?;
            let startup = STARTUPINFOW {
                cb: std::mem::size_of::<STARTUPINFOW>() as u32,
                ..Default::default()
            };
            let mut info = PROCESS_INFORMATION::default();
            // All UTF-16 buffers outlive creation. Explicit application path,
            // no shell, no handle inheritance, no inherited console streams.
            unsafe {
                CreateProcessW(
                    PCWSTR(exe.as_ptr()),
                    Some(PWSTR(cmd.as_mut_ptr())),
                    None,
                    None,
                    false,
                    CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                    Some(env.as_ptr().cast()),
                    PCWSTR::null(),
                    &startup,
                    &mut info,
                )
            }
            .map_err(|e| ContainedProcessError::SpawnFailed(e.to_string()))?;
            // Both handles are uniquely owned on success. Only the process
            // handle needs to survive for the optional supervisor wait.
            unsafe {
                let _ = CloseHandle(info.hThread);
            }
            Ok(Self {
                pid: info.dwProcessId,
                process: unsafe { OwnedHandle::from_raw_handle(info.hProcess.0) },
            })
        }
        pub fn id(&self) -> u32 {
            self.pid
        }
        fn wait_ms(&self, timeout: u32) -> io::Result<Option<std::process::ExitStatus>> {
            use std::os::windows::process::ExitStatusExt;
            let h = HANDLE(self.process.as_raw_handle());
            // Self holds the live handle for the entire wait and status query.
            match unsafe { WaitForSingleObject(h, timeout) } {
                WAIT_TIMEOUT => Ok(None),
                WAIT_OBJECT_0 => {
                    let mut code = 0;
                    unsafe { GetExitCodeProcess(h, &mut code) }.map_err(io::Error::other)?;
                    Ok(Some(std::process::ExitStatus::from_raw(code)))
                }
                _ => Err(io::Error::last_os_error()),
            }
        }
        pub fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
            self.wait_ms(0)
        }
        pub fn wait(&mut self) -> io::Result<std::process::ExitStatus> {
            self.wait_ms(u32::MAX)?
                .ok_or_else(|| io::Error::other("Unexpected supervisor timeout"))
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    }

    pub(super) struct WinContainedProcess {
        pub(super) pid: u32,
        pub(super) identity: ProcessIdentity,
        child: OwnedHandle,
        job: OwnedHandle,
        pub(super) stdin: Option<io::PipeWriter>,
        pub(super) stdout: Option<io::PipeReader>,
        pub(super) stderr: Option<io::PipeReader>,
        eof_grace: Duration,
        eof_deadline: Option<Instant>,
    }

    impl Drop for WinContainedProcess {
        fn drop(&mut self) {
            // Terminate the entire Job Object (leader + all descendants) before closing handles.
            // SAFETY: `self.job` and `self.child` are valid owned Win32 handles.
            unsafe {
                let _ = TerminateJobObject(HANDLE(self.job.as_raw_handle()), 1);
                let _ = WaitForSingleObject(
                    HANDLE(self.child.as_raw_handle()),
                    DEFAULT_TEARDOWN_GRACE.as_millis() as u32,
                );
            }
        }
    }

    pub(super) fn get_system32_dir() -> Result<PathBuf, ContainedProcessError> {
        let mut buf = [0u16; 512];
        // SAFETY: `buf` is writable for `buf.len()` UTF-16 code units.
        let len = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len == 0 || len >= buf.len() {
            return Err(ContainedProcessError::UntrustedExecutable(format!(
                "GetSystemDirectoryW failed: {}",
                io::Error::last_os_error()
            )));
        }
        Ok(PathBuf::from(OsString::from_wide(&buf[..len])))
    }

    pub(super) fn query_handle_identity(
        pid: u32,
        process_handle: HANDLE,
    ) -> Result<ProcessIdentity, ContainedProcessError> {
        let mut created = FILETIME::default();
        let mut exited = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        // SAFETY: `process_handle` is a valid process handle with query rights.
        unsafe {
            GetProcessTimes(
                process_handle,
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            )
        }
        .map_err(|e| {
            ContainedProcessError::IdentityLookupFailed(format!("GetProcessTimes: {e}"))
        })?;

        let creation_time_100ns =
            (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime);
        if creation_time_100ns == 0 || exited.dwLowDateTime != 0 || exited.dwHighDateTime != 0 {
            return Err(ContainedProcessError::IdentityLookupFailed(
                "process has already exited or has invalid creation time".into(),
            ));
        }

        let mut path_buf = [0u16; 1024];
        let mut len = path_buf.len() as u32;
        // SAFETY: `path_buf` is valid for `len` UTF-16 units.
        unsafe {
            QueryFullProcessImageNameW(
                process_handle,
                PROCESS_NAME_WIN32,
                PWSTR(path_buf.as_mut_ptr()),
                &mut len,
            )
        }
        .map_err(|e| {
            ContainedProcessError::IdentityLookupFailed(format!("QueryFullProcessImageNameW: {e}"))
        })?;

        let exe_path = PathBuf::from(OsString::from_wide(&path_buf[..len as usize]));
        Ok(ProcessIdentity {
            pid,
            creation_time_100ns,
            exe_path,
        })
    }

    pub(super) fn query_pid_identity(pid: u32) -> Result<ProcessIdentity, ContainedProcessError> {
        // SAFETY: Opening process strictly for limited query info and closing immediately.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
            .map_err(|e| {
                ContainedProcessError::IdentityLookupFailed(format!("OpenProcess({pid}): {e}"))
            })?;
        let res = query_handle_identity(pid, handle);
        // SAFETY: `handle` was returned by `OpenProcess`.
        unsafe {
            let _ = CloseHandle(handle);
        }
        res
    }

    fn create_kill_on_close_job() -> Result<OwnedHandle, ContainedProcessError> {
        // SAFETY: Anonymous, non-inheritable Job Object configured with KILL_ON_JOB_CLOSE.
        let raw = unsafe { CreateJobObjectW(None, PCWSTR::null()) }.map_err(|e| {
            ContainedProcessError::ContainmentUnavailable(format!("CreateJobObjectW: {e}"))
        })?;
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
            ContainedProcessError::ContainmentUnavailable(format!("SetInformationJobObject: {e}"))
        })?;
        Ok(job)
    }

    pub(super) fn spawn(
        command: &ContainedCommand,
    ) -> Result<WinContainedProcess, ContainedProcessError> {
        let mut cmd_line = build_windows_command_line(&command.program, &command.args)?;
        let env_map = command.effective_env();
        let env_block = build_unicode_env_block(&env_map)?;
        let cwd_wide: Option<Vec<u16>> = match &command.cwd {
            Some(dir) => {
                let canon = dir.canonicalize().map_err(|e| {
                    ContainedProcessError::SpawnFailed(format!(
                        "invalid cwd {}: {e}",
                        dir.display()
                    ))
                })?;
                let mut w: Vec<u16> = canon.as_os_str().encode_wide().collect();
                if w.contains(&0) {
                    return Err(ContainedProcessError::InvalidCommand(
                        "cwd contains NUL".into(),
                    ));
                }
                w.push(0);
                Some(w)
            }
            None => None,
        };

        let job = create_kill_on_close_job()?;

        let (child_stdin, parent_stdin) = io::pipe()?;
        let (parent_stdout, child_stdout) = io::pipe()?;
        let (parent_stderr, child_stderr_handle): (Option<io::PipeReader>, OwnedHandle) =
            if command.capture_stderr {
                let (r, w) = io::pipe()?;
                (Some(r), w.into())
            } else {
                let nul = File::options().write(true).open("NUL")?;
                (None, nul.into())
            };

        let child_stdin_handle: OwnedHandle = child_stdin.into();
        let child_stdout_handle: OwnedHandle = child_stdout.into();
        let mut inherited_handles = [
            HANDLE(child_stdin_handle.as_raw_handle()),
            HANDLE(child_stdout_handle.as_raw_handle()),
            HANDLE(child_stderr_handle.as_raw_handle()),
        ];

        // Mark ONLY these three child stdio handles inheritable; parent ends remain non-inheritable.
        for &h in &inherited_handles {
            // SAFETY: Valid newly created pipe/NUL handles owned in this frame.
            unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT) }
                .map_err(|e| {
                    ContainedProcessError::ContainmentUnavailable(format!(
                        "SetHandleInformation: {e}"
                    ))
                })?;
        }

        let mut attr_size = 0usize;
        // SAFETY: First call queries required attribute-list byte size.
        unsafe {
            let _ = InitializeProcThreadAttributeList(None, 1, None, &mut attr_size);
        }
        if attr_size == 0 {
            return Err(ContainedProcessError::ContainmentUnavailable(
                "InitializeProcThreadAttributeList returned zero size".into(),
            ));
        }
        let mut attr_storage = vec![0usize; attr_size.div_ceil(std::mem::size_of::<usize>())];
        let attr_list = LPPROC_THREAD_ATTRIBUTE_LIST(attr_storage.as_mut_ptr().cast::<c_void>());
        // SAFETY: `attr_storage` is aligned and sized to `attr_size` bytes.
        unsafe { InitializeProcThreadAttributeList(Some(attr_list), 1, None, &mut attr_size) }
            .map_err(|e| {
                ContainedProcessError::ContainmentUnavailable(format!(
                    "InitializeProcThreadAttributeList: {e}"
                ))
            })?;

        let update_res = unsafe {
            UpdateProcThreadAttribute(
                attr_list,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                Some(inherited_handles.as_mut_ptr().cast::<c_void>()),
                std::mem::size_of_val(&inherited_handles),
                None,
                None,
            )
        };

        let mut startup = STARTUPINFOEXW::default();
        startup.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = inherited_handles[0];
        startup.StartupInfo.hStdOutput = inherited_handles[1];
        startup.StartupInfo.hStdError = inherited_handles[2];
        startup.lpAttributeList = attr_list;

        let mut proc_info = PROCESS_INFORMATION::default();
        let create_res = if update_res.is_ok() {
            let cwd_ptr = cwd_wide
                .as_ref()
                .map_or(PCWSTR::null(), |w| PCWSTR(w.as_ptr()));
            // SAFETY: Command line, env block, cwd, handle array, and attribute list all outlive call.
            Some(unsafe {
                CreateProcessW(
                    PCWSTR::null(),
                    Some(PWSTR(cmd_line.as_mut_ptr())),
                    None,
                    None,
                    true,
                    CREATE_SUSPENDED
                        | CREATE_NO_WINDOW
                        | CREATE_UNICODE_ENVIRONMENT
                        | EXTENDED_STARTUPINFO_PRESENT,
                    Some(env_block.as_ptr().cast::<c_void>()),
                    cwd_ptr,
                    &startup.StartupInfo,
                    &mut proc_info,
                )
            })
        } else {
            None
        };

        // Always delete attribute list right after CreateProcessW.
        // SAFETY: `attr_list` was initialized above.
        unsafe {
            DeleteProcThreadAttributeList(attr_list);
        }

        if let Err(err) = update_res {
            return Err(ContainedProcessError::ContainmentUnavailable(format!(
                "UpdateProcThreadAttribute: {err}"
            )));
        }
        if let Some(Err(err)) = create_res {
            return Err(ContainedProcessError::SpawnFailed(format!(
                "CreateProcessW: {err}"
            )));
        }

        // SAFETY: `proc_info.hProcess` and `proc_info.hThread` are valid newly created handles.
        let child = unsafe { OwnedHandle::from_raw_handle(proc_info.hProcess.0) };
        let main_thread = unsafe { OwnedHandle::from_raw_handle(proc_info.hThread.0) };

        // Close parent's copies of child pipe ends immediately so EOF detection works.
        drop(child_stdin_handle);
        drop(child_stdout_handle);
        drop(child_stderr_handle);

        // Assign to kill-on-close Job Object BEFORE resuming the main thread!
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
            return Err(ContainedProcessError::ContainmentUnavailable(format!(
                "AssignProcessToJobObject: {err}"
            )));
        }

        let identity = query_handle_identity(proc_info.dwProcessId, HANDLE(child.as_raw_handle()))?;

        // Resume main thread ONLY after Job Object containment is established.
        let prev_suspend = unsafe { ResumeThread(HANDLE(main_thread.as_raw_handle())) };
        if prev_suspend == u32::MAX {
            unsafe {
                let _ = TerminateJobObject(HANDLE(job.as_raw_handle()), 1);
                let _ = WaitForSingleObject(
                    HANDLE(child.as_raw_handle()),
                    DEFAULT_TEARDOWN_GRACE.as_millis() as u32,
                );
            }
            return Err(ContainedProcessError::ContainmentUnavailable(format!(
                "ResumeThread failed: {}",
                io::Error::last_os_error()
            )));
        }

        let _ = (null::<u8>(), null_mut::<u8>());
        Ok(WinContainedProcess {
            pid: proc_info.dwProcessId,
            identity,
            child,
            job,
            stdin: Some(parent_stdin),
            stdout: Some(parent_stdout),
            stderr: parent_stderr,
            eof_grace: command.eof_grace,
            eof_deadline: None,
        })
    }

    impl WinContainedProcess {
        pub(super) fn try_wait(&self) -> Result<Option<ContainedExit>, ContainedProcessError> {
            self.wait_timeout(Duration::ZERO)
        }

        pub(super) fn wait_timeout(
            &self,
            timeout: Duration,
        ) -> Result<Option<ContainedExit>, ContainedProcessError> {
            let ms = timeout.as_millis().min(u32::MAX as u128 - 1) as u32;
            // SAFETY: `self.child` is a live process handle.
            let wait = unsafe { WaitForSingleObject(HANDLE(self.child.as_raw_handle()), ms) };
            if wait == WAIT_TIMEOUT {
                return Ok(None);
            }
            if wait != WAIT_OBJECT_0 {
                return Err(ContainedProcessError::Io(io::Error::last_os_error()));
            }
            let mut code = 0u32;
            // SAFETY: `self.child` is signaled; query its exit code.
            unsafe { GetExitCodeProcess(HANDLE(self.child.as_raw_handle()), &mut code) }.map_err(
                |e| ContainedProcessError::Io(io::Error::other(format!("GetExitCodeProcess: {e}"))),
            )?;
            Ok(Some(ContainedExit { exit_code: code }))
        }

        pub(super) fn terminate_tree(&self) -> Result<(), ContainedProcessError> {
            // SAFETY: `self.job` is a valid owned Job Object handle.
            unsafe { TerminateJobObject(HANDLE(self.job.as_raw_handle()), 1) }.map_err(|e| {
                ContainedProcessError::ContainmentUnavailable(format!("TerminateJobObject: {e}"))
            })
        }

        /// Drains all currently readable bytes using `PeekNamedPipe` without
        /// blocking if a rogue grandchild still keeps the pipe write-end open
        /// after leader exit. Returns `Ok(true)` once EOF or post-exit grace expires.
        pub(super) fn drain_pipe_nonblocking(
            &mut self,
            pipe: &mut io::PipeReader,
            out: &mut Vec<u8>,
        ) -> Result<bool, ContainedProcessError> {
            let exited = self.try_wait()?.is_some();
            if exited && self.eof_deadline.is_none() {
                self.eof_deadline = Some(Instant::now() + self.eof_grace);
            }

            let mut avail = 0u32;
            // SAFETY: `pipe` is a valid anonymous pipe read handle; only `lpTotalBytesAvail` queried.
            let peek_res = unsafe {
                PeekNamedPipe(
                    HANDLE(pipe.as_raw_handle()),
                    None,
                    0,
                    None,
                    Some(&mut avail),
                    None,
                )
            };
            match peek_res {
                Ok(()) => {
                    if avail > 0 {
                        let start = out.len();
                        out.resize(start + avail as usize, 0);
                        let n = pipe.read(&mut out[start..])?;
                        out.truncate(start + n);
                        return Ok(false);
                    }
                    // Pipe still has an open writer handle (possibly a grandchild).
                    // Once post-exit grace expires, treat as done so caller cannot hang.
                    if let Some(deadline) = self.eof_deadline
                        && Instant::now() >= deadline
                    {
                        return Ok(true);
                    }
                    Ok(false)
                }
                Err(_) => {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::BrokenPipe {
                        Ok(true)
                    } else {
                        Err(ContainedProcessError::Io(err))
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_and_cmd_files_are_strictly_rejected() {
        for bad in [
            "script.bat",
            "SCRIPT.BAT",
            "helper.cmd",
            "helper.CmD",
            r"C:\Temp\evil.bat",
            "",
            "bad\"quote.exe",
            "bad\0nul.exe",
        ] {
            assert!(
                validate_program_path(OsStr::new(bad)).is_err(),
                "expected rejection for {bad:?}"
            );
        }
        assert!(validate_program_path(OsStr::new(r"C:\Windows\System32\cmd.exe")).is_ok());
    }

    #[test]
    fn trusted_exe_validates_bare_exe_names_and_rejects_traversal() {
        for bad in [
            "",
            "cmd.bat",
            "run.cmd",
            "notepad",
            r"..\cmd.exe",
            r"C:\Windows\System32\cmd.exe",
            "sub/tool.exe",
            "cmd.exe\0",
            " cmd.exe",
        ] {
            assert!(
                TrustedExe::validate_bare_exe_name(bad).is_err(),
                "expected TrustedExe rejection for {bad:?}"
            );
        }
        assert!(TrustedExe::validate_bare_exe_name("cmd.exe").is_ok());
        assert!(TrustedExe::validate_bare_exe_name("powershell.exe").is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn command_line_quoting_and_env_block_follow_win32_rules() {
        let line = build_windows_command_line(
            OsStr::new(r"C:\Windows\System32\cmd.exe"),
            &[
                OsString::from("/D"),
                OsString::from("/C"),
                OsString::from(""),
                OsString::from("set A=1&&echo ok"),
                OsString::from(r#"a"b\"#),
                OsString::from(r"plain\path"),
            ],
        )
        .unwrap();
        assert_eq!(line.last(), Some(&0));
        let rendered = String::from_utf16(&line[..line.len() - 1]).unwrap();
        assert_eq!(
            rendered,
            r#""C:\Windows\System32\cmd.exe" /D /C "" "set A=1&&echo ok" "a\"b\\" plain\path"#
        );

        let mut env = BTreeMap::new();
        env.insert(OsString::from("Z_KEY"), OsString::from("2"));
        env.insert(OsString::from("a_key"), OsString::from("1"));
        let block = build_unicode_env_block(&env).unwrap();
        assert!(block.ends_with(&[0, 0]));
        let text = String::from_utf16(&block[..block.len() - 2]).unwrap();
        assert_eq!(text, "a_key=1\0Z_KEY=2");
    }

    #[cfg(windows)]
    #[test]
    fn trusted_exe_resolves_system32_independent_of_path() {
        let sys32 = TrustedExe::system32_dir().expect("System32 dir");
        assert!(sys32.is_absolute());
        let resolved = TrustedExe::resolve_system32("cmd.exe").expect("resolve cmd.exe");
        assert_eq!(resolved.path().parent(), Some(sys32.as_path()));
        assert!(resolved.path().is_file());
        assert!(TrustedExe::resolve_system32("definitely_not_a_system_tool_xyz.exe").is_err());
    }

    #[cfg(windows)]
    #[test]
    fn inherited_hidden_entries_do_not_prevent_child_startup() {
        let mut env = ContainedCommand::inherited_env(
            [
                ("=C:".into(), "path".into()),
                ("=ExitCode".into(), "0".into()),
                ("PATH".into(), "x".into()),
            ]
            .into_iter(),
        );
        assert_eq!(env.len(), 1);
        assert!(build_unicode_env_block(&env).is_ok());
        env.insert("bad=override".into(), "value".into());
        assert!(build_unicode_env_block(&env).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn contained_process_captures_identity_and_kills_grandchild_on_drop() {
        let ps = TrustedExe::resolve_system32(r"WindowsPowerShell\v1.0\powershell.exe")
            .or_else(|_| {
                let sys32 = TrustedExe::system32_dir()?;
                TrustedExe::resolve_in_dir(
                    &sys32.join("WindowsPowerShell").join("v1.0"),
                    "powershell.exe",
                )
            })
            .expect("resolve powershell.exe");

        // Spawn a leader powershell that launches a long-sleeping grandchild ping/cmd
        // and prints the grandchild PID to stdout, then sleeps itself.
        let cmd_exe = TrustedExe::resolve_system32("cmd.exe").expect("resolve cmd.exe");
        let script = format!(
            "$p = Start-Process -FilePath '{}' -ArgumentList '/C','ping -n 60 127.0.0.1 >nul' -WindowStyle Hidden -PassThru; \
             Write-Output $p.Id; [Console]::Out.Flush(); Start-Sleep -Seconds 60",
            cmd_exe.path().display()
        );

        let mut command = ContainedCommand::from_trusted(&ps);
        command.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
        let mut proc = ContainedProcess::spawn(&command).expect("spawn contained process");

        let leader_id = proc.identity().clone();
        assert_eq!(leader_id.pid, proc.pid());
        assert!(leader_id.creation_time_100ns > 0);
        assert!(leader_id.matches_live());

        // Read grandchild PID emitted on first stdout line.
        let mut stdout = proc.take_stdout().expect("stdout pipe");
        let mut collected = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let grandchild_pid: u32 = loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for grandchild PID; got {:?}",
                String::from_utf8_lossy(&collected)
            );
            let _ = proc
                .drain_pipe_nonblocking(&mut stdout, &mut collected)
                .unwrap();
            if let Ok(s) = std::str::from_utf8(&collected)
                && let Some(line) = s.lines().next()
                && let Ok(pid) = line.trim().parse::<u32>()
            {
                break pid;
            }
            std::thread::sleep(Duration::from_millis(20));
        };

        let grandchild_identity =
            ProcessIdentity::query_pid(grandchild_pid).expect("grandchild should be alive");
        assert!(grandchild_identity.matches_live());

        // Drop ContainedProcess -> TerminateJobObject must eliminate BOTH leader and grandchild!
        drop(proc);

        let kill_deadline = Instant::now() + Duration::from_secs(2);
        while (leader_id.matches_live() || grandchild_identity.matches_live())
            && Instant::now() < kill_deadline
        {
            std::thread::sleep(Duration::from_millis(15));
        }

        assert!(
            !leader_id.matches_live(),
            "leader process survived ContainedProcess drop"
        );
        assert!(
            !grandchild_identity.matches_live(),
            "grandchild process survived Job Object termination on drop"
        );
    }

    #[cfg(windows)]
    #[test]
    fn contained_process_rejects_batch_and_runs_clean_exit_roundtrip() {
        let mut bad = ContainedCommand::new("evil.bat");
        assert!(matches!(
            ContainedProcess::spawn(&bad),
            Err(ContainedProcessError::BatchScriptRejected(_))
        ));
        bad.arg("ignored");

        let cmd_exe = TrustedExe::resolve_system32("cmd.exe").expect("cmd.exe");
        let mut good = ContainedCommand::from_trusted(&cmd_exe);
        good.args(["/D", "/C", "echo skystrike-ok"]);
        let mut proc = ContainedProcess::spawn(&good).expect("spawn cmd.exe");
        let exit = proc
            .wait_timeout(Duration::from_secs(5))
            .expect("wait")
            .expect("process should finish");
        assert!(exit.success());

        let mut stdout = proc.take_stdout().unwrap();
        let mut out = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !proc.drain_pipe_nonblocking(&mut stdout, &mut out).unwrap()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            String::from_utf8_lossy(&out).contains("skystrike-ok"),
            "unexpected stdout: {:?}",
            String::from_utf8_lossy(&out)
        );
    }

    #[cfg(windows)]
    #[test]
    fn env_clear_strips_parent_secrets_and_process_identity_verifies_self() {
        assert!(ProcessIdentity::query_pid(0).is_err());
        let me = ProcessIdentity::query_pid(std::process::id()).expect("query self");
        assert_eq!(me.pid, std::process::id());
        assert!(me.creation_time_100ns > 0);
        assert!(me.matches_live());

        // Relative anchor directory must be rejected by TrustedExe.
        assert!(TrustedExe::resolve_in_dir(Path::new("relative"), "cmd.exe").is_err());

        // env_clear ensures parent-only environment variables are never leaked to child.
        let cmd_exe = TrustedExe::resolve_system32("cmd.exe").expect("cmd.exe");
        let mut cmd = ContainedCommand::from_trusted(&cmd_exe);
        cmd.env_clear()
            .env("SKYSTRIKE_CLEAN_MARKER", "present")
            .args(["/D", "/C", "echo %SKYSTRIKE_CLEAN_MARKER%_%USERNAME%"]);
        if let Some(sysroot) = std::env::var_os("SystemRoot") {
            cmd.env("SystemRoot", sysroot);
        }
        let mut proc = ContainedProcess::spawn(&cmd).expect("spawn clean-env cmd");
        let exit = proc
            .wait_timeout(Duration::from_secs(5))
            .unwrap()
            .expect("cmd finished");
        assert!(exit.success());

        let mut stdout = proc.take_stdout().unwrap();
        let mut out = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !proc.drain_pipe_nonblocking(&mut stdout, &mut out).unwrap()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        let text = String::from_utf8_lossy(&out);
        assert!(
            text.contains("present_%USERNAME%"),
            "unexpected env leak: {text:?}"
        );
    }
}
