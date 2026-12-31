use serde::{Deserialize, Serialize};

use crate::ProtoError;

/// Canonical control-plane named pipe path for a given process ID.
/// Canonical per-user control pipe endpoint used by `skystrike` GUI and `skystrike-cli attach`.
pub const DEFAULT_ATTACH_PIPE_NAME: &str = r"\\.\pipe\skystrike-attach";

pub fn control_pipe_name(pid: u32) -> String {
    format!(r"\\.\pipe\skystrike-ctrl-{pid}")
}

/// Control messages exchanged over `\\.\pipe\skystrike-ctrl-<pid>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlRequest {
    Ping,
    Snapshot {
        hwnd: Option<i64>,
    },
    Shutdown,
    SnapshotFor {
        hwnd: Option<i64>,
        request_id: u64,
    },
    Pause,
    Resume,
    Stop,
    Status,
    /// Check an attached child against the current host mode and privacy state.
    CheckAccess {
        host_pid: u32,
        drive: bool,
    },
    /// Offer a draft for manual review. This must never submit input.
    ReviewDraft {
        id: String,
        text: String,
    },
    Health,
    InterruptTask {
        id: String,
        pause: bool,
    },
    /// Validated, display-only annotations for a specific attached HUD.
    Annotate {
        host_pid: u32,
        batch: Vec<u8>,
    },
    RegisterMcp {
        host_pid: u32,
        drive: bool,
    },
    UnregisterMcp,
    Readiness,
    McpStep {
        seq: u64,
        payload: Vec<u8>,
    },
    McpReceipt {
        seq: u64,
    },
}

/// Control responses returned by the `--uia-worker`, host controller, or sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlResponse {
    Pong {
        pid: u32,
    },
    SnapshotReady {
        generation: u64,
        node_count: u32,
    },
    AckShutdown,
    StatusReport {
        state: String,
        paused: bool,
    },
    Error(String),
    Health {
        pid: u32,
        state: String,
        mode: String,
        permission: String,
        protected: bool,
        voice_ready: bool,
        route: Option<String>,
        model_configured: bool,
        verified: bool,
        actions: u64,
        turns: u64,
        latency_ms: u64,
    },
    Readiness {
        pid: u32,
        overlay: Option<bool>,
        hooks: bool,
        available: bool,
    },
}

pub fn encode_control_request(req: &ControlRequest) -> Result<Vec<u8>, ProtoError> {
    let body = postcard::to_allocvec(req).map_err(|e| ProtoError::Codec(e.to_string()))?;
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&(body.len() as u32).to_le_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

pub fn decode_control_request(bytes: &[u8]) -> Result<ControlRequest, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

pub fn encode_control_response(resp: &ControlResponse) -> Result<Vec<u8>, ProtoError> {
    let body = postcard::to_allocvec(resp).map_err(|e| ProtoError::Codec(e.to_string()))?;
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&(body.len() as u32).to_le_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

pub fn decode_control_response(bytes: &[u8]) -> Result<ControlResponse, ProtoError> {
    postcard::from_bytes(bytes).map_err(|e| ProtoError::Codec(e.to_string()))
}

#[cfg(windows)]
mod win_pipe {
    use super::*;
    use std::cell::UnsafeCell;
    use std::os::windows::io::{BorrowedHandle, IntoRawHandle};
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, HANDLE,
        WAIT_OBJECT_0,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ, FILE_GENERIC_WRITE, FILE_SHARE_NONE,
        FlushFileBuffers, OPEN_EXISTING, ReadFile, WriteFile,
    };
    use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows::Win32::System::Pipes::{ConnectNamedPipe, DisconnectNamedPipe};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::PCWSTR;

    /// One operation owns its event and stable OVERLAPPED address. The calling
    /// pipe worker keeps its heap buffer alive through finish(), even on timeout.
    struct Operation {
        event: HANDLE,
        // The kernel can still be mutating Internal/InternalHigh while we
        // inspect the event. Never borrow the in-flight OVERLAPPED as &T.
        state: Box<UnsafeCell<OVERLAPPED>>,
    }

    impl Operation {
        fn new() -> Result<Self, ProtoError> {
            let event = unsafe { CreateEventW(None, true, false, None) }
                .map_err(|e| ProtoError::Ipc(format!("CreateEventW failed: {e}")))?;
            Ok(Self {
                event,
                state: Box::new(UnsafeCell::new(OVERLAPPED {
                    hEvent: event,
                    ..Default::default()
                })),
            })
        }

        fn finish(
            &self,
            handle: HANDLE,
            submitted: windows::core::Result<()>,
            timeout_ms: u32,
        ) -> Result<u32, ProtoError> {
            let mut timed_out = false;
            if let Err(e) = submitted {
                if e.code() != ERROR_IO_PENDING.to_hresult() {
                    return Err(ProtoError::Ipc(format!("Pipe I/O submission failed: {e}")));
                }
                if unsafe { WaitForSingleObject(self.event, timeout_ms) } != WAIT_OBJECT_0 {
                    // CancelIoEx merely requests cancellation. Even ERROR_NOT_FOUND
                    // may mean that a completion just won the race. Always drain.
                    timed_out = true;
                    let _ = unsafe { CancelIoEx(handle, Some(self.state.get())) };
                }
            }
            let mut transferred = 0;
            loop {
                // The pipe's exclusive borrow, operation, manual-reset event
                // and heap buffer all outlive this blocking completion wait.
                let result = unsafe {
                    GetOverlappedResult(handle, self.state.get(), &mut transferred, true)
                };
                if matches!(&result, Err(e) if e.code() == ERROR_IO_INCOMPLETE.to_hresult()
                    || e.code() == ERROR_IO_PENDING.to_hresult())
                {
                    continue;
                }
                if timed_out {
                    return Err(ProtoError::Ipc(format!(
                        "Named pipe operation timed out after {timeout_ms} ms"
                    )));
                }
                return result
                    .map(|_| transferred)
                    .map_err(|e| ProtoError::Ipc(format!("Pipe I/O failed: {e}")));
            }
        }
    }

    impl Drop for Operation {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    pub struct OverlappedPipeServer {
        handle: HANDLE,
    }

    // SAFETY: Owns a single Win32 named-pipe HANDLE guarded by `&mut self` calls.
    unsafe impl Send for OverlappedPipeServer {}

    impl OverlappedPipeServer {
        pub fn client_pid(&self) -> Option<u32> {
            let mut pid = 0;
            unsafe {
                windows::Win32::System::Pipes::GetNamedPipeClientProcessId(self.handle, &mut pid)
            }
            .ok()?;
            (pid > 0).then_some(pid)
        }

        pub fn create(pipe_name: &str) -> Result<Self, ProtoError> {
            let owned = crate::security::create_secure_pipe_handle(pipe_name, true, 1, 65536)
                .map_err(|e| ProtoError::Ipc(e.to_string()))?;
            Ok(Self {
                handle: HANDLE(owned.into_raw_handle()),
            })
        }

        pub fn wait_for_client(&mut self, timeout_ms: u32) -> Result<(), ProtoError> {
            let op = Operation::new()?;
            let submitted = unsafe { ConnectNamedPipe(self.handle, Some(op.state.get())) };
            if matches!(&submitted, Err(e) if e.code()==ERROR_PIPE_CONNECTED.to_hresult()) {
                return Ok(());
            }
            op.finish(self.handle, submitted, timeout_ms).map(|_| ())
        }

        pub fn read_message(&mut self, timeout_ms: u32) -> Result<Vec<u8>, ProtoError> {
            read_overlapped(self.handle, timeout_ms)
        }

        pub fn write_message(&mut self, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
            write_overlapped(self.handle, data, timeout_ms)
        }

        pub fn disconnect(&mut self) {
            unsafe {
                let _ = FlushFileBuffers(self.handle);
                let _ = DisconnectNamedPipe(self.handle);
            }
        }
    }

    impl Drop for OverlappedPipeServer {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    pub struct OverlappedPipeClient {
        handle: HANDLE,
    }

    // SAFETY: Owns a single Win32 client pipe HANDLE accessed via `&mut self`.
    unsafe impl Send for OverlappedPipeClient {}

    impl OverlappedPipeClient {
        pub fn server_pid(&self) -> Option<u32> {
            let mut pid = 0;
            unsafe {
                windows::Win32::System::Pipes::GetNamedPipeServerProcessId(self.handle, &mut pid)
            }
            .ok()?;
            (pid > 0).then_some(pid)
        }

        pub fn connect(pipe_name: &str) -> Result<Self, ProtoError> {
            crate::security::validate_pipe_endpoint(pipe_name)
                .map_err(|e| ProtoError::Ipc(e.to_string()))?;
            let wide: Vec<u16> = pipe_name.encode_utf16().chain(std::iter::once(0)).collect();
            let handle = unsafe {
                CreateFileW(
                    PCWSTR(wide.as_ptr()),
                    (FILE_GENERIC_READ | FILE_GENERIC_WRITE).0,
                    FILE_SHARE_NONE,
                    None,
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    None,
                )
            }
            .map_err(|e| ProtoError::Ipc(format!("CreateFileW({pipe_name}) failed: {e}")))?;
            // Verify server owner SID before exchanging any bytes over the pipe.
            let verify_res = unsafe {
                let borrowed = BorrowedHandle::borrow_raw(handle.0);
                crate::security::verify_pipe_server_owner(borrowed)
            };
            if let Err(err) = verify_res {
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return Err(ProtoError::Ipc(err.to_string()));
            }
            Ok(Self { handle })
        }

        pub fn exchange(
            &mut self,
            req: &ControlRequest,
            timeout_ms: u32,
        ) -> Result<ControlResponse, ProtoError> {
            let out = encode_control_request(req)?;
            write_overlapped(self.handle, &out, timeout_ms)?;
            let raw = read_overlapped(self.handle, timeout_ms)?;
            if raw.len() < 4 {
                return Err(ProtoError::BufferTooSmall {
                    expected: 4,
                    actual: raw.len(),
                });
            }
            let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            if raw.len() - 4 != len {
                return Err(ProtoError::Ipc("Invalid pipe response length".into()));
            }
            decode_control_response(&raw[4..])
        }
    }

    impl Drop for OverlappedPipeClient {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    fn read_overlapped(handle: HANDLE, timeout_ms: u32) -> Result<Vec<u8>, ProtoError> {
        let op = Operation::new()?;
        let mut buf = vec![0u8; 65536];
        let submitted = unsafe { ReadFile(handle, Some(&mut buf), None, Some(op.state.get())) };
        let read = op.finish(handle, submitted, timeout_ms)?;
        buf.truncate(read as usize);
        Ok(buf)
    }

    fn write_overlapped(handle: HANDLE, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
        let op = Operation::new()?;
        let buf = data.to_vec().into_boxed_slice();
        let submitted = unsafe { WriteFile(handle, Some(&buf), None, Some(op.state.get())) };
        let written = op.finish(handle, submitted, timeout_ms)?;
        if written as usize != buf.len() {
            return Err(ProtoError::Ipc("Incomplete named pipe write".into()));
        }
        Ok(())
    }
}

#[cfg(windows)]
pub use win_pipe::{OverlappedPipeClient, OverlappedPipeServer};

#[cfg(unix)]
mod unix_pipe {
    use super::*;
    use std::ffi::c_int;
    use std::io::{Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn geteuid() -> u32;
        #[cfg(target_os = "linux")]
        fn getsockopt(
            sockfd: c_int,
            level: c_int,
            optname: c_int,
            optval: *mut std::ffi::c_void,
            optlen: *mut u32,
        ) -> c_int;
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        ))]
        fn getpeereid(sockfd: c_int, euid: *mut u32, egid: *mut u32) -> c_int;
    }

    fn current_euid() -> u32 {
        // SAFETY: `geteuid` is always safe and cannot fail.
        unsafe { geteuid() }
    }

    fn verify_peer_uid(stream: &UnixStream, expected_uid: u32) -> Result<(), ProtoError> {
        let fd = stream.as_raw_fd();
        #[cfg(target_os = "linux")]
        {
            #[repr(C)]
            struct UCred {
                pid: i32,
                uid: u32,
                gid: u32,
            }
            const SOL_SOCKET: c_int = 1;
            const SO_PEERCRED: c_int = 17;
            let mut cred = UCred {
                pid: 0,
                uid: u32::MAX,
                gid: u32::MAX,
            };
            let mut len = std::mem::size_of::<UCred>() as u32;
            // SAFETY: `fd` is an open Unix domain socket and `cred` matches kernel `struct ucred`.
            let rc = unsafe {
                getsockopt(
                    fd,
                    SOL_SOCKET,
                    SO_PEERCRED,
                    (&mut cred as *mut UCred).cast::<std::ffi::c_void>(),
                    &mut len,
                )
            };
            if rc != 0 || (len as usize) < std::mem::size_of::<UCred>() {
                return Err(ProtoError::Ipc(format!(
                    "SO_PEERCRED verification failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            if cred.uid != expected_uid {
                return Err(ProtoError::Ipc(format!(
                    "peer UID {} does not match required UID {expected_uid}",
                    cred.uid
                )));
            }
            Ok(())
        }
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        ))]
        {
            let mut peer_euid = u32::MAX;
            let mut peer_egid = u32::MAX;
            // SAFETY: `fd` is an open Unix domain socket and output pointers are valid.
            let rc = unsafe { getpeereid(fd, &mut peer_euid, &mut peer_egid) };
            if rc != 0 {
                return Err(ProtoError::Ipc(format!(
                    "getpeereid verification failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            if peer_euid != expected_uid {
                return Err(ProtoError::Ipc(format!(
                    "peer UID {peer_euid} does not match required UID {expected_uid}"
                )));
            }
            Ok(())
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        )))]
        {
            let _ = (fd, expected_uid);
            Err(ProtoError::Ipc(
                "Unix peer credential verification unsupported on this OS".into(),
            ))
        }
    }

    fn ensure_private_runtime_dir(euid: u32) -> Result<PathBuf, ProtoError> {
        let base = if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR")
            && !xdg.is_empty()
        {
            PathBuf::from(xdg).join("skystrike")
        } else if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            PathBuf::from(home).join(".skystrike-run")
        } else {
            std::env::temp_dir().join(format!("skystrike-uid-{euid}"))
        };

        if let Some(parent) = base.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                ProtoError::Ipc(format!(
                    "failed to prepare runtime parent dir {}: {e}",
                    parent.display()
                ))
            })?;
        }

        match std::fs::symlink_metadata(&base) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::DirBuilder::new().mode(0o700).create(&base) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(err) => {
                        return Err(ProtoError::Ipc(format!(
                            "failed to create private runtime dir {}: {err}",
                            base.display()
                        )));
                    }
                }
            }
            Err(e) => {
                return Err(ProtoError::Ipc(format!(
                    "failed to stat runtime dir {}: {e}",
                    base.display()
                )));
            }
        }

        let meta = std::fs::symlink_metadata(&base).map_err(|e| {
            ProtoError::Ipc(format!(
                "failed to verify runtime dir {}: {e}",
                base.display()
            ))
        })?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(ProtoError::Ipc(format!(
                "refusing non-directory or symlink runtime dir {}",
                base.display()
            )));
        }
        if meta.uid() != euid {
            return Err(ProtoError::Ipc(format!(
                "refusing runtime dir {} owned by UID {} (expected {euid})",
                base.display(),
                meta.uid()
            )));
        }
        if (meta.mode() & 0o077) != 0 {
            std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).map_err(
                |e| {
                    ProtoError::Ipc(format!(
                        "failed to enforce 0o700 permissions on {}: {e}",
                        base.display()
                    ))
                },
            )?;
            let post = std::fs::symlink_metadata(&base).map_err(|e| {
                ProtoError::Ipc(format!(
                    "failed to re-verify runtime dir {}: {e}",
                    base.display()
                ))
            })?;
            if (post.mode() & 0o077) != 0 || post.uid() != euid {
                return Err(ProtoError::Ipc(format!(
                    "runtime dir {} failed owner/0o700 verification",
                    base.display()
                )));
            }
        }
        Ok(base)
    }

    fn socket_path_for_pipe(pipe_name: &str, euid: u32) -> Result<PathBuf, ProtoError> {
        let trimmed = pipe_name.trim();
        if trimmed.is_empty()
            || trimmed.contains('\0')
            || trimmed.contains("..")
            || trimmed.starts_with('/')
        {
            return Err(ProtoError::Ipc(format!(
                "invalid pipe endpoint: {pipe_name}"
            )));
        }
        let leaf = trimmed.strip_prefix(r"\\.\pipe\").unwrap_or(trimmed);
        if leaf.is_empty()
            || leaf.contains('/')
            || leaf.contains('\\')
            || !leaf
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(ProtoError::Ipc(format!(
                "invalid pipe endpoint leaf: {pipe_name}"
            )));
        }
        let dir = ensure_private_runtime_dir(euid)?;
        Ok(dir.join(format!("{leaf}.sock")))
    }

    fn verify_existing_socket_owner(path: &Path, euid: u32) -> Result<bool, ProtoError> {
        match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ProtoError::Ipc(format!(
                        "refusing symlink at Unix control socket {}",
                        path.display()
                    )));
                }
                if !meta.file_type().is_socket() {
                    return Err(ProtoError::Ipc(format!(
                        "refusing non-socket path at Unix control socket {}",
                        path.display()
                    )));
                }
                if meta.uid() != euid {
                    return Err(ProtoError::Ipc(format!(
                        "refusing Unix control socket {} owned by UID {} (expected {euid})",
                        path.display(),
                        meta.uid()
                    )));
                }
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(ProtoError::Ipc(format!(
                "failed to stat Unix control socket {}: {e}",
                path.display()
            ))),
        }
    }

    pub struct OverlappedPipeServer {
        path: PathBuf,
        owner_uid: u32,
        listener: UnixListener,
        stream: Option<UnixStream>,
    }

    impl OverlappedPipeServer {
        pub fn client_pid(&self) -> Option<u32> {
            None
        }

        pub fn create(pipe_name: &str) -> Result<Self, ProtoError> {
            let euid = current_euid();
            let path = socket_path_for_pipe(pipe_name, euid)?;
            if verify_existing_socket_owner(&path, euid)? {
                std::fs::remove_file(&path).map_err(|e| {
                    ProtoError::Ipc(format!(
                        "failed to unlink stale socket {}: {e}",
                        path.display()
                    ))
                })?;
            }
            // Parent directory is verified 0o700 + owner-only, closing bind->chmod exposure.
            let listener = UnixListener::bind(&path).map_err(|e| {
                ProtoError::Ipc(format!("UnixListener::bind({}): {e}", path.display()))
            })?;
            if let Err(e) = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            {
                let _ = std::fs::remove_file(&path);
                return Err(ProtoError::Ipc(format!(
                    "failed to enforce 0o600 on {}: {e}",
                    path.display()
                )));
            }
            let meta = std::fs::symlink_metadata(&path).map_err(|e| {
                let _ = std::fs::remove_file(&path);
                ProtoError::Ipc(format!(
                    "failed to verify bound socket {}: {e}",
                    path.display()
                ))
            })?;
            if !meta.file_type().is_socket() || meta.uid() != euid || (meta.mode() & 0o077) != 0 {
                let _ = std::fs::remove_file(&path);
                return Err(ProtoError::Ipc(format!(
                    "bound socket {} failed 0o600/owner verification",
                    path.display()
                )));
            }
            listener
                .set_nonblocking(true)
                .map_err(|e| ProtoError::Ipc(format!("set_nonblocking failed: {e}")))?;
            Ok(Self {
                path,
                owner_uid: euid,
                listener,
                stream: None,
            })
        }

        pub fn wait_for_client(&mut self, timeout_ms: u32) -> Result<(), ProtoError> {
            let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            loop {
                match self.listener.accept() {
                    Ok((stream, _)) => {
                        verify_peer_uid(&stream, self.owner_uid)?;
                        let _ = stream.set_nonblocking(false);
                        self.stream = Some(stream);
                        return Ok(());
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            return Err(ProtoError::Ipc(format!(
                                "Unix control socket timed out after {timeout_ms} ms"
                            )));
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(err) => {
                        return Err(ProtoError::Ipc(format!(
                            "UnixListener::accept failed: {err}"
                        )));
                    }
                }
            }
        }

        pub fn read_message(&mut self, timeout_ms: u32) -> Result<Vec<u8>, ProtoError> {
            let stream = self
                .stream
                .as_mut()
                .ok_or_else(|| ProtoError::Ipc("No client connected".into()))?;
            let timeout = Some(Duration::from_millis(u64::from(timeout_ms.max(1))));
            let _ = stream.set_read_timeout(timeout);
            let mut len_buf = [0u8; 4];
            stream
                .read_exact(&mut len_buf)
                .map_err(|e| ProtoError::Ipc(format!("Unix control read header failed: {e}")))?;
            let body_len = u32::from_le_bytes(len_buf) as usize;
            if body_len > 65_536 {
                return Err(ProtoError::Ipc(
                    "Control message exceeds 64 KiB limit".into(),
                ));
            }
            let mut framed = Vec::with_capacity(4 + body_len);
            framed.extend_from_slice(&len_buf);
            framed.resize(4 + body_len, 0);
            stream
                .read_exact(&mut framed[4..])
                .map_err(|e| ProtoError::Ipc(format!("Unix control read body failed: {e}")))?;
            Ok(framed)
        }

        pub fn write_message(&mut self, data: &[u8], timeout_ms: u32) -> Result<(), ProtoError> {
            let stream = self
                .stream
                .as_mut()
                .ok_or_else(|| ProtoError::Ipc("No client connected".into()))?;
            let timeout = Some(Duration::from_millis(u64::from(timeout_ms.max(1))));
            let _ = stream.set_write_timeout(timeout);
            stream
                .write_all(data)
                .map_err(|e| ProtoError::Ipc(format!("Unix control write failed: {e}")))?;
            stream
                .flush()
                .map_err(|e| ProtoError::Ipc(format!("Unix control flush failed: {e}")))
        }

        pub fn disconnect(&mut self) {
            self.stream = None;
        }
    }

    impl Drop for OverlappedPipeServer {
        fn drop(&mut self) {
            self.stream = None;
            if verify_existing_socket_owner(&self.path, self.owner_uid).unwrap_or(false) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }

    pub struct OverlappedPipeClient {
        stream: UnixStream,
    }

    impl OverlappedPipeClient {
        pub fn server_pid(&self) -> Option<u32> {
            None
        }

        pub fn connect(pipe_name: &str) -> Result<Self, ProtoError> {
            let euid = current_euid();
            let path = socket_path_for_pipe(pipe_name, euid)?;
            if !verify_existing_socket_owner(&path, euid)? {
                return Err(ProtoError::Ipc(format!(
                    "Unix control socket not found: {}",
                    path.display()
                )));
            }
            let meta = std::fs::symlink_metadata(&path).map_err(|e| {
                ProtoError::Ipc(format!("failed to stat socket {}: {e}", path.display()))
            })?;
            if (meta.mode() & 0o077) != 0 {
                return Err(ProtoError::Ipc(format!(
                    "refusing overly permissive Unix control socket {}",
                    path.display()
                )));
            }
            let stream = UnixStream::connect(&path).map_err(|e| {
                ProtoError::Ipc(format!("UnixStream::connect({}): {e}", path.display()))
            })?;
            verify_peer_uid(&stream, euid)?;
            Ok(Self { stream })
        }

        pub fn exchange(
            &mut self,
            req: &ControlRequest,
            timeout_ms: u32,
        ) -> Result<ControlResponse, ProtoError> {
            let timeout = Some(Duration::from_millis(u64::from(timeout_ms.max(1))));
            let _ = self.stream.set_write_timeout(timeout);
            let _ = self.stream.set_read_timeout(timeout);
            let out = encode_control_request(req)?;
            self.stream
                .write_all(&out)
                .map_err(|e| ProtoError::Ipc(format!("Unix control write failed: {e}")))?;
            self.stream
                .flush()
                .map_err(|e| ProtoError::Ipc(format!("Unix control flush failed: {e}")))?;
            let mut len_buf = [0u8; 4];
            self.stream
                .read_exact(&mut len_buf)
                .map_err(|e| ProtoError::Ipc(format!("Unix control read header failed: {e}")))?;
            let len = u32::from_le_bytes(len_buf) as usize;
            if len > 65_536 {
                return Err(ProtoError::Ipc("Invalid pipe response length".into()));
            }
            let mut body = vec![0u8; len];
            self.stream
                .read_exact(&mut body)
                .map_err(|e| ProtoError::Ipc(format!("Unix control read body failed: {e}")))?;
            decode_control_response(&body)
        }
    }
}

#[cfg(unix)]
pub use unix_pipe::{OverlappedPipeClient, OverlappedPipeServer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_pipe_name_and_codec_roundtrip() {
        let name = control_pipe_name(4242);
        assert_eq!(name, r"\\.\pipe\skystrike-ctrl-4242");

        let req_bytes =
            encode_control_request(&ControlRequest::Snapshot { hwnd: Some(0x1234) }).unwrap();
        let req_len =
            u32::from_le_bytes([req_bytes[0], req_bytes[1], req_bytes[2], req_bytes[3]]) as usize;
        assert_eq!(
            decode_control_request(&req_bytes[4..4 + req_len]).unwrap(),
            ControlRequest::Snapshot { hwnd: Some(0x1234) }
        );

        let resp_bytes = encode_control_response(&ControlResponse::SnapshotReady {
            generation: 7,
            node_count: 19,
        })
        .unwrap();
        let resp_len =
            u32::from_le_bytes([resp_bytes[0], resp_bytes[1], resp_bytes[2], resp_bytes[3]])
                as usize;
        assert_eq!(
            decode_control_response(&resp_bytes[4..4 + resp_len]).unwrap(),
            ControlResponse::SnapshotReady {
                generation: 7,
                node_count: 19
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn overlapped_named_pipe_loopback_roundtrip() {
        let pipe = control_pipe_name(std::process::id());
        let mut server = OverlappedPipeServer::create(&pipe).unwrap();
        let pipe_client = pipe.clone();

        let handle = std::thread::spawn(move || {
            let mut client = OverlappedPipeClient::connect(&pipe_client).unwrap();
            client.exchange(&ControlRequest::Ping, 1100).unwrap()
        });

        server.wait_for_client(1100).unwrap();
        let raw = server.read_message(1100).unwrap();
        let req = decode_control_request(&raw[4..]).unwrap();
        assert_eq!(req, ControlRequest::Ping);
        let reply = encode_control_response(&ControlResponse::Pong {
            pid: std::process::id(),
        })
        .unwrap();
        server.write_message(&reply, 1100).unwrap();
        let resp = handle.join().unwrap();
        server.disconnect();

        assert_eq!(
            resp,
            ControlResponse::Pong {
                pid: std::process::id()
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn cancelled_connect_read_and_write_drain_before_reuse_or_drop() {
        let name = format!("{}-cancel", control_pipe_name(std::process::id()));
        let mut server = OverlappedPipeServer::create(&name).unwrap();
        assert!(
            server
                .wait_for_client(1)
                .unwrap_err()
                .to_string()
                .contains("timed out")
        );
        let client = OverlappedPipeClient::connect(&name).unwrap();
        server.wait_for_client(500).unwrap();
        for _ in 0..4 {
            assert!(
                server
                    .read_message(1)
                    .unwrap_err()
                    .to_string()
                    .contains("timed out")
            );
        }
        let error = server.write_message(&vec![1; 1024 * 1024], 1).unwrap_err();
        assert!(error.to_string().contains("timed out"), "{error}");
        drop(client);
    }
}
