//! Hardened SkyProto IPC security primitives:
//!
//! - Win32 user-only Named Pipe & SHM SDDL generator (`O:{sid}D:P(A;;GA;;;{sid})`),
//!   `FILE_FLAG_FIRST_PIPE_INSTANCE | PIPE_REJECT_REMOTE_CLIENTS`, and server
//!   owner SID verification (`GetSecurityInfo` + `EqualSid`) before sending bytes.
//! - [`ControlWatchdog`]: 25 ms heartbeat / 75 ms control-loss timeout with
//!   latching revocation and priority cancel preemption.
//! - [`FrameBudget`] + RAII [`FrameReservation`]: atomic session byte budget
//!   (default 32 MiB) returning reserved bytes automatically on drop or error.
//! - [`HandoffIsolation`]: `watch<bool>` + `RwLock<()>` drain barrier ensuring
//!   all in-flight frame/IPC readers exit cleanly before a sensitive handoff.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Notify, OwnedRwLockReadGuard, RwLock, RwLockWriteGuard, watch};
use tokio::time::Instant;

/// Heartbeat challenge interval (`25 ms`).
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_millis(25);
/// Hard control-loss timeout (`75 ms`) before latching revocation.
pub const CONTROL_LOSS_TIMEOUT: Duration = Duration::from_millis(75);
/// Default maximum concurrent frame bytes per session (`32 MiB`).
pub const DEFAULT_SESSION_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Errors returned by SkyProto security, SDDL, watchdog, and budget checks.
#[derive(Debug, Error)]
pub enum SecurityError {
    #[error("invalid Windows SID format: {0}")]
    InvalidSid(String),
    #[error("invalid named pipe endpoint: {0}")]
    InvalidPipeEndpoint(String),
    #[error("named pipe server owner SID does not match current user")]
    PipeOwnerMismatch,
    #[error("session frame byte budget exceeded (requested {requested}, limit {limit})")]
    FrameBudgetExceeded { requested: usize, limit: usize },
    #[error("frame reservation split ({requested}) exceeds held reservation ({held})")]
    InvalidReservationSplit { requested: usize, held: usize },
    #[error("handoff drain barrier timed out after {0:?}")]
    HandoffDrainTimeout(Duration),
    #[error("OS IPC security error: {0}")]
    Os(String),
    #[error("operation requires Windows")]
    UnsupportedPlatform,
}

// ============================================================================
// Win32 User-Only SDDL & Pipe Security
// ============================================================================

/// Validates a canonical Windows SID string (`S-1-<authority>-<subauth>...`)
/// to prevent SDDL injection characters such as `(`, `)`, `;`, whitespace, or NUL.
pub fn validate_sid_format(sid: &str) -> Result<(), SecurityError> {
    if sid.is_empty() || sid.len() > 184 {
        return Err(SecurityError::InvalidSid(sid.to_owned()));
    }
    let mut parts = sid.split('-');
    if parts.next() != Some("S") || parts.next() != Some("1") {
        return Err(SecurityError::InvalidSid(sid.to_owned()));
    }
    let authority = parts
        .next()
        .ok_or_else(|| SecurityError::InvalidSid(sid.to_owned()))?;
    if authority.is_empty() || !authority.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SecurityError::InvalidSid(sid.to_owned()));
    }
    let mut sub_count = 0usize;
    for sub in parts {
        if sub.is_empty() || !sub.bytes().all(|b| b.is_ascii_digit()) {
            return Err(SecurityError::InvalidSid(sid.to_owned()));
        }
        if sub.parse::<u32>().is_err() {
            return Err(SecurityError::InvalidSid(sid.to_owned()));
        }
        sub_count += 1;
    }
    if sub_count == 0 || sub_count > 15 {
        return Err(SecurityError::InvalidSid(sid.to_owned()));
    }
    Ok(())
}

/// Generates the strict user-only protected DACL SDDL for Win32 Named Pipes:
/// `O:{sid}D:P(A;;GA;;;{sid})`.
pub fn user_only_pipe_sddl(sid: &str) -> Result<String, SecurityError> {
    validate_sid_format(sid)?;
    Ok(format!("O:{sid}D:P(A;;GA;;;{sid})"))
}

/// Generates the strict user-only protected DACL SDDL for Win32 Shared Memory
/// mappings (`CreateFileMappingW`): `O:{sid}D:P(A;;GA;;;{sid})`.
pub fn user_only_shm_sddl(sid: &str) -> Result<String, SecurityError> {
    user_only_pipe_sddl(sid)
}

/// Validates a local Win32 Named Pipe endpoint (`\\.\pipe\<leaf>`), rejecting
/// remote UNC pipes (`\\host\pipe\...`), traversal segments, and interior NULs.
pub fn validate_pipe_endpoint(endpoint: &str) -> Result<(), SecurityError> {
    const PREFIX: &str = r"\\.\pipe\";
    if endpoint.contains('\0') {
        return Err(SecurityError::InvalidPipeEndpoint(
            "endpoint contains NUL".into(),
        ));
    }
    let Some(leaf) = endpoint.strip_prefix(PREFIX) else {
        return Err(SecurityError::InvalidPipeEndpoint(
            "endpoint must start with \\\\.\\pipe\\".into(),
        ));
    };
    if leaf.is_empty() || leaf.contains('\\') || leaf.contains('/') || leaf == "." || leaf == ".." {
        return Err(SecurityError::InvalidPipeEndpoint(
            "pipe leaf name is empty or contains path separators".into(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
mod win_ipc {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};
    use std::ptr::{null, null_mut};

    use tokio::net::windows::named_pipe::{
        ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions,
    };
    use windows::Win32::Foundation::{
        ERROR_ALREADY_EXISTS, ERROR_PIPE_BUSY, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows::Win32::Security::SECURITY_ATTRIBUTES;
    use windows::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX,
    };
    use windows::Win32::System::Memory::{CreateFileMappingW, OpenFileMappingW, PAGE_READWRITE};
    use windows::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_READMODE_MESSAGE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_MESSAGE,
        PIPE_WAIT,
    };
    use windows::core::{BOOL, PCWSTR};

    const SDDL_REVISION_1: u32 = 1;
    const TOKEN_USER_CLASS: i32 = 1;
    const SE_KERNEL_OBJECT: i32 = 6;
    const OWNER_SECURITY_INFORMATION: u32 = 0x0000_0001;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn GetTokenInformation(
            token_handle: *mut c_void,
            token_information_class: i32,
            token_information: *mut c_void,
            token_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *const c_void, string_sid: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
        fn GetSecurityInfo(
            handle: *mut c_void,
            object_type: i32,
            security_info: u32,
            ppsid_owner: *mut *mut c_void,
            ppsid_group: *mut *mut c_void,
            pp_dacl: *mut *mut c_void,
            pp_sacl: *mut *mut c_void,
            pp_security_descriptor: *mut *mut c_void,
        ) -> u32;
        fn EqualSid(sid1: *const c_void, sid2: *const c_void) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    struct LocalAllocGuard(*mut c_void);

    impl Drop for LocalAllocGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by a Win32 API allocating via LocalAlloc.
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    fn with_current_user_psid<T>(
        f: impl FnOnce(*const c_void) -> Result<T, SecurityError>,
    ) -> Result<T, SecurityError> {
        // Pseudo-handle for `GetCurrentProcessToken()`.
        const CURRENT_PROCESS_TOKEN: *mut c_void = -4isize as *mut c_void;
        // `TOKEN_USER` header + `SECURITY_MAX_SID_SIZE` (68 bytes).
        let mut storage = [0usize; 2 + 68usize.div_ceil(std::mem::size_of::<usize>())];
        let mut needed = 0u32;
        // SAFETY: `storage` is properly aligned and remains live during `f`.
        let ok = unsafe {
            GetTokenInformation(
                CURRENT_PROCESS_TOKEN,
                TOKEN_USER_CLASS,
                storage.as_mut_ptr().cast::<c_void>(),
                std::mem::size_of_val(&storage) as u32,
                &mut needed,
            )
        };
        if ok == 0 {
            return Err(SecurityError::Os(format!(
                "GetTokenInformation(TokenUser) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: First field of `TOKEN_USER` is `SID_AND_ATTRIBUTES.Sid` (`PSID`).
        let psid = unsafe { *(storage.as_ptr().cast::<*const c_void>()) };
        if psid.is_null() {
            return Err(SecurityError::Os("TokenUser returned null PSID".into()));
        }
        f(psid)
    }

    /// Queries the current process user's Windows SID string (e.g. `"S-1-5-21-..."`).
    pub fn current_user_sid() -> Result<String, SecurityError> {
        with_current_user_psid(|psid| {
            let mut wide: *mut u16 = null_mut();
            // SAFETY: `psid` is valid for the duration of this closure.
            let ok = unsafe { ConvertSidToStringSidW(psid, &mut wide) };
            if ok == 0 || wide.is_null() {
                return Err(SecurityError::Os(format!(
                    "ConvertSidToStringSidW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let _guard = LocalAllocGuard(wide.cast::<c_void>());
            let mut len = 0usize;
            // SAFETY: `ConvertSidToStringSidW` guarantees NUL termination.
            let sid = unsafe {
                while *wide.add(len) != 0 {
                    len += 1;
                }
                String::from_utf16(std::slice::from_raw_parts(wide, len))
                    .map_err(|e| SecurityError::Os(format!("invalid UTF-16 SID: {e}")))?
            };
            validate_sid_format(&sid)?;
            Ok(sid)
        })
    }

    fn sddl_to_descriptor(sddl: &str) -> Result<LocalAllocGuard, SecurityError> {
        let wide: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
        let mut sd: *mut c_void = null_mut();
        // SAFETY: `wide` is NUL-terminated; `sd` receives a LocalAlloc security descriptor.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(SecurityError::Os(format!(
                "ConvertStringSecurityDescriptorToSecurityDescriptorW failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(LocalAllocGuard(sd))
    }

    /// Creates a raw Win32 `OVERLAPPED` named pipe server handle secured with
    /// `O:{sid}D:P(A;;GA;;;{sid})`, `FILE_FLAG_FIRST_PIPE_INSTANCE`, and
    /// `PIPE_REJECT_REMOTE_CLIENTS`.
    pub fn create_secure_pipe_handle(
        endpoint: &str,
        first_instance: bool,
        max_instances: u32,
        buffer_bytes: u32,
    ) -> Result<OwnedHandle, SecurityError> {
        validate_pipe_endpoint(endpoint)?;
        let sid = current_user_sid()?;
        let sddl = user_only_pipe_sddl(&sid)?;
        let sd = sddl_to_descriptor(&sddl)?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: BOOL(0),
        };
        let wide: Vec<u16> = endpoint.encode_utf16().chain(std::iter::once(0)).collect();
        let mut open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED;
        if first_instance {
            open_mode |= FILE_FLAG_FIRST_PIPE_INSTANCE;
        }
        let pipe_mode =
            PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS;
        // SAFETY: `wide` and `sa` (with live `sd`) outlive `CreateNamedPipeW`.
        let handle = unsafe {
            CreateNamedPipeW(
                PCWSTR(wide.as_ptr()),
                open_mode,
                pipe_mode,
                max_instances.max(1),
                buffer_bytes,
                buffer_bytes,
                0,
                Some(&sa),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(SecurityError::Os(format!(
                "CreateNamedPipeW({endpoint}) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `handle` is a newly created valid kernel handle owned exclusively here.
        let owned = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        let _ = (null::<u8>(), handle != HANDLE::default());
        Ok(owned)
    }

    /// Creates an async Tokio [`NamedPipeServer`] hardened with user-only SDDL,
    /// `reject_remote_clients(true)`, and optional `first_pipe_instance`.
    pub fn create_secure_tokio_pipe_server(
        endpoint: &str,
        first_instance: bool,
    ) -> Result<NamedPipeServer, SecurityError> {
        validate_pipe_endpoint(endpoint)?;
        let sid = current_user_sid()?;
        let sddl = user_only_pipe_sddl(&sid)?;
        let sd = sddl_to_descriptor(&sddl)?;
        let mut sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: BOOL(0),
        };
        // SAFETY: `sa` and its inner `sd` remain live through `create_with_security_attributes_raw`.
        unsafe {
            ServerOptions::new()
                .first_pipe_instance(first_instance)
                .reject_remote_clients(true)
                .create_with_security_attributes_raw(
                    endpoint,
                    (&mut sa as *mut SECURITY_ATTRIBUTES).cast::<c_void>(),
                )
        }
        .map_err(|e| SecurityError::Os(format!("NamedPipeServer create({endpoint}) failed: {e}")))
    }

    /// Verifies via `GetSecurityInfo` + `EqualSid` that a connected pipe handle
    /// belongs to the current process's user SID (preventing local pipe squatting).
    pub fn verify_pipe_server_owner(handle: BorrowedHandle<'_>) -> Result<(), SecurityError> {
        let raw_handle = handle.as_raw_handle();
        with_current_user_psid(|expected_sid| {
            let mut owner: *mut c_void = null_mut();
            let mut sd: *mut c_void = null_mut();
            // SAFETY: `handle` is a borrowed live Win32 handle; `owner` points into `sd` freed by `_guard`.
            let err = unsafe {
                GetSecurityInfo(
                    raw_handle,
                    SE_KERNEL_OBJECT,
                    OWNER_SECURITY_INFORMATION,
                    &mut owner,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    &mut sd,
                )
            };
            if err != 0 {
                return Err(SecurityError::Os(format!(
                    "GetSecurityInfo(SE_KERNEL_OBJECT) failed: error {err}"
                )));
            }
            let _guard = LocalAllocGuard(sd);
            if owner.is_null() {
                return Err(SecurityError::PipeOwnerMismatch);
            }
            // SAFETY: Both `owner` (inside `sd`) and `expected_sid` are live valid SIDs.
            let same = unsafe { EqualSid(owner, expected_sid) != 0 };
            if !same {
                return Err(SecurityError::PipeOwnerMismatch);
            }
            Ok(())
        })
    }

    /// Creates or opens a Windows file-mapping section secured with a born-private
    /// user-only protected DACL (`O:{sid}D:P(A;;GA;;;{sid})`).
    ///
    /// If the named section already existed (`ERROR_ALREADY_EXISTS`), verifies via
    /// `GetSecurityInfo` + `EqualSid` that the existing section belongs to the current
    /// user SID before returning, closing the handle fail-closed on owner mismatch.
    ///
    /// Returns `(handle, created_new)`.
    pub fn create_secure_file_mapping(
        name: &str,
        len: usize,
    ) -> Result<(OwnedHandle, bool), SecurityError> {
        if name.is_empty() || name.contains('\0') {
            return Err(SecurityError::Os(
                "file-mapping name must be non-empty without NUL bytes".into(),
            ));
        }
        let sid = current_user_sid()?;
        let sddl = user_only_shm_sddl(&sid)?;
        let sd = sddl_to_descriptor(&sddl)?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: BOOL(0),
        };
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let size_hi = ((len as u64) >> 32) as u32;
        let size_lo = (len as u64 & 0xFFFF_FFFF) as u32;
        // SAFETY: `wide` and `sa` (with live `sd`) outlive `CreateFileMappingW`.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                Some(&sa),
                PAGE_READWRITE,
                size_hi,
                size_lo,
                PCWSTR(wide.as_ptr()),
            )
        }
        .map_err(|e| SecurityError::Os(format!("CreateFileMappingW({name}) failed: {e}")))?;
        let already_existed = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
        // SAFETY: `handle` is a valid newly opened kernel section handle owned exclusively here.
        let owned = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        verify_pipe_server_owner(owned.as_handle())?;
        Ok((owned, !already_existed))
    }

    /// Opens an existing Windows file-mapping section and verifies via
    /// `GetSecurityInfo` + `EqualSid` that it is owned by the current user SID.
    pub fn open_verified_file_mapping(
        name: &str,
        desired_access: u32,
    ) -> Result<OwnedHandle, SecurityError> {
        if name.is_empty() || name.contains('\0') {
            return Err(SecurityError::Os(
                "file-mapping name must be non-empty without NUL bytes".into(),
            ));
        }
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is NUL-terminated; handle is immediately wrapped in `OwnedHandle`.
        let handle = unsafe { OpenFileMappingW(desired_access, false, PCWSTR(wide.as_ptr())) }
            .map_err(|e| SecurityError::Os(format!("OpenFileMappingW({name}) failed: {e}")))?;
        // SAFETY: `handle` is a valid section handle owned exclusively here.
        let owned = unsafe { OwnedHandle::from_raw_handle(handle.0) };
        verify_pipe_server_owner(owned.as_handle())?;
        Ok(owned)
    }

    /// Connects a Tokio [`NamedPipeClient`] to `endpoint` with busy retry and
    /// immediately verifies the server's owner SID before returning.
    pub async fn connect_verified_tokio_pipe(
        endpoint: &str,
        timeout: Duration,
    ) -> Result<NamedPipeClient, SecurityError> {
        validate_pipe_endpoint(endpoint)?;
        let deadline = Instant::now() + timeout;
        loop {
            match ClientOptions::new().open(endpoint) {
                Ok(client) => {
                    verify_pipe_server_owner(client.as_handle())?;
                    return Ok(client);
                }
                Err(e)
                    if e.raw_os_error() == Some(ERROR_PIPE_BUSY.0 as i32)
                        && Instant::now() < deadline =>
                {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(e) => {
                    return Err(SecurityError::Os(format!(
                        "NamedPipeClient open({endpoint}) failed: {e}"
                    )));
                }
            }
        }
    }
}

#[cfg(windows)]
pub use win_ipc::{
    connect_verified_tokio_pipe, create_secure_file_mapping, create_secure_pipe_handle,
    create_secure_tokio_pipe_server, current_user_sid, open_verified_file_mapping,
    verify_pipe_server_owner,
};

#[cfg(not(windows))]
pub fn current_user_sid() -> Result<String, SecurityError> {
    Err(SecurityError::UnsupportedPlatform)
}

// ============================================================================
// ControlWatchdog (25 ms heartbeat / 75 ms loss timeout + Priority Cancel)
// ============================================================================

/// Wire heartbeat challenge/echo payload exchanged across the control plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthChallenge {
    pub binding_id: u64,
    pub generation: u64,
    pub nonce: u64,
}

/// Errors produced by [`ControlWatchdog`] state transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WatchdogError {
    #[error("control plane heartbeat timed out (>= 75 ms); binding revoked")]
    ControlLost,
    #[error("heartbeat binding or generation mismatch")]
    BindingMismatch,
    #[error("stale or duplicate heartbeat nonce")]
    StaleNonce,
    #[error("unexpected future heartbeat nonce")]
    FutureNonce,
    #[error("control watchdog priority-cancelled")]
    Cancelled,
}

/// Cloneable priority cancel signal that preempts normal control/frame queues.
#[derive(Clone, Debug)]
pub struct PriorityCancelToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl Default for PriorityCancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl PriorityCancelToken {
    /// Creates an active, uncancelled priority signal.
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Trips priority cancellation immediately and wakes all async waiters.
    pub fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::AcqRel) {
            self.notify.notify_waiters();
        }
    }

    /// Returns `true` if priority cancellation has been triggered.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Resolves immediately once priority cancellation has occurred.
    pub async fn cancelled(&self) {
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

/// Bidirectional 25 ms / 75 ms control-plane watchdog with latching revocation
/// and priority cancellation.
///
/// Once control is lost (`>= 75 ms` without contact) or priority-cancelled,
/// revocation latches permanently: a late heartbeat can NEVER restore the binding.
pub struct ControlWatchdog {
    binding_id: u64,
    generation: u64,
    last_sent: Instant,
    last_contact: Instant,
    outstanding_nonce: u64,
    acknowledged_nonce: u64,
    revoked: bool,
    cancel: PriorityCancelToken,
}

impl ControlWatchdog {
    /// Creates a new watchdog anchored to `(binding_id, generation)` at `now`.
    pub fn new(binding_id: u64, generation: u64, now: Instant) -> Self {
        Self {
            binding_id,
            generation,
            last_sent: now,
            last_contact: now,
            outstanding_nonce: 0,
            acknowledged_nonce: 0,
            revoked: false,
            cancel: PriorityCancelToken::new(),
        }
    }

    /// Returns a cloneable priority cancel handle bound to this watchdog.
    pub fn cancel_token(&self) -> PriorityCancelToken {
        self.cancel.clone()
    }

    /// Immediately revokes this watchdog on the priority lane.
    pub fn priority_cancel(&mut self) {
        self.revoked = true;
        self.cancel.cancel();
    }

    /// Absolute instant at which control loss triggers if no reply arrives.
    #[inline]
    pub fn deadline(&self) -> Instant {
        self.last_contact + CONTROL_LOSS_TIMEOUT
    }

    /// Returns `true` if control has been lost or permanently revoked.
    #[inline]
    pub fn is_control_lost(&self, now: Instant) -> bool {
        self.revoked
            || self.cancel.is_cancelled()
            || now.saturating_duration_since(self.last_contact) >= CONTROL_LOSS_TIMEOUT
    }

    /// Polls the watchdog at `now`:
    /// - Returns `Err(Cancelled)` if priority-cancelled.
    /// - Latches revocation and returns `Err(ControlLost)` if `>= 75 ms` elapsed.
    /// - Emits a monotonically incrementing [`HealthChallenge`] every `>= 25 ms`.
    pub fn poll(&mut self, now: Instant) -> Result<Option<HealthChallenge>, WatchdogError> {
        if self.cancel.is_cancelled() {
            self.revoked = true;
            return Err(WatchdogError::Cancelled);
        }
        if self.is_control_lost(now) {
            self.revoked = true;
            return Err(WatchdogError::ControlLost);
        }
        if now.saturating_duration_since(self.last_sent) < HEARTBEAT_INTERVAL {
            return Ok(None);
        }
        self.last_sent = now;
        self.outstanding_nonce = self.outstanding_nonce.saturating_add(1);
        Ok(Some(HealthChallenge {
            binding_id: self.binding_id,
            generation: self.generation,
            nonce: self.outstanding_nonce,
        }))
    }

    /// Runtime side: validates a peer's echoed challenge and advances `last_contact`.
    pub fn respond(&mut self, reply: HealthChallenge, now: Instant) -> Result<(), WatchdogError> {
        if self.cancel.is_cancelled() {
            self.revoked = true;
            return Err(WatchdogError::Cancelled);
        }
        if self.is_control_lost(now) {
            self.revoked = true;
            return Err(WatchdogError::ControlLost);
        }
        if reply.nonce > self.outstanding_nonce {
            return Err(WatchdogError::FutureNonce);
        }
        self.echo(reply, now).map(|_| ())
    }

    /// Peer/adapter side: validates an incoming challenge and returns it for echo.
    pub fn echo(
        &mut self,
        challenge: HealthChallenge,
        now: Instant,
    ) -> Result<HealthChallenge, WatchdogError> {
        if self.cancel.is_cancelled() {
            self.revoked = true;
            return Err(WatchdogError::Cancelled);
        }
        if self.is_control_lost(now) {
            self.revoked = true;
            return Err(WatchdogError::ControlLost);
        }
        if challenge.binding_id != self.binding_id || challenge.generation != self.generation {
            self.revoked = true;
            return Err(WatchdogError::BindingMismatch);
        }
        if challenge.nonce <= self.acknowledged_nonce {
            return Err(WatchdogError::StaleNonce);
        }
        self.acknowledged_nonce = challenge.nonce;
        self.last_contact = now;
        Ok(challenge)
    }
}

// ============================================================================
// FrameBudget + RAII FrameReservation
// ============================================================================

#[derive(Debug)]
struct FrameBudgetInner {
    used: AtomicUsize,
    limit: usize,
}

/// Lock-free atomic byte budget shared across all frame buffers in a session.
#[derive(Clone, Debug)]
pub struct FrameBudget {
    inner: Arc<FrameBudgetInner>,
}

impl Default for FrameBudget {
    fn default() -> Self {
        Self::new(DEFAULT_SESSION_FRAME_BYTES)
    }
}

impl FrameBudget {
    /// Creates a new frame budget capped at `limit_bytes`.
    pub fn new(limit_bytes: usize) -> Self {
        Self {
            inner: Arc::new(FrameBudgetInner {
                used: AtomicUsize::new(0),
                limit: limit_bytes,
            }),
        }
    }

    /// Currently reserved bytes across all live [`FrameReservation`] guards.
    #[inline]
    pub fn used(&self) -> usize {
        self.inner.used.load(Ordering::Acquire)
    }

    /// Configured hard byte ceiling.
    #[inline]
    pub fn limit(&self) -> usize {
        self.inner.limit
    }

    /// Remaining reservable bytes.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.inner.limit.saturating_sub(self.used())
    }

    /// Atomically reserves `bytes`, returning an RAII [`FrameReservation`] that
    /// refunds the exact quota on drop.
    pub fn reserve(&self, bytes: usize) -> Result<FrameReservation, SecurityError> {
        let mut guard = FrameReservation {
            budget: self.clone(),
            bytes: 0,
        };
        guard.resize(bytes)?;
        Ok(guard)
    }
}

/// RAII charge against a [`FrameBudget`]. Dropping returns held bytes atomically.
#[derive(Debug)]
#[must_use = "dropping FrameReservation immediately releases the reserved byte budget"]
pub struct FrameReservation {
    budget: FrameBudget,
    bytes: usize,
}

impl FrameReservation {
    /// Number of bytes currently held by this reservation.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Atomically resizes this reservation to `new_bytes` without transiently
    /// exceeding the parent [`FrameBudget`] limit. On error, the previous byte
    /// reservation remains intact.
    pub fn resize(&mut self, new_bytes: usize) -> Result<(), SecurityError> {
        let limit = self.budget.inner.limit;
        let mut current = self.budget.inner.used.load(Ordering::Acquire);
        loop {
            let base = current.saturating_sub(self.bytes);
            let Some(next) = base.checked_add(new_bytes).filter(|&n| n <= limit) else {
                return Err(SecurityError::FrameBudgetExceeded {
                    requested: new_bytes,
                    limit,
                });
            };
            match self.budget.inner.used.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.bytes = new_bytes;
                    return Ok(());
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Splits `amount` bytes off this reservation into a new independent guard
    /// with zero net change to the parent [`FrameBudget`].
    pub fn split(&mut self, amount: usize) -> Result<FrameReservation, SecurityError> {
        if amount > self.bytes {
            return Err(SecurityError::InvalidReservationSplit {
                requested: amount,
                held: self.bytes,
            });
        }
        self.bytes -= amount;
        Ok(FrameReservation {
            budget: self.budget.clone(),
            bytes: amount,
        })
    }
}

impl Drop for FrameReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget
                .inner
                .used
                .fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

// ============================================================================
// HandoffIsolation Drain Barrier (watch<bool> + RwLock<()>)
// ============================================================================

/// Drain barrier coordinating sensitive handoffs (e.g. password focus or user
/// takeover) against concurrent frame-tap and IPC delivery workers.
///
/// Workers hold a [`HandoffReadGuard`] while sending frames/responses and select
/// on [`HandoffIsolation::subscribe`]. When [`HandoffIsolation::begin_handoff_and_drain`]
/// runs, `isolated` flips to `true` (waking every worker immediately and blocking
/// all new readers), then awaits the exclusive `RwLock` write lock until every
/// in-flight reader has completely drained.
#[derive(Clone)]
pub struct HandoffIsolation {
    tx: Arc<watch::Sender<bool>>,
    rw: Arc<RwLock<()>>,
    epoch: Arc<AtomicU64>,
}

impl Default for HandoffIsolation {
    fn default() -> Self {
        Self::new()
    }
}

/// Active reader guard blocking handoff drain completion until dropped.
pub struct HandoffReadGuard {
    _guard: OwnedRwLockReadGuard<()>,
    epoch: u64,
}

impl HandoffReadGuard {
    /// Isolation epoch under which this reader was admitted.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Exclusive drain guard proving zero active readers remain during handoff.
pub struct HandoffDrainGuard<'a> {
    isolation: &'a HandoffIsolation,
    _write_guard: RwLockWriteGuard<'a, ()>,
    epoch: u64,
}

impl HandoffDrainGuard<'_> {
    /// Epoch entered by this handoff isolation phase.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Ends handoff isolation and re-allows new reader admissions.
    pub fn release_and_resume(self) {
        let iso = self.isolation;
        drop(self._write_guard);
        iso.end_handoff();
    }
}

impl HandoffIsolation {
    /// Creates an open (non-isolated) handoff barrier at epoch 0.
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self {
            tx: Arc::new(tx),
            rw: Arc::new(RwLock::new(())),
            epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns `true` while handoff isolation is active.
    #[inline]
    pub fn is_isolated(&self) -> bool {
        *self.tx.borrow()
    }

    /// Current monotonic handoff epoch.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Returns a `watch::Receiver<bool>` notified immediately when isolation toggles.
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }

    /// Non-blocking reader entry. Returns `None` if isolated or a drain is active.
    pub fn try_enter(&self) -> Option<HandoffReadGuard> {
        if self.is_isolated() {
            return None;
        }
        let guard = Arc::clone(&self.rw).try_read_owned().ok()?;
        // Double-check after acquiring shared lock to close any flag/lock TOCTOU window.
        if self.is_isolated() {
            return None;
        }
        Some(HandoffReadGuard {
            _guard: guard,
            epoch: self.epoch(),
        })
    }

    /// Async reader entry. Returns `None` if handoff isolation is active.
    pub async fn enter(&self) -> Option<HandoffReadGuard> {
        if self.is_isolated() {
            return None;
        }
        let guard = Arc::clone(&self.rw).read_owned().await;
        if self.is_isolated() {
            return None;
        }
        Some(HandoffReadGuard {
            _guard: guard,
            epoch: self.epoch(),
        })
    }

    /// Trips isolation (`true`), wakes all subscribers, and waits until every
    /// in-flight [`HandoffReadGuard`] has dropped.
    pub async fn begin_handoff_and_drain(&self) -> HandoffDrainGuard<'_> {
        let next_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.tx.send_replace(true);
        let write_guard = self.rw.write().await;
        HandoffDrainGuard {
            isolation: self,
            _write_guard: write_guard,
            epoch: next_epoch,
        }
    }

    /// Same as [`Self::begin_handoff_and_drain`], bounded by `timeout`.
    ///
    /// Note: isolation remains latched (`true`) even on timeout so no new work
    /// enters until the operator explicitly resolves the stall and calls [`Self::end_handoff`].
    pub async fn begin_handoff_and_drain_timeout(
        &self,
        timeout: Duration,
    ) -> Result<HandoffDrainGuard<'_>, SecurityError> {
        let next_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.tx.send_replace(true);
        let write_guard = tokio::time::timeout(timeout, self.rw.write())
            .await
            .map_err(|_| SecurityError::HandoffDrainTimeout(timeout))?;
        Ok(HandoffDrainGuard {
            isolation: self,
            _write_guard: write_guard,
            epoch: next_epoch,
        })
    }

    /// Clears isolation (`false`) so workers can enter again.
    pub fn end_handoff(&self) {
        let _ = self.tx.send_replace(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sddl_generator_validates_sid_and_formats_exact_descriptor() {
        let sid = "S-1-5-21-3623811015-3361044348-30300820-1013";
        assert_eq!(
            user_only_pipe_sddl(sid).unwrap(),
            "O:S-1-5-21-3623811015-3361044348-30300820-1013D:P(A;;GA;;;S-1-5-21-3623811015-3361044348-30300820-1013)"
        );
        assert_eq!(
            user_only_shm_sddl("S-1-5-18").unwrap(),
            "O:S-1-5-18D:P(A;;GA;;;S-1-5-18)"
        );

        // SDDL injection / malformed SIDs must fail closed.
        for bad in [
            "",
            "S-1-5-18)(A;;GA;;;WD",
            "S-2-5-18",
            "S-1-5",
            "S-1-5-abc",
            "WD",
            "S-1-5-18\0",
        ] {
            assert!(
                user_only_pipe_sddl(bad).is_err(),
                "expected invalid SID rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn pipe_endpoint_validator_rejects_remote_and_traversal_paths() {
        assert!(validate_pipe_endpoint(r"\\.\pipe\skystrike-ctrl-1234").is_ok());
        for bad in [
            r"\\remote-host\pipe\skystrike-ctrl-1",
            r"\\.\pipe\",
            r"\\.\pipe\a\b",
            r"\\.\pipe\..",
            r"C:\Temp\pipe",
            "\\\\.\\pipe\\bad\0name",
        ] {
            assert!(
                validate_pipe_endpoint(bad).is_err(),
                "expected pipe endpoint rejection for {bad:?}"
            );
        }
    }

    #[tokio::test]
    async fn control_watchdog_enforces_25ms_75ms_latch_and_priority_cancel() {
        let t0 = Instant::now();
        let mut runtime = ControlWatchdog::new(7, 1, t0);
        let mut adapter = ControlWatchdog::new(7, 1, t0);

        // Before 25 ms: no heartbeat emitted yet.
        assert_eq!(runtime.poll(t0 + Duration::from_millis(24)), Ok(None));

        // At 25 ms: nonce 1 emitted; echoed by adapter; accepted by runtime.
        let ch1 = runtime
            .poll(t0 + Duration::from_millis(25))
            .unwrap()
            .expect("heartbeat at 25 ms");
        assert_eq!(ch1.nonce, 1);

        // Future nonce rejected.
        assert_eq!(
            runtime.respond(
                HealthChallenge {
                    binding_id: 7,
                    generation: 1,
                    nonce: 2
                },
                t0 + Duration::from_millis(30)
            ),
            Err(WatchdogError::FutureNonce)
        );

        let echo1 = adapter.echo(ch1, t0 + Duration::from_millis(30)).unwrap();
        runtime
            .respond(echo1, t0 + Duration::from_millis(35))
            .unwrap();

        // Duplicate stale nonce rejected.
        assert_eq!(
            runtime.respond(echo1, t0 + Duration::from_millis(40)),
            Err(WatchdogError::StaleNonce)
        );

        // At 35 ms + 75 ms = 110 ms: control lost and permanently latched!
        assert_eq!(
            runtime.poll(t0 + Duration::from_millis(110)),
            Err(WatchdogError::ControlLost)
        );
        // Late heartbeat cannot revive a revoked watchdog.
        assert_eq!(
            runtime.respond(
                HealthChallenge {
                    binding_id: 7,
                    generation: 1,
                    nonce: 1
                },
                t0 + Duration::from_millis(40)
            ),
            Err(WatchdogError::ControlLost)
        );

        // Priority cancellation immediately preempts and wakes async waiter.
        let mut cancel_wd = ControlWatchdog::new(9, 2, t0);
        let token = cancel_wd.cancel_token();
        let waiter = tokio::spawn(async move {
            token.cancelled().await;
            true
        });
        cancel_wd.priority_cancel();
        assert!(waiter.await.unwrap());
        assert_eq!(
            cancel_wd.poll(t0 + Duration::from_millis(25)),
            Err(WatchdogError::Cancelled)
        );
    }

    #[test]
    fn frame_budget_and_raii_reservation_never_leak_or_overflow() {
        let budget = FrameBudget::new(1024);
        assert_eq!(budget.limit(), 1024);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.remaining(), 1024);

        let mut r1 = budget.reserve(600).unwrap();
        assert_eq!(budget.used(), 600);

        let r2 = budget.reserve(424).unwrap();
        assert_eq!(budget.used(), 1024);
        assert!(matches!(
            budget.reserve(1),
            Err(SecurityError::FrameBudgetExceeded { .. })
        ));

        // Failed grow leaves r1 intact.
        assert!(r1.resize(601).is_err());
        assert_eq!(r1.bytes(), 600);
        assert_eq!(budget.used(), 1024);

        // Shrink and split preserve exact accounting.
        r1.resize(300).unwrap();
        assert_eq!(budget.used(), 724);
        let r3 = r1.split(100).unwrap();
        assert_eq!(r1.bytes(), 200);
        assert_eq!(r3.bytes(), 100);
        assert_eq!(budget.used(), 724);

        drop(r2);
        drop(r3);
        drop(r1);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.remaining(), 1024);
    }

    #[tokio::test]
    async fn handoff_isolation_drains_in_flight_readers_and_blocks_new_entries() {
        let iso = HandoffIsolation::new();
        let mut sub = iso.subscribe();

        let reader = iso.enter().await.expect("initial enter should succeed");
        assert_eq!(reader.epoch(), 0);

        let iso_drain = iso.clone();
        let drain_task = tokio::spawn(async move {
            let guard = iso_drain.begin_handoff_and_drain().await;
            assert_eq!(guard.epoch(), 1);
            guard.release_and_resume();
        });

        // Subscriber wakes immediately once handoff begins.
        sub.changed().await.unwrap();
        assert!(*sub.borrow());
        // New readers are rejected while draining.
        assert!(iso.try_enter().is_none());
        assert!(iso.enter().await.is_none());

        // Drain cannot complete while `reader` is still alive.
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(!drain_task.is_finished());

        // Dropping the reader unblocks the drain barrier cleanly.
        drop(reader);
        drain_task.await.unwrap();

        // After resume, new readers are admitted at epoch 1.
        assert!(!iso.is_isolated());
        let resumed = iso.enter().await.expect("enter after resume");
        assert_eq!(resumed.epoch(), 1);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn windows_secure_named_pipe_enforces_first_instance_and_verifies_owner() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let sid = current_user_sid().expect("current user SID");
        assert!(sid.starts_with("S-1-"), "unexpected SID: {sid}");

        let endpoint = format!(
            r"\\.\pipe\skystrike-sec-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );

        let mut server = create_secure_tokio_pipe_server(&endpoint, true).unwrap();
        // FILE_FLAG_FIRST_PIPE_INSTANCE must reject a second competing first-instance server.
        assert!(create_secure_tokio_pipe_server(&endpoint, true).is_err());

        let ep_client = endpoint.clone();
        let client_task = tokio::spawn(async move {
            let mut client = connect_verified_tokio_pipe(&ep_client, Duration::from_secs(2))
                .await
                .expect("verified owner connect");
            client.write_all(b"ping").await.unwrap();
            let mut buf = [0u8; 4];
            client.read_exact(&mut buf).await.unwrap();
            buf
        });

        server.connect().await.unwrap();
        let mut req = [0u8; 4];
        server.read_exact(&mut req).await.unwrap();
        assert_eq!(&req, b"ping");
        server.write_all(b"pong").await.unwrap();

        let reply = client_task.await.unwrap();
        assert_eq!(&reply, b"pong");
    }

    #[cfg(windows)]
    #[test]
    fn windows_raw_secure_pipe_handle_enforces_first_instance_and_owner() {
        use std::os::windows::io::AsHandle;

        let endpoint = format!(
            r"\\.\pipe\skystrike-rawsec-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let pipe = create_secure_pipe_handle(&endpoint, true, 1, 4096).unwrap();
        // Second first-instance creation on the same name MUST fail.
        assert!(create_secure_pipe_handle(&endpoint, true, 1, 4096).is_err());
        // Owner SID verification passes for current user's pipe.
        verify_pipe_server_owner(pipe.as_handle()).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_secure_file_mapping_creates_owner_verified_section() {
        use std::os::windows::io::AsHandle;
        use windows::Win32::System::Memory::FILE_MAP_ALL_ACCESS;

        let name = format!(
            r"Local\SkyStrikeSecureShmTest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let (created, is_new) = create_secure_file_mapping(&name, 4096).unwrap();
        assert!(is_new);
        verify_pipe_server_owner(created.as_handle()).unwrap();

        let (reopened, is_new_second) = create_secure_file_mapping(&name, 4096).unwrap();
        assert!(!is_new_second);
        verify_pipe_server_owner(reopened.as_handle()).unwrap();

        let opened = open_verified_file_mapping(&name, FILE_MAP_ALL_ACCESS.0).unwrap();
        verify_pipe_server_owner(opened.as_handle()).unwrap();
    }

    #[tokio::test]
    async fn handoff_drain_timeout_keeps_isolation_latched_and_budget_is_thread_safe() {
        let iso = HandoffIsolation::new();
        let held = iso.enter().await.unwrap();
        let err = iso
            .begin_handoff_and_drain_timeout(Duration::from_millis(15))
            .await
            .err()
            .expect("should time out while reader is held");
        assert!(matches!(err, SecurityError::HandoffDrainTimeout(_)));
        assert!(
            iso.is_isolated(),
            "isolation must stay latched after timeout"
        );
        assert!(iso.try_enter().is_none());
        drop(held);
        iso.end_handoff();
        assert!(iso.try_enter().is_some());

        // Multi-threaded FrameBudget stress check.
        let budget = FrameBudget::new(4096);
        let mut handles = Vec::new();
        for _ in 0..8 {
            let b = budget.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    if let Ok(mut res) = b.reserve(512) {
                        assert!(b.used() <= b.limit());
                        let _ = res.resize(256);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(budget.used(), 0);
    }
}
