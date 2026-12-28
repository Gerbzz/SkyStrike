//! Pure-Rust clean-room port of OpenSky's `app/on-device.js` (plus the packaged
//! server lifecycle from `app/whisper.js` and verified resumable download contract
//! from `app/download.js` / `app/save-file.js` / `app/certificates.js`).
//!
//! Manages the local Qwen3-VL-2B-Instruct GGUF vision model run via `llama-server`:
//! - Pinned Hugging Face artifact metadata (sizes and SHA-256 digests).
//! - Single-flight, resumable, SHA-256-verified HTTPS downloads with atomic flush+rename.
//! - Packaged `llama-server` process launch from the models directory (relative paths to
//!   avoid Windows code-page failures), Windows-on-ARM translated binary preference,
//!   `0xC000001D` illegal-instruction fallback, secret API path prefix, and `/health` polling.
//! - `OnDevice` coordinator exposing one download at a time, live disk/memory headroom,
//!   throttled progress reporting, cancellation, and guarded server startup.

use std::collections::hash_map::RandomState;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufWriter, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::StreamExt;
use reqwest::header::{CONTENT_LENGTH, RANGE};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Notify;

use crate::VoiceError;

/// Pinned Hugging Face base URL hosting the Qwen3-VL-2B-Instruct GGUF artifacts.
pub const ON_DEVICE_SOURCE_BASE_URL: &str = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/";

/// Logical identifier for the pinned on-device vision-language model.
pub const ON_DEVICE_MODEL_ID: &str = "qwen3-vl-2b";

/// Startup health-check timeout for `llama-server` (120 s, double Whisper's 60 s).
pub const MODEL_SERVER_TIMEOUT_MS: u64 = 120_000;

/// Context window passed to `llama-server`.
pub const MODEL_CTX_SIZE: u32 = 8_192;

/// Parallel slot count passed to `llama-server`.
pub const MODEL_PARALLEL: u32 = 1;

/// Minimum interval between throttled `getting` progress reports.
pub const PROGRESS_THROTTLE_MS: u64 = 250;

/// Per-chunk stall timeout during HTTPS downloads (30 s).
pub const DOWNLOAD_STALL_TIMEOUT_MS: u64 = 30_000;

/// Extra free disk space required beyond remaining download bytes (200 MB decimal).
pub const DOWNLOAD_HEADROOM_BYTES: u64 = 200_000_000;

/// Retry backoff pauses after a transient download failure that made progress.
pub const DOWNLOAD_RETRY_PAUSES_MS: &[u64] = &[1_000, 3_000, 10_000, 30_000];

/// Health-check polling interval while waiting for `llama-server` to become ready.
pub const HEALTH_POLL_INTERVAL_MS: u64 = 50;

/// Grace window to collect a child exit code after a connection failure.
pub const EXIT_CODE_GRACE_MS: u64 = 500;

/// Maximum server launch attempts before giving up.
pub const MAX_SERVER_LAUNCH_ATTEMPTS: usize = 3;

/// Windows `STATUS_ILLEGAL_INSTRUCTION` exit code triggering compatible binary fallback.
pub const ILLEGAL_INSTRUCTION_EXIT_CODE: i32 = 0xC000_001D_u32 as i32;

/// Minimum recommended system memory (GiB, rounded) for the on-device model.
pub const ON_DEVICE_NEEDS_MEMORY_GB: u64 = 8;

/// Base recommended free storage (decimal GB) prior to counting finished model files.
pub const ON_DEVICE_NEEDS_STORAGE_GB: u64 = 3;

/// Pinned primary weights and multimodal projector files for `qwen3-vl-2b`.
pub const ON_DEVICE_MODEL_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        name: "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        size: 1_107_409_952,
        digest: "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    },
    ModelFileSpec {
        name: "mmproj-Qwen3VL-2B-Instruct-F16.gguf",
        size: 819_394_848,
        digest: "c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5",
    },
];

/// Pinned on-device model specification.
pub const ON_DEVICE_MODEL: OnDeviceModelSpec = OnDeviceModelSpec {
    id: ON_DEVICE_MODEL_ID,
    files: ON_DEVICE_MODEL_FILES,
};

/// Combined byte size of all pinned model files (`1_926_804_800` bytes).
pub const ON_DEVICE_TOTAL_BYTES: u64 = 1_107_409_952 + 819_394_848;

/// Boxed `Send` future returned by object-safe async traits in this module.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Specification of a single pinned model file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFileSpec {
    pub name: &'static str,
    pub size: u64,
    /// Lowercase hex SHA-256 digest.
    pub digest: &'static str,
}

impl ModelFileSpec {
    /// Returns the full HTTPS download URL given a base URL prefix.
    pub fn url_from(&self, base_url: &str) -> String {
        format!("{base_url}{}", self.name)
    }

    /// Returns the canonical Hugging Face URL for this file.
    pub fn url(&self) -> String {
        self.url_from(ON_DEVICE_SOURCE_BASE_URL)
    }
}

/// Specification of a multi-file on-device model bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnDeviceModelSpec {
    pub id: &'static str,
    pub files: &'static [ModelFileSpec],
}

impl OnDeviceModelSpec {
    /// Total expected byte size across all files in the model bundle.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }
}

/// Returns the platform-appropriate `llama-server` executable name.
pub fn program(platform: &str) -> &'static str {
    if matches!(platform, "win32" | "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Returns the native ARM64 companion executable name for an x64 Windows binary.
///
/// Matches OpenSky's `forArm`: replaces a trailing `.exe` with `-arm64.exe`.
pub fn for_arm_program(name: &str) -> String {
    if let Some(stem) = name.strip_suffix(".exe") {
        format!("{stem}-arm64.exe")
    } else {
        name.to_string()
    }
}

/// Resolves the current platform string in Node/OpenSky convention (`"win32"`, etc.).
pub fn current_platform() -> &'static str {
    if cfg!(windows) {
        "win32"
    } else if cfg!(target_os = "macos") {
        "darwin"
    } else {
        "linux"
    }
}

/// Lifecycle phase reported by [`OnDevice::state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnDevicePhase {
    #[default]
    Idle,
    Getting,
    Checking,
    Ready,
    Stopped,
    Space,
    Changed,
    Certificate,
    Failed,
}

impl OnDevicePhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Getting => "getting",
            Self::Checking => "checking",
            Self::Ready => "ready",
            Self::Stopped => "stopped",
            Self::Space => "space",
            Self::Changed => "changed",
            Self::Certificate => "certificate",
            Self::Failed => "failed",
        }
    }
}

/// Download failure category matching OpenSky's `DownloadError.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadErrorKind {
    Cancelled,
    Stopped,
    Space,
    Changed,
    Certificate,
    Failed,
}

impl DownloadErrorKind {
    /// Returns whether this error kind is transient by default.
    pub const fn default_passing(self) -> bool {
        matches!(self, Self::Stopped)
    }

    /// Maps a download error kind to the resulting [`OnDevicePhase`].
    ///
    /// Matches OpenSky: `error.kind === "cancelled" ? "idle" : error.kind || "failed"`.
    pub const fn to_phase(self) -> OnDevicePhase {
        match self {
            Self::Cancelled => OnDevicePhase::Idle,
            Self::Stopped => OnDevicePhase::Stopped,
            Self::Space => OnDevicePhase::Space,
            Self::Changed => OnDevicePhase::Changed,
            Self::Certificate => OnDevicePhase::Certificate,
            Self::Failed => OnDevicePhase::Failed,
        }
    }
}

/// Error returned by [`ModelServer`], the verified downloader, and [`OnDevice`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OnDeviceError {
    #[error("The local model isn’t part of this version of Opensky.")]
    Unsupported,
    #[error("The local model is still downloading. Try again soon.")]
    Downloading,
    #[error("The local model isn’t here yet. Download it in Settings.")]
    MissingModel,
    #[error("The local model couldn’t start.")]
    StartFailed,
    #[error("Opensky is closing.")]
    Closing,
    #[error("The server stopped.")]
    ServerStopped,
    #[error("The local model timed out while starting.")]
    Timeout,
    #[error("{program} exited with {code:?}.")]
    ProcessExited { program: String, code: Option<i32> },
    #[error("Failed to spawn {program}: {message}")]
    SpawnFailed { program: String, message: String },
    #[error("Download {kind:?}: {message}")]
    Download {
        kind: DownloadErrorKind,
        passing: bool,
        message: String,
    },
}

impl OnDeviceError {
    pub fn download(kind: DownloadErrorKind, passing: bool, message: impl Into<String>) -> Self {
        Self::Download {
            kind,
            passing,
            message: message.into(),
        }
    }

    pub fn download_default(kind: DownloadErrorKind) -> Self {
        Self::download(
            kind,
            kind.default_passing(),
            format!("Download {}", kind.to_phase().as_str()),
        )
    }

    pub fn download_kind(&self) -> Option<DownloadErrorKind> {
        match self {
            Self::Download { kind, .. } => Some(*kind),
            _ => None,
        }
    }

    pub fn is_passing(&self) -> bool {
        match self {
            Self::Download { passing, .. } => *passing,
            _ => false,
        }
    }

    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout)
    }

    pub fn exit_code(&self) -> Option<i32> {
        match self {
            Self::ProcessExited { code, .. } => *code,
            _ => None,
        }
    }
}

impl From<OnDeviceError> for VoiceError {
    fn from(err: OnDeviceError) -> Self {
        Self::Bridge(err.to_string())
    }
}

/// Hardware requirements snapshot reported alongside [`OnDeviceState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OnDeviceNeeds {
    /// Required system RAM in GiB.
    pub memory: u64,
    /// Remaining installation storage headroom in decimal GB (rounded up to 0.1 GB).
    pub storage: f64,
}

/// Byte accounting of finalized vs partial model files on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnDeviceSaved {
    /// Total bytes across files matching their pinned final size.
    pub finished: u64,
    /// `finished` plus valid `.part` bytes (`bytes <= file.size`).
    pub done: u64,
}

/// Full status snapshot emitted by [`OnDevice::state`] and change callbacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnDeviceState {
    pub supported: bool,
    /// Total system memory rounded to whole GiB (`Math.round(memory / 2^30)`).
    pub memory: u64,
    /// Free disk space on the model folder's volume in decimal GB.
    pub storage: f64,
    pub needs: OnDeviceNeeds,
    pub have: bool,
    pub state: OnDevicePhase,
    pub done: u64,
    pub total: u64,
}

/// Cooperative cancellation signal compatible with async waiters and sync `close()`.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Resolves immediately if already cancelled, or when [`Self::cancel`] is called.
    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

/// Generates a secret localhost API prefix (`"/"` + 32 lowercase hex characters).
///
/// Prevents unrelated web pages from addressing the local `llama-server` port.
pub fn generate_secret_prefix() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut hasher = Sha256::new();

    // `RandomState` is seeded from OS CSPRNG in `std`.
    for _ in 0..2 {
        let state = RandomState::new();
        let mut h = state.build_hasher();
        h.write_u64(SEQ.fetch_add(1, Ordering::Relaxed));
        hasher.update(h.finish().to_le_bytes());
    }

    let now_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    hasher.update(now_nanos.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());

    let digest = hasher.finalize();
    let mut out = String::with_capacity(33);
    out.push('/');
    for byte in &digest[..16] {
        out.push(nibble_hex(byte >> 4));
        out.push(nibble_hex(byte & 0x0F));
    }
    out
}

fn nibble_hex(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'a' + (nibble - 10)) as char,
        _ => unreachable!(),
    }
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(nibble_hex(byte >> 4));
        out.push(nibble_hex(byte & 0x0F));
    }
    out
}

fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let needle = needle_lower.as_bytes();
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Returns true if an error message or TLS code indicates an untrusted certificate.
pub fn is_certificate_refusal(code_or_msg: &str) -> bool {
    const CODES: &[&str] = &[
        "CERT_NOT_YET_VALID",
        "CERT_HAS_EXPIRED",
        "CERT_REVOKED",
        "CERT_UNTRUSTED",
        "CERT_REJECTED",
        "CERT_SIGNATURE_FAILURE",
        "DEPTH_ZERO_SELF_SIGNED_CERT",
        "SELF_SIGNED_CERT_IN_CHAIN",
        "UNABLE_TO_GET_ISSUER_CERT",
        "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
        "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
        "ERR_TLS_CERT_ALTNAME_INVALID",
    ];
    const PHRASES: &[&str] = &[
        "invalid peer certificate",
        "unknownissuer",
        "unknown issuer",
        "certificate verify failed",
        "certificate expired",
        "not valid for name",
        "self-signed certificate",
        "bad certificate",
        "certexpired",
        "certrevoked",
        "invalidcertificate",
    ];
    CODES.iter().any(|code| code_or_msg.contains(code))
        || PHRASES
            .iter()
            .any(|phrase| contains_ascii_case_insensitive(code_or_msg, phrase))
}

/// Returns true when an HTTP status code from a file download is transient.
pub const fn is_transient_http_status(status: u16) -> bool {
    status >= 500 || status == 429
}

/// Returns true if `url` uses the `https:` scheme.
pub fn is_https_url(url: &str) -> bool {
    reqwest::Url::parse(url)
        .map(|parsed| parsed.scheme() == "https")
        .unwrap_or(false)
}

/// Returns the rounded GiB memory value matching `Math.round(bytes / 2 ** 30)`.
pub fn rounded_gib(bytes: u64) -> u64 {
    const GIB: f64 = (1u64 << 30) as f64;
    (bytes as f64 / GIB).round() as u64
}

/// Computes remaining storage headroom in decimal GB matching OpenSky:
/// `Math.ceil((ON_DEVICE_NEEDS_STORAGE_GB * 1e9 - finished) / 1e8) / 10`.
///
/// Partial files receive no credit because they may still fail verification.
pub fn remaining_storage_need_gb(finished_bytes: u64) -> f64 {
    let base = ON_DEVICE_NEEDS_STORAGE_GB as f64 * 1e9;
    let remaining = base - finished_bytes as f64;
    (remaining / 1e8).ceil() / 10.0
}

/// Returns total physical RAM in bytes on the current host, or `0` if unavailable.
pub fn system_total_memory_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            ..Default::default()
        };
        // SAFETY: `status` is properly initialized with its exact struct byte length
        // and remains valid for the synchronous kernel32 call.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 { status.ull_total_phys } else { 0 }
    }
    #[cfg(all(not(windows), target_os = "linux"))]
    {
        let Ok(meminfo) = fs::read_to_string("/proc/meminfo") else {
            return 0;
        };
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let mut parts = rest.split_whitespace();
                if let Some(kb_str) = parts.next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }
    #[cfg(all(not(windows), not(target_os = "linux")))]
    {
        0
    }
}

/// Returns free available bytes on the volume containing `existing_dir`, or `None` on failure.
pub fn volume_free_bytes(existing_dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                lp_directory_name: *const u16,
                lp_free_bytes_available_to_caller: *mut u64,
                lp_total_number_of_bytes: *mut u64,
                lp_total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }

        let wide: Vec<u16> = existing_dir
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_available: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        // SAFETY: `wide` is NUL-terminated UTF-16 and all output pointers reference
        // valid stack `u64` locals for the duration of the call.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_available,
                &mut total_bytes,
                &mut total_free,
            )
        };
        (ok != 0).then_some(free_available)
    }
    #[cfg(not(windows))]
    {
        let _ = existing_dir;
        None
    }
}

fn nearest_existing_dir_ref(mut dir: &Path) -> &Path {
    while !dir.exists() {
        match dir.parent() {
            Some(parent) if parent != dir => dir = parent,
            _ => break,
        }
    }
    dir
}

/// Walks upward from `folder` until an existing ancestor is found.
pub fn nearest_existing_dir(folder: &Path) -> PathBuf {
    nearest_existing_dir_ref(folder).to_path_buf()
}

/// Flushes file contents to stable storage before atomic rename, ignoring
/// filesystems that do not support `fsync` (matching OpenSky's `save-file.js`).
pub fn flush_file_best_effort(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    match file.sync_all() {
        Ok(()) => Ok(()),
        Err(err) if is_fsync_unsupported(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

fn is_fsync_unsupported(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    match err.raw_os_error() {
        #[cfg(windows)]
        Some(1 | 5 | 50 | 87) => true, // INVALID_FUNCTION, ACCESS_DENIED (some net shares), NOT_SUPPORTED, INVALID_PARAMETER
        #[cfg(not(windows))]
        Some(22 | 38 | 45 | 95 | 1) => true, // EINVAL, ENOSYS, EOPNOTSUPP/ENOTSUP, EPERM
        _ => false,
    }
}

fn is_enospc(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    match err.raw_os_error() {
        #[cfg(windows)]
        Some(39 | 112) => true, // ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL
        #[cfg(not(windows))]
        Some(28) => true, // ENOSPC
        _ => false,
    }
}

/// Trait for querying available disk space (injectable for deterministic tests).
pub trait SpaceProbe: Send + Sync {
    /// Returns free bytes available to the caller for `path` (or `None` on failure).
    fn free_bytes(&self, path: &Path) -> Option<u64>;
}

/// OS-backed [`SpaceProbe`].
#[derive(Debug, Default)]
pub struct OsSpaceProbe;

impl SpaceProbe for OsSpaceProbe {
    fn free_bytes(&self, path: &Path) -> Option<u64> {
        volume_free_bytes(nearest_existing_dir_ref(path))
    }
}

/// Trait abstracting the packaged `llama-server` lifecycle.
pub trait OnDeviceServer: Send + Sync {
    /// Returns true if the packaged model server executable is present on disk.
    fn available(&self) -> bool;
    /// Ensures the server is running and verified healthy, returning its base URL.
    fn start(&self) -> BoxFuture<'_, Result<String, OnDeviceError>>;
    /// Marks the server closed and terminates any running child process.
    fn close(&self);
}

/// Configuration for [`ModelServer`].
#[derive(Debug, Clone)]
pub struct ModelServerConfig {
    /// Directory containing packaged `llama-server` binaries.
    pub dir: PathBuf,
    /// Directory containing downloaded model files (used as child `cwd`).
    pub models_dir: PathBuf,
    /// Target platform name (`"win32"`, `"darwin"`, `"linux"`).
    pub platform: String,
    /// Startup `/health` verification timeout.
    pub timeout: Duration,
    /// True when Windows on ARM is running an x64 build under emulation.
    pub translated: bool,
    /// Ordered candidate executable names.
    pub programs: Vec<String>,
}

impl ModelServerConfig {
    pub fn new(dir: impl Into<PathBuf>, models_dir: impl Into<PathBuf>) -> Self {
        Self::with_options(dir, models_dir, current_platform(), false, None)
    }

    pub fn with_options(
        dir: impl Into<PathBuf>,
        models_dir: impl Into<PathBuf>,
        platform: &str,
        translated: bool,
        timeout: Option<Duration>,
    ) -> Self {
        let dir = dir.into();
        let models_dir = models_dir.into();
        let primary = program(platform).to_string();
        let programs = if translated {
            let arm_name = for_arm_program(&primary);
            if arm_name != primary && dir.join(&arm_name).exists() {
                vec![arm_name, primary]
            } else {
                vec![primary]
            }
        } else {
            vec![primary]
        };
        Self {
            dir,
            models_dir,
            platform: platform.to_string(),
            timeout: timeout.unwrap_or(Duration::from_millis(MODEL_SERVER_TIMEOUT_MS)),
            translated,
            programs,
        }
    }
}

struct RunningChild {
    child: Child,
    stdin: Option<ChildStdin>,
}

struct ServerInner {
    programs: Vec<String>,
    url: Option<String>,
    closed: bool,
    starting: bool,
    start_notify: Arc<Notify>,
    child: Option<RunningChild>,
    active_cancel: Option<CancelSignal>,
}

/// Packaged `llama-server` process manager mirroring OpenSky's `ModelServer`
/// (and its inherited `PackagedServer` launch/health/fallback machinery).
pub struct ModelServer {
    pub dir: PathBuf,
    pub models_dir: PathBuf,
    pub platform: String,
    pub timeout: Duration,
    pub translated: bool,
    inner: Mutex<ServerInner>,
    client: reqwest::Client,
}

impl ModelServer {
    pub fn new(dir: impl Into<PathBuf>, models_dir: impl Into<PathBuf>) -> Self {
        Self::from_config(ModelServerConfig::new(dir, models_dir))
    }

    pub fn with_options(
        dir: impl Into<PathBuf>,
        models_dir: impl Into<PathBuf>,
        platform: &str,
        translated: bool,
        timeout: Option<Duration>,
    ) -> Self {
        Self::from_config(ModelServerConfig::with_options(
            dir, models_dir, platform, translated, timeout,
        ))
    }

    pub fn from_config(config: ModelServerConfig) -> Self {
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .build()
            .unwrap_or_default();
        Self {
            dir: config.dir,
            models_dir: config.models_dir,
            platform: config.platform,
            timeout: config.timeout,
            translated: config.translated,
            inner: Mutex::new(ServerInner {
                programs: config.programs,
                url: None,
                closed: false,
                starting: false,
                start_notify: Arc::new(Notify::new()),
                child: None,
                active_cancel: None,
            }),
            client,
        }
    }

    /// Returns the ordered list of candidate executable names.
    pub fn programs(&self) -> Vec<String> {
        self.inner
            .lock()
            .map(|inner| inner.programs.clone())
            .unwrap_or_default()
    }

    /// Returns true if the primary executable exists in `self.dir`.
    ///
    /// Matches OpenSky `ModelServer.available()`: checks `this.programs[0]`.
    pub fn available(&self) -> bool {
        let Some(first) = self
            .inner
            .lock()
            .ok()
            .and_then(|i| i.programs.first().cloned())
        else {
            return false;
        };
        self.dir.join(first).exists()
    }

    /// Working directory for `llama-server`.
    ///
    /// Running from the models folder keeps `--model` and `--mmproj` paths relative,
    /// avoiding characters outside the Windows ANSI code page.
    pub fn folder(&self) -> &Path {
        &self.models_dir
    }

    /// Builds the exact command-line arguments passed to `llama-server`.
    pub fn args(&self, port: u16, prefix: &str) -> Vec<String> {
        vec![
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--api-prefix".to_string(),
            prefix.to_string(),
            "--model".to_string(),
            ON_DEVICE_MODEL.files[0].name.to_string(),
            "--mmproj".to_string(),
            ON_DEVICE_MODEL.files[1].name.to_string(),
            "--ctx-size".to_string(),
            MODEL_CTX_SIZE.to_string(),
            "--parallel".to_string(),
            MODEL_PARALLEL.to_string(),
            "--offline".to_string(),
            "--no-webui".to_string(),
            "--jinja".to_string(),
        ]
    }

    /// Warm-up hook (intentional no-op matching `ModelServer.warm()`).
    pub async fn warm(&self, _url: &str) -> Result<(), OnDeviceError> {
        Ok(())
    }

    /// Allocates an ephemeral loopback port on `127.0.0.1`.
    pub fn free_port() -> io::Result<u16> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        drop(listener);
        Ok(port)
    }

    /// Starts (or returns the already-verified URL of) `llama-server` with single-flight coalescing.
    pub async fn start(&self) -> Result<String, OnDeviceError> {
        let notify = loop {
            let wait_notified = {
                let mut inner = self.inner.lock().map_err(|_| OnDeviceError::Closing)?;
                if inner.closed {
                    return Err(OnDeviceError::Closing);
                }
                if let Some(url) = inner.url.clone() {
                    return Ok(url);
                }
                if inner.starting {
                    let mut notified = Box::pin(Arc::clone(&inner.start_notify).notified_owned());
                    notified.as_mut().enable();
                    Some(notified)
                } else {
                    inner.starting = true;
                    break Arc::clone(&inner.start_notify);
                }
            };
            if let Some(notified) = wait_notified {
                notified.await;
            }
        };

        let result = self.launch().await;
        if let Ok(mut inner) = self.inner.lock() {
            inner.starting = false;
            notify.notify_waiters();
        } else {
            notify.notify_waiters();
        }
        result
    }

    async fn launch(&self) -> Result<String, OnDeviceError> {
        let mut last_failure: Option<OnDeviceError> = None;

        for _attempt in 0..MAX_SERVER_LAUNCH_ATTEMPTS {
            let program_name = {
                let inner = self.inner.lock().map_err(|_| OnDeviceError::Closing)?;
                if inner.closed {
                    return Err(OnDeviceError::Closing);
                }
                let Some(first) = inner.programs.first().cloned() else {
                    return Err(OnDeviceError::Unsupported);
                };
                first
            };

            match self.open(&program_name).await {
                Ok(url) => return Ok(url),
                Err(error) => {
                    let is_timeout = error.is_timeout();
                    let illegal_instruction =
                        error.exit_code() == Some(ILLEGAL_INSTRUCTION_EXIT_CODE);
                    last_failure = Some(error);

                    if is_timeout {
                        break;
                    }
                    if illegal_instruction
                        && let Ok(mut inner) = self.inner.lock()
                        && inner.programs.len() > 1
                    {
                        inner.programs.remove(0);
                    }
                }
            }
        }

        Err(last_failure.unwrap_or(OnDeviceError::Closing))
    }

    async fn open(&self, program_name: &str) -> Result<String, OnDeviceError> {
        let port = Self::free_port().map_err(|err| OnDeviceError::SpawnFailed {
            program: program_name.to_string(),
            message: err.to_string(),
        })?;

        let prefix = generate_secret_prefix();
        let url = format!("http://127.0.0.1:{port}{prefix}");
        let exe_path = self.dir.join(program_name);

        let mut cmd = Command::new(&exe_path);
        cmd.args(self.args(port, &prefix))
            .current_dir(self.folder())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let cancel = CancelSignal::new();
        let mut child = {
            let inner = self.inner.lock().map_err(|_| OnDeviceError::Closing)?;
            if inner.closed {
                return Err(OnDeviceError::Closing);
            }
            drop(inner);
            cmd.spawn().map_err(|err| OnDeviceError::SpawnFailed {
                program: program_name.to_string(),
                message: err.to_string(),
            })?
        };
        let stdin = child.stdin.take();

        {
            let mut inner = self.inner.lock().map_err(|_| OnDeviceError::Closing)?;
            if inner.closed {
                drop(stdin);
                let _ = child.start_kill();
                return Err(OnDeviceError::Closing);
            }
            inner.active_cancel = Some(cancel.clone());
            inner.child = Some(RunningChild { child, stdin });
        }

        let check_result = self
            .check_health_with_exit_watch(program_name, &url, &cancel)
            .await;
        if let Err(err) = check_result {
            let mut cause = err;
            let mut running = {
                let mut inner = self.inner.lock().ok();
                inner.as_mut().and_then(|i| {
                    if i.url.is_none() {
                        i.active_cancel = None;
                        i.child.take()
                    } else {
                        None
                    }
                })
            };

            if let Some(ref mut proc_handle) = running {
                if !cause.is_timeout() {
                    let grace = Duration::from_millis(EXIT_CODE_GRACE_MS);
                    if let Ok(Ok(status)) =
                        tokio::time::timeout(grace, proc_handle.child.wait()).await
                    {
                        cause = OnDeviceError::ProcessExited {
                            program: program_name.to_string(),
                            code: status.code(),
                        };
                    }
                }
                drop(proc_handle.stdin.take());
                let _ = proc_handle.child.start_kill();
            }
            cancel.cancel();
            return Err(cause);
        }

        // Verify the child was not closed or replaced while warming up.
        let mut inner = self.inner.lock().map_err(|_| OnDeviceError::Closing)?;
        if inner.closed || inner.child.is_none() {
            return Err(OnDeviceError::ServerStopped);
        }
        inner.url = Some(url.clone());
        Ok(url)
    }

    async fn check_health_with_exit_watch(
        &self,
        program_name: &str,
        url: &str,
        cancel: &CancelSignal,
    ) -> Result<(), OnDeviceError> {
        #[derive(Deserialize)]
        struct HealthStatus {
            status: Option<String>,
        }

        let deadline = Instant::now() + self.timeout;
        let health_url = format!("{url}/health");

        loop {
            if cancel.is_cancelled() {
                return Err(OnDeviceError::Closing);
            }
            if Instant::now() >= deadline {
                return Err(OnDeviceError::Timeout);
            }

            // Check if the child already exited unexpectedly.
            if let Ok(mut inner) = self.inner.lock() {
                if inner.closed {
                    return Err(OnDeviceError::Closing);
                }
                if let Some(running) = inner.child.as_mut()
                    && let Ok(Some(status)) = running.child.try_wait()
                {
                    inner.child = None;
                    inner.url = None;
                    return Err(OnDeviceError::ProcessExited {
                        program: program_name.to_string(),
                        code: status.code(),
                    });
                }
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            let req_future = self.client.get(&health_url).send();
            let ok = tokio::select! {
                _ = cancel.cancelled() => return Err(OnDeviceError::Closing),
                _ = tokio::time::sleep(remaining) => return Err(OnDeviceError::Timeout),
                res = req_future => {
                    match res {
                        Ok(resp) if resp.status().is_success() => resp
                            .json::<HealthStatus>()
                            .await
                            .ok()
                            .is_some_and(|v| v.status.as_deref() == Some("ok")),
                        _ => false,
                    }
                }
            };

            if ok {
                self.warm(url).await?;
                return Ok(());
            }

            let remaining = deadline.saturating_duration_since(Instant::now());
            let sleep_dur = remaining.min(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
            tokio::select! {
                _ = cancel.cancelled() => return Err(OnDeviceError::Closing),
                _ = tokio::time::sleep(sleep_dur) => {}
            }
        }
    }

    /// Marks the server closed, drops the child's stdin pipe, and kills the child process.
    pub fn close(&self) {
        let (running, cancel, notify) = match self.inner.lock() {
            Ok(mut inner) => {
                inner.closed = true;
                inner.url = None;
                (
                    inner.child.take(),
                    inner.active_cancel.take(),
                    Arc::clone(&inner.start_notify),
                )
            }
            Err(_) => return,
        };
        if let Some(c) = cancel {
            c.cancel();
        }
        if let Some(mut proc_handle) = running {
            drop(proc_handle.stdin.take());
            let _ = proc_handle.child.start_kill();
        }
        notify.notify_waiters();
    }
}

impl OnDeviceServer for ModelServer {
    fn available(&self) -> bool {
        Self::available(self)
    }

    fn start(&self) -> BoxFuture<'_, Result<String, OnDeviceError>> {
        Box::pin(Self::start(self))
    }

    fn close(&self) {
        Self::close(self);
    }
}

impl Drop for ModelServer {
    fn drop(&mut self) {
        self.close();
    }
}

/// One streamed chunk source returned by [`DownloadTransport::open`].
pub struct DownloadResponse {
    /// Final resolved URL after any redirects (must remain `https:`).
    pub url: String,
    /// HTTP status code (`200` full body, `206` ranged continuation).
    pub status: u16,
    /// Optional `Content-Length` hint.
    pub content_length: Option<u64>,
    /// Asynchronous stream of payload chunks.
    pub body: Pin<Box<dyn futures_util::Stream<Item = Result<Vec<u8>, OnDeviceError>> + Send>>,
}

/// Injectable HTTPS download transport for production (`reqwest`) and tests.
pub trait DownloadTransport: Send + Sync {
    fn open(
        &self,
        url: String,
        range_start: Option<u64>,
        cancel: CancelSignal,
    ) -> BoxFuture<'_, Result<DownloadResponse, OnDeviceError>>;
}

/// Default `reqwest`-backed HTTPS download transport.
#[derive(Debug, Clone)]
pub struct ReqwestDownloadTransport {
    client: reqwest::Client,
}

impl ReqwestDownloadTransport {
    pub fn new() -> Self {
        let client = reqwest::Client::builder().build().unwrap_or_default();
        Self { client }
    }
}

impl Default for ReqwestDownloadTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadTransport for ReqwestDownloadTransport {
    fn open(
        &self,
        url: String,
        range_start: Option<u64>,
        cancel: CancelSignal,
    ) -> BoxFuture<'_, Result<DownloadResponse, OnDeviceError>> {
        let client = self.client.clone();
        Box::pin(async move {
            if cancel.is_cancelled() {
                return Err(OnDeviceError::download_default(
                    DownloadErrorKind::Cancelled,
                ));
            }
            let mut req = client.get(&url);
            if let Some(offset) = range_start.filter(|&o| o > 0) {
                req = req.header(RANGE, format!("bytes={offset}-"));
            }
            let response = tokio::select! {
                _ = cancel.cancelled() => {
                    return Err(OnDeviceError::download_default(DownloadErrorKind::Cancelled));
                }
                res = req.send() => res.map_err(|err| classify_reqwest_error(&err))?,
            };
            let final_url = response.url().to_string();
            let status = response.status().as_u16();
            let content_length = response
                .headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());

            let stream = response.bytes_stream().map(|item| match item {
                Ok(bytes) => Ok(bytes.to_vec()),
                Err(err) => Err(classify_reqwest_error(&err)),
            });
            Ok(DownloadResponse {
                url: final_url,
                status,
                content_length,
                body: Box::pin(stream),
            })
        })
    }
}

fn classify_reqwest_error(err: &reqwest::Error) -> OnDeviceError {
    let msg = err.to_string();
    if is_certificate_refusal(&msg) {
        return OnDeviceError::download(DownloadErrorKind::Certificate, false, msg);
    }
    OnDeviceError::download(DownloadErrorKind::Stopped, true, msg)
}

/// Download policy knobs matching OpenSky's `download.js`.
#[derive(Debug, Clone)]
pub struct DownloadPolicy {
    pub retry_pauses_ms: Vec<u64>,
    pub stall_timeout: Duration,
    pub headroom_bytes: u64,
}

impl Default for DownloadPolicy {
    fn default() -> Self {
        Self {
            retry_pauses_ms: DOWNLOAD_RETRY_PAUSES_MS.to_vec(),
            stall_timeout: Duration::from_millis(DOWNLOAD_STALL_TIMEOUT_MS),
            headroom_bytes: DOWNLOAD_HEADROOM_BYTES,
        }
    }
}

/// Downloads, resumes, SHA-256-verifies, flushes, and atomically installs one pinned file.
#[allow(clippy::too_many_arguments)]
pub async fn download_verified_file(
    url: &str,
    expected_size: u64,
    expected_sha256: &str,
    dest: &Path,
    transport: &dyn DownloadTransport,
    space_probe: &dyn SpaceProbe,
    policy: &DownloadPolicy,
    cancel: &CancelSignal,
    mut progress: impl FnMut(u64, u64) + Send,
) -> Result<(), OnDeviceError> {
    let part_path = part_file_path(dest);
    let saved_part = || file_len_or_zero(&part_path);

    let mut from = saved_part();
    let mut arrived = false;
    let mut tries = 0usize;

    loop {
        match download_attempt(
            url,
            expected_size,
            expected_sha256,
            dest,
            &part_path,
            transport,
            space_probe,
            policy,
            cancel,
            &mut progress,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(err) => {
                let now = saved_part();
                arrived = arrived || now > from;
                // A connection that brings next to nothing does not count as working.
                if now.saturating_sub(from) > expected_size / 1000 {
                    from = now;
                    tries = 0;
                }
                if !err.is_passing() || !arrived || tries >= policy.retry_pauses_ms.len() {
                    return Err(err);
                }
            }
        }

        let pause = Duration::from_millis(policy.retry_pauses_ms[tries]);
        tries += 1;
        tokio::select! {
            _ = cancel.cancelled() => {
                return Err(OnDeviceError::download_default(DownloadErrorKind::Cancelled));
            }
            _ = tokio::time::sleep(pause) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_attempt(
    url: &str,
    expected_size: u64,
    expected_sha256: &str,
    dest: &Path,
    part_path: &Path,
    transport: &dyn DownloadTransport,
    space_probe: &dyn SpaceProbe,
    policy: &DownloadPolicy,
    cancel: &CancelSignal,
    progress: &mut (impl FnMut(u64, u64) + Send),
) -> Result<(), OnDeviceError> {
    if cancel.is_cancelled() {
        return Err(OnDeviceError::download_default(
            DownloadErrorKind::Cancelled,
        ));
    }
    if !is_https_url(url) {
        return Err(OnDeviceError::download(
            DownloadErrorKind::Failed,
            false,
            "Model downloads require HTTPS.",
        ));
    }

    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|err| {
        let kind = if is_enospc(&err) {
            DownloadErrorKind::Space
        } else {
            DownloadErrorKind::Failed
        };
        OnDeviceError::download(kind, false, err.to_string())
    })?;

    if fs::metadata(dest).is_ok_and(|meta| meta.len() == expected_size) {
        progress(expected_size, expected_size);
        return Ok(());
    }

    let mut have = file_len_or_zero(part_path);
    if have > expected_size {
        let _ = fs::remove_file(part_path);
        have = 0;
    }

    let needed = expected_size
        .saturating_sub(have)
        .saturating_add(policy.headroom_bytes);
    if let Some(free) = space_probe.free_bytes(parent)
        && free < needed
    {
        return Err(OnDeviceError::download_default(DownloadErrorKind::Space));
    }

    let mut inline_hasher: Option<Sha256> = None;

    if have < expected_size {
        let mut response = transport
            .open(url.to_string(), (have > 0).then_some(have), cancel.clone())
            .await?;

        if cancel.is_cancelled() {
            return Err(OnDeviceError::download_default(
                DownloadErrorKind::Cancelled,
            ));
        }

        let effective_url = if response.url.is_empty() {
            url
        } else {
            &response.url
        };
        if !is_https_url(effective_url) {
            return Err(OnDeviceError::download(
                DownloadErrorKind::Failed,
                false,
                "Redirected download URL is not HTTPS.",
            ));
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .map_err(|err| {
                let kind = if is_enospc(&err) {
                    DownloadErrorKind::Space
                } else {
                    DownloadErrorKind::Stopped
                };
                OnDeviceError::download(kind, kind == DownloadErrorKind::Stopped, err.to_string())
            })?;

        if have > 0 && response.status == 200 {
            drop(file);
            file = OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(part_path)
                .map_err(|err| {
                    OnDeviceError::download(DownloadErrorKind::Failed, false, err.to_string())
                })?;
            have = 0;
        } else if response.status != if have > 0 { 206 } else { 200 } {
            let passing = is_transient_http_status(response.status);
            return Err(OnDeviceError::download(
                DownloadErrorKind::Failed,
                passing,
                format!("HTTP {}", response.status),
            ));
        }

        if have == 0 {
            inline_hasher = Some(Sha256::new());
        }

        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        progress(have, expected_size);

        let stream_result: Result<(), OnDeviceError> = async {
            loop {
                let next_chunk = tokio::select! {
                    _ = cancel.cancelled() => {
                        return Err(OnDeviceError::download_default(DownloadErrorKind::Cancelled));
                    }
                    _ = tokio::time::sleep(policy.stall_timeout) => {
                        return Err(OnDeviceError::download(
                            DownloadErrorKind::Stopped,
                            true,
                            "Download stalled.",
                        ));
                    }
                    chunk = response.body.next() => chunk,
                };

                let Some(chunk_res) = next_chunk else {
                    break;
                };
                let chunk = chunk_res?;
                if cancel.is_cancelled() {
                    return Err(OnDeviceError::download_default(
                        DownloadErrorKind::Cancelled,
                    ));
                }

                have = have.saturating_add(chunk.len() as u64);
                if have > expected_size {
                    return Err(OnDeviceError::download(
                        DownloadErrorKind::Changed,
                        false,
                        "Received more bytes than expected.",
                    ));
                }

                if let Err(err) = writer.write_all(&chunk) {
                    let kind = if is_enospc(&err) {
                        DownloadErrorKind::Space
                    } else {
                        DownloadErrorKind::Stopped
                    };
                    return Err(OnDeviceError::download(
                        kind,
                        kind == DownloadErrorKind::Stopped,
                        err.to_string(),
                    ));
                }
                if let Some(hasher) = inline_hasher.as_mut() {
                    hasher.update(&chunk);
                }
                progress(have, expected_size);
            }
            if let Err(err) = writer.flush() {
                let kind = if is_enospc(&err) {
                    DownloadErrorKind::Space
                } else {
                    DownloadErrorKind::Stopped
                };
                return Err(OnDeviceError::download(
                    kind,
                    kind == DownloadErrorKind::Stopped,
                    err.to_string(),
                ));
            }
            Ok(())
        }
        .await;

        let _ = writer.flush();
        drop(writer);

        // An overlong response is corrupt even if a previous chunk ended at expected_size.
        if have > expected_size {
            let _ = fs::remove_file(part_path);
        }

        if let Err(err) = stream_result {
            if cancel.is_cancelled() {
                return Err(OnDeviceError::download_default(
                    DownloadErrorKind::Cancelled,
                ));
            }
            return Err(err);
        }

        if cancel.is_cancelled() {
            return Err(OnDeviceError::download_default(
                DownloadErrorKind::Cancelled,
            ));
        }
        if have < expected_size {
            return Err(OnDeviceError::download_default(DownloadErrorKind::Stopped));
        }
    } else {
        progress(expected_size, expected_size);
    }

    // Verify SHA-256 digest before promoting `.part` to its final name.
    let actual_digest = match inline_hasher {
        Some(hasher) => hex_encode_lower(&hasher.finalize()),
        None => hash_file_sha256_cancellable(part_path, cancel)?,
    };
    if cancel.is_cancelled() {
        return Err(OnDeviceError::download_default(
            DownloadErrorKind::Cancelled,
        ));
    }
    if !actual_digest.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(part_path);
        return Err(OnDeviceError::download(
            DownloadErrorKind::Changed,
            false,
            "Downloaded file checksum mismatch.",
        ));
    }

    flush_file_best_effort(part_path).map_err(|err| {
        let kind = if is_enospc(&err) {
            DownloadErrorKind::Space
        } else {
            DownloadErrorKind::Failed
        };
        OnDeviceError::download(kind, false, err.to_string())
    })?;

    fs::rename(part_path, dest).map_err(|err| {
        let kind = if is_enospc(&err) {
            DownloadErrorKind::Space
        } else {
            DownloadErrorKind::Failed
        };
        OnDeviceError::download(kind, false, err.to_string())
    })?;

    Ok(())
}

fn hash_file_sha256_cancellable(
    path: &Path,
    cancel: &CancelSignal,
) -> Result<String, OnDeviceError> {
    let mut reader = File::open(path).map_err(|err| {
        OnDeviceError::download(DownloadErrorKind::Failed, false, err.to_string())
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        if cancel.is_cancelled() {
            return Err(OnDeviceError::download_default(
                DownloadErrorKind::Cancelled,
            ));
        }
        let read = reader.read(&mut buf).map_err(|err| {
            OnDeviceError::download(DownloadErrorKind::Failed, false, err.to_string())
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex_encode_lower(&hasher.finalize()))
}

fn part_file_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

fn file_len_or_zero(path: &Path) -> u64 {
    fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

/// Configuration for [`OnDevice`].
pub struct OnDeviceConfig {
    /// Directory containing the packaged `llama-server` executable.
    pub programs: PathBuf,
    /// Directory storing downloaded GGUF model files.
    pub folder: PathBuf,
    /// Override host total memory in bytes (`None` queries the OS).
    pub memory_bytes: Option<u64>,
    /// True when Windows on ARM is running the x64 build under emulation.
    pub translated: bool,
    /// Override platform name (`None` detects current OS).
    pub platform: Option<String>,
    /// Model specification (defaults to [`ON_DEVICE_MODEL`]).
    pub model: OnDeviceModelSpec,
    /// Base URL prefix for downloads (defaults to [`ON_DEVICE_SOURCE_BASE_URL`]).
    pub source_base_url: String,
    /// Download retry/stall/headroom policy.
    pub download_policy: DownloadPolicy,
    /// Minimum spacing between throttled `getting` state notifications.
    pub progress_throttle: Duration,
    /// Optional callback fired whenever state transitions or progress updates.
    pub on_change: Option<Arc<dyn Fn(OnDeviceState) + Send + Sync>>,
    /// Optional custom server implementation (defaults to [`ModelServer`]).
    pub server: Option<Arc<dyn OnDeviceServer>>,
    /// Optional custom HTTP transport (defaults to [`ReqwestDownloadTransport`]).
    pub transport: Option<Arc<dyn DownloadTransport>>,
    /// Optional custom free-space probe (defaults to [`OsSpaceProbe`]).
    pub space_probe: Option<Arc<dyn SpaceProbe>>,
}

impl OnDeviceConfig {
    pub fn new(programs: impl Into<PathBuf>, folder: impl Into<PathBuf>) -> Self {
        Self {
            programs: programs.into(),
            folder: folder.into(),
            memory_bytes: None,
            translated: false,
            platform: None,
            model: ON_DEVICE_MODEL,
            source_base_url: ON_DEVICE_SOURCE_BASE_URL.to_string(),
            download_policy: DownloadPolicy::default(),
            progress_throttle: Duration::from_millis(PROGRESS_THROTTLE_MS),
            on_change: None,
            server: None,
            transport: None,
            space_probe: None,
        }
    }
}

struct CoordinatorInner {
    phase: OnDevicePhase,
    job_active: bool,
    done: u64,
    cancel: Option<CancelSignal>,
    done_notify: Arc<Notify>,
}

/// One-download-at-a-time coordinator and status source for the local Qwen3-VL-2B model.
///
/// Mirrors OpenSky's `OnDevice` class.
#[derive(Clone)]
pub struct OnDevice {
    folder: PathBuf,
    memory_bytes: u64,
    model: OnDeviceModelSpec,
    total_bytes: u64,
    source_base_url: String,
    download_policy: DownloadPolicy,
    progress_throttle: Duration,
    on_change: Option<Arc<dyn Fn(OnDeviceState) + Send + Sync>>,
    server: Arc<dyn OnDeviceServer>,
    transport: Arc<dyn DownloadTransport>,
    space_probe: Arc<dyn SpaceProbe>,
    inner: Arc<Mutex<CoordinatorInner>>,
}

impl OnDevice {
    pub fn new(config: OnDeviceConfig) -> Self {
        let platform = config.platform.as_deref().unwrap_or(current_platform());
        let server = config.server.unwrap_or_else(|| {
            Arc::new(ModelServer::with_options(
                config.programs,
                config.folder.clone(),
                platform,
                config.translated,
                None,
            ))
        });
        let transport = config
            .transport
            .unwrap_or_else(|| Arc::new(ReqwestDownloadTransport::new()));
        let space_probe = config.space_probe.unwrap_or_else(|| Arc::new(OsSpaceProbe));
        let memory_bytes = config
            .memory_bytes
            .unwrap_or_else(system_total_memory_bytes);
        let total_bytes = config.model.total_bytes();

        Self {
            folder: config.folder,
            memory_bytes,
            model: config.model,
            total_bytes,
            source_base_url: config.source_base_url,
            download_policy: config.download_policy,
            progress_throttle: config.progress_throttle,
            on_change: config.on_change,
            server,
            transport,
            space_probe,
            inner: Arc::new(Mutex::new(CoordinatorInner {
                phase: OnDevicePhase::Idle,
                job_active: false,
                done: 0,
                cancel: None,
                done_notify: Arc::new(Notify::new()),
            })),
        }
    }

    /// Returns the full destination path for a model file name.
    pub fn file(&self, name: &str) -> PathBuf {
        self.folder.join(name)
    }

    /// Returns the on-disk byte size for a file in the models folder, or `0` if absent.
    pub fn size(&self, name: &str) -> u64 {
        file_len_or_zero(&self.file(name))
    }

    /// Accounts finalized and valid `.part` bytes across all files in the model bundle.
    pub fn saved(&self) -> OnDeviceSaved {
        let mut finished = 0u64;
        let mut partial = 0u64;
        let mut path = PathBuf::with_capacity(self.folder.as_os_str().len() + 64);
        for file in self.model.files {
            path.as_mut_os_string().clear();
            path.push(&self.folder);
            path.push(file.name);
            if file_len_or_zero(&path) == file.size {
                finished = finished.saturating_add(file.size);
            } else {
                path.as_mut_os_string().push(".part");
                let bytes = file_len_or_zero(&path);
                if bytes <= file.size {
                    partial = partial.saturating_add(bytes);
                }
            }
        }
        OnDeviceSaved {
            finished,
            done: finished.saturating_add(partial),
        }
    }

    /// Returns true when every pinned model file is present at its exact final size.
    pub fn complete(&self) -> bool {
        let mut finished = 0u64;
        let mut path = PathBuf::with_capacity(self.folder.as_os_str().len() + 64);
        for file in self.model.files {
            path.as_mut_os_string().clear();
            path.push(&self.folder);
            path.push(file.name);
            if file_len_or_zero(&path) != file.size {
                return false;
            }
            finished = finished.saturating_add(file.size);
        }
        finished == self.total_bytes
    }

    /// Returns free disk space on the model folder's volume in decimal GB, or `0.0` on failure.
    pub fn free(&self) -> f64 {
        let dir = nearest_existing_dir_ref(&self.folder);
        self.space_probe
            .free_bytes(dir)
            .map(|bytes| bytes as f64 / 1e9)
            .unwrap_or(0.0)
    }

    /// Returns true if a download task is currently in flight.
    pub fn is_downloading(&self) -> bool {
        self.inner
            .lock()
            .map(|inner| inner.job_active)
            .unwrap_or(false)
    }

    /// Returns the current [`OnDeviceState`] snapshot.
    pub fn state(&self) -> OnDeviceState {
        let saved = self.saved();
        let ready = saved.finished == self.total_bytes;
        let storage = remaining_storage_need_gb(saved.finished);
        let (job_active, phase, active_done) = self
            .inner
            .lock()
            .map(|inner| (inner.job_active, inner.phase, inner.done))
            .unwrap_or((false, OnDevicePhase::Idle, saved.done));

        let state = if ready {
            OnDevicePhase::Ready
        } else if phase == OnDevicePhase::Ready {
            OnDevicePhase::Idle
        } else {
            phase
        };

        OnDeviceState {
            supported: self.server.available(),
            memory: rounded_gib(self.memory_bytes),
            storage: self.free(),
            needs: OnDeviceNeeds {
                memory: ON_DEVICE_NEEDS_MEMORY_GB,
                storage,
            },
            have: ready || job_active,
            state,
            done: if job_active { active_done } else { saved.done },
            total: self.total_bytes,
        }
    }

    fn report(&self, phase: OnDevicePhase) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.phase = phase;
        }
        if let Some(cb) = &self.on_change {
            cb(self.state());
        }
    }

    /// Starts downloading any missing model files if no download is running and the model
    /// is not already complete. Returns `None` when skipped.
    pub fn download(&self) -> Option<tokio::task::JoinHandle<OnDevicePhase>> {
        let saved = self.saved();
        if saved.finished == self.total_bytes {
            return None;
        }

        let cancel = CancelSignal::new();
        {
            let mut inner = self.inner.lock().ok()?;
            if inner.job_active {
                return None;
            }
            inner.job_active = true;
            inner.done = saved.done;
            inner.phase = OnDevicePhase::Getting;
            inner.cancel = Some(cancel.clone());
        }

        let this = self.clone();
        let handle = tokio::spawn(async move {
            let mut before = 0u64;
            let mut last_report: Option<Instant> = None;
            let mut outcome = OnDevicePhase::Ready;

            for item in this.model.files {
                let url = item.url_from(&this.source_base_url);
                let dest = this.file(item.name);
                let throttle = this.progress_throttle;
                let res = download_verified_file(
                    &url,
                    item.size,
                    item.digest,
                    &dest,
                    this.transport.as_ref(),
                    this.space_probe.as_ref(),
                    &this.download_policy,
                    &cancel,
                    |file_done, file_size| {
                        if let Ok(mut inner) = this.inner.lock() {
                            inner.done = before.saturating_add(file_done);
                        }
                        if file_done == file_size {
                            this.report(OnDevicePhase::Checking);
                            return;
                        }
                        let now = Instant::now();
                        if let Some(prev) = last_report
                            && now.duration_since(prev) < throttle
                        {
                            return;
                        }
                        last_report = Some(now);
                        this.report(OnDevicePhase::Getting);
                    },
                )
                .await;

                if let Err(err) = res {
                    outcome = err
                        .download_kind()
                        .map(DownloadErrorKind::to_phase)
                        .unwrap_or(OnDevicePhase::Failed);
                    break;
                }
                before = before.saturating_add(item.size);
            }

            let notify = {
                let mut inner = this.inner.lock().ok();
                inner.as_mut().map(|i| {
                    i.job_active = false;
                    i.cancel = None;
                    Arc::clone(&i.done_notify)
                })
            };
            this.report(outcome);
            if let Some(n) = notify {
                n.notify_waiters();
            }
            outcome
        });

        Some(handle)
    }

    /// Cancels an active download (non-blocking signal).
    pub fn cancel_now(&self) {
        if let Ok(inner) = self.inner.lock()
            && let Some(cancel) = &inner.cancel
        {
            cancel.cancel();
        }
    }

    /// Cancels any active download and waits until the task finishes cleanup and reporting.
    pub async fn cancel(&self) {
        let notify = {
            let Ok(inner) = self.inner.lock() else {
                return;
            };
            if let Some(cancel) = &inner.cancel {
                cancel.cancel();
            }
            if !inner.job_active {
                return;
            }
            Arc::clone(&inner.done_notify)
        };

        loop {
            let notified = notify.notified();
            if !self.is_downloading() {
                return;
            }
            notified.await;
        }
    }

    /// Validates availability, download state, and model completeness, then starts the server.
    pub async fn start(&self) -> Result<String, OnDeviceError> {
        if !self.server.available() {
            return Err(OnDeviceError::Unsupported);
        }
        if self.is_downloading() {
            return Err(OnDeviceError::Downloading);
        }
        if !self.complete() {
            return Err(OnDeviceError::MissingModel);
        }
        self.server
            .start()
            .await
            .map_err(|_| OnDeviceError::StartFailed)
    }

    /// Cancels any active download and shuts down the model server.
    pub fn close(&self) {
        self.cancel_now();
        self.server.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-os-on-device-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        hex_encode_lower(&Sha256::digest(bytes))
    }

    struct FixedSpaceProbe(Option<u64>);

    impl SpaceProbe for FixedSpaceProbe {
        fn free_bytes(&self, _path: &Path) -> Option<u64> {
            self.0
        }
    }

    struct MockServer {
        available: AtomicBool,
        closed: AtomicBool,
        start_result: Mutex<Result<String, OnDeviceError>>,
        starts: AtomicUsize,
    }

    impl MockServer {
        fn new(available: bool, start_result: Result<String, OnDeviceError>) -> Self {
            Self {
                available: AtomicBool::new(available),
                closed: AtomicBool::new(false),
                start_result: Mutex::new(start_result),
                starts: AtomicUsize::new(0),
            }
        }
    }

    impl OnDeviceServer for MockServer {
        fn available(&self) -> bool {
            self.available.load(Ordering::Acquire)
        }

        fn start(&self) -> BoxFuture<'_, Result<String, OnDeviceError>> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            let res = self.start_result.lock().unwrap().clone();
            Box::pin(async move { res })
        }

        fn close(&self) {
            self.closed.store(true, Ordering::Release);
        }
    }

    enum ScriptedOpen {
        Ok {
            url: String,
            status: u16,
            chunks: Vec<Result<Vec<u8>, OnDeviceError>>,
            gate: Option<Arc<Notify>>,
        },
        Err(OnDeviceError),
    }

    #[derive(Default)]
    struct ScriptedTransport {
        scripts: Mutex<HashMap<String, VecDeque<ScriptedOpen>>>,
        requests: Mutex<Vec<(String, Option<u64>)>>,
    }

    impl ScriptedTransport {
        fn push(&self, url: impl Into<String>, entry: ScriptedOpen) {
            self.scripts
                .lock()
                .unwrap()
                .entry(url.into())
                .or_default()
                .push_back(entry);
        }

        fn requests(&self) -> Vec<(String, Option<u64>)> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl DownloadTransport for ScriptedTransport {
        fn open(
            &self,
            url: String,
            range_start: Option<u64>,
            _cancel: CancelSignal,
        ) -> BoxFuture<'_, Result<DownloadResponse, OnDeviceError>> {
            self.requests
                .lock()
                .unwrap()
                .push((url.clone(), range_start));
            let next = self
                .scripts
                .lock()
                .unwrap()
                .get_mut(&url)
                .and_then(|q| q.pop_front());
            Box::pin(async move {
                match next {
                    Some(ScriptedOpen::Ok {
                        url,
                        status,
                        chunks,
                        gate,
                    }) => {
                        let stream = futures_util::stream::unfold(
                            (VecDeque::from(chunks), gate),
                            |(mut q, gate)| async move {
                                let item = q.pop_front()?;
                                if let Some(ref g) = gate {
                                    g.notified().await;
                                }
                                Some((item, (q, gate)))
                            },
                        );
                        Ok(DownloadResponse {
                            url,
                            status,
                            content_length: None,
                            body: Box::pin(stream),
                        })
                    }
                    Some(ScriptedOpen::Err(err)) => Err(err),
                    None => Err(OnDeviceError::download(
                        DownloadErrorKind::Failed,
                        false,
                        format!("Unexpected request for {url}"),
                    )),
                }
            })
        }
    }

    fn leaked_model(files: Vec<ModelFileSpec>) -> OnDeviceModelSpec {
        OnDeviceModelSpec {
            id: "test-model",
            files: Box::leak(files.into_boxed_slice()),
        }
    }

    fn leaked_digest(data: &[u8]) -> &'static str {
        Box::leak(sha256_hex(data).into_boxed_str())
    }

    #[test]
    fn constants_and_program_selection_match_opensky() {
        assert_eq!(program("win32"), "llama-server.exe");
        assert_eq!(program("windows"), "llama-server.exe");
        assert_eq!(program("darwin"), "llama-server");
        assert_eq!(program("linux"), "llama-server");
        assert_eq!(
            for_arm_program("llama-server.exe"),
            "llama-server-arm64.exe"
        );
        assert_eq!(for_arm_program("llama-server"), "llama-server");

        assert_eq!(ON_DEVICE_MODEL.id, "qwen3-vl-2b");
        assert_eq!(ON_DEVICE_MODEL.files.len(), 2);
        assert_eq!(ON_DEVICE_MODEL.total_bytes(), ON_DEVICE_TOTAL_BYTES);
        assert_eq!(ON_DEVICE_TOTAL_BYTES, 1_926_804_800);
        assert_eq!(
            ON_DEVICE_MODEL.files[0].url(),
            format!("{ON_DEVICE_SOURCE_BASE_URL}Qwen3VL-2B-Instruct-Q4_K_M.gguf")
        );
    }

    #[test]
    fn model_server_arm_preference_availability_folder_and_args() {
        let bin_dir = temp_dir("bin");
        let models_dir = temp_dir("models");

        fs::write(bin_dir.join("llama-server.exe"), b"x64").unwrap();
        let plain = ModelServer::with_options(&bin_dir, &models_dir, "win32", true, None);
        assert_eq!(plain.programs(), vec!["llama-server.exe"]);
        assert!(plain.available());
        assert_eq!(plain.folder(), models_dir.as_path());

        fs::write(bin_dir.join("llama-server-arm64.exe"), b"arm").unwrap();
        let arm = ModelServer::with_options(&bin_dir, &models_dir, "win32", true, None);
        assert_eq!(
            arm.programs(),
            vec!["llama-server-arm64.exe", "llama-server.exe"]
        );
        assert!(arm.available());

        // Missing ARM binary when translated=false keeps only primary.
        let not_translated = ModelServer::with_options(&bin_dir, &models_dir, "win32", false, None);
        assert_eq!(not_translated.programs(), vec!["llama-server.exe"]);

        // Exact CLI flag order and values.
        assert_eq!(
            plain.args(4321, "/secret"),
            vec![
                "--host",
                "127.0.0.1",
                "--port",
                "4321",
                "--api-prefix",
                "/secret",
                "--model",
                "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                "--mmproj",
                "mmproj-Qwen3VL-2B-Instruct-F16.gguf",
                "--ctx-size",
                "8192",
                "--parallel",
                "1",
                "--offline",
                "--no-webui",
                "--jinja",
            ]
        );

        let _ = fs::remove_dir_all(&bin_dir);
        let _ = fs::remove_dir_all(&models_dir);
    }

    #[test]
    fn saved_complete_and_state_headroom_ignore_partial_credit() {
        let dir = temp_dir("state");
        let programs = temp_dir("state-bin");
        let server = Arc::new(MockServer::new(true, Ok("http://127.0.0.1:1/x".into())));

        let mut cfg = OnDeviceConfig::new(&programs, &dir);
        cfg.memory_bytes = Some((7.8 * (1u64 << 30) as f64) as u64);
        cfg.server = Some(server.clone());
        cfg.space_probe = Some(Arc::new(FixedSpaceProbe(Some(12_500_000_000))));
        let device = OnDevice::new(cfg);

        // Initially empty.
        let s0 = device.state();
        assert!(s0.supported);
        assert_eq!(s0.memory, 8);
        assert!((s0.storage - 12.5).abs() < 1e-6);
        assert_eq!(s0.needs.memory, 8);
        assert!((s0.needs.storage - 3.0).abs() < 1e-6);
        assert!(!s0.have);
        assert_eq!(s0.state, OnDevicePhase::Idle);
        assert_eq!(s0.done, 0);
        assert_eq!(s0.total, ON_DEVICE_TOTAL_BYTES);

        // Valid partial file counts toward `done`, NOT `needs.storage`.
        fs::write(
            dir.join(format!("{}.part", ON_DEVICE_MODEL.files[0].name)),
            vec![0u8; 500],
        )
        .unwrap();
        let s1 = device.state();
        assert_eq!(s1.done, 500);
        assert_eq!(device.saved().finished, 0);
        assert!((s1.needs.storage - 3.0).abs() < 1e-6);

        // Oversized `.part` is ignored.
        let small_model = leaked_model(vec![ModelFileSpec {
            name: "a.gguf",
            size: 10,
            digest: leaked_digest(b"0123456789"),
        }]);
        let mut cfg2 = OnDeviceConfig::new(&programs, &dir);
        cfg2.model = small_model;
        cfg2.server = Some(server);
        cfg2.space_probe = Some(Arc::new(FixedSpaceProbe(Some(5_000_000_000))));
        let dev2 = OnDevice::new(cfg2);
        fs::write(dir.join("a.gguf.part"), vec![0u8; 11]).unwrap();
        assert_eq!(
            dev2.saved(),
            OnDeviceSaved {
                finished: 0,
                done: 0
            }
        );
        assert!(!dev2.complete());

        // Ready phase resets to idle when files disappear.
        dev2.report(OnDevicePhase::Ready);
        assert_eq!(dev2.state().state, OnDevicePhase::Idle);

        // Exact final file marks ready.
        fs::write(dir.join("a.gguf"), b"0123456789").unwrap();
        assert!(dev2.complete());
        let sr = dev2.state();
        assert!(sr.have);
        assert_eq!(sr.state, OnDevicePhase::Ready);
        assert_eq!(sr.done, 10);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&programs);
    }

    #[test]
    fn nearest_existing_dir_walks_up_missing_ancestors() {
        let base = temp_dir("ancestor");
        let deep = base.join("a").join("b").join("c");
        assert!(!deep.exists());
        assert_eq!(nearest_existing_dir(&deep), base);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn remaining_storage_need_matches_opensky_formula() {
        assert!((remaining_storage_need_gb(0) - 3.0).abs() < 1e-9);
        assert!((remaining_storage_need_gb(1_107_409_952) - 1.9).abs() < 1e-9);
        assert!((remaining_storage_need_gb(1_926_804_800) - 1.1).abs() < 1e-9);
    }

    #[test]
    fn secret_prefix_format_and_tls_classification() {
        let a = generate_secret_prefix();
        let b = generate_secret_prefix();
        assert_eq!(a.len(), 33);
        assert!(a.starts_with('/'));
        assert!(
            a[1..]
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_ne!(a, b);

        assert!(is_certificate_refusal("DEPTH_ZERO_SELF_SIGNED_CERT"));
        assert!(is_certificate_refusal(
            "invalid peer certificate: UnknownIssuer"
        ));
        assert!(!is_certificate_refusal("connection reset by peer"));
        assert!(is_https_url("https://example.com/a.gguf"));
        assert!(!is_https_url("http://example.com/a.gguf"));
        assert!(is_transient_http_status(503));
        assert!(is_transient_http_status(429));
        assert!(!is_transient_http_status(404));
    }

    #[test]
    fn state_serde_roundtrip() {
        let state = OnDeviceState {
            supported: true,
            memory: 16,
            storage: 42.5,
            needs: OnDeviceNeeds {
                memory: 8,
                storage: 3.0,
            },
            have: true,
            state: OnDevicePhase::Getting,
            done: 123,
            total: 456,
        };
        let json = serde_json::to_string(&state).unwrap();
        assert!(json.contains("\"getting\""));
        let decoded: OnDeviceState = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, state);
    }

    #[tokio::test]
    async fn download_two_files_verifies_and_reports_checking_then_ready() {
        let dir = temp_dir("dl-ok");
        let programs = temp_dir("dl-ok-bin");
        let f1 = b"hello-model-one".to_vec();
        let f2 = b"mmproj-two".to_vec();
        let base = "https://example.invalid/models/";

        let model = leaked_model(vec![
            ModelFileSpec {
                name: "m1.gguf",
                size: f1.len() as u64,
                digest: leaked_digest(&f1),
            },
            ModelFileSpec {
                name: "m2.gguf",
                size: f2.len() as u64,
                digest: leaked_digest(&f2),
            },
        ]);

        let transport = Arc::new(ScriptedTransport::default());
        transport.push(
            format!("{base}m1.gguf"),
            ScriptedOpen::Ok {
                url: format!("{base}m1.gguf"),
                status: 200,
                chunks: vec![Ok(f1[..5].to_vec()), Ok(f1[5..].to_vec())],
                gate: None,
            },
        );
        transport.push(
            format!("{base}m2.gguf"),
            ScriptedOpen::Ok {
                url: format!("{base}m2.gguf"),
                status: 200,
                chunks: vec![Ok(f2.clone())],
                gate: None,
            },
        );

        let phases = Arc::new(Mutex::new(Vec::new()));
        let phases_cb = phases.clone();
        let mut cfg = OnDeviceConfig::new(&programs, &dir);
        cfg.model = model;
        cfg.source_base_url = base.to_string();
        cfg.progress_throttle = Duration::ZERO;
        cfg.transport = Some(transport);
        cfg.server = Some(Arc::new(MockServer::new(
            true,
            Ok("http://127.0.0.1:9/p".into()),
        )));
        cfg.space_probe = Some(Arc::new(FixedSpaceProbe(Some(1_000_000_000))));
        cfg.on_change = Some(Arc::new(move |st| {
            phases_cb.lock().unwrap().push(st.state);
        }));

        let device = OnDevice::new(cfg);
        let outcome = device.download().expect("should spawn").await.unwrap();
        assert_eq!(outcome, OnDevicePhase::Ready);
        assert!(device.complete());
        assert_eq!(fs::read(dir.join("m1.gguf")).unwrap(), f1);
        assert_eq!(fs::read(dir.join("m2.gguf")).unwrap(), f2);
        assert!(!dir.join("m1.gguf.part").exists());
        assert!(!dir.join("m2.gguf.part").exists());
        // Already complete -> second download is a no-op.
        assert!(device.download().is_none());

        let seen = phases.lock().unwrap().clone();
        assert!(seen.contains(&OnDevicePhase::Checking));
        assert_eq!(seen.last().copied(), Some(OnDevicePhase::Ready));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&programs);
    }

    #[tokio::test]
    async fn download_resumes_with_range_and_handles_200_reset() {
        let dir = temp_dir("dl-resume");
        let programs = temp_dir("dl-resume-bin");
        let data = b"ABCDEFGHIJKL".to_vec();
        let url = "https://example.invalid/r.gguf";
        let dest = dir.join("r.gguf");
        let part = dir.join("r.gguf.part");
        fs::write(&part, &data[..4]).unwrap();

        let transport = ScriptedTransport::default();
        transport.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 206,
                chunks: vec![Ok(data[4..].to_vec())],
                gate: None,
            },
        );
        let policy = DownloadPolicy {
            retry_pauses_ms: vec![0, 0],
            stall_timeout: Duration::from_secs(5),
            headroom_bytes: 200_000_000,
        };
        let cancel = CancelSignal::new();
        download_verified_file(
            url,
            data.len() as u64,
            &sha256_hex(&data),
            &dest,
            &transport,
            &FixedSpaceProbe(Some(1_000_000_000)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .expect("resume should succeed");
        assert_eq!(transport.requests(), vec![(url.into(), Some(4))]);
        assert_eq!(fs::read(&dest).unwrap(), data);

        // Now test server replying 200 OK to a Range request: truncates and restarts.
        fs::remove_file(&dest).unwrap();
        fs::write(&part, b"XXXX").unwrap();
        let transport2 = ScriptedTransport::default();
        transport2.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 200,
                chunks: vec![Ok(data.clone())],
                gate: None,
            },
        );
        download_verified_file(
            url,
            data.len() as u64,
            &sha256_hex(&data),
            &dest,
            &transport2,
            &FixedSpaceProbe(Some(1_000_000_000)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .expect("200 reset should succeed");
        assert_eq!(fs::read(&dest).unwrap(), data);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&programs);
    }

    #[tokio::test]
    async fn download_rejects_bad_digest_overlong_non_https_and_low_space() {
        let dir = temp_dir("dl-errors");
        let url = "https://example.invalid/e.gguf";
        let dest = dir.join("e.gguf");
        let part = dir.join("e.gguf.part");
        let policy = DownloadPolicy {
            retry_pauses_ms: vec![0],
            stall_timeout: Duration::from_secs(5),
            headroom_bytes: 200_000_000,
        };
        let cancel = CancelSignal::new();

        // Low disk space.
        let t_space = ScriptedTransport::default();
        let err = download_verified_file(
            url,
            100,
            &sha256_hex(b"x"),
            &dest,
            &t_space,
            &FixedSpaceProbe(Some(199_999_999)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.download_kind(), Some(DownloadErrorKind::Space));

        // Non-HTTPS redirect rejected.
        let t_http = ScriptedTransport::default();
        t_http.push(
            url,
            ScriptedOpen::Ok {
                url: "http://example.invalid/e.gguf".into(),
                status: 200,
                chunks: vec![],
                gate: None,
            },
        );
        let err = download_verified_file(
            url,
            4,
            &sha256_hex(b"test"),
            &dest,
            &t_http,
            &FixedSpaceProbe(Some(500_000_000)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.download_kind(), Some(DownloadErrorKind::Failed));

        // Checksum mismatch removes `.part`.
        let t_bad = ScriptedTransport::default();
        t_bad.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 200,
                chunks: vec![Ok(b"NOPE".to_vec())],
                gate: None,
            },
        );
        let err = download_verified_file(
            url,
            4,
            &sha256_hex(b"GOOD"),
            &dest,
            &t_bad,
            &FixedSpaceProbe(Some(500_000_000)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.download_kind(), Some(DownloadErrorKind::Changed));
        assert!(!part.exists());

        // Overlong response fails with Changed and removes `.part`.
        let t_long = ScriptedTransport::default();
        t_long.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 200,
                chunks: vec![Ok(b"12345".to_vec())],
                gate: None,
            },
        );
        let err = download_verified_file(
            url,
            4,
            &sha256_hex(b"1234"),
            &dest,
            &t_long,
            &FixedSpaceProbe(Some(500_000_000)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.download_kind(), Some(DownloadErrorKind::Changed));
        assert!(!part.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn download_retries_after_progress_and_stops_when_nothing_arrives() {
        let dir = temp_dir("dl-retry");
        let url = "https://example.invalid/retry.gguf";
        let dest = dir.join("retry.gguf");
        let data = b"0123456789".to_vec();
        let policy = DownloadPolicy {
            retry_pauses_ms: vec![0, 0],
            stall_timeout: Duration::from_secs(5),
            headroom_bytes: 0,
        };
        let cancel = CancelSignal::new();

        // First attempt makes progress then drops -> retries and succeeds.
        let t = ScriptedTransport::default();
        t.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 200,
                chunks: vec![
                    Ok(data[..4].to_vec()),
                    Err(OnDeviceError::download_default(DownloadErrorKind::Stopped)),
                ],
                gate: None,
            },
        );
        t.push(
            url,
            ScriptedOpen::Ok {
                url: url.into(),
                status: 206,
                chunks: vec![Ok(data[4..].to_vec())],
                gate: None,
            },
        );
        download_verified_file(
            url,
            data.len() as u64,
            &sha256_hex(&data),
            &dest,
            &t,
            &FixedSpaceProbe(Some(100)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .expect("retry should complete");
        assert_eq!(t.requests().len(), 2);

        // No bytes arrived -> does not retry.
        fs::remove_file(&dest).unwrap();
        let t_none = ScriptedTransport::default();
        t_none.push(
            url,
            ScriptedOpen::Err(OnDeviceError::download_default(DownloadErrorKind::Stopped)),
        );
        let err = download_verified_file(
            url,
            data.len() as u64,
            &sha256_hex(&data),
            &dest,
            &t_none,
            &FixedSpaceProbe(Some(100)),
            &policy,
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.download_kind(), Some(DownloadErrorKind::Stopped));
        assert_eq!(t_none.requests().len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn single_flight_cancel_and_start_guards() {
        let dir = temp_dir("guards");
        let programs = temp_dir("guards-bin");
        let data = b"abcdef".to_vec();
        let base = "https://example.invalid/g/";
        let model = leaked_model(vec![ModelFileSpec {
            name: "g.gguf",
            size: data.len() as u64,
            digest: leaked_digest(&data),
        }]);

        // Unsupported server guard.
        let unavail = OnDevice::new({
            let mut c = OnDeviceConfig::new(&programs, &dir);
            c.model = model;
            c.server = Some(Arc::new(MockServer::new(
                false,
                Ok("http://127.0.0.1:1/p".into()),
            )));
            c
        });
        assert_eq!(
            unavail.start().await.unwrap_err(),
            OnDeviceError::Unsupported
        );

        // Missing model guard.
        let missing = OnDevice::new({
            let mut c = OnDeviceConfig::new(&programs, &dir);
            c.model = model;
            c.server = Some(Arc::new(MockServer::new(
                true,
                Ok("http://127.0.0.1:1/p".into()),
            )));
            c
        });
        assert_eq!(
            missing.start().await.unwrap_err(),
            OnDeviceError::MissingModel
        );

        // Downloading guard + single-flight + cancel -> idle.
        let gate = Arc::new(Notify::new());
        let transport = Arc::new(ScriptedTransport::default());
        transport.push(
            format!("{base}g.gguf"),
            ScriptedOpen::Ok {
                url: format!("{base}g.gguf"),
                status: 200,
                chunks: vec![Ok(data[..2].to_vec())],
                gate: Some(gate),
            },
        );
        let server = Arc::new(MockServer::new(true, Ok("http://127.0.0.1:7777/ok".into())));
        let dev = OnDevice::new({
            let mut c = OnDeviceConfig::new(&programs, &dir);
            c.model = model;
            c.source_base_url = base.to_string();
            c.transport = Some(transport);
            c.server = Some(server.clone());
            c.space_probe = Some(Arc::new(FixedSpaceProbe(Some(500_000_000))));
            c
        });
        assert!(dev.download().is_some());
        assert!(dev.download().is_none());
        assert!(dev.state().have);
        assert_eq!(dev.start().await.unwrap_err(), OnDeviceError::Downloading);
        assert_eq!(server.starts.load(Ordering::SeqCst), 0);

        dev.cancel().await;
        assert!(!dev.is_downloading());
        assert_eq!(dev.state().state, OnDevicePhase::Idle);

        // Present model starts successfully; server errors map to StartFailed.
        fs::write(dir.join("g.gguf"), &data).unwrap();
        assert_eq!(dev.start().await.unwrap(), "http://127.0.0.1:7777/ok");
        *server.start_result.lock().unwrap() = Err(OnDeviceError::Timeout);
        assert_eq!(dev.start().await.unwrap_err(), OnDeviceError::StartFailed);
        assert_eq!(server.starts.load(Ordering::SeqCst), 2);

        dev.close();
        assert!(server.closed.load(Ordering::Acquire));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&programs);
    }

    #[tokio::test]
    async fn model_server_health_poll_accepts_ok_status_and_rejects_after_close() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let prefix = "/abc123";
        let serve = tokio::spawn(async move {
            let mut hits = 0u32;
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits += 1;
                let mut buf = [0u8; 512];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if hits >= 2 && req.contains("GET /abc123/health ") {
                    r#"{"status":"ok"}"#
                } else {
                    r#"{"status":"loading"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                if hits >= 2 {
                    break;
                }
            }
        });

        let bin_dir = temp_dir("srv-bin");
        let models_dir = temp_dir("srv-models");
        let server = ModelServer::with_options(
            &bin_dir,
            &models_dir,
            current_platform(),
            false,
            Some(Duration::from_secs(5)),
        );
        let cancel = CancelSignal::new();
        let url = format!("http://{addr}{prefix}");
        server
            .check_health_with_exit_watch("llama-server", &url, &cancel)
            .await
            .expect("health poll should succeed once status is ok");
        serve.await.unwrap();

        server.close();
        assert_eq!(server.start().await.unwrap_err(), OnDeviceError::Closing);

        let _ = fs::remove_dir_all(&bin_dir);
        let _ = fs::remove_dir_all(&models_dir);
    }
}
