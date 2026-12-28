//! Pinned Codex connector installer, streaming `.tgz` single-file extractor, and
//! resumable SHA-512 verified downloader.
//!
//! Pure-Rust clean-room port of OpenSky's `app/connector.js` (together with the
//! minimal downloader and durable-flush semantics from `app/download.js` and
//! `app/save-file.js` required to operate self-contained within
//! `skystrike-providers` using zero extra crates):
//! - Pinned Codex release catalog (`CONNECTOR_VERSION = "0.178.0"`) covering all
//!   6 desktop builds (`darwin-arm64`, `darwin-x64`, `win32-x64`, `win32-arm64`,
//!   `linux-x64`, `linux-arm64`) with exact tarball sizes and Base64 SHA-512
//!   digests.
//! - Symlink-safe installation probe (`is_installed` via `symlink_metadata`,
//!   requiring both `codex` and `codex-code-mode-host` to be non-empty regular
//!   files).
//! - Constant-memory streaming RFC 1952 GZIP + RFC 1951 DEFLATE decompressor and
//!   USTAR single-entry extractor (`TarStreamExtractor`, `extract`) where archive
//!   member names never become filesystem paths, temporary `<output>.new` files
//!   are durably flushed before atomic rename, and `ENOSPC` maps to
//!   [`DownloadErrorKind::Space`].
//! - Single-flight coalesced installation (`ConnectorManager::install_connector`)
//!   that shares one writer across concurrent callers, repairs missing binaries
//!   without clobbering running executables, deletes the transient `.tgz`, and
//!   prunes older connector version directories.

use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use base64::Engine as _;
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Notify, watch};

/// Pinned `@openai/codex` release version fetched by OpenSky/SkyStrike.
pub const CONNECTOR_VERSION: &str = "0.178.0";

/// Alias matching `connector.js`'s exported `version` constant.
pub const VERSION: &str = CONNECTOR_VERSION;

/// Base executable name for the Codex CLI binary (without `.exe`).
pub const CODEX_PROGRAM_BASE: &str = "codex";

/// Base executable name for the companion desktop tool host binary (without `.exe`).
pub const CODEX_HOST_BASE: &str = "codex-code-mode-host";

/// Maximum accepted tar entry size in bytes (`2e9`, matching `connector.js`).
pub const MAX_TAR_ENTRY_BYTES: u64 = 2_000_000_000;

/// Free disk-space headroom required before downloading (`200 MB`, matching `download.js`).
pub const DISK_HEADROOM_BYTES: u64 = 200_000_000;

/// Per-chunk stall timeout before aborting an idle download attempt (30 seconds).
pub const DEFAULT_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Backoff schedule between transient retryable download attempts.
pub const DEFAULT_RETRY_PAUSES: [Duration; 4] = [
    Duration::from_secs(1),
    Duration::from_secs(3),
    Duration::from_secs(10),
    Duration::from_secs(30),
];

/// Base URL of the npm registry hosting pinned `@openai/codex` platform tarballs.
pub const NPM_REGISTRY_BASE_URL: &str = "https://registry.npmjs.org/@openai/codex/-";

/// Metadata describing one pinned `@openai/codex` platform tarball.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct ConnectorBuild {
    /// Node-style platform name (`"darwin"`, `"win32"`, `"linux"`).
    pub platform: &'static str,
    /// Node-style CPU architecture (`"arm64"`, `"x64"`).
    pub arch: &'static str,
    /// Vendor target triple inside `package/vendor/<target>/bin/`.
    pub target: &'static str,
    /// Exact expected `.tgz` archive size in bytes.
    pub size: u64,
    /// Expected Base64-encoded SHA-512 integrity digest of the `.tgz` archive.
    pub sha512_base64: &'static str,
}

impl ConnectorBuild {
    /// Returns the `"{platform}-{arch}"` identifier used by npm package names.
    pub fn platform_arch(&self) -> String {
        format!("{}-{}", self.platform, self.arch)
    }

    /// Returns `".exe"` on Windows targets and `""` on POSIX targets.
    pub const fn exe_extension(&self) -> &'static str {
        if matches_str(self.platform, "win32") {
            ".exe"
        } else {
            ""
        }
    }

    /// Returns the Codex CLI filename for this build (`"codex.exe"` or `"codex"`).
    pub const fn program_name(&self) -> &'static str {
        if matches_str(self.platform, "win32") {
            "codex.exe"
        } else {
            "codex"
        }
    }

    /// Returns the desktop host filename for this build.
    pub const fn host_name(&self) -> &'static str {
        if matches_str(self.platform, "win32") {
            "codex-code-mode-host.exe"
        } else {
            "codex-code-mode-host"
        }
    }

    /// Returns the pinned HTTPS tarball URL for `version`.
    pub fn tarball_url(&self, version: &str) -> String {
        format!(
            "{NPM_REGISTRY_BASE_URL}/codex-{version}-{}-{}.tgz",
            self.platform, self.arch
        )
    }

    /// Returns the exact expected tar member path for `binary_name`.
    pub fn archive_member_path(&self, binary_name: &str) -> String {
        format!("package/vendor/{}/bin/{binary_name}", self.target)
    }

    /// Builds a [`DownloadSpec`] pinning URL, byte length, and Base64 SHA-512 digest.
    pub fn download_spec(&self, version: &str) -> DownloadSpec {
        DownloadSpec {
            url: self.tarball_url(version),
            size: self.size,
            algorithm: HashAlgorithm::Sha512,
            encoding: DigestEncoding::Base64,
            digest: self.sha512_base64.to_string(),
        }
    }
}

const fn matches_str(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Complete table of pinned `@openai/codex` `0.178.0` release archives.
pub const PINNED_BUILDS: &[ConnectorBuild] = &[
    ConnectorBuild {
        platform: "darwin",
        arch: "arm64",
        target: "aarch64-apple-darwin",
        size: 144_187_423,
        sha512_base64: "q28a5045JXJ76XC+YkT/YdBg3Ua9VkycXxhK2YEO41FeTWoFA/Vypsd2xpfp6//+k8oQp9c+Enhkb0IesB0yQg==",
    },
    ConnectorBuild {
        platform: "darwin",
        arch: "x64",
        target: "x86_64-apple-darwin",
        size: 155_586_237,
        sha512_base64: "mJ/DMpC5UqlqcO44b0x50dNb674Ml4UZA44b5CmqqCm+PFcHUdQLkwprXF/moj+6H0MFapPKN4DX6eF3kE65sA==",
    },
    ConnectorBuild {
        platform: "win32",
        arch: "x64",
        target: "x86_64-pc-windows-msvc",
        size: 169_649_929,
        sha512_base64: "/U9I4O4fMDw6NHxvFhgtWnE0LVnQHIOz/dE8ktVFCH/K6dE/3AeDTa2/02KJ9/Itle7zxIyTjYepypJJmLnzAg==",
    },
    ConnectorBuild {
        platform: "win32",
        arch: "arm64",
        target: "aarch64-pc-windows-msvc",
        size: 157_676_187,
        sha512_base64: "Jjm78BUZa0emHO1MzFsmj/8M+rsmyUWcBvBJwILosu0CIqCZ894YyxEAI7Z/8a7Eebd1RgUgLJ8yNPoKOhfxCA==",
    },
    ConnectorBuild {
        platform: "linux",
        arch: "x64",
        target: "x86_64-unknown-linux-musl",
        size: 159_961_158,
        sha512_base64: "B/+rnXGqC65TJO29PE38R2W/q+fdUe3l/+EMtStML5l2+0RHWO++8U2nOYMz26CYIeXO4b/m6eQluGbi9Upb+g==",
    },
    ConnectorBuild {
        platform: "linux",
        arch: "arm64",
        target: "aarch64-unknown-linux-musl",
        size: 162_098_182,
        sha512_base64: "gWK0bE5DGVbjihSwp/gC60ihEdEx+Sdyth1mR8xojzFkLIjG24qP+5wKHPCm18/yYvudQKiey0z9KxC+ZsY5kQ==",
    },
];

/// Looks up a pinned build by Node-style `(platform, arch)` pair.
pub fn lookup_build(platform: &str, arch: &str) -> Option<&'static ConnectorBuild> {
    PINNED_BUILDS
        .iter()
        .find(|b| b.platform == platform && b.arch == arch)
}

/// Looks up a pinned build by `"{platform}-{arch}"` key (e.g. `"win32-x64"`).
pub fn lookup_build_by_key(platform_arch: &str) -> Option<&'static ConnectorBuild> {
    let (platform, arch) = platform_arch.split_once('-')?;
    lookup_build(platform, arch)
}

/// Maps the current host OS and CPU architecture to OpenSky's `(platform, arch)` key.
pub const fn current_platform_arch() -> Option<(&'static str, &'static str)> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some(("darwin", "arm64"))
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        Some(("darwin", "x64"))
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Some(("win32", "x64"))
    } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
        Some(("win32", "arm64"))
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some(("linux", "x64"))
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        Some(("linux", "arm64"))
    } else {
        None
    }
}

/// Returns the pinned [`ConnectorBuild`] matching the current host platform, if supported.
pub fn current_build() -> Option<&'static ConnectorBuild> {
    let (platform, arch) = current_platform_arch()?;
    lookup_build(platform, arch)
}

/// Returns the Codex CLI executable filename for the current host OS.
pub const fn current_program_name() -> &'static str {
    if cfg!(windows) { "codex.exe" } else { "codex" }
}

/// Returns the Codex desktop host executable filename for the current host OS.
pub const fn current_host_name() -> &'static str {
    if cfg!(windows) {
        "codex-code-mode-host.exe"
    } else {
        "codex-code-mode-host"
    }
}

/// Failure category matching OpenSky's `DownloadError.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadErrorKind {
    /// Connection dropped or stalled mid-transfer (transient / retryable by default).
    Stopped,
    /// Request failed, unsupported platform/folder, or unexpected HTTP status.
    Failed,
    /// Checksum mismatch, overlong stream, corrupt gzip/tar, or missing/duplicate entry.
    Changed,
    /// Insufficient disk space before download or `ENOSPC` during write/flush.
    Space,
    /// TLS certificate trust verification failed.
    Certificate,
    /// Operation aborted via [`CancelToken`].
    Cancelled,
}

impl DownloadErrorKind {
    /// Canonical lowercase identifier matching OpenSky's JS `DownloadError.kind`.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Failed => "failed",
            Self::Changed => "changed",
            Self::Space => "space",
            Self::Certificate => "certificate",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether this error kind is transient (`passing`) by default.
    pub const fn default_passing(&self) -> bool {
        matches!(self, Self::Stopped)
    }

    /// Plain-language user-facing error message matching OpenSky's setup UI.
    pub const fn user_message(&self) -> &'static str {
        match self {
            Self::Space => "There isn’t enough free space for the ChatGPT connector.",
            Self::Changed => {
                "The ChatGPT connector didn’t arrive intact, so Opensky threw it away. Try again."
            }
            Self::Certificate => "The server’s certificate isn’t trusted.",
            Self::Cancelled => "Download cancelled.",
            Self::Stopped | Self::Failed => {
                "The ChatGPT connector couldn’t be downloaded. Check your internet connection."
            }
        }
    }
}

impl fmt::Display for DownloadErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by connector installation, download, and archive extraction.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Download {kind}: {detail}")]
pub struct ConnectorError {
    pub kind: DownloadErrorKind,
    /// `true` for transient errors that may succeed on retry (`DownloadError.passing`).
    pub passing: bool,
    pub detail: String,
}

impl ConnectorError {
    /// Creates an error with the default `passing` flag for `kind`.
    pub fn new(kind: DownloadErrorKind) -> Self {
        Self {
            kind,
            passing: kind.default_passing(),
            detail: kind.as_str().to_string(),
        }
    }

    /// Creates an error with an explicit `passing` flag.
    pub fn with_passing(kind: DownloadErrorKind, passing: bool) -> Self {
        Self {
            kind,
            passing,
            detail: kind.as_str().to_string(),
        }
    }

    /// Creates an error with explicit `passing` flag and diagnostic detail.
    pub fn with_detail(kind: DownloadErrorKind, passing: bool, detail: impl Into<String>) -> Self {
        Self {
            kind,
            passing,
            detail: detail.into(),
        }
    }

    /// Classifies an [`io::Error`], mapping `ENOSPC` / `StorageFull` to [`DownloadErrorKind::Space`].
    pub fn from_io(err: &io::Error, fallback: DownloadErrorKind) -> Self {
        if is_no_space_error(err) {
            Self::with_detail(DownloadErrorKind::Space, false, err.to_string())
        } else {
            Self::with_detail(fallback, fallback.default_passing(), err.to_string())
        }
    }
}

impl From<ConnectorError> for crate::ProviderError {
    fn from(err: ConnectorError) -> Self {
        match err.kind {
            DownloadErrorKind::Certificate => Self::PolicyRejected(err.to_string()),
            _ => Self::Transport(err.to_string()),
        }
    }
}

/// Returns `true` if `err` represents an out-of-disk-space (`ENOSPC` / `ERROR_DISK_FULL`) error.
pub fn is_no_space_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_HANDLE_DISK_FULL (39) or ERROR_DISK_FULL (112)
        if matches!(err.raw_os_error(), Some(39 | 112)) {
            return true;
        }
    }
    #[cfg(unix)]
    {
        // ENOSPC = 28 on Linux and macOS
        if err.raw_os_error() == Some(28) {
            return true;
        }
    }
    false
}

/// Returns `true` if a filesystem `sync_all` error indicates an unsupported drive (matching
/// OpenSky's `save-file.js` ignore set: `EINVAL`, `ENOTSUP`, `ENOSYS`, `EPERM`).
fn is_flush_unsupported(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput | io::ErrorKind::PermissionDenied
    ) {
        return true;
    }
    #[cfg(unix)]
    {
        // Linux: EPERM=1, EINVAL=22, ENOSYS=38, ENOTSUP=95
        // macOS: EPERM=1, EINVAL=22, ENOTSUP=45, ENOSYS=78
        if matches!(err.raw_os_error(), Some(1 | 22 | 38 | 45 | 78 | 95)) {
            return true;
        }
    }
    false
}

/// Flushes a written file to stable storage before atomic rename (`save-file.js::flush`).
///
/// Opens the file in read-write mode (`r+`) and invokes `sync_all()`. Filesystems
/// that do not support `fsync` (`EINVAL`, `ENOTSUP`, `ENOSYS`, `EPERM`) are ignored
/// gracefully; real I/O and `ENOSPC` errors are propagated.
pub fn flush_file(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    if let Err(err) = file.sync_all()
        && !is_flush_unsupported(&err)
    {
        return Err(err);
    }
    Ok(())
}

/// Cooperative cancellation token modeled after `AbortSignal` / `AbortController`.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelToken {
    /// Creates an active (non-cancelled) token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Marks the token cancelled and wakes all awaiting tasks.
    pub fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::SeqCst) {
            self.notify.notify_waiters();
        }
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Returns `Err(ConnectorError::new(DownloadErrorKind::Cancelled))` when cancelled.
    pub fn check(&self) -> Result<(), ConnectorError> {
        if self.is_cancelled() {
            Err(ConnectorError::new(DownloadErrorKind::Cancelled))
        } else {
            Ok(())
        }
    }

    /// Resolves as soon as this token is cancelled.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// Progress callback `(bytes_done, total_bytes)`.
pub type ProgressCallback = Arc<dyn Fn(u64, u64) + Send + Sync>;

/// Hash algorithm supported by [`DownloadSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HashAlgorithm {
    Sha256,
    Sha512,
}

/// Digest text encoding supported by [`DownloadSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DigestEncoding {
    Hex,
    Base64,
}

/// Pinned download specification matching `download.js` items.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadSpec {
    pub url: String,
    pub size: u64,
    pub algorithm: HashAlgorithm,
    pub encoding: DigestEncoding,
    pub digest: String,
}

/// Options controlling [`download_file`] retries, stall timeout, progress, and cancellation.
#[derive(Clone)]
pub struct DownloadOptions {
    pub cancel: Option<CancelToken>,
    pub progress: Option<ProgressCallback>,
    pub retry_pauses: Vec<Duration>,
    pub stall_timeout: Duration,
    pub disk_headroom_bytes: u64,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            cancel: None,
            progress: None,
            retry_pauses: DEFAULT_RETRY_PAUSES.to_vec(),
            stall_timeout: DEFAULT_STALL_TIMEOUT,
            disk_headroom_bytes: DISK_HEADROOM_BYTES,
        }
    }
}

impl fmt::Debug for DownloadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DownloadOptions")
            .field("has_cancel", &self.cancel.is_some())
            .field("has_progress", &self.progress.is_some())
            .field("retry_pauses", &self.retry_pauses)
            .field("stall_timeout", &self.stall_timeout)
            .field("disk_headroom_bytes", &self.disk_headroom_bytes)
            .finish()
    }
}

/// Options passed to [`ConnectorManager::install_connector`] and [`install_connector`].
#[derive(Clone, Default)]
pub struct InstallOptions {
    pub cancel: Option<CancelToken>,
    pub progress: Option<ProgressCallback>,
    pub download: DownloadOptions,
}

impl fmt::Debug for InstallOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InstallOptions")
            .field("has_cancel", &self.cancel.is_some())
            .field("has_progress", &self.progress.is_some())
            .field("download", &self.download)
            .finish()
    }
}

impl InstallOptions {
    fn effective_download_options(&self) -> DownloadOptions {
        let mut opts = self.download.clone();
        if opts.cancel.is_none() {
            opts.cancel = self.cancel.clone();
        }
        if opts.progress.is_none() {
            opts.progress = self.progress.clone();
        }
        opts
    }

    fn effective_cancel(&self) -> Option<&CancelToken> {
        self.cancel.as_ref().or(self.download.cancel.as_ref())
    }
}

/// Returns `true` if `path` is a non-empty regular file (never following symlinks,
/// matching `fs.lstatSync(file)?.isFile() && stat.size > 0` in `connector.js`).
pub fn is_installed(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.is_file() && meta.len() > 0)
        .unwrap_or(false)
}

fn append_path_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os: OsString = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn remove_file_if_exists(path: &Path) {
    let _ = fs::remove_file(path);
}

fn file_size_if_exists(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

#[cfg(windows)]
fn available_disk_space(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    use windows::core::PCWSTR;

    let wide: Vec<u16> = dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free_bytes: u64 = 0;
    // SAFETY: `wide` is NUL-terminated for the duration of the Win32 call and
    // `free_bytes` is a valid, aligned out-parameter.
    unsafe {
        GetDiskFreeSpaceExW(PCWSTR(wide.as_ptr()), Some(&mut free_bytes), None, None).ok()?;
    }
    Some(free_bytes)
}

#[cfg(not(windows))]
fn available_disk_space(_dir: &Path) -> Option<u64> {
    None
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-512 & SHA-256 (zero external crypto crates)
// ---------------------------------------------------------------------------

const SHA512_INITIAL: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Streaming FIPS 180-4 SHA-512 hasher.
#[derive(Debug, Clone)]
pub struct Sha512 {
    state: [u64; 8],
    block: [u8; 128],
    block_len: usize,
    total_bits: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub fn new() -> Self {
        Self {
            state: SHA512_INITIAL,
            block: [0u8; 128],
            block_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u128) * 8);
        if self.block_len > 0 {
            let take = (128 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 128 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while data.len() >= 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[..128]);
            self.compress(&block);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_bits;
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 112 {
            self.block[self.block_len..128].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block.fill(0);
        } else {
            self.block[self.block_len..112].fill(0);
        }
        self.block[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for (i, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
            w[i] = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

const SHA256_INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_INITIAL,
            block: [0u8; 64],
            block_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bits;
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block.fill(0);
        } else {
            self.block[self.block_len..56].fill(0);
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

enum StreamingHasher {
    Sha256(Sha256),
    Sha512(Sha512),
}

impl StreamingHasher {
    fn new(algorithm: HashAlgorithm) -> Self {
        match algorithm {
            HashAlgorithm::Sha256 => Self::Sha256(Sha256::new()),
            HashAlgorithm::Sha512 => Self::Sha512(Sha512::new()),
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(bytes),
            Self::Sha512(h) => h.update(bytes),
        }
    }

    fn finish_encoded(self, encoding: DigestEncoding) -> String {
        match self {
            Self::Sha256(h) => {
                let raw = h.finalize();
                match encoding {
                    DigestEncoding::Base64 => base64::engine::general_purpose::STANDARD.encode(raw),
                    DigestEncoding::Hex => encode_hex_lower(&raw),
                }
            }
            Self::Sha512(h) => {
                let raw = h.finalize();
                match encoding {
                    DigestEncoding::Base64 => base64::engine::general_purpose::STANDARD.encode(raw),
                    DigestEncoding::Hex => encode_hex_lower(&raw),
                }
            }
        }
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Computes the encoded hash digest of `data`.
pub fn compute_digest(data: &[u8], algorithm: HashAlgorithm, encoding: DigestEncoding) -> String {
    let mut hasher = StreamingHasher::new(algorithm);
    hasher.update(data);
    hasher.finish_encoded(encoding)
}

/// Streams a file from disk and returns its encoded digest, honoring `cancel`.
pub fn hash_file(
    path: &Path,
    algorithm: HashAlgorithm,
    encoding: DigestEncoding,
    cancel: Option<&CancelToken>,
) -> Result<String, ConnectorError> {
    if let Some(token) = cancel {
        token.check()?;
    }
    let mut file =
        File::open(path).map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    let mut hasher = StreamingHasher::new(algorithm);
    let mut buf = [0u8; 64 * 1024];
    loop {
        if let Some(token) = cancel {
            token.check()?;
        }
        let n = file
            .read(&mut buf)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    if let Some(token) = cancel {
        token.check()?;
    }
    Ok(hasher.finish_encoded(encoding))
}

// ---------------------------------------------------------------------------
// Pure-Rust Streaming RFC 1952 GZIP + RFC 1951 DEFLATE Decompressor
// ---------------------------------------------------------------------------

const MAX_HUFF_BITS: usize = 15;
const FAST_HUFF_BITS: usize = 9;
const FAST_HUFF_SIZE: usize = 1 << FAST_HUFF_BITS;
const DEFLATE_WINDOW_SIZE: usize = 32_768;
const DEFLATE_FLUSH_THRESHOLD: usize = 16_384;

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xedb8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

fn corrupt_gzip(detail: &'static str) -> ConnectorError {
    ConnectorError::with_detail(DownloadErrorKind::Changed, false, detail)
}

struct BitReader<R: Read> {
    reader: R,
    buf: [u8; 8192],
    pos: usize,
    len: usize,
    bit_buf: u64,
    bit_count: u8,
}

impl<R: Read> BitReader<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buf: [0u8; 8192],
            pos: 0,
            len: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn read_raw_byte(&mut self) -> Result<Option<u8>, ConnectorError> {
        if self.pos < self.len {
            let b = self.buf[self.pos];
            self.pos += 1;
            return Ok(Some(b));
        }
        let n = self
            .reader
            .read(&mut self.buf)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
        if n == 0 {
            return Ok(None);
        }
        self.pos = 1;
        self.len = n;
        Ok(Some(self.buf[0]))
    }

    fn fill_bits(&mut self, min_bits: u8) -> Result<(), ConnectorError> {
        while self.bit_count < min_bits {
            let Some(byte) = self.read_raw_byte()? else {
                break;
            };
            self.bit_buf |= (byte as u64) << self.bit_count;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, ConnectorError> {
        if count == 0 {
            return Ok(0);
        }
        self.fill_bits(count)?;
        if self.bit_count < count {
            return Err(corrupt_gzip("unexpected EOF in deflate stream"));
        }
        let mask = (1u64 << count) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= count;
        self.bit_count -= count;
        Ok(val)
    }

    fn read_bit(&mut self) -> Result<u32, ConnectorError> {
        self.read_bits(1)
    }

    fn consume_bits(&mut self, count: u8) {
        self.bit_buf >>= count;
        self.bit_count -= count;
    }

    fn align_to_byte(&mut self) {
        let drop_bits = self.bit_count % 8;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
    }

    /// Reads one byte from an already byte-aligned stream, returning `None` at clean EOF.
    fn read_aligned_byte_opt(&mut self) -> Result<Option<u8>, ConnectorError> {
        debug_assert_eq!(self.bit_count % 8, 0);
        if self.bit_count >= 8 {
            let b = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            return Ok(Some(b));
        }
        self.read_raw_byte()
    }

    fn read_aligned_byte(&mut self) -> Result<u8, ConnectorError> {
        self.read_aligned_byte_opt()?
            .ok_or_else(|| corrupt_gzip("unexpected EOF in gzip stream"))
    }

    fn read_aligned_exact(&mut self, out: &mut [u8]) -> Result<(), ConnectorError> {
        for slot in out.iter_mut() {
            *slot = self.read_aligned_byte()?;
        }
        Ok(())
    }

    fn read_aligned_u16_le(&mut self) -> Result<u16, ConnectorError> {
        let mut b = [0u8; 2];
        self.read_aligned_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_aligned_u32_le(&mut self) -> Result<u32, ConnectorError> {
        let mut b = [0u8; 4];
        self.read_aligned_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
}

struct HuffmanTable {
    counts: [u16; MAX_HUFF_BITS + 1],
    first_code: [u32; MAX_HUFF_BITS + 1],
    first_symbol: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
    fast_table: [(u16, u8); FAST_HUFF_SIZE],
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, ConnectorError> {
        let mut counts = [0u16; MAX_HUFF_BITS + 1];
        for &len in lengths {
            if len as usize > MAX_HUFF_BITS {
                return Err(corrupt_gzip("Huffman code length exceeds 15 bits"));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }

        let total_symbols: usize = counts.iter().map(|&c| c as usize).sum();
        if total_symbols == 0 {
            return Ok(Self {
                counts,
                first_code: [0u32; MAX_HUFF_BITS + 1],
                first_symbol: [0u16; MAX_HUFF_BITS + 1],
                symbols: Vec::new(),
                fast_table: [(0, 0); FAST_HUFF_SIZE],
            });
        }

        let mut left: i32 = 1;
        for &count in &counts[1..=MAX_HUFF_BITS] {
            left = (left << 1) - count as i32;
            if left < 0 {
                return Err(corrupt_gzip("oversubscribed Huffman table"));
            }
        }

        let mut first_code = [0u32; MAX_HUFF_BITS + 1];
        let mut first_symbol = [0u16; MAX_HUFF_BITS + 1];
        let mut code: u32 = 0;
        let mut sym_idx: u16 = 0;
        for len in 1..=MAX_HUFF_BITS {
            first_code[len] = code;
            first_symbol[len] = sym_idx;
            code = (code + counts[len] as u32) << 1;
            sym_idx += counts[len];
        }

        let mut next_offset = first_symbol;
        let mut next_code = first_code;
        let mut symbols = vec![0u16; total_symbols];
        let mut fast_table = [(0u16, 0u8); FAST_HUFF_SIZE];

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = len as usize;
            let idx = next_offset[l] as usize;
            symbols[idx] = sym as u16;
            next_offset[l] += 1;

            let c = next_code[l];
            next_code[l] += 1;
            if l <= FAST_HUFF_BITS {
                let rev = ((c as u16).reverse_bits() >> (16 - len)) as usize;
                let step = 1usize << l;
                let mut slot = rev;
                while slot < FAST_HUFF_SIZE {
                    fast_table[slot] = (sym as u16, len);
                    slot += step;
                }
            }
        }

        Ok(Self {
            counts,
            first_code,
            first_symbol,
            symbols,
            fast_table,
        })
    }

    fn fixed_lit_len() -> &'static Self {
        static TABLE: OnceLock<HuffmanTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut lengths = [0u8; 288];
            lengths[0..=143].fill(8);
            lengths[144..=255].fill(9);
            lengths[256..=279].fill(7);
            lengths[280..=287].fill(8);
            Self::from_lengths(&lengths).expect("RFC 1951 fixed lit/len table is valid")
        })
    }

    fn fixed_dist() -> &'static Self {
        static TABLE: OnceLock<HuffmanTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            let lengths = [5u8; 32];
            Self::from_lengths(&lengths).expect("RFC 1951 fixed dist table is valid")
        })
    }

    fn decode<R: Read>(&self, br: &mut BitReader<R>) -> Result<u16, ConnectorError> {
        if self.symbols.is_empty() {
            return Err(corrupt_gzip("empty Huffman table referenced"));
        }
        br.fill_bits(FAST_HUFF_BITS as u8)?;
        if br.bit_count > 0 {
            let peek = (br.bit_buf & ((FAST_HUFF_SIZE - 1) as u64)) as usize;
            let (sym, len) = self.fast_table[peek];
            if len > 0 && len <= br.bit_count {
                br.consume_bits(len);
                return Ok(sym);
            }
        }

        let mut code: u32 = 0;
        for len in 1..=MAX_HUFF_BITS {
            code = (code << 1) | br.read_bit()?;
            let count = self.counts[len] as u32;
            let first = self.first_code[len];
            if count > 0 && code >= first && (code - first) < count {
                let idx = self.first_symbol[len] as usize + (code - first) as usize;
                return Ok(self.symbols[idx]);
            }
        }
        Err(corrupt_gzip("invalid Huffman symbol in deflate stream"))
    }
}

struct InflateOutput<F> {
    window: [u8; DEFLATE_WINDOW_SIZE],
    win_pos: usize,
    total_written: u64,
    out_buf: Vec<u8>,
    crc32: u32,
    isize_mod32: u32,
    sink: F,
}

impl<F> InflateOutput<F>
where
    F: FnMut(&[u8]) -> Result<(), ConnectorError>,
{
    fn new(sink: F) -> Self {
        Self {
            window: [0u8; DEFLATE_WINDOW_SIZE],
            win_pos: 0,
            total_written: 0,
            out_buf: Vec::with_capacity(DEFLATE_FLUSH_THRESHOLD),
            crc32: 0,
            isize_mod32: 0,
            sink,
        }
    }

    fn reset_member(&mut self) {
        self.win_pos = 0;
        self.total_written = 0;
        self.crc32 = 0;
        self.isize_mod32 = 0;
    }

    fn push_byte(&mut self, byte: u8) -> Result<(), ConnectorError> {
        self.window[self.win_pos] = byte;
        self.win_pos = (self.win_pos + 1) & (DEFLATE_WINDOW_SIZE - 1);
        self.total_written += 1;
        self.out_buf.push(byte);
        if self.out_buf.len() >= DEFLATE_FLUSH_THRESHOLD {
            self.flush()?;
        }
        Ok(())
    }

    fn copy_match(&mut self, distance: usize, length: usize) -> Result<(), ConnectorError> {
        if distance == 0 || distance > DEFLATE_WINDOW_SIZE || (distance as u64) > self.total_written
        {
            return Err(corrupt_gzip("deflate back-reference exceeds window"));
        }
        for _ in 0..length {
            let src = (self.win_pos + DEFLATE_WINDOW_SIZE - distance) & (DEFLATE_WINDOW_SIZE - 1);
            let byte = self.window[src];
            self.push_byte(byte)?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ConnectorError> {
        if self.out_buf.is_empty() {
            return Ok(());
        }
        self.crc32 = crc32_update(self.crc32, &self.out_buf);
        self.isize_mod32 = self.isize_mod32.wrapping_add(self.out_buf.len() as u32);
        (self.sink)(&self.out_buf)?;
        self.out_buf.clear();
        Ok(())
    }
}

fn decode_huffman_block<R: Read, F: FnMut(&[u8]) -> Result<(), ConnectorError>>(
    br: &mut BitReader<R>,
    lit_len: &HuffmanTable,
    dist: &HuffmanTable,
    out: &mut InflateOutput<F>,
) -> Result<(), ConnectorError> {
    loop {
        let sym = lit_len.decode(br)?;
        match sym {
            0..=255 => out.push_byte(sym as u8)?,
            256 => return Ok(()),
            257..=285 => {
                let len_idx = (sym - 257) as usize;
                let length =
                    LEN_BASE[len_idx] as usize + br.read_bits(LEN_EXTRA[len_idx])? as usize;
                let dist_sym = dist.decode(br)? as usize;
                if dist_sym >= 30 {
                    return Err(corrupt_gzip("invalid deflate distance symbol"));
                }
                let distance =
                    DIST_BASE[dist_sym] as usize + br.read_bits(DIST_EXTRA[dist_sym])? as usize;
                out.copy_match(distance, length)?;
            }
            _ => return Err(corrupt_gzip("invalid deflate literal/length symbol")),
        }
    }
}

fn read_dynamic_tables<R: Read>(
    br: &mut BitReader<R>,
) -> Result<(HuffmanTable, HuffmanTable), ConnectorError> {
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err(corrupt_gzip("invalid dynamic Huffman header counts"));
    }

    let mut cl_lengths = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut all_lengths = Vec::with_capacity(total);
    while all_lengths.len() < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => all_lengths.push(sym as u8),
            16 => {
                let Some(&prev) = all_lengths.last() else {
                    return Err(corrupt_gzip("repeat code without prior length"));
                };
                let repeat = br.read_bits(2)? as usize + 3;
                if all_lengths.len() + repeat > total {
                    return Err(corrupt_gzip("code length repeat overflows table"));
                }
                all_lengths.extend(std::iter::repeat_n(prev, repeat));
            }
            17 => {
                let repeat = br.read_bits(3)? as usize + 3;
                if all_lengths.len() + repeat > total {
                    return Err(corrupt_gzip("zero repeat overflows table"));
                }
                all_lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            18 => {
                let repeat = br.read_bits(7)? as usize + 11;
                if all_lengths.len() + repeat > total {
                    return Err(corrupt_gzip("long zero repeat overflows table"));
                }
                all_lengths.extend(std::iter::repeat_n(0u8, repeat));
            }
            _ => return Err(corrupt_gzip("invalid code-length symbol")),
        }
    }

    if all_lengths[256] == 0 {
        return Err(corrupt_gzip(
            "dynamic Huffman block missing end-of-block symbol",
        ));
    }

    let lit_len = HuffmanTable::from_lengths(&all_lengths[..hlit])?;
    let dist = HuffmanTable::from_lengths(&all_lengths[hlit..])?;
    Ok((lit_len, dist))
}

fn read_gzip_header<R: Read>(br: &mut BitReader<R>, first_byte: u8) -> Result<(), ConnectorError> {
    let id2 = br.read_aligned_byte()?;
    if first_byte != 0x1f || id2 != 0x8b {
        return Err(corrupt_gzip("invalid gzip magic header"));
    }
    let cm = br.read_aligned_byte()?;
    if cm != 8 {
        return Err(corrupt_gzip("unsupported gzip compression method"));
    }
    let flg = br.read_aligned_byte()?;
    if flg & 0xe0 != 0 {
        return Err(corrupt_gzip("reserved gzip header flags set"));
    }
    let mut fixed = [0u8; 6]; // MTIME (4) + XFL (1) + OS (1)
    br.read_aligned_exact(&mut fixed)?;

    let mut header_crc = crc32_update(0, &[first_byte, id2, cm, flg]);
    header_crc = crc32_update(header_crc, &fixed);

    if flg & 0x04 != 0 {
        let xlen = br.read_aligned_u16_le()?;
        header_crc = crc32_update(header_crc, &xlen.to_le_bytes());
        for _ in 0..xlen {
            let b = br.read_aligned_byte()?;
            header_crc = crc32_update(header_crc, &[b]);
        }
    }
    if flg & 0x08 != 0 {
        loop {
            let b = br.read_aligned_byte()?;
            header_crc = crc32_update(header_crc, &[b]);
            if b == 0 {
                break;
            }
        }
    }
    if flg & 0x10 != 0 {
        loop {
            let b = br.read_aligned_byte()?;
            header_crc = crc32_update(header_crc, &[b]);
            if b == 0 {
                break;
            }
        }
    }
    if flg & 0x02 != 0 {
        let expected_crc16 = br.read_aligned_u16_le()?;
        if (header_crc & 0xffff) as u16 != expected_crc16 {
            return Err(corrupt_gzip("gzip header CRC16 mismatch"));
        }
    }
    Ok(())
}

/// Decompresses a single- or multi-member RFC 1952 GZIP stream incrementally into `sink`.
///
/// Uses constant memory (32 KiB DEFLATE window + 16 KiB output buffer) and validates
/// CRC-32 and ISIZE trailers on every gzip member.
pub fn gunzip_stream<R, F>(reader: R, sink: F) -> Result<(), ConnectorError>
where
    R: Read,
    F: FnMut(&[u8]) -> Result<(), ConnectorError>,
{
    let mut br = BitReader::new(reader);
    let first_byte = br
        .read_aligned_byte_opt()?
        .ok_or_else(|| corrupt_gzip("empty gzip archive"))?;

    let fixed_lit_len = HuffmanTable::fixed_lit_len();
    let fixed_dist = HuffmanTable::fixed_dist();
    let mut out = InflateOutput::new(sink);
    let mut next_first = Some(first_byte);

    while let Some(id1) = next_first {
        read_gzip_header(&mut br, id1)?;
        out.reset_member();

        loop {
            let bfinal = br.read_bits(1)?;
            let btype = br.read_bits(2)?;
            match btype {
                0 => {
                    br.align_to_byte();
                    let len = br.read_aligned_u16_le()?;
                    let nlen = br.read_aligned_u16_le()?;
                    if len != !nlen {
                        return Err(corrupt_gzip("corrupt stored deflate block length"));
                    }
                    for _ in 0..len {
                        let b = br.read_aligned_byte()?;
                        out.push_byte(b)?;
                    }
                }
                1 => decode_huffman_block(&mut br, fixed_lit_len, fixed_dist, &mut out)?,
                2 => {
                    let (dyn_lit, dyn_dist) = read_dynamic_tables(&mut br)?;
                    decode_huffman_block(&mut br, &dyn_lit, &dyn_dist, &mut out)?;
                }
                _ => return Err(corrupt_gzip("invalid deflate block type 3")),
            }
            if bfinal != 0 {
                break;
            }
        }

        out.flush()?;
        br.align_to_byte();

        let expected_crc = br.read_aligned_u32_le()?;
        let expected_isize = br.read_aligned_u32_le()?;
        if out.crc32 != expected_crc || out.isize_mod32 != expected_isize {
            return Err(corrupt_gzip("gzip CRC32/ISIZE trailer mismatch"));
        }

        next_first = br.read_aligned_byte_opt()?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Single-Entry Streaming TAR Extractor (exact port of `connector.js::Extract`)
// ---------------------------------------------------------------------------

fn tar_header_text(header: &[u8], from: usize, to: usize) -> std::borrow::Cow<'_, str> {
    let slice = &header[from..to];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end])
}

fn tar_name_matches(prefix: &str, base: &str, wanted: &str) -> bool {
    if prefix.is_empty() {
        base == wanted
    } else {
        wanted.len() == prefix.len() + 1 + base.len()
            && wanted.starts_with(prefix)
            && wanted.as_bytes()[prefix.len()] == b'/'
            && wanted.ends_with(base)
    }
}

fn parse_tar_octal(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    u64::from_str_radix(trimmed, 8).ok()
}

fn open_exclusive_executable(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o755);
    }
    opts.open(path)
}

/// Streaming single-entry tar extractor matching `opensky/app/connector.js`'s `Extract`.
///
/// Archive member names never become filesystem paths: every entry other than the
/// single exact `wanted` regular file is skipped, symlinks and directories are ignored,
/// zero-length or duplicate matching entries fail with [`DownloadErrorKind::Changed`],
/// and disk-full writes fail with [`DownloadErrorKind::Space`].
pub struct TarStreamExtractor {
    wanted: String,
    output_tmp: PathBuf,
    rest: Vec<u8>,
    left: u64,
    padding: u64,
    found: bool,
    file: Option<File>,
}

impl TarStreamExtractor {
    /// Creates a new extractor writing the matching `wanted` entry into `output_tmp`.
    pub fn new(wanted: impl Into<String>, output_tmp: impl Into<PathBuf>) -> Self {
        Self {
            wanted: wanted.into(),
            output_tmp: output_tmp.into(),
            rest: Vec::new(),
            left: 0,
            padding: 0,
            found: false,
            file: None,
        }
    }

    /// Returns `true` once the complete wanted entry has been extracted and closed.
    pub fn found(&self) -> bool {
        self.found
    }

    /// Feeds the next chunk of uncompressed tar bytes into the state machine.
    pub fn take(&mut self, chunk: &[u8]) -> Result<(), ConnectorError> {
        let combined: Vec<u8>;
        let mut data: &[u8] = if self.rest.is_empty() {
            chunk
        } else {
            combined = [self.rest.as_slice(), chunk].concat();
            self.rest.clear();
            &combined
        };

        while !data.is_empty() {
            if self.left > 0 {
                let part_len = self.left.min(data.len() as u64) as usize;
                let part = &data[..part_len];
                if let Some(file) = self.file.as_mut() {
                    file.write_all(part)
                        .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
                }
                self.left -= part_len as u64;
                data = &data[part_len..];
                if self.left == 0
                    && let Some(file) = self.file.take()
                {
                    drop(file);
                    self.found = true;
                }
                continue;
            }

            if self.padding > 0 {
                let skip = self.padding.min(data.len() as u64) as usize;
                self.padding -= skip as u64;
                data = &data[skip..];
                continue;
            }

            if data.len() < 512 {
                break;
            }

            let header = &data[..512];
            data = &data[512..];

            if header.iter().all(|&b| b == 0) {
                continue;
            }

            let size_text = tar_header_text(header, 124, 136);
            let Some(size) = parse_tar_octal(&size_text) else {
                return Err(ConnectorError::with_detail(
                    DownloadErrorKind::Changed,
                    false,
                    "invalid tar octal size",
                ));
            };
            if size > MAX_TAR_ENTRY_BYTES {
                return Err(ConnectorError::with_detail(
                    DownloadErrorKind::Changed,
                    false,
                    "tar entry exceeds 2 GB limit",
                ));
            }

            self.left = size;
            self.padding = (512 - (size % 512)) % 512;

            let typeflag = header[156];
            let is_regular = typeflag == b'0' || typeflag == 0;
            if is_regular {
                let prefix = tar_header_text(header, 345, 500);
                let base = tar_header_text(header, 0, 100);
                if tar_name_matches(&prefix, &base, &self.wanted) {
                    if size == 0 || self.found {
                        return Err(ConnectorError::with_detail(
                            DownloadErrorKind::Changed,
                            false,
                            "tar entry empty or duplicated",
                        ));
                    }
                    let file = open_exclusive_executable(&self.output_tmp)
                        .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
                    self.file = Some(file);
                }
            }
        }

        if !data.is_empty() {
            self.rest.extend_from_slice(data);
        }
        Ok(())
    }

    /// Completes extraction, verifying that the wanted entry was found in full.
    pub fn finish(mut self) -> Result<(), ConnectorError> {
        self.file.take();
        if !self.found || self.left > 0 {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Changed,
                false,
                "expected entry missing or truncated in connector archive",
            ));
        }
        Ok(())
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            remove_file_if_exists(&self.path);
        }
    }
}

/// Extracts a single regular file `wanted_entry` from a gzipped tar reader into `output`.
///
/// Writes into `<output>.new`, flushes the file to stable storage, and atomically renames
/// it onto `output`. Always cleans up `<output>.new` on failure.
pub fn extract_from_reader<R: Read>(
    reader: R,
    wanted_entry: &str,
    output: &Path,
) -> Result<(), ConnectorError> {
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    }

    let tmp_path = append_path_suffix(output, ".new");
    remove_file_if_exists(&tmp_path);
    let mut guard = TempFileGuard::new(tmp_path.clone());

    {
        let mut extractor = TarStreamExtractor::new(wanted_entry, &tmp_path);
        gunzip_stream(reader, |chunk| extractor.take(chunk))?;
        extractor.finish()?;
    }

    flush_file(&tmp_path).map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    fs::rename(&tmp_path, output)
        .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    guard.disarm();
    Ok(())
}

/// Extracts a single regular file `wanted_entry` from a `.tgz` archive on disk into `output`.
///
/// Exact Rust equivalent of `opensky/app/connector.js::extract(archive, name, output)`.
pub fn extract(archive: &Path, wanted_entry: &str, output: &Path) -> Result<(), ConnectorError> {
    let file =
        File::open(archive).map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    extract_from_reader(file, wanted_entry, output)
}

/// Asynchronous wrapper around [`extract`] using `tokio::task::spawn_blocking`.
pub async fn extract_async(
    archive: PathBuf,
    wanted_entry: String,
    output: PathBuf,
) -> Result<(), ConnectorError> {
    tokio::task::spawn_blocking(move || extract(&archive, &wanted_entry, &output))
        .await
        .map_err(|e| {
            ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                format!("extraction task failed: {e}"),
            )
        })?
}

// ---------------------------------------------------------------------------
// Resumable Verified Downloader (matching `opensky/app/download.js`)
// ---------------------------------------------------------------------------

/// Streaming HTTP response returned by [`DownloadTransport`].
pub struct DownloadResponse {
    /// Final URL after any redirects (must use `https://`).
    pub final_url: String,
    /// HTTP status code (`200` or `206` expected).
    pub status: u16,
    /// Streaming byte chunks from the response body.
    pub body: Pin<Box<dyn Stream<Item = Result<Vec<u8>, ConnectorError>> + Send>>,
}

/// Boxed future returned by [`DownloadTransport::get`].
pub type DownloadTransportFuture<'a> =
    Pin<Box<dyn Future<Output = Result<DownloadResponse, ConnectorError>> + Send + 'a>>;

/// Pluggable HTTP transport for resumable HTTPS downloads.
pub trait DownloadTransport: Send + Sync {
    fn get(
        &self,
        url: &str,
        range_start: Option<u64>,
        cancel: Option<CancelToken>,
    ) -> DownloadTransportFuture<'_>;
}

/// Production [`DownloadTransport`] backed by `reqwest::Client`.
#[derive(Debug, Clone)]
pub struct ReqwestDownloadTransport {
    client: reqwest::Client,
}

impl ReqwestDownloadTransport {
    /// Creates a new transport with a default `reqwest::Client`.
    pub fn new() -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder().build()?;
        Ok(Self { client })
    }

    /// Wraps a caller-provided `reqwest::Client`.
    pub fn from_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

fn classify_reqwest_error(err: &reqwest::Error) -> ConnectorError {
    let mut chain = err.to_string();
    let mut source = std::error::Error::source(err);
    while let Some(src) = source {
        chain.push_str(": ");
        chain.push_str(&src.to_string());
        source = src.source();
    }
    let lower = chain.to_ascii_lowercase();
    let is_cert = lower.contains("certificate")
        || lower.contains("unknownissuer")
        || lower.contains("self signed")
        || lower.contains("self-signed")
        || lower.contains("cert_untrusted")
        || lower.contains("cert_has_expired")
        || lower.contains("cert_not_yet_valid")
        || lower.contains("cert_revoked")
        || lower.contains("altname")
        || lower.contains("badcertificate");
    if is_cert {
        ConnectorError::with_detail(DownloadErrorKind::Certificate, false, chain)
    } else {
        ConnectorError::with_detail(DownloadErrorKind::Stopped, true, chain)
    }
}

impl DownloadTransport for ReqwestDownloadTransport {
    fn get(
        &self,
        url: &str,
        range_start: Option<u64>,
        cancel: Option<CancelToken>,
    ) -> DownloadTransportFuture<'_> {
        let url = url.to_string();
        Box::pin(async move {
            if let Some(token) = cancel.as_ref() {
                token.check()?;
            }
            let mut req = self.client.get(&url);
            if let Some(start) = range_start
                && start > 0
            {
                req = req.header(reqwest::header::RANGE, format!("bytes={start}-"));
            }

            let response = match cancel.as_ref() {
                Some(token) => {
                    tokio::select! {
                        biased;
                        _ = token.cancelled() => {
                            return Err(ConnectorError::new(DownloadErrorKind::Cancelled));
                        }
                        res = req.send() => res.map_err(|e| classify_reqwest_error(&e))?,
                    }
                }
                None => req.send().await.map_err(|e| classify_reqwest_error(&e))?,
            };

            let status = response.status().as_u16();
            let final_url = response.url().to_string();
            let stream = response.bytes_stream().map(|item| match item {
                Ok(bytes) => Ok(bytes.to_vec()),
                Err(err) => Err(classify_reqwest_error(&err)),
            });

            Ok(DownloadResponse {
                final_url,
                status,
                body: Box::pin(stream),
            })
        })
    }
}

/// Downloads a pinned file with automatic resume, retry backoff, disk-space preflight,
/// HTTPS enforcement, digest verification, and durable flush-before-rename.
pub async fn download_file(
    spec: &DownloadSpec,
    file: &Path,
    transport: &dyn DownloadTransport,
    options: &DownloadOptions,
) -> Result<PathBuf, ConnectorError> {
    let part = append_path_suffix(file, ".part");
    let mut from = file_size_if_exists(&part);
    let mut arrived = false;
    let mut tries = 0usize;

    loop {
        match download_attempt(spec, file, &part, transport, options).await {
            Ok(path) => return Ok(path),
            Err(err) => {
                let now = file_size_if_exists(&part);
                arrived |= now > from;
                if now.saturating_sub(from) > spec.size / 1000 {
                    from = now;
                    tries = 0;
                }
                if !err.passing || !arrived || tries >= options.retry_pauses.len() {
                    return Err(err);
                }
            }
        }

        let pause = options.retry_pauses[tries];
        tries += 1;
        match options.cancel.as_ref() {
            Some(token) => {
                tokio::select! {
                    biased;
                    _ = token.cancelled() => {
                        return Err(ConnectorError::new(DownloadErrorKind::Cancelled));
                    }
                    _ = tokio::time::sleep(pause) => {}
                }
            }
            None => tokio::time::sleep(pause).await,
        }
    }
}

async fn download_attempt(
    spec: &DownloadSpec,
    file: &Path,
    part: &Path,
    transport: &dyn DownloadTransport,
    options: &DownloadOptions,
) -> Result<PathBuf, ConnectorError> {
    if let Some(token) = options.cancel.as_ref() {
        token.check()?;
    }

    if let Some(parent) = file.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    }

    if fs::metadata(file).is_ok_and(|m| m.len() == spec.size) {
        if let Some(progress) = options.progress.as_ref() {
            progress(spec.size, spec.size);
        }
        return Ok(file.to_path_buf());
    }

    let mut have = file_size_if_exists(part);
    if have > spec.size {
        remove_file_if_exists(part);
        have = 0;
    }

    if let Some(parent) = file.parent()
        && let Some(free_bytes) = available_disk_space(parent)
    {
        let needed = spec
            .size
            .saturating_sub(have)
            .saturating_add(options.disk_headroom_bytes);
        if free_bytes < needed {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Space,
                false,
                format!("need {needed} free bytes, only {free_bytes} available"),
            ));
        }
    }

    if have < spec.size {
        let mut handle = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(part)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Stopped))?;
        handle
            .seek(SeekFrom::End(0))
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Stopped))?;

        let range_start = (have > 0).then_some(have);
        let resp_fut = transport.get(&spec.url, range_start, options.cancel.clone());
        let mut response = match options.cancel.as_ref() {
            Some(token) => {
                tokio::select! {
                    biased;
                    _ = token.cancelled() => {
                        return Err(ConnectorError::new(DownloadErrorKind::Cancelled));
                    }
                    _ = tokio::time::sleep(options.stall_timeout) => {
                        return Err(ConnectorError::with_detail(
                            DownloadErrorKind::Stopped,
                            true,
                            "download request timed out waiting for headers",
                        ));
                    }
                    res = resp_fut => res?,
                }
            }
            None => {
                tokio::select! {
                    _ = tokio::time::sleep(options.stall_timeout) => {
                        return Err(ConnectorError::with_detail(
                            DownloadErrorKind::Stopped,
                            true,
                            "download request timed out waiting for headers",
                        ));
                    }
                    res = resp_fut => res?,
                }
            }
        };

        if let Some(token) = options.cancel.as_ref() {
            token.check()?;
        }

        let effective_url = if response.final_url.is_empty() {
            spec.url.as_str()
        } else {
            response.final_url.as_str()
        };
        let parsed = reqwest::Url::parse(effective_url).map_err(|_| {
            ConnectorError::with_detail(DownloadErrorKind::Failed, false, "invalid download URL")
        })?;
        if parsed.scheme() != "https" {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                "connector download requires https://",
            ));
        }

        if have > 0 && response.status == 200 {
            handle
                .set_len(0)
                .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Stopped))?;
            handle
                .seek(SeekFrom::Start(0))
                .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Stopped))?;
            have = 0;
        } else {
            let expected_status = if have > 0 { 206 } else { 200 };
            if response.status != expected_status {
                let passing = response.status >= 500 || response.status == 429;
                return Err(ConnectorError::with_detail(
                    DownloadErrorKind::Failed,
                    passing,
                    format!("unexpected HTTP status {}", response.status),
                ));
            }
        }

        if let Some(progress) = options.progress.as_ref() {
            progress(have, spec.size);
        }

        let mut overlong = false;
        let stream_result: Result<(), ConnectorError> = async {
            loop {
                let next_item = match options.cancel.as_ref() {
                    Some(token) => {
                        tokio::select! {
                            biased;
                            _ = token.cancelled() => {
                                return Err(ConnectorError::new(DownloadErrorKind::Cancelled));
                            }
                            _ = tokio::time::sleep(options.stall_timeout) => {
                                return Err(ConnectorError::with_detail(
                                    DownloadErrorKind::Stopped,
                                    true,
                                    "download stalled waiting for body chunk",
                                ));
                            }
                            item = response.body.next() => item,
                        }
                    }
                    None => {
                        tokio::select! {
                            _ = tokio::time::sleep(options.stall_timeout) => {
                                return Err(ConnectorError::with_detail(
                                    DownloadErrorKind::Stopped,
                                    true,
                                    "download stalled waiting for body chunk",
                                ));
                            }
                            item = response.body.next() => item,
                        }
                    }
                };

                let Some(chunk_res) = next_item else {
                    break;
                };
                if let Some(token) = options.cancel.as_ref() {
                    token.check()?;
                }
                let chunk = chunk_res?;
                have = have.saturating_add(chunk.len() as u64);
                if have > spec.size {
                    overlong = true;
                    return Err(ConnectorError::with_detail(
                        DownloadErrorKind::Changed,
                        false,
                        "download exceeded expected size",
                    ));
                }
                handle
                    .write_all(&chunk)
                    .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Stopped))?;
                if let Some(progress) = options.progress.as_ref() {
                    progress(have, spec.size);
                }
            }
            Ok(())
        }
        .await;

        drop(handle);
        if overlong {
            remove_file_if_exists(part);
        }
        stream_result?;

        if let Some(token) = options.cancel.as_ref() {
            token.check()?;
        }
        if have < spec.size {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Stopped,
                true,
                format!("download ended early at {have}/{} bytes", spec.size),
            ));
        }
    } else if let Some(progress) = options.progress.as_ref() {
        progress(spec.size, spec.size);
    }

    let part_path = part.to_path_buf();
    let algorithm = spec.algorithm;
    let encoding = spec.encoding;
    let cancel_clone = options.cancel.clone();
    let actual_digest = tokio::task::spawn_blocking(move || {
        hash_file(&part_path, algorithm, encoding, cancel_clone.as_ref())
    })
    .await
    .map_err(|e| {
        ConnectorError::with_detail(
            DownloadErrorKind::Failed,
            false,
            format!("checksum task failed: {e}"),
        )
    })??;

    if let Some(token) = options.cancel.as_ref() {
        token.check()?;
    }
    if actual_digest != spec.digest {
        remove_file_if_exists(part);
        return Err(ConnectorError::with_detail(
            DownloadErrorKind::Changed,
            false,
            "archive digest mismatch",
        ));
    }

    let part_for_flush = part.to_path_buf();
    tokio::task::spawn_blocking(move || flush_file(&part_for_flush))
        .await
        .map_err(|e| {
            ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                format!("flush task failed: {e}"),
            )
        })?
        .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;

    fs::rename(part, file).map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;
    Ok(file.to_path_buf())
}

// ---------------------------------------------------------------------------
// Connector Manager & Module-Level API (exact port of `opensky/app/connector.js`)
// ---------------------------------------------------------------------------

/// Boxed future returned by [`ArchiveDownloader::download`].
pub type ArchiveDownloadFuture<'a> =
    Pin<Box<dyn Future<Output = Result<PathBuf, ConnectorError>> + Send + 'a>>;

/// Pluggable archive downloader invoked by [`ConnectorManager`].
///
/// The default implementation delegates to [`download_file`] over [`ReqwestDownloadTransport`].
pub trait ArchiveDownloader: Send + Sync {
    fn download(
        &self,
        spec: DownloadSpec,
        archive_path: PathBuf,
        options: DownloadOptions,
    ) -> ArchiveDownloadFuture<'_>;
}

struct TransportArchiveDownloader {
    transport: Arc<dyn DownloadTransport>,
}

impl ArchiveDownloader for TransportArchiveDownloader {
    fn download(
        &self,
        spec: DownloadSpec,
        archive_path: PathBuf,
        options: DownloadOptions,
    ) -> ArchiveDownloadFuture<'_> {
        let transport = Arc::clone(&self.transport);
        Box::pin(
            async move { download_file(&spec, &archive_path, transport.as_ref(), &options).await },
        )
    }
}

struct LazyReqwestArchiveDownloader {
    transport: OnceLock<Result<Arc<ReqwestDownloadTransport>, String>>,
}

impl LazyReqwestArchiveDownloader {
    fn new() -> Self {
        Self {
            transport: OnceLock::new(),
        }
    }
}

impl ArchiveDownloader for LazyReqwestArchiveDownloader {
    fn download(
        &self,
        spec: DownloadSpec,
        archive_path: PathBuf,
        options: DownloadOptions,
    ) -> ArchiveDownloadFuture<'_> {
        Box::pin(async move {
            let transport_res = self.transport.get_or_init(|| {
                ReqwestDownloadTransport::new()
                    .map(Arc::new)
                    .map_err(|e| e.to_string())
            });
            let transport = match transport_res {
                Ok(t) => Arc::clone(t),
                Err(msg) => {
                    return Err(ConnectorError::with_detail(
                        DownloadErrorKind::Failed,
                        false,
                        format!("failed to initialize HTTP client: {msg}"),
                    ));
                }
            };
            download_file(&spec, &archive_path, transport.as_ref(), &options).await
        })
    }
}

struct InFlightInstall {
    id: u64,
    rx: watch::Receiver<Option<Result<PathBuf, ConnectorError>>>,
}

struct InFlightGuard<'a> {
    slot: &'a Mutex<Option<InFlightInstall>>,
    id: u64,
    armed: bool,
}

impl<'a> InFlightGuard<'a> {
    fn new(slot: &'a Mutex<Option<InFlightInstall>>, id: u64) -> Self {
        Self {
            slot,
            id,
            armed: true,
        }
    }

    fn clear_now(&mut self) {
        if self.armed {
            self.armed = false;
            if let Ok(mut guard) = self.slot.lock()
                && guard.as_ref().is_some_and(|entry| entry.id == self.id)
            {
                *guard = None;
            }
        }
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.clear_now();
    }
}

/// Manages installation, repair, path lookup, and single-flight coalescing for
/// the pinned Codex CLI + desktop host binaries.
pub struct ConnectorManager {
    version: String,
    platform_arch: Option<(&'static str, &'static str)>,
    folder: Mutex<PathBuf>,
    downloader: Arc<dyn ArchiveDownloader>,
    in_flight: Mutex<Option<InFlightInstall>>,
    next_flight_id: AtomicU64,
}

impl Default for ConnectorManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectorManager {
    /// Creates a manager targeting the current host platform with an unset folder.
    pub fn new() -> Self {
        Self {
            version: CONNECTOR_VERSION.to_string(),
            platform_arch: current_platform_arch(),
            folder: Mutex::new(PathBuf::new()),
            downloader: Arc::new(LazyReqwestArchiveDownloader::new()),
            in_flight: Mutex::new(None),
            next_flight_id: AtomicU64::new(1),
        }
    }

    /// Creates a manager targeting the current host platform rooted at `folder`.
    pub fn with_folder(folder: impl Into<PathBuf>) -> Self {
        let mgr = Self::new();
        mgr.use_connector_folder(folder);
        mgr
    }

    /// Creates a manager pinned to an explicit `(platform, arch)` pair (e.g. `"win32"`, `"x64"`).
    pub fn for_platform(
        folder: impl Into<PathBuf>,
        platform: &'static str,
        arch: &'static str,
    ) -> Self {
        Self {
            version: CONNECTOR_VERSION.to_string(),
            platform_arch: Some((platform, arch)),
            folder: Mutex::new(folder.into()),
            downloader: Arc::new(LazyReqwestArchiveDownloader::new()),
            in_flight: Mutex::new(None),
            next_flight_id: AtomicU64::new(1),
        }
    }

    /// Replaces the HTTP transport used for archive downloads.
    pub fn with_transport(mut self, transport: Arc<dyn DownloadTransport>) -> Self {
        self.downloader = Arc::new(TransportArchiveDownloader { transport });
        self
    }

    /// Replaces the archive downloader directly (useful for testing package layouts).
    pub fn with_downloader(mut self, downloader: Arc<dyn ArchiveDownloader>) -> Self {
        self.downloader = downloader;
        self
    }

    /// Returns the pinned Codex connector version string.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Sets the root folder where versioned connector binaries are stored.
    pub fn use_connector_folder(&self, dir: impl Into<PathBuf>) {
        if let Ok(mut guard) = self.folder.lock() {
            *guard = dir.into();
        }
    }

    /// Returns the currently configured connector folder.
    pub fn folder(&self) -> PathBuf {
        self.folder.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Returns the pinned [`ConnectorBuild`] for this manager's platform/architecture.
    pub fn build(&self) -> Option<&'static ConnectorBuild> {
        let (platform, arch) = self.platform_arch?;
        lookup_build(platform, arch)
    }

    /// Returns the installed Codex CLI path iff both `codex` and `codex-code-mode-host`
    /// exist as non-empty regular files under `<folder>/<version>/`.
    pub fn connector_path(&self) -> Option<PathBuf> {
        let folder = self.folder();
        if folder.as_os_str().is_empty() {
            return None;
        }
        let (program, host) = match self.build() {
            Some(b) => (b.program_name(), b.host_name()),
            None => (current_program_name(), current_host_name()),
        };
        let bin = folder.join(&self.version);
        let cli = bin.join(program);
        let host_bin = bin.join(host);
        if is_installed(&cli) && is_installed(&host_bin) {
            Some(cli)
        } else {
            None
        }
    }

    /// Returns the expected path to the companion `codex-code-mode-host` binary if installed.
    pub fn host_path(&self) -> Option<PathBuf> {
        let folder = self.folder();
        if folder.as_os_str().is_empty() {
            return None;
        }
        let host = self
            .build()
            .map(ConnectorBuild::host_name)
            .unwrap_or_else(current_host_name);
        let host_bin = folder.join(&self.version).join(host);
        is_installed(&host_bin).then_some(host_bin)
    }

    /// Installs or repairs the pinned Codex connector, coalescing concurrent callers
    /// so only one writer downloads and unpacks the archive at a time.
    pub async fn install_connector(
        &self,
        options: InstallOptions,
    ) -> Result<PathBuf, ConnectorError> {
        enum FlightAction {
            Join(watch::Receiver<Option<Result<PathBuf, ConnectorError>>>),
            Lead {
                tx: watch::Sender<Option<Result<PathBuf, ConnectorError>>>,
                id: u64,
            },
        }

        let action = {
            let mut slot = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(in_flight) = slot.as_ref() {
                FlightAction::Join(in_flight.rx.clone())
            } else {
                let (tx, rx) = watch::channel(None);
                let id = self.next_flight_id.fetch_add(1, Ordering::Relaxed);
                *slot = Some(InFlightInstall { id, rx });
                FlightAction::Lead { tx, id }
            }
        };

        let (tx, flight_id) = match action {
            FlightAction::Join(mut rx) => return wait_for_shared_install(&mut rx).await,
            FlightAction::Lead { tx, id } => (tx, id),
        };

        let mut guard = InFlightGuard::new(&self.in_flight, flight_id);
        let result = self.install_inner(options).await;
        guard.clear_now();
        let _ = tx.send(Some(result.clone()));
        result
    }

    async fn install_inner(&self, options: InstallOptions) -> Result<PathBuf, ConnectorError> {
        let folder = self.folder();
        let Some(build) = self.build() else {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                "no pinned connector build for this platform/arch",
            ));
        };
        if folder.as_os_str().is_empty() {
            return Err(ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                "connector folder is not configured",
            ));
        }

        if let Some(output) = self.connector_path() {
            return Ok(output);
        }

        let version_dir = folder.join(&self.version);
        let archive = version_dir.join("connector.tgz");
        // A crash may leave a completed file. Only trust a freshly verified
        // archive here. The downloader still resumes and checks a partial one.
        remove_file_if_exists(&archive);

        let spec = build.download_spec(&self.version);
        let download_opts = options.effective_download_options();
        self.downloader
            .download(spec, archive.clone(), download_opts)
            .await?;

        let _archive_cleanup = TempFileGuard::new(archive.clone());

        let host_name = build.host_name();
        let program_name = build.program_name();
        for name in [host_name, program_name] {
            if let Some(token) = options.effective_cancel() {
                token.check()?;
            }
            let file = version_dir.join(name);
            // Repair older installs without replacing a running executable.
            if !is_installed(&file) {
                let member = build.archive_member_path(name);
                extract_async(archive.clone(), member, file).await?;
            }
        }

        drop(_archive_cleanup);

        // Earlier versions are no longer used.
        cleanup_old_versions(&folder, &self.version)
            .map_err(|e| ConnectorError::from_io(&e, DownloadErrorKind::Failed))?;

        self.connector_path().ok_or_else(|| {
            ConnectorError::with_detail(
                DownloadErrorKind::Failed,
                false,
                "connector binaries missing after extraction",
            )
        })
    }
}

async fn wait_for_shared_install(
    rx: &mut watch::Receiver<Option<Result<PathBuf, ConnectorError>>>,
) -> Result<PathBuf, ConnectorError> {
    loop {
        if let Some(result) = rx.borrow().clone() {
            return result;
        }
        if rx.changed().await.is_err() {
            return Err(ConnectorError::new(DownloadErrorKind::Cancelled));
        }
    }
}

fn cleanup_old_versions(folder: &Path, keep_version: &str) -> io::Result<()> {
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy() == keep_version {
            continue;
        }
        let path = entry.path();
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if meta.is_dir() {
            match fs::remove_dir_all(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        } else {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

static DEFAULT_MANAGER: OnceLock<ConnectorManager> = OnceLock::new();

fn default_manager() -> &'static ConnectorManager {
    DEFAULT_MANAGER.get_or_init(ConnectorManager::new)
}

/// Configures the process-global connector installation directory (`useConnectorFolder`).
pub fn use_connector_folder(dir: impl Into<PathBuf>) {
    default_manager().use_connector_folder(dir);
}

/// Returns the installed Codex CLI path in the process-global connector folder (`connectorPath`).
pub fn connector_path() -> Option<PathBuf> {
    default_manager().connector_path()
}

/// Installs or repairs the pinned Codex connector in the process-global folder (`installConnector`).
pub async fn install_connector(options: InstallOptions) -> Result<PathBuf, ConnectorError> {
    default_manager().install_connector(options).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "skystrike_os_connector_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Minimal RFC 1952 GZIP stored-block encoder for building deterministic `.tgz` test fixtures.
    fn gzip_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 32);
        // Header: ID1, ID2, CM=8, FLG=0, MTIME=0, XFL=0, OS=255
        out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff]);
        let chunks: Vec<&[u8]> = if data.is_empty() {
            vec![&[][..]]
        } else {
            data.chunks(65_535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let bfinal = u8::from(idx + 1 == chunks.len());
            out.push(bfinal); // bfinal in bit 0, btype=00 in bits 1..2
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
        let crc = crc32_update(0, data);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    /// Builds a USTAR archive from `(name, prefix, data, typeflag)` tuples and wraps it in GZIP.
    fn build_tgz(entries: &[(&str, &str, &[u8], u8)]) -> Vec<u8> {
        let mut tar = Vec::new();
        for &(name, prefix, data, typeflag) in entries {
            let mut header = [0u8; 512];
            header[..name.len()].copy_from_slice(name.as_bytes());
            let size_oct = format!("{:011o}", data.len());
            header[124..124 + size_oct.len()].copy_from_slice(size_oct.as_bytes());
            header[156] = typeflag;
            if !prefix.is_empty() {
                header[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
            }
            tar.extend_from_slice(&header);
            tar.extend_from_slice(data);
            let pad = (512 - (data.len() % 512)) % 512;
            tar.resize(tar.len() + pad, 0);
        }
        tar.resize(tar.len() + 1024, 0);
        gzip_stored(&tar)
    }

    #[test]
    fn pinned_builds_match_opensky_manifest() {
        assert_eq!(CONNECTOR_VERSION, "0.178.0");
        assert_eq!(PINNED_BUILDS.len(), 6);

        let win = lookup_build_by_key("win32-x64").expect("win32-x64 build");
        assert_eq!(win.target, "x86_64-pc-windows-msvc");
        assert_eq!(win.size, 169_649_929);
        assert_eq!(win.program_name(), "codex.exe");
        assert_eq!(win.host_name(), "codex-code-mode-host.exe");
        assert_eq!(
            win.tarball_url(CONNECTOR_VERSION),
            "https://registry.npmjs.org/@openai/codex/-/codex-0.178.0-win32-x64.tgz"
        );
        assert_eq!(
            win.archive_member_path(win.program_name()),
            "package/vendor/x86_64-pc-windows-msvc/bin/codex.exe"
        );

        let mac = lookup_build("darwin", "arm64").expect("darwin-arm64 build");
        assert_eq!(mac.target, "aarch64-apple-darwin");
        assert_eq!(mac.program_name(), "codex");
        assert_eq!(mac.host_name(), "codex-code-mode-host");

        assert!(lookup_build_by_key("freebsd-x64").is_none());
    }

    #[test]
    fn sha512_and_sha256_match_fips_reference_vectors() {
        assert_eq!(
            compute_digest(b"", HashAlgorithm::Sha512, DigestEncoding::Base64),
            "z4PhNX7vuL3xVChQ1m2AB9Yg5AULVxXcg/SpIdNs6c5H0NE8XYXysP+DGNKHfuwvY7kxvUdBeoGlODJ6+SfaPg=="
        );
        assert_eq!(
            compute_digest(b"abc", HashAlgorithm::Sha512, DigestEncoding::Hex),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            compute_digest(b"abc", HashAlgorithm::Sha512, DigestEncoding::Base64),
            "3a81oZNherrMQXNJriBBMRLm+k6JqX6iCp7u5ktV05ohkpkqJ0/BqDa6PCOj/uu9RU1EI2Q86A4qmslPpUyknw=="
        );
        assert_eq!(
            compute_digest(b"", HashAlgorithm::Sha256, DigestEncoding::Hex),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            compute_digest(b"abc", HashAlgorithm::Sha256, DigestEncoding::Hex),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // Multi-block streaming consistency (>128 bytes for SHA-512)
        let payload = b"0123456789abcdef".repeat(25);
        let one_shot = compute_digest(&payload, HashAlgorithm::Sha512, DigestEncoding::Base64);
        let mut h = Sha512::new();
        for chunk in payload.chunks(17) {
            h.update(chunk);
        }
        let streamed = base64::engine::general_purpose::STANDARD.encode(h.finalize());
        assert_eq!(one_shot, streamed);
    }

    #[test]
    fn gunzip_decodes_stored_fixed_dynamic_and_multimember_streams() {
        // 1. Stored block (btype=0)
        let raw = b"stored block payload ".repeat(100);
        let stored_gz = gzip_stored(&raw);
        let mut decoded = Vec::new();
        gunzip_stream(&stored_gz[..], |c| {
            decoded.extend_from_slice(c);
            Ok(())
        })
        .expect("stored gzip");
        assert_eq!(decoded, raw);

        // 2. Fixed Huffman (btype=1) generated by Node zlib
        let fixed_gz = base64::engine::general_purpose::STANDARD
            .decode("H4sIAAAAAAAECstIzcnJV0jLrEhNUcgoTUvLTcxTKM8vyklRBABw4VJpGgAAAA==")
            .expect("valid base64");
        decoded.clear();
        gunzip_stream(&fixed_gz[..], |c| {
            decoded.extend_from_slice(c);
            Ok(())
        })
        .expect("fixed huffman gzip");
        assert_eq!(decoded, b"hello fixed huffman world!");

        // 3. Dynamic Huffman (btype=2) generated by Node zlib
        let dyn_gz = base64::engine::general_purpose::STANDARD
            .decode(
                "H4sIAAAAAAAACk2UQU7lQAxE95yCC4wU293tzkgc5n/4iAVCoxEbbs8i5SqvS7Ly3kvy+Pr+//PnOI7j7/Pt89/H7eV4vj++by/H06Mmq8ny2sI0eo0xrnG5xqhx2jUObaO2tXF1apw17omrS+Pi1WvbmrImdxw9NW4+6nmN2SBPHl3XaI3jVmMGOELjvcYT6rJRvtIdRmsgb3xaiB2p8VHjgNhsnO+UB7EuFGPKhNmpXsaYZ9kTpzGmYXShGGMG3E4FM9YccLvFaay54NaFYqy54XYqmbEntgbCmg6z0UBYM2B2KZix5oTZxsGYCbHROBhzQ+xSL2NMbI2CKR1aR6vFlANaU5DOlBNaTRzOlAmtQ7WcKU+oS1E6U1p5FYgzZUDsUC1nygGxKU5nygWx3lCYcsPsVC9nTGy7YbKlwaw3ErYMqJ3q5Yw5oXY3TMZcUOuNRDGhdqmYM2e9zZoY0yE2BBKMOSB2qVcw5qw3VhtbJryGOIItT7hbyhVsaRhNHMGWDrFDuYItB8SmMIMtF8RaI2HLhNihXsGYJ+Rl42RMq39wQ2HMqH+wegVjTqjdjZMxF9R6Q2HMXT+DVkzfJq6Op1+PdloWMQcAAA==",
            )
            .expect("valid base64");
        let mut expected_dyn = String::new();
        for i in 0..64 {
            expected_dyn.push_str(&format!(
                "entry-{i:04x}: alpha={} beta={}\n",
                (i * 17) % 97,
                (i * 31) % 89
            ));
        }
        decoded.clear();
        gunzip_stream(&dyn_gz[..], |c| {
            decoded.extend_from_slice(c);
            Ok(())
        })
        .expect("dynamic huffman gzip");
        assert_eq!(decoded, expected_dyn.as_bytes());

        // 4. Multi-member concatenated gzip
        let mut multi = gzip_stored(b"first-member-");
        multi.extend_from_slice(&fixed_gz);
        decoded.clear();
        gunzip_stream(&multi[..], |c| {
            decoded.extend_from_slice(c);
            Ok(())
        })
        .expect("multi-member gzip");
        assert_eq!(decoded, b"first-member-hello fixed huffman world!");

        // 5. Corrupted CRC trailer must fail with Changed
        let mut bad = fixed_gz.clone();
        let last = bad.len() - 5;
        bad[last] ^= 0xff;
        let err = gunzip_stream(&bad[..], |_| Ok(())).unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);
    }

    #[test]
    fn extract_only_writes_expected_regular_entry_and_blocks_traversal() {
        let dir = TestDir::new("extract_safe");
        let archive = dir.path().join("connector.tgz");
        let output = dir.path().join("codex");
        let wanted = "package/vendor/bin/codex";

        fs::write(
            &archive,
            build_tgz(&[
                ("../outside", "", b"no", b'0'),
                (wanted, "", b"link", b'2'),
                (wanted, "", b"program", b'0'),
            ]),
        )
        .unwrap();

        extract(&archive, wanted, &output).expect("extract wanted program");
        assert_eq!(fs::read(&output).unwrap(), b"program");
        assert!(!dir.path().join("../outside").exists());
        let mut entries: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(entries, vec!["codex", "connector.tgz"]);

        // Missing entry fails with Changed and leaves no `.new` temp file
        fs::write(&archive, build_tgz(&[("package/other", "", b"x", b'0')])).unwrap();
        let err = extract(&archive, wanted, &output).unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);
        assert!(!append_path_suffix(&output, ".new").exists());

        // USTAR prefix + name concatenation and NUL typeflag
        let prefixed = dir.path().join("codex_prefixed");
        fs::write(
            &archive,
            build_tgz(&[("codex", "package/vendor/bin", b"prefixed-ok", 0)]),
        )
        .unwrap();
        extract(&archive, wanted, &prefixed).expect("extract prefixed entry");
        assert_eq!(fs::read(&prefixed).unwrap(), b"prefixed-ok");

        // Duplicate regular entry rejected with Changed
        fs::write(
            &archive,
            build_tgz(&[(wanted, "", b"one", b'0'), (wanted, "", b"two", b'0')]),
        )
        .unwrap();
        let err = extract(&archive, wanted, &prefixed).unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);

        // Zero-length entry rejected with Changed
        fs::write(&archive, build_tgz(&[(wanted, "", b"", b'0')])).unwrap();
        let err = extract(&archive, wanted, &prefixed).unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);
    }

    #[test]
    fn tar_stream_extractor_handles_arbitrary_tiny_chunks() {
        let dir = TestDir::new("tiny_chunks");
        let tmp = dir.path().join("bin.new");
        let wanted = "package/vendor/x86_64-pc-windows-msvc/bin/codex.exe";
        let payload = b"MZ-synthetic-pe-binary-payload-0123456789".repeat(20);
        let tgz = build_tgz(&[(wanted, "", &payload, b'0')]);

        let mut raw_tar = Vec::new();
        gunzip_stream(&tgz[..], |c| {
            raw_tar.extend_from_slice(c);
            Ok(())
        })
        .unwrap();

        let mut extractor = TarStreamExtractor::new(wanted, &tmp);
        for chunk in raw_tar.chunks(7) {
            extractor.take(chunk).unwrap();
        }
        extractor.finish().unwrap();
        assert_eq!(fs::read(&tmp).unwrap(), payload);
    }

    struct MockArchiveDownloader {
        source: Mutex<Vec<u8>>,
        downloads: AtomicUsize,
        delay: Duration,
    }

    impl ArchiveDownloader for MockArchiveDownloader {
        fn download(
            &self,
            spec: DownloadSpec,
            archive_path: PathBuf,
            _options: DownloadOptions,
        ) -> ArchiveDownloadFuture<'_> {
            Box::pin(async move {
                assert_eq!(spec.algorithm, HashAlgorithm::Sha512);
                assert_eq!(spec.encoding, DigestEncoding::Base64);
                self.downloads.fetch_add(1, Ordering::SeqCst);
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                if let Some(parent) = archive_path.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                let bytes = self.source.lock().unwrap().clone();
                fs::write(&archive_path, bytes).unwrap();
                Ok(archive_path)
            })
        }
    }

    #[tokio::test]
    async fn connector_installs_repairs_prunes_and_coalesces_across_platforms() {
        let layouts = [
            ("win32", "x64", "x86_64-pc-windows-msvc", ".exe"),
            ("darwin", "arm64", "aarch64-apple-darwin", ""),
            ("linux", "x64", "x86_64-unknown-linux-musl", ""),
            ("linux", "arm64", "aarch64-unknown-linux-musl", ""),
        ];

        for (platform, arch, target, ext) in layouts {
            let dir = TestDir::new(&format!("install_{platform}_{arch}"));
            // Plant an obsolete previous version directory that must be pruned.
            let old_dir = dir.path().join("0.100.0");
            fs::create_dir_all(&old_dir).unwrap();
            fs::write(old_dir.join("stale"), b"old").unwrap();

            let cli = format!("codex{ext}");
            let host = format!("codex-code-mode-host{ext}");
            let host_member = format!("package/vendor/{target}/bin/{host}");
            let cli_member = format!("package/vendor/{target}/bin/{cli}");

            let good_tgz = build_tgz(&[
                (&host_member, "", b"host", b'0'),
                (&cli_member, "", b"cli", b'0'),
                ("../other", "", b"ignored", b'0'),
            ]);
            let bad_host_tgz = build_tgz(&[
                (&host_member, "", b"", b'0'),
                (&cli_member, "", b"cli", b'0'),
            ]);

            let downloader = Arc::new(MockArchiveDownloader {
                source: Mutex::new(good_tgz.clone()),
                downloads: AtomicUsize::new(0),
                delay: Duration::from_millis(25),
            });
            let manager = ConnectorManager::for_platform(dir.path(), platform, arch)
                .with_downloader(Arc::clone(&downloader) as Arc<dyn ArchiveDownloader>);

            // 1. Fresh install extracts both binaries and prunes older versions.
            let output = manager
                .install_connector(InstallOptions::default())
                .await
                .expect("initial install");
            let bin = output.parent().unwrap();
            let helper = bin.join(&host);
            let mut bin_names: Vec<String> = fs::read_dir(bin)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            bin_names.sort();
            let mut expected_names = vec![cli.clone(), host.clone()];
            expected_names.sort();
            assert_eq!(bin_names, expected_names);
            assert_eq!(fs::read(&helper).unwrap(), b"host");
            assert_eq!(manager.connector_path(), Some(output.clone()));
            assert!(!old_dir.exists(), "old connector version should be pruned");

            // 2. Already installed -> zero additional downloads.
            let again = manager
                .install_connector(InstallOptions::default())
                .await
                .expect("cached install");
            assert_eq!(again, output);
            assert_eq!(downloader.downloads.load(Ordering::SeqCst), 1);

            // 3. Missing desktop host invalidates connector_path; failed repair preserves running CLI.
            fs::remove_file(&helper).unwrap();
            assert!(manager.connector_path().is_none());
            fs::write(&output, b"running").unwrap();
            *downloader.source.lock().unwrap() = bad_host_tgz;
            let err = manager
                .install_connector(InstallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(err.kind, DownloadErrorKind::Changed);
            assert_eq!(fs::read(&output).unwrap(), b"running");
            assert!(!helper.exists());

            // 4. Two concurrent installs coalesce into a single download and repair host.
            *downloader.source.lock().unwrap() = good_tgz;
            let (r1, r2) = tokio::join!(
                manager.install_connector(InstallOptions::default()),
                manager.install_connector(InstallOptions::default()),
            );
            assert_eq!(r1.unwrap(), output);
            assert_eq!(r2.unwrap(), output);
            assert_eq!(downloader.downloads.load(Ordering::SeqCst), 3);
            assert_eq!(fs::read(&output).unwrap(), b"running");
            assert_eq!(fs::read(&helper).unwrap(), b"host");
            assert_eq!(manager.connector_path(), Some(output));
        }
    }

    type DownloadHandler =
        Box<dyn Fn(&str, Option<u64>) -> Result<DownloadResponse, ConnectorError> + Send + Sync>;

    struct ScriptedTransport {
        handler: DownloadHandler,
    }

    impl DownloadTransport for ScriptedTransport {
        fn get(
            &self,
            url: &str,
            range_start: Option<u64>,
            _cancel: Option<CancelToken>,
        ) -> DownloadTransportFuture<'_> {
            let res = (self.handler)(url, range_start);
            Box::pin(async move { res })
        }
    }

    #[tokio::test]
    async fn download_file_resumes_verifies_sha512_and_enforces_https() {
        let dir = TestDir::new("download_resume");
        let target = dir.path().join("connector.tgz");
        let payload = b"synthetic-connector-tarball-bytes-".repeat(200);
        let digest = compute_digest(&payload, HashAlgorithm::Sha512, DigestEncoding::Base64);
        let spec = DownloadSpec {
            url: "https://registry.npmjs.org/@openai/codex/-/codex-0.178.0-win32-x64.tgz"
                .to_string(),
            size: payload.len() as u64,
            algorithm: HashAlgorithm::Sha512,
            encoding: DigestEncoding::Base64,
            digest,
        };

        // Pre-populate a partial `.part` file to verify Range resume (206).
        let part = append_path_suffix(&target, ".part");
        fs::write(&part, &payload[..128]).unwrap();

        let payload_clone = payload.clone();
        let transport = ScriptedTransport {
            handler: Box::new(move |url, range_start| {
                assert_eq!(range_start, Some(128));
                let rest = payload_clone[128..].to_vec();
                let stream = futures_util::stream::iter(vec![Ok(rest)]);
                Ok(DownloadResponse {
                    final_url: url.to_string(),
                    status: 206,
                    body: Box::pin(stream),
                })
            }),
        };

        let last_progress = Arc::new(Mutex::new((0u64, 0u64)));
        let lp = Arc::clone(&last_progress);
        let opts = DownloadOptions {
            progress: Some(Arc::new(move |done, total| {
                *lp.lock().unwrap() = (done, total);
            })),
            retry_pauses: vec![Duration::from_millis(1)],
            disk_headroom_bytes: 0,
            ..DownloadOptions::default()
        };

        let out = download_file(&spec, &target, &transport, &opts)
            .await
            .expect("resumed download");
        assert_eq!(out, target);
        assert_eq!(fs::read(&target).unwrap(), payload);
        assert!(!part.exists());
        assert_eq!(
            *last_progress.lock().unwrap(),
            (payload.len() as u64, payload.len() as u64)
        );

        // Non-HTTPS redirect target is rejected as Failed (non-passing).
        let target_http = dir.path().join("insecure.tgz");
        let bad_transport = ScriptedTransport {
            handler: Box::new(|_url, _| {
                let stream = futures_util::stream::iter(vec![Ok(b"hi".to_vec())]);
                Ok(DownloadResponse {
                    final_url: "http://evil.example/codex.tgz".to_string(),
                    status: 200,
                    body: Box::pin(stream),
                })
            }),
        };
        let err = download_file(&spec, &target_http, &bad_transport, &opts)
            .await
            .unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Failed);
        assert!(!err.passing);

        // Overlong response deletes `.part` and returns Changed.
        let target_overlong = dir.path().join("overlong.tgz");
        let overlong_payload = vec![b'x'; payload.len() + 10];
        let overlong_transport = ScriptedTransport {
            handler: Box::new(move |url, _| {
                let stream = futures_util::stream::iter(vec![Ok(overlong_payload.clone())]);
                Ok(DownloadResponse {
                    final_url: url.to_string(),
                    status: 200,
                    body: Box::pin(stream),
                })
            }),
        };
        let err = download_file(&spec, &target_overlong, &overlong_transport, &opts)
            .await
            .unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);
        assert!(!append_path_suffix(&target_overlong, ".part").exists());

        // Pre-cancelled token immediately fails with Cancelled.
        let cancel = CancelToken::new();
        cancel.cancel();
        let cancelled_opts = DownloadOptions {
            cancel: Some(cancel),
            ..opts
        };
        let err = download_file(
            &spec,
            &dir.path().join("cancelled.tgz"),
            &transport,
            &cancelled_opts,
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Cancelled);
    }

    #[tokio::test]
    async fn download_file_retries_transient_drop_and_rejects_bad_digest() {
        let dir = TestDir::new("download_retry");
        let target = dir.path().join("retry.tgz");
        let payload = b"retryable-connector-stream-chunk-".repeat(120);
        let digest = compute_digest(&payload, HashAlgorithm::Sha512, DigestEncoding::Base64);
        let spec = DownloadSpec {
            url: "https://registry.npmjs.org/@openai/codex/-/codex-0.178.0-linux-x64.tgz"
                .to_string(),
            size: payload.len() as u64,
            algorithm: HashAlgorithm::Sha512,
            encoding: DigestEncoding::Base64,
            digest,
        };

        let attempt = Arc::new(AtomicUsize::new(0));
        let attempt_clone = Arc::clone(&attempt);
        let payload_clone = payload.clone();
        let transport = ScriptedTransport {
            handler: Box::new(move |url, range_start| {
                let n = attempt_clone.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    assert_eq!(range_start, None);
                    // Deliver first half then drop stream early -> passing Stopped.
                    let half = payload_clone[..payload_clone.len() / 2].to_vec();
                    let stream = futures_util::stream::iter(vec![Ok(half)]);
                    Ok(DownloadResponse {
                        final_url: url.to_string(),
                        status: 200,
                        body: Box::pin(stream),
                    })
                } else {
                    let start = range_start.unwrap_or(0) as usize;
                    assert_eq!(start, payload_clone.len() / 2);
                    let rest = payload_clone[start..].to_vec();
                    let stream = futures_util::stream::iter(vec![Ok(rest)]);
                    Ok(DownloadResponse {
                        final_url: url.to_string(),
                        status: 206,
                        body: Box::pin(stream),
                    })
                }
            }),
        };

        let opts = DownloadOptions {
            retry_pauses: vec![Duration::from_millis(1), Duration::from_millis(1)],
            disk_headroom_bytes: 0,
            ..DownloadOptions::default()
        };

        let out = download_file(&spec, &target, &transport, &opts)
            .await
            .expect("retry should recover");
        assert_eq!(out, target);
        assert_eq!(attempt.load(Ordering::SeqCst), 2);
        assert_eq!(fs::read(&target).unwrap(), payload);

        // Wrong digest must remove `.part` and fail with Changed.
        let bad_target = dir.path().join("bad_digest.tgz");
        let bad_spec = DownloadSpec {
            digest: "not-the-right-sha512".to_string(),
            ..spec
        };
        let full_payload = payload.clone();
        let full_transport = ScriptedTransport {
            handler: Box::new(move |url, _| {
                let stream = futures_util::stream::iter(vec![Ok(full_payload.clone())]);
                Ok(DownloadResponse {
                    final_url: url.to_string(),
                    status: 200,
                    body: Box::pin(stream),
                })
            }),
        };
        let err = download_file(&bad_spec, &bad_target, &full_transport, &opts)
            .await
            .unwrap_err();
        assert_eq!(err.kind, DownloadErrorKind::Changed);
        assert!(!bad_target.exists());
        assert!(!append_path_suffix(&bad_target, ".part").exists());
    }

    #[test]
    fn is_installed_rejects_empty_files_and_flush_file_persists() {
        let dir = TestDir::new("installed_flush");
        let empty = dir.path().join("empty");
        fs::write(&empty, b"").unwrap();
        assert!(!is_installed(&empty));

        let real = dir.path().join("codex");
        fs::write(&real, b"binary-bytes").unwrap();
        flush_file(&real).expect("flush regular file");
        assert!(is_installed(&real));
        assert!(!is_installed(dir.path()));
    }
}
