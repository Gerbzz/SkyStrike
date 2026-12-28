//! Resumable, pinned, integrity-verified HTTPS file downloader
//! (clean-room pure-Rust port of `opensky/app/download.js`, incorporating
//! TLS refusal classification from `opensky/app/certificates.js` and durable
//! flush error handling from `opensky/app/save-file.js`).
//!
//! Security and durability invariants:
//! - Only HTTPS response URLs are accepted (downgrades fail with [`DownloadErrorKind::Failed`]).
//! - Nothing is renamed to its final destination path until its exact length and
//!   cryptographic digest match the pinned [`DownloadItem`].
//! - Partial files are durably flushed before renaming (`flush_file_durable`) so a
//!   power loss cannot leave a zero-filled file under its final name.
//! - Overlong responses delete the `.part` file unconditionally (even on cancellation)
//!   so a corrupt prefix is never resumed.
//! - Transient failures retry with exponential backoff only while meaningful bytes
//!   keep arriving (`delta > size / 1000`); if nothing ever arrived, or if the
//!   failure is non-passing (4xx, TLS certificate refusal, disk full, checksum
//!   mismatch, cancellation), `download` returns immediately.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exponential backoff pauses (milliseconds) between retries after passing failures.
pub const RETRY_PAUSES_MS: [u64; 4] = [1_000, 3_000, 10_000, 30_000];

/// Extra free disk space headroom required beyond the remaining download size (200 MB).
pub const DISK_SPACE_RESERVE_BYTES: u64 = 200_000_000;

/// Maximum silence allowed between incoming response chunks (30 seconds).
pub const STALL_TIMEOUT_MS: u64 = 30_000;

/// Denominator for meaningful progress: an attempt resets retry backoff only when
/// `now - from > item.size / PROGRESS_DIVISOR`.
pub const PROGRESS_DIVISOR: u64 = 1_000;

/// Read buffer size used while streaming `.part` bytes through the digest hasher.
const VERIFY_CHUNK_BYTES: usize = 64 * 1024;

/// Sleep slice used by cooperative retry backoff waiting when checking cancellation.
const CANCEL_POLL_SLICE_MS: u64 = 25;

/// TLS certificate refusal codes that indicate an untrusted server certificate
/// rather than a dropped network connection (`opensky/app/certificates.js`).
pub const UNTRUSTED_CERT_CODES: &[&str] = &[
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

/// Returns `true` when `code` identifies a TLS certificate trust refusal.
pub fn is_untrusted_cert_code(code: &str) -> bool {
    UNTRUSTED_CERT_CODES.contains(&code)
}

/// Filesystem error codes meaning the volume cannot flush file buffers
/// (e.g. some network drives), copied from `opensky/app/save-file.js`.
pub const UNSUPPORTED_FLUSH_CODES: &[&str] = &["EINVAL", "ENOTSUP", "ENOSYS", "EPERM"];

/// Returns `true` when a POSIX/Node error code indicates an unsupported fsync.
pub fn is_unsupported_flush_code(code: &str) -> bool {
    UNSUPPORTED_FLUSH_CODES.contains(&code)
}

/// Returns `true` when an [`io::Error`] represents an unsupported `sync_all` operation
/// (`EINVAL`, `ENOTSUP`, `ENOSYS`, `EPERM`, or their Windows equivalents).
pub fn is_unsupported_sync_error(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::Unsupported | io::ErrorKind::InvalidInput
    ) {
        return true;
    }
    #[cfg(unix)]
    if let Some(code) = err.raw_os_error() {
        // EINVAL=22, EPERM=1 on all Unix; ENOTSUP/EOPNOTSUPP and ENOSYS vary by OS.
        if code == 22 || code == 1 {
            return true;
        }
        #[cfg(target_os = "linux")]
        if code == 95 || code == 38 {
            return true;
        }
        #[cfg(target_os = "macos")]
        if code == 45 || code == 102 || code == 78 {
            return true;
        }
    }
    #[cfg(windows)]
    if let Some(code) = err.raw_os_error() {
        // ERROR_INVALID_FUNCTION (1), ERROR_NOT_SUPPORTED (50),
        // ERROR_INVALID_PARAMETER (87), ERROR_CALL_NOT_IMPLEMENTED (120).
        if matches!(code, 1 | 50 | 87 | 120) {
            return true;
        }
    }
    false
}

/// Returns `true` when an [`io::Error`] indicates the disk or volume is out of space (`ENOSPC`).
pub fn is_enospc_error(err: &io::Error) -> bool {
    if let Some(code) = err.raw_os_error() {
        // POSIX/CRT ENOSPC is 28.
        if code == 28 {
            return true;
        }
        // Windows ERROR_HANDLE_DISK_FULL (39) and ERROR_DISK_FULL (112).
        #[cfg(windows)]
        if matches!(code, 39 | 112) {
            return true;
        }
    }
    err.kind() == io::ErrorKind::StorageFull
}

/// Durably flushes an already-written file on disk, ignoring filesystems that do not
/// support `sync_all` (`EINVAL`, `ENOTSUP`, `ENOSYS`, `EPERM`).
pub fn flush_file_durable(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    match file.sync_all() {
        Ok(()) => Ok(()),
        Err(err) if is_unsupported_sync_error(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

/// Returns `file` with `".part"` appended directly to its OS string
/// (matching OpenSky's `file + ".part"` rather than replacing extensions).
pub fn part_path(file: &Path) -> PathBuf {
    let os = file.as_os_str();
    let mut path = OsString::with_capacity(os.len() + ".part".len());
    path.push(os);
    path.push(".part");
    PathBuf::from(path)
}

/// Checks that `url` uses the HTTPS scheme (case-insensitive) with a non-empty authority.
pub fn is_https_url(url: &str) -> bool {
    let trimmed = url.trim();
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    !authority.is_empty() && !authority.chars().any(char::is_whitespace)
}

/// Returns `true` when `delta` represents meaningful progress for a file of `total_size`
/// bytes (`delta > total_size / 1000`, evaluated exactly without floating-point rounding
/// or integer overflow).
pub fn is_meaningful_progress(delta: u64, total_size: u64) -> bool {
    u128::from(delta) * u128::from(PROGRESS_DIVISOR) > u128::from(total_size)
}

/// Cryptographic digest algorithm supported for pinned downloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HashAlgorithm {
    #[default]
    Sha256,
    Sha512,
}

impl HashAlgorithm {
    /// Parses an algorithm identifier (`"sha256"` or `"sha512"`, case-insensitive).
    pub fn from_id(value: &str) -> Option<Self> {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("sha256") || trimmed.eq_ignore_ascii_case("sha-256") {
            Some(Self::Sha256)
        } else if trimmed.eq_ignore_ascii_case("sha512") || trimmed.eq_ignore_ascii_case("sha-512")
        {
            Some(Self::Sha512)
        } else {
            None
        }
    }

    /// Returns the canonical OpenSky algorithm identifier (`"sha256"` or `"sha512"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Sha512 => "sha512",
        }
    }
}

/// Digest encoding supported for pinned downloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DigestEncoding {
    #[default]
    Hex,
    Base64,
}

impl DigestEncoding {
    /// Parses an encoding identifier (`"hex"` or `"base64"`, case-insensitive).
    pub fn from_id(value: &str) -> Option<Self> {
        let trimmed = value.trim();
        if trimmed.eq_ignore_ascii_case("hex") {
            Some(Self::Hex)
        } else if trimmed.eq_ignore_ascii_case("base64") {
            Some(Self::Base64)
        } else {
            None
        }
    }

    /// Returns the canonical OpenSky encoding identifier (`"hex"` or `"base64"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hex => "hex",
            Self::Base64 => "base64",
        }
    }
}

/// Pinned file descriptor specifying exact URL, byte length, hash algorithm, and expected digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadItem {
    pub url: String,
    pub size: u64,
    #[serde(default)]
    pub algorithm: HashAlgorithm,
    pub digest: String,
    #[serde(default)]
    pub encoding: DigestEncoding,
}

impl DownloadItem {
    /// Creates a pinned item verified with lowercase hex SHA-256.
    pub fn sha256_hex(url: impl Into<String>, size: u64, digest: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            size,
            algorithm: HashAlgorithm::Sha256,
            digest: digest.into(),
            encoding: DigestEncoding::Hex,
        }
    }

    /// Creates a pinned item verified with standard padded base64 SHA-512.
    pub fn sha512_base64(url: impl Into<String>, size: u64, digest: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            size,
            algorithm: HashAlgorithm::Sha512,
            digest: digest.into(),
            encoding: DigestEncoding::Base64,
        }
    }
}

/// Failure classification matching OpenSky's `DownloadError.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadErrorKind {
    Stopped,
    Cancelled,
    Space,
    Failed,
    Changed,
    Certificate,
}

impl DownloadErrorKind {
    /// Returns the canonical OpenSky error kind string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Cancelled => "cancelled",
            Self::Space => "space",
            Self::Failed => "failed",
            Self::Changed => "changed",
            Self::Certificate => "certificate",
        }
    }
}

/// Error returned by [`download`] and [`attempt`].
///
/// `passing` mirrors OpenSky's retry flag: `true` for trouble that can clear up on its
/// own (dropped connections, HTTP 429, and HTTP 5xx).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Download {}", .kind.as_str())]
pub struct DownloadError {
    pub kind: DownloadErrorKind,
    pub passing: bool,
}

impl DownloadError {
    /// Creates an error with OpenSky's default `passing` flag (`kind == Stopped`).
    pub const fn new(kind: DownloadErrorKind) -> Self {
        Self {
            kind,
            passing: matches!(kind, DownloadErrorKind::Stopped),
        }
    }

    /// Creates an error with an explicit `passing` retryability flag.
    pub const fn with_passing(kind: DownloadErrorKind, passing: bool) -> Self {
        Self { kind, passing }
    }

    /// Returns a passing `"stopped"` error.
    pub const fn stopped() -> Self {
        Self::new(DownloadErrorKind::Stopped)
    }

    /// Returns a non-passing `"cancelled"` error.
    pub const fn cancelled() -> Self {
        Self::new(DownloadErrorKind::Cancelled)
    }

    /// Returns a non-passing `"space"` error.
    pub const fn space() -> Self {
        Self::new(DownloadErrorKind::Space)
    }

    /// Returns a non-passing `"failed"` error.
    pub const fn failed() -> Self {
        Self::new(DownloadErrorKind::Failed)
    }

    /// Returns a non-passing `"changed"` error.
    pub const fn changed() -> Self {
        Self::new(DownloadErrorKind::Changed)
    }

    /// Returns a non-passing `"certificate"` error.
    pub const fn certificate() -> Self {
        Self::new(DownloadErrorKind::Certificate)
    }

    /// Returns the error classification.
    pub const fn kind(&self) -> DownloadErrorKind {
        self.kind
    }

    /// Returns `true` when this error is transient and eligible for retry.
    pub const fn is_passing(&self) -> bool {
        self.passing
    }
}

/// Thread-safe cooperative cancellation token for downloads and retry delays.
#[derive(Debug, Clone, Default)]
pub struct DownloadCancelToken {
    cancelled: Arc<AtomicBool>,
}

impl DownloadCancelToken {
    /// Creates an uncancelled token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to any in-flight download, verification loop, or retry wait.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` if [`DownloadCancelToken::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Request descriptor passed to [`DownloadOps::request`].
#[derive(Debug, Clone)]
pub struct DownloadRequest {
    pub url: String,
    /// When `Some(offset)` (`offset > 0`), the transport should send `Range: bytes={offset}-`.
    pub range_start: Option<u64>,
    /// Maximum allowed silence between incoming body chunks.
    pub stall_timeout: Duration,
    /// Cooperative cancellation token.
    pub cancel: DownloadCancelToken,
}

impl DownloadRequest {
    /// Formats the HTTP `Range` header value when resuming (`"bytes={offset}-"`).
    pub fn range_header(&self) -> Option<String> {
        self.range_start.map(|start| format!("bytes={start}-"))
    }
}

/// Error emitted by a [`DownloadOps::request`] or [`DownloadBody::next_chunk`] call.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TransportError {
    /// The transport was aborted by the caller's cancellation token.
    #[error("transport cancelled")]
    Cancelled,
    /// No bytes arrived within the configured stall timeout.
    #[error("transport stalled")]
    Stalled,
    /// The server certificate could not be verified.
    #[error("untrusted server certificate")]
    Certificate { code: Option<String> },
    /// Disk full / `ENOSPC` encountered while receiving or persisting data.
    #[error("no space left on device")]
    Space,
    /// Generic network or transport failure with an optional underlying error code
    /// (such as Node/OpenSSL TLS refusal codes or `"ENOSPC"`).
    #[error("{message}")]
    Other {
        cause_code: Option<String>,
        message: String,
    },
}

impl TransportError {
    /// Constructs a generic transport failure with an optional error code.
    pub fn other(message: impl Into<String>) -> Self {
        Self::Other {
            cause_code: None,
            message: message.into(),
        }
    }

    /// Constructs a transport failure carrying an underlying cause code
    /// (e.g. `"SELF_SIGNED_CERT_IN_CHAIN"` or `"ENOSPC"`).
    pub fn with_code(code: impl Into<String>, message: impl Into<String>) -> Self {
        let code = code.into();
        if is_untrusted_cert_code(&code) {
            Self::Certificate { code: Some(code) }
        } else if code == "ENOSPC" {
            Self::Space
        } else {
            Self::Other {
                cause_code: Some(code),
                message: message.into(),
            }
        }
    }

    /// Maps a transport error into OpenSky's [`DownloadError`], giving cancellation priority.
    pub fn into_download_error(self, cancel: &DownloadCancelToken) -> DownloadError {
        if cancel.is_cancelled() {
            return DownloadError::cancelled();
        }
        match self {
            Self::Cancelled => DownloadError::cancelled(),
            Self::Certificate { .. } => DownloadError::certificate(),
            Self::Space => DownloadError::space(),
            Self::Other { cause_code, .. }
                if cause_code.as_deref().is_some_and(is_untrusted_cert_code) =>
            {
                DownloadError::certificate()
            }
            Self::Other { cause_code, .. } if cause_code.as_deref() == Some("ENOSPC") => {
                DownloadError::space()
            }
            Self::Stalled | Self::Other { .. } => DownloadError::stopped(),
        }
    }
}

/// Streaming response body source yielded by [`DownloadResponse`].
pub trait DownloadBody {
    /// Returns the next chunk of response bytes, or `Ok(None)` at EOF.
    fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, TransportError>;
}

/// In-memory chunked [`DownloadBody`] adapter useful for tests and buffered replies.
pub struct VecBody {
    chunks: std::vec::IntoIter<Vec<u8>>,
}

impl VecBody {
    /// Wraps a single contiguous buffer as a one-chunk body.
    pub fn single(data: impl Into<Vec<u8>>) -> Self {
        let bytes = data.into();
        let chunks = if bytes.is_empty() {
            Vec::new()
        } else {
            vec![bytes]
        };
        Self {
            chunks: chunks.into_iter(),
        }
    }

    /// Wraps an explicit sequence of byte chunks.
    pub fn from_chunks(chunks: Vec<Vec<u8>>) -> Self {
        Self {
            chunks: chunks.into_iter(),
        }
    }
}

impl DownloadBody for VecBody {
    fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, TransportError> {
        Ok(self.chunks.next())
    }
}

/// Adapter exposing any [`Read`] stream as a [`DownloadBody`].
pub struct ReadBody<R: Read> {
    reader: R,
    buf_size: usize,
}

impl<R: Read> ReadBody<R> {
    /// Creates a streaming body reading chunks up to 64 KiB.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf_size: VERIFY_CHUNK_BYTES,
        }
    }

    /// Creates a streaming body with an explicit read chunk size (clamped to at least 1 byte).
    pub fn with_chunk_size(reader: R, buf_size: usize) -> Self {
        Self {
            reader,
            buf_size: buf_size.max(1),
        }
    }
}

impl<R: Read> DownloadBody for ReadBody<R> {
    fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, TransportError> {
        let mut buf = vec![0u8; self.buf_size];
        match self.reader.read(&mut buf) {
            Ok(0) => Ok(None),
            Ok(n) => {
                buf.truncate(n);
                Ok(Some(buf))
            }
            Err(err) if is_enospc_error(&err) => Err(TransportError::Space),
            Err(err) => Err(TransportError::other(err.to_string())),
        }
    }
}

/// Response returned by [`DownloadOps::request`].
pub struct DownloadResponse {
    /// Final resolved URL after redirects. If empty, the original request URL is used.
    pub url: String,
    /// HTTP status code (`200`, `206`, `404`, `429`, `503`, etc.).
    pub status: u16,
    /// Streaming response body.
    pub body: Box<dyn DownloadBody>,
}

impl DownloadResponse {
    /// Constructs a response from a URL, status code, and any [`DownloadBody`].
    pub fn new(url: impl Into<String>, status: u16, body: impl DownloadBody + 'static) -> Self {
        Self {
            url: url.into(),
            status,
            body: Box::new(body),
        }
    }
}

/// Configuration knobs for [`download`] and [`attempt`].
#[derive(Debug, Clone)]
pub struct DownloadOptions {
    pub cancel: DownloadCancelToken,
    pub stall_timeout: Duration,
    pub disk_space_reserve: u64,
    pub retry_pauses: Vec<Duration>,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            cancel: DownloadCancelToken::new(),
            stall_timeout: Duration::from_millis(STALL_TIMEOUT_MS),
            disk_space_reserve: DISK_SPACE_RESERVE_BYTES,
            retry_pauses: RETRY_PAUSES_MS
                .iter()
                .copied()
                .map(Duration::from_millis)
                .collect(),
        }
    }
}

impl DownloadOptions {
    /// Creates options bound to the supplied cancellation token.
    pub fn with_cancel(cancel: DownloadCancelToken) -> Self {
        Self {
            cancel,
            ..Self::default()
        }
    }
}

/// Host I/O, transport, timer, and progress callbacks supplied to [`download`] and [`attempt`].
pub trait DownloadOps {
    /// Issues one HTTP(S) request (with optional byte-range resume header).
    fn request(&mut self, req: &DownloadRequest) -> Result<DownloadResponse, TransportError>;

    /// Reports the number of bytes available to unprivileged callers on the volume holding `dir`.
    ///
    /// Defaults to `u64::MAX` so callers without a platform free-space probe still enforce
    /// `ENOSPC` detection during writes and flushes.
    fn available_disk_bytes(&mut self, _dir: &Path) -> io::Result<u64> {
        Ok(u64::MAX)
    }

    /// Durably flushes `path` to storage before renaming it to its final destination name.
    fn flush_file(&mut self, path: &Path) -> io::Result<()> {
        flush_file_durable(path)
    }

    /// Sleeps for `duration` between retries, aborting early with [`DownloadError::cancelled`]
    /// if `cancel` is triggered.
    fn delay(
        &mut self,
        duration: Duration,
        cancel: &DownloadCancelToken,
    ) -> Result<(), DownloadError> {
        if cancel.is_cancelled() {
            return Err(DownloadError::cancelled());
        }
        let slice = Duration::from_millis(CANCEL_POLL_SLICE_MS);
        let mut remaining = duration;
        while !remaining.is_zero() {
            let step = remaining.min(slice);
            thread::sleep(step);
            if cancel.is_cancelled() {
                return Err(DownloadError::cancelled());
            }
            remaining = remaining.saturating_sub(step);
        }
        Ok(())
    }

    /// Receives progress updates `(bytes_on_disk, total_size)`.
    fn progress(&mut self, _received: u64, _total: u64) {}
}

fn saved_part_size(part: &Path) -> u64 {
    fs::metadata(part).map(|m| m.len()).unwrap_or(0)
}

fn parent_dir_for(file: &Path) -> &Path {
    match file.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// Fetches one pinned file with automatic resumable retry while meaningful progress arrives.
///
/// Mirrors `download(item, file, options)` in `opensky/app/download.js`:
/// - On a passing failure, checks how many new bytes landed in `file + ".part"`.
/// - Marks `arrived = true` once any byte beyond the starting offset has been saved.
/// - Resets the backoff index whenever `now - from > item.size / 1000`.
/// - Retries up to `options.retry_pauses.len()` times (default 4 pauses: 1s, 3s, 10s, 30s).
/// - Gives up immediately on non-passing failures or when nothing ever arrived.
pub fn download<O: DownloadOps>(
    item: &DownloadItem,
    file: &Path,
    options: &DownloadOptions,
    ops: &mut O,
) -> Result<PathBuf, DownloadError> {
    let part = part_path(file);
    let mut from = saved_part_size(&part);
    let mut arrived = false;
    let mut tries = 0usize;

    loop {
        match attempt(item, file, options, ops) {
            Ok(path) => return Ok(path),
            Err(err) => {
                let now = saved_part_size(&part);
                if now > from {
                    arrived = true;
                }
                let delta = now.saturating_sub(from);
                if is_meaningful_progress(delta, item.size) {
                    from = now;
                    tries = 0;
                }
                if !err.is_passing() || !arrived || tries >= options.retry_pauses.len() {
                    return Err(err);
                }
            }
        }
        let pause = options.retry_pauses[tries];
        tries += 1;
        ops.delay(pause, &options.cancel)
            .map_err(|_| DownloadError::cancelled())?;
    }
}

/// Performs a single download-or-resume attempt, verifies the digest, durably flushes
/// the `.part` file, and atomically renames it into `file`.
pub fn attempt<O: DownloadOps>(
    item: &DownloadItem,
    file: &Path,
    options: &DownloadOptions,
    ops: &mut O,
) -> Result<PathBuf, DownloadError> {
    let cancel = &options.cancel;
    if cancel.is_cancelled() {
        return Err(DownloadError::cancelled());
    }

    let part = part_path(file);
    let parent = parent_dir_for(file);
    if parent != Path::new(".") {
        fs::create_dir_all(parent).map_err(|err| {
            if is_enospc_error(&err) {
                DownloadError::space()
            } else {
                DownloadError::failed()
            }
        })?;
    }

    // Fast path: once a file reaches its final name, only its size is checked.
    if let Ok(meta) = fs::metadata(file)
        && meta.is_file()
        && meta.len() == item.size
    {
        ops.progress(item.size, item.size);
        return Ok(file.to_path_buf());
    }

    let mut have = saved_part_size(&part);
    if have > item.size {
        let _ = fs::remove_file(&part);
        have = 0;
    }

    let available = ops
        .available_disk_bytes(parent)
        .map_err(|_| DownloadError::failed())?;
    let required = (item.size - have).saturating_add(options.disk_space_reserve);
    if available < required {
        return Err(DownloadError::space());
    }

    if have < item.size {
        let mut handle = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&part)
            .map_err(|err| {
                if is_enospc_error(&err) {
                    DownloadError::space()
                } else {
                    DownloadError::stopped()
                }
            })?;
        handle.seek(SeekFrom::Start(have)).map_err(|err| {
            if is_enospc_error(&err) {
                DownloadError::space()
            } else {
                DownloadError::stopped()
            }
        })?;

        let mut oversized = false;
        let transfer_result =
            transfer_body(item, options, ops, &mut handle, &mut have, &mut oversized);

        // Close handle explicitly before potentially deleting the `.part` file on Windows.
        drop(handle);

        // An overlong response is corrupt even if an earlier chunk ended exactly at
        // `item.size`. Never resume from that prefix.
        if oversized {
            let _ = fs::remove_file(&part);
        }

        transfer_result?;

        if cancel.is_cancelled() {
            return Err(DownloadError::cancelled());
        }
        if have < item.size {
            return Err(DownloadError::stopped());
        }
    } else {
        ops.progress(item.size, item.size);
    }

    let computed = verify_file_digest(&part, item.algorithm, item.encoding, cancel)?;
    if cancel.is_cancelled() {
        return Err(DownloadError::cancelled());
    }
    if computed != item.digest {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::changed());
    }

    // Only its size is checked from now on, so the final name must not appear before flush.
    ops.flush_file(&part).map_err(|err| {
        if is_enospc_error(&err) {
            DownloadError::space()
        } else {
            DownloadError::failed()
        }
    })?;
    fs::rename(&part, file).map_err(|err| {
        if is_enospc_error(&err) {
            DownloadError::space()
        } else {
            DownloadError::failed()
        }
    })?;
    Ok(file.to_path_buf())
}

fn transfer_body<O: DownloadOps>(
    item: &DownloadItem,
    options: &DownloadOptions,
    ops: &mut O,
    handle: &mut File,
    have: &mut u64,
    oversized: &mut bool,
) -> Result<(), DownloadError> {
    let cancel = &options.cancel;
    if cancel.is_cancelled() {
        return Err(DownloadError::cancelled());
    }

    let req = DownloadRequest {
        url: item.url.clone(),
        range_start: (*have > 0).then_some(*have),
        stall_timeout: options.stall_timeout,
        cancel: cancel.clone(),
    };

    let mut response = ops
        .request(&req)
        .map_err(|err| err.into_download_error(cancel))?;

    // Check cancellation before touching or truncating an existing `.part` file.
    if cancel.is_cancelled() {
        return Err(DownloadError::cancelled());
    }

    let final_url = if response.url.is_empty() {
        item.url.as_str()
    } else {
        response.url.as_str()
    };
    if !is_https_url(final_url) {
        return Err(DownloadError::failed());
    }

    if *have > 0 && response.status == 200 {
        handle
            .set_len(0)
            .map_err(|err| map_transfer_io_err(&err, cancel))?;
        handle
            .seek(SeekFrom::Start(0))
            .map_err(|err| map_transfer_io_err(&err, cancel))?;
        *have = 0;
    } else {
        let expected = if *have > 0 { 206 } else { 200 };
        if response.status != expected {
            let passing = response.status >= 500 || response.status == 429;
            return Err(DownloadError::with_passing(
                DownloadErrorKind::Failed,
                passing,
            ));
        }
    }

    ops.progress(*have, item.size);

    let mut last_chunk = Instant::now();
    loop {
        if last_chunk.elapsed() >= options.stall_timeout {
            return Err(if cancel.is_cancelled() {
                DownloadError::cancelled()
            } else {
                DownloadError::stopped()
            });
        }

        let maybe_chunk = response
            .body
            .next_chunk()
            .map_err(|err| err.into_download_error(cancel))?;

        let Some(chunk) = maybe_chunk else {
            break;
        };

        last_chunk = Instant::now();
        if cancel.is_cancelled() {
            return Err(DownloadError::cancelled());
        }
        if chunk.is_empty() {
            continue;
        }

        let next = have.checked_add(chunk.len() as u64);
        match next {
            Some(total) if total <= item.size => {
                *have = total;
            }
            _ => {
                *oversized = true;
                return Err(if cancel.is_cancelled() {
                    DownloadError::cancelled()
                } else {
                    DownloadError::changed()
                });
            }
        }

        handle
            .write_all(&chunk)
            .map_err(|err| map_transfer_io_err(&err, cancel))?;
        ops.progress(*have, item.size);
    }

    Ok(())
}

fn map_transfer_io_err(err: &io::Error, cancel: &DownloadCancelToken) -> DownloadError {
    if cancel.is_cancelled() {
        DownloadError::cancelled()
    } else if is_enospc_error(err) {
        DownloadError::space()
    } else {
        DownloadError::stopped()
    }
}

fn verify_file_digest(
    part: &Path,
    algorithm: HashAlgorithm,
    encoding: DigestEncoding,
    cancel: &DownloadCancelToken,
) -> Result<String, DownloadError> {
    let mut reader = File::open(part).map_err(|err| {
        if cancel.is_cancelled() {
            DownloadError::cancelled()
        } else if is_enospc_error(&err) {
            DownloadError::space()
        } else {
            DownloadError::failed()
        }
    })?;
    verify_reader_digest(&mut reader, algorithm, encoding, cancel)
}

fn verify_reader_digest<R: Read>(
    reader: &mut R,
    algorithm: HashAlgorithm,
    encoding: DigestEncoding,
    cancel: &DownloadCancelToken,
) -> Result<String, DownloadError> {
    let mut hasher = DigestHasher::new(algorithm);
    let mut buf = vec![0u8; VERIFY_CHUNK_BYTES];
    loop {
        if cancel.is_cancelled() {
            return Err(DownloadError::cancelled());
        }
        let read = reader.read(&mut buf).map_err(|_| {
            if cancel.is_cancelled() {
                DownloadError::cancelled()
            } else {
                DownloadError::failed()
            }
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    if cancel.is_cancelled() {
        return Err(DownloadError::cancelled());
    }
    Ok(hasher.finish_encoded(encoding))
}

/// Computes the encoded digest of `data` using the requested algorithm and encoding.
pub fn compute_digest(data: &[u8], algorithm: HashAlgorithm, encoding: DigestEncoding) -> String {
    let mut hasher = DigestHasher::new(algorithm);
    hasher.update(data);
    hasher.finish_encoded(encoding)
}

/// Encodes `bytes` as lowercase hexadecimal.
pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Encodes `bytes` as standard padded RFC 4648 base64.
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Streaming pure-Rust FIPS 180-4 digest hasher supporting SHA-256 and SHA-512.
enum DigestHasher {
    Sha256(Sha256),
    Sha512(Sha512),
}

impl DigestHasher {
    fn new(algorithm: HashAlgorithm) -> Self {
        match algorithm {
            HashAlgorithm::Sha256 => Self::Sha256(Sha256::new()),
            HashAlgorithm::Sha512 => Self::Sha512(Sha512::new()),
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(data),
            Self::Sha512(h) => h.update(data),
        }
    }

    fn finish_encoded(self, encoding: DigestEncoding) -> String {
        fn encode(bytes: &[u8], encoding: DigestEncoding) -> String {
            match encoding {
                DigestEncoding::Hex => encode_hex_lower(bytes),
                DigestEncoding::Base64 => encode_base64(bytes),
            }
        }
        match self {
            Self::Sha256(h) => encode(&h.finalize(), encoding),
            Self::Sha512(h) => encode(&h.finalize(), encoding),
        }
    }
}

/// Pure-Rust streaming FIPS 180-4 SHA-256 implementation.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const H: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Initializes a new SHA-256 hasher.
    pub const fn new() -> Self {
        Self {
            state: Self::H,
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    /// Feeds bytes into the hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let need = 64 - self.block_len;
            let take = need.min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while let Some((block, rest)) = data.split_first_chunk::<64>() {
            self.compress(block);
            data = rest;
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Finalizes the digest and returns the 32-byte SHA-256 hash.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = u128::from(self.total_len) * 8;
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..64].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&(bit_len as u64).to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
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
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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

/// Pure-Rust streaming FIPS 180-4 SHA-512 implementation.
#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    block: [u8; 128],
    block_len: usize,
    total_len: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    const H: [u64; 8] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
        0x510e527fade682d1,
        0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b,
        0x5be0cd19137e2179,
    ];

    const K: [u64; 80] = [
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

    /// Initializes a new SHA-512 hasher.
    pub const fn new() -> Self {
        Self {
            state: Self::H,
            block: [0u8; 128],
            block_len: 0,
            total_len: 0,
        }
    }

    /// Feeds bytes into the hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u128);
        if self.block_len > 0 {
            let need = 128 - self.block_len;
            let take = need.min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 128 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while let Some((block, rest)) = data.split_first_chunk::<128>() {
            self.compress(block);
            data = rest;
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    /// Finalizes the digest and returns the 64-byte SHA-512 hash.
    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 112 {
            self.block[self.block_len..128].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block_len = 0;
        }
        self.block[self.block_len..112].fill(0);
        self.block[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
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
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    const SAMPLE_URL: &str = "https://example.com/model";
    const SAMPLE_SHA256_HEX: &str =
        "93ed33fba47aac2cf9a9c8b1751aaee5ac8fd1c5bcd78fc0b22782ebb6e2da46";
    const SAMPLE_SHA512_B64: &str =
        "YxGfs7SZbSidpFUA0J7X00duMMKZLAx3koGE59tn1RVoCcjD5CqFjDD4sIFIMnbyt53gZek+9f254PAZ/wZ6eA==";

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "skystrike-os-download-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sample_body() -> Vec<u8> {
        b"synthetic model ".repeat(64)
    }

    fn sample_item(size: u64) -> DownloadItem {
        DownloadItem::sha256_hex(SAMPLE_URL, size, SAMPLE_SHA256_HEX)
    }

    fn reply(data: impl Into<Vec<u8>>, status: u16) -> Result<DownloadResponse, TransportError> {
        Ok(DownloadResponse::new(
            SAMPLE_URL,
            status,
            VecBody::single(data),
        ))
    }

    type Handler = Box<dyn FnMut(&DownloadRequest) -> Result<DownloadResponse, TransportError>>;

    type FlushHook = Box<dyn FnMut(&Path) -> io::Result<()>>;
    type DelayOverride =
        Box<dyn FnMut(Duration, &DownloadCancelToken) -> Result<(), DownloadError>>;

    struct MockOps {
        handler: Handler,
        ranges: Vec<Option<String>>,
        waits: Vec<u64>,
        progress_events: Vec<(u64, u64)>,
        available_bytes: u64,
        flush_result: Option<FlushHook>,
        flushed: Vec<PathBuf>,
        delay_override: Option<DelayOverride>,
    }

    impl MockOps {
        fn new(
            handler: impl FnMut(&DownloadRequest) -> Result<DownloadResponse, TransportError> + 'static,
        ) -> Self {
            Self {
                handler: Box::new(handler),
                ranges: Vec::new(),
                waits: Vec::new(),
                progress_events: Vec::new(),
                available_bytes: u64::MAX,
                flush_result: None,
                flushed: Vec::new(),
                delay_override: None,
            }
        }

        fn scripted(
            replies: Vec<Box<dyn FnOnce() -> Result<DownloadResponse, TransportError>>>,
        ) -> Self {
            let mut queue = VecDeque::from(replies);
            Self::new(move |_| queue.pop_front().expect("unexpected request")())
        }
    }

    impl DownloadOps for MockOps {
        fn request(&mut self, req: &DownloadRequest) -> Result<DownloadResponse, TransportError> {
            self.ranges.push(req.range_header());
            (self.handler)(req)
        }

        fn available_disk_bytes(&mut self, _dir: &Path) -> io::Result<u64> {
            Ok(self.available_bytes)
        }

        fn flush_file(&mut self, path: &Path) -> io::Result<()> {
            self.flushed.push(path.to_path_buf());
            if let Some(hook) = self.flush_result.as_mut() {
                hook(path)
            } else {
                flush_file_durable(path)
            }
        }

        fn delay(
            &mut self,
            duration: Duration,
            cancel: &DownloadCancelToken,
        ) -> Result<(), DownloadError> {
            self.waits.push(duration.as_millis() as u64);
            if let Some(hook) = self.delay_override.as_mut() {
                hook(duration, cancel)
            } else if cancel.is_cancelled() {
                Err(DownloadError::cancelled())
            } else {
                Ok(())
            }
        }

        fn progress(&mut self, received: u64, total: u64) {
            self.progress_events.push((received, total));
        }
    }

    struct AbortAfterFirstChunk {
        first: Option<Vec<u8>>,
        cancel: DownloadCancelToken,
    }

    impl DownloadBody for AbortAfterFirstChunk {
        fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, TransportError> {
            if let Some(chunk) = self.first.take() {
                Ok(Some(chunk))
            } else {
                self.cancel.cancel();
                Ok(None)
            }
        }
    }

    #[test]
    fn sha256_and_sha512_match_known_vectors() {
        assert_eq!(
            compute_digest(b"", HashAlgorithm::Sha256, DigestEncoding::Hex),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            compute_digest(b"abc", HashAlgorithm::Sha256, DigestEncoding::Hex),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            compute_digest(&sample_body(), HashAlgorithm::Sha256, DigestEncoding::Hex),
            SAMPLE_SHA256_HEX
        );
        assert_eq!(
            compute_digest(b"abc", HashAlgorithm::Sha512, DigestEncoding::Hex),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            compute_digest(b"", HashAlgorithm::Sha512, DigestEncoding::Base64),
            "z4PhNX7vuL3xVChQ1m2AB9Yg5AULVxXcg/SpIdNs6c5H0NE8XYXysP+DGNKHfuwvY7kxvUdBeoGlODJ6+SfaPg=="
        );
        assert_eq!(
            compute_digest(
                &sample_body(),
                HashAlgorithm::Sha512,
                DigestEncoding::Base64
            ),
            SAMPLE_SHA512_B64
        );
    }

    #[test]
    fn stopped_download_continues_where_it_left_off_and_verifies_digest() {
        let dir = TempDir::new("resume");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();

        let partial = body[..100].to_vec();
        let mut first = MockOps::new(move |_| reply(partial.clone(), 200));
        let err = download(&item, &file, &opts, &mut first).unwrap_err();
        assert_eq!(err, DownloadError::stopped());
        assert!(!file.exists());
        assert_eq!(fs::metadata(part_path(&file)).unwrap().len(), 100);

        let rest = body[100..].to_vec();
        let mut second = MockOps::new(move |_| reply(rest.clone(), 206));
        let out = download(&item, &file, &opts, &mut second).unwrap();
        assert_eq!(out, file);
        assert_eq!(second.ranges, vec![Some("bytes=100-".to_string())]);
        assert_eq!(fs::read(&file).unwrap(), body);
        assert_eq!(second.flushed, vec![part_path(&file)]);
        assert!(!part_path(&file).exists());
    }

    #[test]
    fn carries_on_after_drops_and_resets_backoff_on_meaningful_progress() {
        let dir = TempDir::new("backoff");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();

        let p1 = body[..300].to_vec();
        let p2 = body[300..700].to_vec();
        let p3 = body[700..].to_vec();
        let mut ops = MockOps::scripted(vec![
            Box::new(move || reply(p1, 200)),
            Box::new(|| reply(b"busy".to_vec(), 503)),
            Box::new(|| Err(TransportError::other("offline"))),
            Box::new(move || reply(p2, 206)),
            Box::new(move || reply(p3, 206)),
        ]);

        download(&item, &file, &opts, &mut ops).unwrap();
        assert_eq!(fs::read(&file).unwrap(), body);
        assert_eq!(
            ops.ranges,
            vec![
                None,
                Some("bytes=300-".to_string()),
                Some("bytes=300-".to_string()),
                Some("bytes=300-".to_string()),
                Some("bytes=700-".to_string()),
            ]
        );
        // Backoff grows across failures then resets to the first pause after new bytes arrive.
        assert_eq!(ops.waits, vec![1_000, 3_000, 10_000, 1_000]);
    }

    #[test]
    fn gives_up_when_nothing_more_arrives_and_immediately_when_nothing_ever_did() {
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();

        for (first_bytes, expected_calls) in [(100usize, 5usize), (0usize, 1usize)] {
            let dir = TempDir::new("give-up");
            let file = dir.path().join("model");
            let mut calls = 0usize;
            let b = body.clone();
            let mut ops = MockOps::new(move |_| {
                calls += 1;
                if calls == 1 && first_bytes > 0 {
                    reply(b[..first_bytes].to_vec(), 200)
                } else {
                    Err(TransportError::other("offline"))
                }
            });
            let err = download(&item, &file, &opts, &mut ops).unwrap_err();
            assert_eq!(err.kind(), DownloadErrorKind::Stopped);
            assert_eq!(ops.ranges.len(), expected_calls);
            assert_eq!(saved_part_size(&part_path(&file)), first_bytes as u64);
        }

        // A 404 refusal is non-passing and stops immediately after the first refusal.
        let dir = TempDir::new("not-found");
        let file = dir.path().join("model");
        let mut calls = 0usize;
        let b = body.clone();
        let mut ops = MockOps::new(move |_| {
            calls += 1;
            if calls == 1 {
                reply(b[..100].to_vec(), 200)
            } else {
                reply(b"gone".to_vec(), 404)
            }
        });
        let err = download(&item, &file, &opts, &mut ops).unwrap_err();
        assert_eq!(err, DownloadError::failed());
        assert!(!err.is_passing());
        assert_eq!(ops.ranges.len(), 2);
    }

    #[test]
    fn trickle_connection_does_not_retry_forever() {
        let dir = TempDir::new("trickle");
        let file = dir.path().join("model");
        let item = DownloadItem::sha256_hex(SAMPLE_URL, 1_000_000, SAMPLE_SHA256_HEX);
        let opts = DownloadOptions::default();
        let mut calls = 0usize;
        let mut ops = MockOps::new(move |_| {
            calls += 1;
            reply(vec![0u8; 10], if calls == 1 { 200 } else { 206 })
        });
        let err = download(&item, &file, &opts, &mut ops).unwrap_err();
        assert_eq!(err.kind(), DownloadErrorKind::Stopped);
        assert_eq!(ops.ranges.len(), 5);
    }

    #[test]
    fn rate_limit_429_is_passing_and_retried() {
        let dir = TempDir::new("rate-limit");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();
        let p1 = body[..50].to_vec();
        let p2 = body[50..].to_vec();
        let mut ops = MockOps::scripted(vec![
            Box::new(move || reply(p1, 200)),
            Box::new(|| reply(b"slow down".to_vec(), 429)),
            Box::new(move || reply(p2, 206)),
        ]);
        download(&item, &file, &opts, &mut ops).unwrap();
        assert_eq!(fs::read(&file).unwrap(), body);
        assert_eq!(ops.waits, vec![1_000, 3_000]);
    }

    #[test]
    fn untrusted_certificate_stops_immediately() {
        let dir = TempDir::new("cert");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();
        let mut calls = 0usize;
        let mut ops = MockOps::new(move |_| {
            calls += 1;
            if calls == 1 {
                reply(body[..100].to_vec(), 200)
            } else {
                Err(TransportError::with_code(
                    "SELF_SIGNED_CERT_IN_CHAIN",
                    "fetch failed",
                ))
            }
        });
        let err = download(&item, &file, &opts, &mut ops).unwrap_err();
        assert_eq!(err, DownloadError::certificate());
        assert_eq!(ops.ranges.len(), 2);
        assert_eq!(saved_part_size(&part_path(&file)), 100);
    }

    #[test]
    fn non_https_redirect_is_rejected_without_retry() {
        let dir = TempDir::new("downgrade");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();
        let mut ops = MockOps::new(move |_| {
            Ok(DownloadResponse::new(
                "http://example.com/model",
                200,
                VecBody::single(body.clone()),
            ))
        });
        let err = download(&item, &file, &opts, &mut ops).unwrap_err();
        assert_eq!(err, DownloadError::failed());
        assert!(!err.is_passing());
        assert_eq!(ops.ranges.len(), 1);
    }

    #[test]
    fn cancelling_during_retry_wait_stops_download() {
        let dir = TempDir::new("cancel-wait");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let cancel = DownloadCancelToken::new();
        let opts = DownloadOptions::with_cancel(cancel.clone());
        let mut ops = MockOps::new(move |_| reply(body[..100].to_vec(), 200));
        let cancel_on_delay = cancel.clone();
        ops.delay_override = Some(Box::new(move |_, token| {
            cancel_on_delay.cancel();
            assert!(token.is_cancelled());
            Err(DownloadError::cancelled())
        }));

        let err = download(&item, &file, &opts, &mut ops).unwrap_err();
        assert_eq!(err, DownloadError::cancelled());
        assert_eq!(ops.ranges.len(), 1);
        assert_eq!(saved_part_size(&part_path(&file)), 100);
    }

    #[test]
    fn changed_digest_deletes_part_and_stream_cancel_preserves_prefix() {
        let dir = TempDir::new("changed-and-cancel");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);

        let mut changed = body.clone();
        changed[5] ^= 1;
        let mut ops = MockOps::new(move |_| reply(changed.clone(), 200));
        let err = download(&item, &file, &DownloadOptions::default(), &mut ops).unwrap_err();
        assert_eq!(err, DownloadError::changed());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        let cancel = DownloadCancelToken::new();
        let stream_cancel = cancel.clone();
        let chunk = body[..10].to_vec();
        let mut ops = MockOps::new(move |_| {
            Ok(DownloadResponse::new(
                SAMPLE_URL,
                200,
                AbortAfterFirstChunk {
                    first: Some(chunk.clone()),
                    cancel: stream_cancel.clone(),
                },
            ))
        });
        let err = download(
            &item,
            &file,
            &DownloadOptions::with_cancel(cancel),
            &mut ops,
        )
        .unwrap_err();
        assert_eq!(err, DownloadError::cancelled());
        assert!(!file.exists());
        assert_eq!(saved_part_size(&part_path(&file)), 10);
    }

    #[test]
    fn cancelled_resume_keeps_partial_when_server_ignores_range() {
        let dir = TempDir::new("cancel-resume-200");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let first = body[..100].to_vec();
        fs::write(part_path(&file), &first).unwrap();

        let cancel = DownloadCancelToken::new();
        let abort = cancel.clone();
        let b = body.clone();
        let mut ops = MockOps::new(move |_| {
            abort.cancel();
            reply(b.clone(), 200)
        });
        let err = download(
            &item,
            &file,
            &DownloadOptions::with_cancel(cancel),
            &mut ops,
        )
        .unwrap_err();
        assert_eq!(err, DownloadError::cancelled());
        assert_eq!(fs::read(part_path(&file)).unwrap(), first);
    }

    #[test]
    fn oversized_response_discards_part_before_clean_retry() {
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        for resumed in [false, true] {
            let dir = TempDir::new("oversized");
            let file = dir.path().join("model");
            let part = part_path(&file);
            if resumed {
                fs::write(&part, &body[..100]).unwrap();
            }
            let start = if resumed { 100 } else { 0 };
            let chunks = vec![body[start..].to_vec(), b"extra".to_vec()];
            let status = if resumed { 206 } else { 200 };
            let mut ops = MockOps::new(move |_| {
                Ok(DownloadResponse::new(
                    SAMPLE_URL,
                    status,
                    VecBody::from_chunks(chunks.clone()),
                ))
            });
            let err = download(&item, &file, &DownloadOptions::default(), &mut ops).unwrap_err();
            assert_eq!(err, DownloadError::changed());
            assert!(!file.exists());
            assert!(!part.exists());

            let b = body.clone();
            let mut retry = MockOps::new(move |_| reply(b.clone(), 200));
            download(&item, &file, &DownloadOptions::default(), &mut retry).unwrap();
            assert_eq!(retry.ranges, vec![None]);
            assert_eq!(fs::read(&file).unwrap(), body);
        }
    }

    #[test]
    fn cancelling_verification_keeps_part_for_completion_later() {
        let dir = TempDir::new("cancel-verify");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        fs::write(part_path(&file), &body).unwrap();

        let cancel = DownloadCancelToken::new();
        struct AbortReader {
            inner: io::Cursor<Vec<u8>>,
            cancel: DownloadCancelToken,
            fired: bool,
        }
        impl Read for AbortReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = self.inner.read(buf)?;
                if !self.fired && n > 0 {
                    self.fired = true;
                    self.cancel.cancel();
                }
                Ok(n)
            }
        }
        let mut reader = AbortReader {
            inner: io::Cursor::new(body.clone()),
            cancel: cancel.clone(),
            fired: false,
        };
        let err =
            verify_reader_digest(&mut reader, item.algorithm, item.encoding, &cancel).unwrap_err();
        assert_eq!(err, DownloadError::cancelled());

        let mut ops = MockOps::new(|_| panic!("should not issue HTTP request"));
        download(&item, &file, &DownloadOptions::default(), &mut ops).unwrap();
        assert_eq!(fs::read(&file).unwrap(), body);
        assert!(ops.ranges.is_empty());
    }

    #[test]
    fn flush_failures_map_error_kinds_and_never_publish_file() {
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();

        for (raw_code, expected) in [(28, DownloadError::space()), (5, DownloadError::failed())] {
            let dir = TempDir::new("flush-fail");
            let file = dir.path().join("model");
            let b = body.clone();
            let mut ops = MockOps::new(move |_| reply(b.clone(), 200));
            ops.flush_result = Some(Box::new(move |_| {
                Err(io::Error::from_raw_os_error(raw_code))
            }));
            let err = download(&item, &file, &opts, &mut ops).unwrap_err();
            assert_eq!(err, expected);
            assert!(!file.exists());
            assert!(part_path(&file).exists());
        }

        // SHA-512 base64 pinning succeeds end-to-end as well.
        let dir = TempDir::new("sha512-b64");
        let file = dir.path().join("model");
        let sha512_item =
            DownloadItem::sha512_base64(SAMPLE_URL, body.len() as u64, SAMPLE_SHA512_B64);
        let b = body.clone();
        let mut ops = MockOps::new(move |_| reply(b.clone(), 200));
        download(&sha512_item, &file, &opts, &mut ops).unwrap();
        assert_eq!(fs::read(&file).unwrap(), body);
    }

    #[test]
    fn space_reserve_and_existing_file_fast_path() {
        let dir = TempDir::new("space-and-cached");
        let file = dir.path().join("model");
        let body = sample_body();
        let item = sample_item(body.len() as u64);
        let opts = DownloadOptions::default();

        let mut low_space = MockOps::new(|_| panic!("should not request"));
        low_space.available_bytes = DISK_SPACE_RESERVE_BYTES;
        let err = download(&item, &file, &opts, &mut low_space).unwrap_err();
        assert_eq!(err, DownloadError::space());

        fs::write(&file, &body).unwrap();
        let mut cached = MockOps::new(|_| panic!("should not request"));
        cached.available_bytes = 0;
        let out = download(&item, &file, &opts, &mut cached).unwrap();
        assert_eq!(out, file);
        assert_eq!(
            cached.progress_events,
            vec![(body.len() as u64, body.len() as u64)]
        );
    }

    #[test]
    fn helpers_match_opensky_edge_cases() {
        assert_eq!(
            part_path(Path::new("/tmp/model.gguf")),
            PathBuf::from("/tmp/model.gguf.part")
        );
        assert!(is_https_url("https://huggingface.co/model"));
        assert!(is_https_url("HTTPS://example.com/a?b=1"));
        assert!(!is_https_url("http://example.com/model"));
        assert!(!is_https_url("file:///tmp/model"));
        assert!(!is_https_url("https://"));
        assert!(!is_https_url("not a url"));

        assert!(!is_meaningful_progress(1, 1_000));
        assert!(is_meaningful_progress(2, 1_000));
        assert!(!is_meaningful_progress(10, 1_000_000));
        assert!(is_meaningful_progress(1_001, 1_000_000));
        assert!(is_meaningful_progress(u64::MAX, u64::MAX));

        assert!(is_untrusted_cert_code("SELF_SIGNED_CERT_IN_CHAIN"));
        assert!(is_untrusted_cert_code("ERR_TLS_CERT_ALTNAME_INVALID"));
        assert!(!is_untrusted_cert_code("ECONNRESET"));

        assert!(is_unsupported_flush_code("EINVAL"));
        assert!(is_unsupported_flush_code("ENOTSUP"));
        assert!(is_unsupported_flush_code("ENOSYS"));
        assert!(is_unsupported_flush_code("EPERM"));
        assert!(!is_unsupported_flush_code("EIO"));
        assert!(!is_unsupported_flush_code("ENOSPC"));
    }
}
