//! Hardened Windows private filesystem operations, anti-TOCTOU atomic edits,
//! and strict pure-Rust PNG `IEND` + decompression-bomb validation.
//!
//! Security invariants ([`Win32SecurityOps`]):
//! - Private files and directories are **born private** via `CreateFileW` /
//!   `CreateDirectoryW` with `O:{sid}D:P(A;;GA;;;{sid})` (`SE_DACL_PROTECTED`).
//! - Opens always pass `FILE_FLAG_OPEN_REPARSE_POINT` and reject reparse points
//!   (NTFS symlinks and directory junctions), non-disk handles, and multi-link
//!   hardlinks (`nNumberOfLinks != 1`).
//! - Anti-TOCTOU verification inspects `dwVolumeSerialNumber`, `nFileIndexHigh`,
//!   and `nFileIndexLow` on the opened handle before mutating ownership or ACLs,
//!   handling elevated UAC `TokenOwner` migration safely.
//! - [`safe_atomic_edit`] edits target files via born-private sibling temp files,
//!   `sync_all`, and atomic replacement while refusing symlinks and hardlinks.
//! - [`validate_png`] strictly verifies PNG magic, chunk CRC-32, `IHDR` geometry,
//!   zero APNG chunks, zero trailing bytes after the first `IEND`, and bounded
//!   pure-Rust RFC 1950/1951 DEFLATE inflation that trips immediately on bombs.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use thiserror::Error;

/// Default maximum encoded PNG byte length (`4 MiB`).
pub const DEFAULT_MAX_PNG_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum decoded RGBA raster / scanline budget (`32 MiB`).
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
/// Default maximum single PNG dimension (`8192 px`).
pub const DEFAULT_MAX_PNG_DIMENSION: u32 = 8192;
/// Default maximum total PNG pixel count (`2,097,152 px` ~= 2 MP).
pub const DEFAULT_MAX_PNG_PIXELS: u64 = 2_097_152;

/// Errors returned by private filesystem operations and PNG validation.
#[derive(Debug, Error)]
pub enum PrivateFsError {
    #[error("permission denied: {0}")]
    PermissionDenied(String),
    #[error("reparse point, symlink, or junction rejected: {0}")]
    ReparsePointRejected(String),
    #[error("hardlinked file rejected (expected nNumberOfLinks == 1, found {0})")]
    MultipleHardLinks(u32),
    #[error("path is not a regular file: {0}")]
    NotRegularFile(String),
    #[error("file identity mismatch (concurrent swap / TOCTOU detected)")]
    IdentityMismatch,
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("invalid PNG payload: {0}")]
    InvalidPng(String),
    #[error("APNG animated images are not permitted")]
    ApngNotAllowed,
    #[error("PNG exceeds size or dimension limits: {0}")]
    PngTooLarge(String),
    #[error("PNG DEFLATE decompression bomb rejected (exceeded {limit} bytes)")]
    DecompressionBomb { limit: usize },
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("operation requires Windows")]
    UnsupportedPlatform,
}

/// Handle-level OS file identity used to defeat path-based TOCTOU races.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileIdentity {
    pub volume_serial: u32,
    pub file_index_high: u32,
    pub file_index_low: u32,
    pub number_of_links: u32,
    pub attributes: u32,
}

/// Abstraction for private filesystem security operations.
pub trait PrivateFsOps {
    fn account_home_dir(&self) -> Result<PathBuf, PrivateFsError>;
    fn reject_reparse_point(&self, path: &Path) -> Result<Option<fs::Metadata>, PrivateFsError>;
    fn create_private_dir(&self, path: &Path) -> Result<(), PrivateFsError>;
    fn create_private_file(&self, path: &Path) -> Result<File, PrivateFsError>;
    fn open_private_file(&self, path: &Path) -> Result<File, PrivateFsError>;
    fn append_private_file(&self, path: &Path) -> Result<File, PrivateFsError>;
    fn verify_private_handle(
        &self,
        file: &File,
        require_single_link: bool,
    ) -> Result<FileIdentity, PrivateFsError>;
}

/// Native Win32 private filesystem & ACL enforcement engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct Win32SecurityOps;

impl Win32SecurityOps {
    /// Returns the user's canonical profile directory via `SHGetKnownFolderPath(FOLDERID_Profile)`.
    pub fn account_home_dir() -> Result<PathBuf, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::account_home_dir()
        }
        #[cfg(not(windows))]
        {
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Returns the current user's Windows SID string (`S-1-5-21-...`).
    pub fn current_user_sid() -> Result<String, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::current_user_sid()
        }
        #[cfg(not(windows))]
        {
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Rejects symlinks, NTFS directory junctions, and any `FILE_ATTRIBUTE_REPARSE_POINT`.
    pub fn reject_reparse_point(path: &Path) -> Result<Option<fs::Metadata>, PrivateFsError> {
        let meta = match fs::symlink_metadata(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(PrivateFsError::Io(e)),
            Ok(m) => m,
        };
        if meta.is_symlink() {
            return Err(PrivateFsError::ReparsePointRejected(
                path.display().to_string(),
            ));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return Err(PrivateFsError::ReparsePointRejected(
                    path.display().to_string(),
                ));
            }
        }
        Ok(Some(meta))
    }

    /// Queries the open handle's OS file identity and link count.
    pub fn query_file_identity(file: &File) -> Result<FileIdentity, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::disk_info(file)
        }
        #[cfg(not(windows))]
        {
            let _ = file;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Creates `path` and missing parents with a user-only protected DACL
    /// (`O:{sid}D:P(A;OICI;GA;;;{sid})`), refusing symlinks/junctions.
    pub fn create_private_dir(path: &Path) -> Result<(), PrivateFsError> {
        Self::reject_reparse_point(path)?;
        #[cfg(windows)]
        {
            win_fs::create_private_dir(path)
        }
        #[cfg(not(windows))]
        {
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Exclusively creates a new born-private file (`CREATE_NEW`, `O:{sid}D:P(A;;GA;;;{sid})`,
    /// `FILE_FLAG_OPEN_REPARSE_POINT`) and verifies its handle immediately.
    pub fn create_private_file(path: &Path) -> Result<File, PrivateFsError> {
        #[cfg(windows)]
        {
            let file = win_fs::create_private_file(path)?;
            win_fs::verify_private_handle(&file, true)?;
            Ok(file)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Opens an existing private file without following reparse points and verifies
    /// `SE_DACL_PROTECTED`, user-only DACL, regular file type, and `nNumberOfLinks == 1`.
    pub fn open_private_file(path: &Path) -> Result<File, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::open_private(path, false)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Opens (or born-private creates) a private file in append mode with full verification.
    pub fn append_private_file(path: &Path) -> Result<File, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::open_private(path, true)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Upgrades an existing user-owned (or elevated `TokenOwner`-owned) inherited
    /// regular file to a protected user-only DACL before opening it privately.
    pub fn open_private_upgrading(path: &Path) -> Result<File, PrivateFsError> {
        #[cfg(windows)]
        {
            match Self::reject_reparse_point(path)? {
                Some(meta) if !meta.is_file() => {
                    return Err(PrivateFsError::NotRegularFile(path.display().to_string()));
                }
                Some(_) => win_fs::upgrade_file(path)?,
                None => {}
            }
            win_fs::open_private(path, false)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Verifies an already-open file handle is a regular disk file, not a reparse
    /// point, optionally has `nNumberOfLinks == 1`, is owned by the current user,
    /// and carries a `SE_DACL_PROTECTED` user-only DACL.
    pub fn verify_private_handle(
        file: &File,
        require_single_link: bool,
    ) -> Result<FileIdentity, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::verify_private_handle(file, require_single_link)
        }
        #[cfg(not(windows))]
        {
            let _ = (file, require_single_link);
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }

    /// Verifies an ordinary user-owned file (including elevated `TokenOwner` default
    /// ownership under UAC) without modifying its ACL.
    pub fn verify_owned_handle(file: &File) -> Result<FileIdentity, PrivateFsError> {
        #[cfg(windows)]
        {
            win_fs::verify_owned_handle(file)
        }
        #[cfg(not(windows))]
        {
            let _ = file;
            Err(PrivateFsError::UnsupportedPlatform)
        }
    }
}

impl PrivateFsOps for Win32SecurityOps {
    fn account_home_dir(&self) -> Result<PathBuf, PrivateFsError> {
        Self::account_home_dir()
    }

    fn reject_reparse_point(&self, path: &Path) -> Result<Option<fs::Metadata>, PrivateFsError> {
        Self::reject_reparse_point(path)
    }

    fn create_private_dir(&self, path: &Path) -> Result<(), PrivateFsError> {
        Self::create_private_dir(path)
    }

    fn create_private_file(&self, path: &Path) -> Result<File, PrivateFsError> {
        Self::create_private_file(path)
    }

    fn open_private_file(&self, path: &Path) -> Result<File, PrivateFsError> {
        Self::open_private_file(path)
    }

    fn append_private_file(&self, path: &Path) -> Result<File, PrivateFsError> {
        Self::append_private_file(path)
    }

    fn verify_private_handle(
        &self,
        file: &File,
        require_single_link: bool,
    ) -> Result<FileIdentity, PrivateFsError> {
        Self::verify_private_handle(file, require_single_link)
    }
}

// ============================================================================
// safe_atomic_edit & PendingExport
// ============================================================================

/// Atomically edits `path` while refusing symlinks, NTFS junctions, and
/// hardlinked targets (`nNumberOfLinks > 1`).
///
/// 1. Validates parent directory and target are not reparse points.
/// 2. If target exists, reads from a `FILE_FLAG_OPEN_REPARSE_POINT` handle verified
///    to be a single-link regular file and captures its [`FileIdentity`].
/// 3. Passes existing bytes (or `None` if creating) to `edit`.
/// 4. Writes replacement bytes into a born-private sibling temporary file, calls
///    `sync_all()`, verifies the temp handle and target have not been tampered with,
///    and atomically replaces `path`.
pub fn safe_atomic_edit<F>(path: &Path, edit: F) -> Result<(), PrivateFsError>
where
    F: FnOnce(Option<&[u8]>) -> Result<Vec<u8>, PrivateFsError>,
{
    if path.as_os_str().is_empty() || path.file_name().is_none() {
        return Err(PrivateFsError::InvalidPath(path.display().to_string()));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Win32SecurityOps::reject_reparse_point(parent)?;
        if !parent.exists() {
            Win32SecurityOps::create_private_dir(parent)?;
        }
    }

    let existing_meta = Win32SecurityOps::reject_reparse_point(path)?;
    let (existing_bytes, original_id) = if let Some(meta) = existing_meta {
        if !meta.is_file() {
            return Err(PrivateFsError::NotRegularFile(path.display().to_string()));
        }
        let mut handle = open_no_follow_readonly(path)?;
        let id = Win32SecurityOps::query_file_identity(&handle)?;
        if id.number_of_links != 1 {
            return Err(PrivateFsError::MultipleHardLinks(id.number_of_links));
        }
        let mut buf = Vec::new();
        handle.read_to_end(&mut buf)?;
        (Some(buf), Some(id))
    } else {
        (None, None)
    };

    let updated = edit(existing_bytes.as_deref())?;

    let tmp_path = unique_sibling_temp(path);
    let mut tmp = Win32SecurityOps::create_private_file(&tmp_path)?;
    let stage_res = (|| -> Result<(), PrivateFsError> {
        tmp.write_all(&updated)?;
        tmp.sync_all()?;
        Win32SecurityOps::verify_private_handle(&tmp, true)?;

        // Re-verify target wasn't swapped for a symlink, junction, or hardlink mid-edit.
        match Win32SecurityOps::reject_reparse_point(path)? {
            Some(meta) if !meta.is_file() => {
                return Err(PrivateFsError::NotRegularFile(path.display().to_string()));
            }
            Some(_) => {
                let recheck = open_no_follow_readonly(path)?;
                let current_id = Win32SecurityOps::query_file_identity(&recheck)?;
                if current_id.number_of_links != 1 {
                    return Err(PrivateFsError::MultipleHardLinks(
                        current_id.number_of_links,
                    ));
                }
                if let Some(orig) = original_id
                    && (current_id.volume_serial != orig.volume_serial
                        || current_id.file_index_high != orig.file_index_high
                        || current_id.file_index_low != orig.file_index_low)
                {
                    return Err(PrivateFsError::IdentityMismatch);
                }
            }
            None => {}
        }
        Ok(())
    })();

    drop(tmp);
    if let Err(err) = stage_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = atomic_replace_file(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Convenience wrapper for atomically writing `bytes` to `path` via [`safe_atomic_edit`].
pub fn safe_atomic_write(path: &Path, bytes: &[u8]) -> Result<(), PrivateFsError> {
    safe_atomic_edit(path, |_| Ok(bytes.to_vec()))
}

/// Staged non-overwriting PNG export. Dropping without [`PendingExport::commit`]
/// cleans up the temporary staged file automatically.
#[must_use]
pub struct PendingExport {
    file: File,
    temp_path: PathBuf,
    target_path: PathBuf,
    temp_identity: FileIdentity,
    info: ValidatedPngInfo,
}

impl PendingExport {
    /// Validates `png` (magic, CRC-32, IHDR, non-APNG, strict `IEND`, bounded DEFLATE)
    /// and stages it in a born-private temporary file inside `dir`.
    pub fn stage_png(
        dir: &Path,
        target_filename: &str,
        png: &[u8],
        limits: PngLimits,
    ) -> Result<Self, PrivateFsError> {
        if target_filename.is_empty()
            || target_filename.contains(['\\', '/', '\0'])
            || target_filename == "."
            || target_filename == ".."
        {
            return Err(PrivateFsError::InvalidPath(target_filename.to_owned()));
        }
        let info = validate_png_with_limits(png, limits)?;
        validate_directory_chain(dir)?;

        let target_path = dir.join(target_filename);
        Win32SecurityOps::reject_reparse_point(&target_path)?;
        let temp_path = unique_sibling_temp(&target_path);

        let mut file = Win32SecurityOps::create_private_file(&temp_path)?;
        if let Err(err) = (|| -> Result<(), PrivateFsError> {
            file.write_all(png)?;
            file.sync_all()?;
            Ok(())
        })() {
            drop(file);
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
        let temp_identity = Win32SecurityOps::verify_private_handle(&file, true)?;
        Ok(Self {
            file,
            temp_path,
            target_path,
            temp_identity,
            info,
        })
    }

    /// Validated PNG metadata extracted before staging.
    #[inline]
    pub const fn png_info(&self) -> ValidatedPngInfo {
        self.info
    }

    /// Publishes atomically via `fs::hard_link` (refusing to overwrite an
    /// existing target file) and removes the temporary staging name on drop.
    pub fn commit(self) -> Result<PathBuf, PrivateFsError> {
        let current = Win32SecurityOps::verify_private_handle(&self.file, true)?;
        if current.volume_serial != self.temp_identity.volume_serial
            || current.file_index_high != self.temp_identity.file_index_high
            || current.file_index_low != self.temp_identity.file_index_low
        {
            return Err(PrivateFsError::IdentityMismatch);
        }
        Win32SecurityOps::reject_reparse_point(&self.target_path)?;
        fs::hard_link(&self.temp_path, &self.target_path)?;
        let target = self.target_path.clone();
        // `Drop` removes `self.temp_path`, restoring target `nNumberOfLinks == 1`.
        drop(self);
        Ok(target)
    }
}

impl Drop for PendingExport {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temp_path);
    }
}

fn validate_directory_chain(dir: &Path) -> Result<(), PrivateFsError> {
    let abs = std::path::absolute(dir)?;
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp);
        if let Component::Normal(_) = comp {
            let meta = Win32SecurityOps::reject_reparse_point(&cur)?
                .ok_or_else(|| PrivateFsError::InvalidPath(cur.display().to_string()))?;
            if !meta.is_dir() {
                return Err(PrivateFsError::InvalidPath(cur.display().to_string()));
            }
        }
    }
    Ok(())
}

fn unique_sibling_temp(target: &Path) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp_name = format!(".{stem}.{}.{seq}.{nanos}.tmp", std::process::id());
    target.with_file_name(tmp_name)
}

fn open_no_follow_readonly(path: &Path) -> Result<File, PrivateFsError> {
    let mut opts = File::options();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    Ok(opts.open(path)?)
}

fn atomic_replace_file(src: &Path, dst: &Path) -> Result<(), PrivateFsError> {
    #[cfg(windows)]
    {
        win_fs::move_file_replace(src, dst)
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)?;
        Ok(())
    }
}

// ============================================================================
// Pure-Rust PNG IEND, APNG & DEFLATE Decompression-Bomb Validator
// ============================================================================

/// Limits enforced by [`validate_png_with_limits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PngLimits {
    pub max_encoded_bytes: usize,
    pub max_decompressed_bytes: usize,
    pub max_dimension: u32,
    pub max_pixels: u64,
}

impl Default for PngLimits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: DEFAULT_MAX_PNG_BYTES,
            max_decompressed_bytes: DEFAULT_MAX_DECOMPRESSED_BYTES,
            max_dimension: DEFAULT_MAX_PNG_DIMENSION,
            max_pixels: DEFAULT_MAX_PNG_PIXELS,
        }
    }
}

/// Verified PNG image metadata returned by [`validate_png`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedPngInfo {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: u8,
    pub interlace_method: u8,
    pub decompressed_scanline_bytes: usize,
}

/// Validates a PNG buffer with default [`PngLimits`].
pub fn validate_png(png: &[u8]) -> Result<ValidatedPngInfo, PrivateFsError> {
    validate_png_with_limits(png, PngLimits::default())
}

/// Strictly validates a PNG buffer:
/// - 8-byte PNG signature
/// - IEEE 802.3 CRC-32 verification on every chunk
/// - Strict `IHDR` geometry, color/bit-depth legality, and dimension/pixel caps
/// - Rejection of APNG chunks (`acTL`, `fcTL`, `fdAT`)
/// - Exact 0-byte `IEND` chunk with CRC `\xae\x42\x60\x82` and **zero trailing bytes**
/// - Bounded pure-Rust zlib/DEFLATE inflation rejecting bombs before allocating RAM
///   and verifying exact expected scanline byte count + Adler-32 checksum.
pub fn validate_png_with_limits(
    png: &[u8],
    limits: PngLimits,
) -> Result<ValidatedPngInfo, PrivateFsError> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const EXACT_IEND: &[u8; 12] = b"\x00\x00\x00\x00IEND\xae\x42\x60\x82";

    if png.len() > limits.max_encoded_bytes {
        return Err(PrivateFsError::PngTooLarge(format!(
            "encoded PNG is {} bytes (limit {})",
            png.len(),
            limits.max_encoded_bytes
        )));
    }
    if png.len() < 8 + 25 + 12 || &png[..8] != PNG_SIG {
        return Err(PrivateFsError::InvalidPng("missing PNG signature".into()));
    }

    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8, u8)> = None;
    let mut idat = Vec::new();
    let mut seen_iend = false;

    while pos < png.len() {
        if pos + 12 > png.len() {
            return Err(PrivateFsError::InvalidPng(
                "truncated PNG chunk header".into(),
            ));
        }
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
        let chunk_type = &png[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Err(PrivateFsError::InvalidPng("chunk length overflow".into()));
        };
        let Some(crc_end) = data_end.checked_add(4) else {
            return Err(PrivateFsError::InvalidPng("chunk CRC overflow".into()));
        };
        if crc_end > png.len() {
            return Err(PrivateFsError::InvalidPng(
                "truncated PNG chunk payload".into(),
            ));
        }
        let data = &png[data_start..data_end];
        let expected_crc = u32::from_be_bytes(png[data_end..crc_end].try_into().unwrap());
        let actual_crc = crc32_png(chunk_type, data);
        if actual_crc != expected_crc {
            return Err(PrivateFsError::InvalidPng(format!(
                "CRC mismatch in chunk {:?}",
                String::from_utf8_lossy(chunk_type)
            )));
        }

        if ihdr.is_none() {
            if chunk_type != b"IHDR" || len != 13 {
                return Err(PrivateFsError::InvalidPng(
                    "first PNG chunk must be 13-byte IHDR".into(),
                ));
            }
            let width = u32::from_be_bytes(data[0..4].try_into().unwrap());
            let height = u32::from_be_bytes(data[4..8].try_into().unwrap());
            let bit_depth = data[8];
            let color_type = data[9];
            let compression = data[10];
            let filter = data[11];
            let interlace = data[12];

            if compression != 0 || filter != 0 || interlace > 1 {
                return Err(PrivateFsError::InvalidPng(
                    "unsupported PNG compression/filter/interlace".into(),
                ));
            }
            if !valid_png_color_and_depth(color_type, bit_depth) {
                return Err(PrivateFsError::InvalidPng(
                    "invalid PNG color_type / bit_depth pair".into(),
                ));
            }
            if width == 0 || height == 0 {
                return Err(PrivateFsError::InvalidPng(
                    "PNG width and height must be non-zero".into(),
                ));
            }
            let pixels = u64::from(width) * u64::from(height);
            if width > limits.max_dimension
                || height > limits.max_dimension
                || pixels > limits.max_pixels
            {
                return Err(PrivateFsError::PngTooLarge(format!(
                    "PNG dimensions {width}x{height} ({pixels} px) exceed limits"
                )));
            }
            // Also guard RGBA expansion size (`width * height * 4 <= max_decompressed_bytes`).
            if pixels.saturating_mul(4) > limits.max_decompressed_bytes as u64 {
                return Err(PrivateFsError::PngTooLarge(format!(
                    "RGBA expansion for {width}x{height} exceeds budget"
                )));
            }
            ihdr = Some((width, height, bit_depth, color_type, interlace));
        } else {
            match chunk_type {
                b"IHDR" => {
                    return Err(PrivateFsError::InvalidPng("duplicate IHDR chunk".into()));
                }
                b"acTL" | b"fcTL" | b"fdAT" => {
                    return Err(PrivateFsError::ApngNotAllowed);
                }
                b"IDAT" => {
                    if idat.len().saturating_add(data.len()) > limits.max_encoded_bytes {
                        return Err(PrivateFsError::PngTooLarge("IDAT stream too large".into()));
                    }
                    idat.extend_from_slice(data);
                }
                b"IEND" => {
                    // Must match exact canonical IEND AND have zero trailing bytes.
                    if &png[pos..] != EXACT_IEND {
                        return Err(PrivateFsError::InvalidPng(
                            "malformed IEND or trailing data after IEND".into(),
                        ));
                    }
                    seen_iend = true;
                    pos = crc_end;
                    break;
                }
                _ => {}
            }
        }
        pos = crc_end;
    }

    if !seen_iend || pos != png.len() {
        return Err(PrivateFsError::InvalidPng(
            "missing IEND or trailing bytes after IEND".into(),
        ));
    }
    let (width, height, bit_depth, color_type, interlace) = ihdr.unwrap();
    if idat.is_empty() {
        return Err(PrivateFsError::InvalidPng("missing IDAT image data".into()));
    }

    let expected_raw = expected_png_scanline_bytes(width, height, bit_depth, color_type, interlace)
        .ok_or_else(|| PrivateFsError::PngTooLarge("scanline byte size overflow".into()))?;
    if expected_raw > limits.max_decompressed_bytes {
        return Err(PrivateFsError::PngTooLarge(format!(
            "expected scanlines {expected_raw} exceed budget {}",
            limits.max_decompressed_bytes
        )));
    }

    let inflated_len = inflate_zlib_bounded(&idat, expected_raw)?;
    if inflated_len != expected_raw {
        return Err(PrivateFsError::InvalidPng(format!(
            "decompressed IDAT length {inflated_len} != expected scanlines {expected_raw}"
        )));
    }

    Ok(ValidatedPngInfo {
        width,
        height,
        bit_depth,
        color_type,
        interlace_method: interlace,
        decompressed_scanline_bytes: inflated_len,
    })
}

fn valid_png_color_and_depth(color_type: u8, bit_depth: u8) -> bool {
    match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16), // Grayscale
        2 => matches!(bit_depth, 8 | 16),             // Truecolor RGB
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),      // Indexed palette
        4 => matches!(bit_depth, 8 | 16),             // Grayscale + Alpha
        6 => matches!(bit_depth, 8 | 16),             // Truecolor RGBA
        _ => false,
    }
}

fn bits_per_pixel(color_type: u8, bit_depth: u8) -> usize {
    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 0,
    };
    channels * usize::from(bit_depth)
}

fn expected_png_scanline_bytes(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
) -> Option<usize> {
    let bpp = bits_per_pixel(color_type, bit_depth);
    let pass_bytes = |pw: u32, ph: u32| -> Option<usize> {
        if pw == 0 || ph == 0 {
            return Some(0);
        }
        let row_bits = usize::try_from(pw).ok()?.checked_mul(bpp)?;
        let row_bytes = row_bits.div_ceil(8).checked_add(1)?; // +1 filter byte per scanline
        row_bytes.checked_mul(usize::try_from(ph).ok()?)
    };

    if interlace == 0 {
        return pass_bytes(width, height);
    }

    // Adam7 7-pass interlaced layout.
    const ADAM7: [(u32, u32, u32, u32); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut total = 0usize;
    for (x0, y0, dx, dy) in ADAM7 {
        let pw = if width > x0 {
            (width - x0).div_ceil(dx)
        } else {
            0
        };
        let ph = if height > y0 {
            (height - y0).div_ceil(dy)
        } else {
            0
        };
        total = total.checked_add(pass_bytes(pw, ph)?)?;
    }
    Some(total)
}

fn crc32_png(chunk_type: &[u8], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

// ============================================================================
// Pure-Rust Bounded RFC 1950 (zlib) + RFC 1951 (DEFLATE) Inflater
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure_bits(&mut self, n: u8) -> Result<(), PrivateFsError> {
        while self.bit_count < n {
            let &b = self
                .data
                .get(self.byte_pos)
                .ok_or_else(|| PrivateFsError::InvalidPng("unexpected EOF in DEFLATE".into()))?;
            self.byte_pos += 1;
            self.bit_buf |= u32::from(b) << self.bit_count;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, PrivateFsError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let discard = self.bit_count % 8;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, PrivateFsError> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn remaining_aligned_bytes(&mut self) -> &'a [u8] {
        self.align_byte();
        let buffered_bytes = usize::from(self.bit_count / 8);
        let start = self.byte_pos.saturating_sub(buffered_bytes);
        self.bit_buf = 0;
        self.bit_count = 0;
        self.byte_pos = start;
        &self.data[start..]
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, PrivateFsError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(PrivateFsError::InvalidPng(
                    "Huffman code length > 15".into(),
                ));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total
                .checked_add(counts[bits])
                .ok_or_else(|| PrivateFsError::InvalidPng("Huffman symbol overflow".into()))?;
        }
        let mut symbols = vec![0u16; usize::from(total)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                offsets[usize::from(len)] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, PrivateFsError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get((index + (code - first)) as usize)
                    .copied()
                    .ok_or_else(|| PrivateFsError::InvalidPng("invalid Huffman symbol".into()));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(PrivateFsError::InvalidPng("invalid Huffman code".into()))
    }
}

/// Inflates an RFC 1950 zlib stream, rejecting any output exceeding `max_out`
/// immediately with [`PrivateFsError::DecompressionBomb`] and verifying Adler-32.
fn inflate_zlib_bounded(zlib: &[u8], max_out: usize) -> Result<usize, PrivateFsError> {
    if zlib.len() < 6 {
        return Err(PrivateFsError::InvalidPng("zlib stream too short".into()));
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(PrivateFsError::InvalidPng(
            "invalid zlib header FCHECK".into(),
        ));
    }
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 {
        return Err(PrivateFsError::InvalidPng(
            "unsupported zlib compression method".into(),
        ));
    }
    if (flg & 0x20) != 0 {
        return Err(PrivateFsError::InvalidPng(
            "zlib preset dictionary unsupported".into(),
        ));
    }

    struct InflateSink {
        window: [u8; 32768],
        win_pos: usize,
        total_out: usize,
        max_out: usize,
        adler_s1: u32,
        adler_s2: u32,
    }

    impl InflateSink {
        fn new(max_out: usize) -> Self {
            Self {
                window: [0u8; 32768],
                win_pos: 0,
                total_out: 0,
                max_out,
                adler_s1: 1,
                adler_s2: 0,
            }
        }

        fn push(&mut self, b: u8) -> Result<(), PrivateFsError> {
            if self.total_out >= self.max_out {
                return Err(PrivateFsError::DecompressionBomb {
                    limit: self.max_out,
                });
            }
            self.window[self.win_pos] = b;
            self.win_pos = (self.win_pos + 1) & 0x7fff;
            self.total_out += 1;
            self.adler_s1 = (self.adler_s1 + u32::from(b)) % 65521;
            self.adler_s2 = (self.adler_s2 + self.adler_s1) % 65521;
            Ok(())
        }

        fn copy_from_window(&mut self, dist: usize, length: usize) -> Result<(), PrivateFsError> {
            if dist == 0 || dist > self.total_out || dist > 32768 {
                return Err(PrivateFsError::InvalidPng(
                    "DEFLATE back-reference out of range".into(),
                ));
            }
            if self.total_out.saturating_add(length) > self.max_out {
                return Err(PrivateFsError::DecompressionBomb {
                    limit: self.max_out,
                });
            }
            for _ in 0..length {
                let src = (self.win_pos + 32768 - dist) & 0x7fff;
                let b = self.window[src];
                self.push(b)?;
            }
            Ok(())
        }
    }

    let mut reader = BitReader::new(&zlib[2..]);
    let mut sink = InflateSink::new(max_out);

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                // Stored uncompressed block.
                reader.align_byte();
                let len = reader.read_aligned_u16()?;
                let nlen = reader.read_aligned_u16()?;
                if len != !nlen {
                    return Err(PrivateFsError::InvalidPng(
                        "corrupt stored DEFLATE block".into(),
                    ));
                }
                for _ in 0..len {
                    let b = reader.read_bits(8)? as u8;
                    sink.push(b)?;
                }
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_huffman_trees()?
                } else {
                    dynamic_huffman_trees(&mut reader)?
                };
                loop {
                    let sym = lit_tree.decode(&mut reader)?;
                    match sym {
                        0..=255 => sink.push(sym as u8)?,
                        256 => break,
                        257..=285 => {
                            const LEN_BASE: [u16; 29] = [
                                3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43,
                                51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
                            ];
                            const LEN_EXTRA: [u8; 29] = [
                                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4,
                                4, 4, 5, 5, 5, 5, 0,
                            ];
                            const DIST_BASE: [u16; 30] = [
                                1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257,
                                385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289,
                                16385, 24577,
                            ];
                            const DIST_EXTRA: [u8; 30] = [
                                0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9,
                                10, 10, 11, 11, 12, 12, 13, 13,
                            ];
                            let li = usize::from(sym - 257);
                            let length = usize::from(LEN_BASE[li])
                                + reader.read_bits(LEN_EXTRA[li])? as usize;
                            let dsym = dist_tree.decode(&mut reader)?;
                            if dsym >= 30 {
                                return Err(PrivateFsError::InvalidPng(
                                    "invalid DEFLATE distance code".into(),
                                ));
                            }
                            let di = usize::from(dsym);
                            let dist = usize::from(DIST_BASE[di])
                                + reader.read_bits(DIST_EXTRA[di])? as usize;
                            sink.copy_from_window(dist, length)?;
                        }
                        _ => {
                            return Err(PrivateFsError::InvalidPng(
                                "invalid DEFLATE literal/length code".into(),
                            ));
                        }
                    }
                }
            }
            _ => {
                return Err(PrivateFsError::InvalidPng(
                    "reserved DEFLATE block type".into(),
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }

    let trailer = reader.remaining_aligned_bytes();
    if trailer.len() != 4 {
        return Err(PrivateFsError::InvalidPng(
            "invalid zlib trailer length".into(),
        ));
    }
    let expected_adler = u32::from_be_bytes(trailer.try_into().unwrap());
    let actual_adler = (sink.adler_s2 << 16) | sink.adler_s1;
    if actual_adler != expected_adler {
        return Err(PrivateFsError::InvalidPng(
            "zlib Adler-32 checksum mismatch".into(),
        ));
    }
    Ok(sink.total_out)
}

fn fixed_huffman_trees() -> Result<(HuffmanTree, HuffmanTree), PrivateFsError> {
    let mut lit = [0u8; 288];
    lit[0..144].fill(8);
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    lit[280..288].fill(8);
    let dist = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit)?,
        HuffmanTree::from_lengths(&dist)?,
    ))
}

fn dynamic_huffman_trees(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTree, HuffmanTree), PrivateFsError> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err(PrivateFsError::InvalidPng(
            "invalid dynamic Huffman counts".into(),
        ));
    }
    let mut cl_lengths = [0u8; 19];
    for &idx in ORDER.iter().take(hclen) {
        cl_lengths[idx] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let &prev = lengths.last().ok_or_else(|| {
                    PrivateFsError::InvalidPng("repeat code 16 with no prior length".into())
                })?;
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(PrivateFsError::InvalidPng("Huffman length overflow".into()));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(PrivateFsError::InvalidPng("Huffman length overflow".into()));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err(PrivateFsError::InvalidPng("Huffman length overflow".into()));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => {
                return Err(PrivateFsError::InvalidPng(
                    "invalid code-length symbol".into(),
                ));
            }
        }
    }
    Ok((
        HuffmanTree::from_lengths(&lengths[..hlit])?,
        HuffmanTree::from_lengths(&lengths[hlit..])?,
    ))
}

// ============================================================================
// Win32 Native Implementation
// ============================================================================

#[cfg(windows)]
mod win_fs {
    use super::*;
    use std::ffi::{OsString, c_void};
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::ptr::{null, null_mut};

    use windows::Win32::Security::SECURITY_ATTRIBUTES;
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{FOLDERID_Profile, SHGetKnownFolderPath};
    use windows::core::{BOOL, PCWSTR};

    const SDDL_REVISION_1: u32 = 1;
    const TOKEN_USER_CLASS: i32 = 1;
    const TOKEN_OWNER_CLASS: i32 = 4;
    const SE_FILE_OBJECT: i32 = 1;
    const OWNER_SECURITY_INFORMATION: u32 = 0x0000_0001;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;
    const SE_DACL_PROTECTED: u16 = 0x1000;
    const ACL_SIZE_INFORMATION_CLASS: u32 = 2;
    const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;
    const ACCESS_DENIED_ACE_TYPE: u8 = 1;
    const INHERITED_ACE: u8 = 0x10;
    const OBJECT_INHERIT_ACE: u8 = 0x01;
    const CONTAINER_INHERIT_ACE: u8 = 0x02;
    const INHERIT_ONLY_ACE: u8 = 0x08;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const GENERIC_ALL: u32 = 0x1000_0000;
    const FILE_ALL_ACCESS: u32 = 0x001F_01FF;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const READ_CONTROL: u32 = 0x0002_0000;
    const WRITE_DAC: u32 = 0x0004_0000;
    const WRITE_OWNER: u32 = 0x0008_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const CREATE_NEW: u32 = 1;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_TYPE_DISK: u32 = 1;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    const INVALID_HANDLE_VALUE_PTR: *mut c_void = -1isize as *mut c_void;

    #[repr(C)]
    #[derive(Default)]
    struct Filetime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: Filetime,
        last_access_time: Filetime,
        last_write_time: Filetime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct AclSizeInformation {
        ace_count: u32,
        acl_bytes_in_use: u32,
        acl_bytes_free: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const SECURITY_ATTRIBUTES,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn CreateDirectoryW(
            lp_path_name: *const u16,
            lp_security_attributes: *const SECURITY_ATTRIBUTES,
        ) -> i32;
        fn GetFileType(h_file: *mut c_void) -> u32;
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }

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
            sddl: *const u16,
            revision: u32,
            sd: *mut *mut c_void,
            sd_size: *mut u32,
        ) -> i32;
        fn GetSecurityInfo(
            handle: *mut c_void,
            object_type: i32,
            security_info: u32,
            ppsid_owner: *mut *mut c_void,
            ppsid_group: *mut *mut c_void,
            pp_dacl: *mut *mut c_void,
            pp_sacl: *mut *mut c_void,
            pp_sd: *mut *mut c_void,
        ) -> u32;
        fn SetSecurityInfo(
            handle: *mut c_void,
            object_type: i32,
            security_info: u32,
            psid_owner: *const c_void,
            psid_group: *const c_void,
            p_dacl: *const c_void,
            p_sacl: *const c_void,
        ) -> u32;
        fn GetSecurityDescriptorControl(
            sd: *const c_void,
            p_control: *mut u16,
            lpdw_revision: *mut u32,
        ) -> i32;
        fn GetSecurityDescriptorDacl(
            sd: *const c_void,
            lpb_dacl_present: *mut i32,
            p_dacl: *mut *mut c_void,
            lpb_dacl_defaulted: *mut i32,
        ) -> i32;
        fn IsValidAcl(acl: *const c_void) -> i32;
        fn GetAclInformation(
            acl: *const c_void,
            info: *mut c_void,
            len: u32,
            info_class: u32,
        ) -> i32;
        fn GetAce(acl: *const c_void, index: u32, p_ace: *mut *mut c_void) -> i32;
        fn IsValidSid(sid: *const c_void) -> i32;
        fn GetLengthSid(sid: *const c_void) -> u32;
        fn EqualSid(sid1: *const c_void, sid2: *const c_void) -> i32;
    }

    pub(super) struct LocalAllocGuard(pub(super) *mut c_void);

    impl Drop for LocalAllocGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Allocated by Win32 LocalAlloc-transferring APIs.
                unsafe {
                    LocalFree(self.0);
                }
            }
        }
    }

    pub(super) fn account_home_dir() -> Result<PathBuf, PrivateFsError> {
        // SAFETY: `SHGetKnownFolderPath` allocates with COM task allocator; freed with `CoTaskMemFree`.
        let raw = unsafe {
            SHGetKnownFolderPath(
                &FOLDERID_Profile,
                windows::Win32::UI::Shell::KF_FLAG_DEFAULT,
                None,
            )
        }
        .map_err(|e| PrivateFsError::Io(io::Error::other(format!("SHGetKnownFolderPath: {e}"))))?;
        let path = unsafe {
            let pcw = PCWSTR(raw.0);
            let wide = pcw.as_wide();
            let pb = PathBuf::from(OsString::from_wide(wide));
            CoTaskMemFree(Some(raw.0.cast::<c_void>()));
            pb
        };
        if !path.is_absolute() {
            return Err(PrivateFsError::InvalidPath(path.display().to_string()));
        }
        Ok(path)
    }

    fn wide_path(path: &Path) -> Result<Vec<u16>, PrivateFsError> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.is_empty() || wide.contains(&0) {
            return Err(PrivateFsError::InvalidPath(path.display().to_string()));
        }
        wide.push(0);
        Ok(wide)
    }

    fn with_token_sid<T>(
        class: i32,
        f: impl FnOnce(*const c_void) -> Result<T, PrivateFsError>,
    ) -> Result<T, PrivateFsError> {
        const CURRENT_PROCESS_TOKEN: *mut c_void = -4isize as *mut c_void;
        let mut storage = [0usize; 2 + 68usize.div_ceil(std::mem::size_of::<usize>())];
        let mut used = 0u32;
        // SAFETY: Aligned stack buffer covers TOKEN_USER/TOKEN_OWNER + max SID size.
        let ok = unsafe {
            GetTokenInformation(
                CURRENT_PROCESS_TOKEN,
                class,
                storage.as_mut_ptr().cast::<c_void>(),
                std::mem::size_of_val(&storage) as u32,
                &mut used,
            )
        };
        if ok == 0 {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        let psid = unsafe { *(storage.as_ptr().cast::<*const c_void>()) };
        if psid.is_null() {
            return Err(PrivateFsError::PermissionDenied("null token SID".into()));
        }
        f(psid)
    }

    pub(super) fn current_user_sid() -> Result<String, PrivateFsError> {
        with_token_sid(TOKEN_USER_CLASS, |psid| {
            let mut text: *mut u16 = null_mut();
            let ok = unsafe { ConvertSidToStringSidW(psid, &mut text) };
            if ok == 0 || text.is_null() {
                return Err(PrivateFsError::Io(io::Error::last_os_error()));
            }
            let _guard = LocalAllocGuard(text.cast::<c_void>());
            let mut len = 0usize;
            let sid = unsafe {
                while *text.add(len) != 0 {
                    len += 1;
                }
                String::from_utf16(std::slice::from_raw_parts(text, len))
                    .map_err(|_| PrivateFsError::PermissionDenied("invalid UTF-16 SID".into()))?
            };
            Ok(sid)
        })
    }

    pub(super) fn descriptor_from_sddl(sddl: &str) -> Result<LocalAllocGuard, PrivateFsError> {
        let wide: Vec<u16> = sddl.encode_utf16().chain(std::iter::once(0)).collect();
        let mut sd: *mut c_void = null_mut();
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        Ok(LocalAllocGuard(sd))
    }

    fn private_file_sd() -> Result<LocalAllocGuard, PrivateFsError> {
        let sid = current_user_sid()?;
        descriptor_from_sddl(&format!("O:{sid}D:P(A;;GA;;;{sid})"))
    }

    fn private_dir_sd() -> Result<LocalAllocGuard, PrivateFsError> {
        let sid = current_user_sid()?;
        descriptor_from_sddl(&format!("O:{sid}D:P(A;OICI;GA;;;{sid})"))
    }

    fn security_attributes(sd: &LocalAllocGuard) -> SECURITY_ATTRIBUTES {
        SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0,
            bInheritHandle: BOOL(0),
        }
    }

    pub(super) fn create_file_with_sd(
        path: &Path,
        sd: &LocalAllocGuard,
    ) -> Result<File, PrivateFsError> {
        let wide = wide_path(path)?;
        let sa = security_attributes(sd);
        // SAFETY: `wide` and `sa`/`sd` outlive `CreateFileW`; transfers handle to `File`.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                &sa,
                CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE_PTR {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        Ok(unsafe { File::from_raw_handle(handle) })
    }

    pub(super) fn create_private_file(path: &Path) -> Result<File, PrivateFsError> {
        create_file_with_sd(path, &private_file_sd()?)
    }

    pub(super) fn disk_info(file: &File) -> Result<FileIdentity, PrivateFsError> {
        let raw = file.as_raw_handle();
        // SAFETY: `file` owns a live Win32 handle for these queries.
        if unsafe { GetFileType(raw) } != FILE_TYPE_DISK {
            return Err(PrivateFsError::PermissionDenied(
                "handle is not a disk file".into(),
            ));
        }
        let mut info = ByHandleFileInformation::default();
        if unsafe { GetFileInformationByHandle(raw, &mut info) } == 0 {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        if info.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(PrivateFsError::ReparsePointRejected(
                "opened handle is a reparse point".into(),
            ));
        }
        Ok(FileIdentity {
            volume_serial: info.volume_serial_number,
            file_index_high: info.file_index_high,
            file_index_low: info.file_index_low,
            number_of_links: info.number_of_links,
            attributes: info.file_attributes,
        })
    }

    fn with_acl<T>(
        file: &File,
        f: impl FnOnce(*const c_void, *const c_void, *const c_void, u16) -> Result<T, PrivateFsError>,
    ) -> Result<T, PrivateFsError> {
        with_token_sid(TOKEN_USER_CLASS, |user_sid| {
            let mut owner: *mut c_void = null_mut();
            let mut dacl: *mut c_void = null_mut();
            let mut sd: *mut c_void = null_mut();
            // SAFETY: `file` handle stays live; `owner`/`dacl` point into `sd`.
            let status = unsafe {
                GetSecurityInfo(
                    file.as_raw_handle(),
                    SE_FILE_OBJECT,
                    OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                    &mut owner,
                    null_mut(),
                    &mut dacl,
                    null_mut(),
                    &mut sd,
                )
            };
            if status != 0 {
                return Err(PrivateFsError::Io(io::Error::from_raw_os_error(
                    status as i32,
                )));
            }
            let guard = LocalAllocGuard(sd);
            if owner.is_null() {
                return Err(PrivateFsError::PermissionDenied("null owner SID".into()));
            }
            let mut control = 0u16;
            let mut revision = 0u32;
            if unsafe { GetSecurityDescriptorControl(guard.0, &mut control, &mut revision) } == 0 {
                return Err(PrivateFsError::Io(io::Error::last_os_error()));
            }
            f(user_sid, owner, dacl, control)
        })
    }

    /// Inspects raw ACE entries inside `dacl` to prove strictly user-only protected access.
    unsafe fn inspect_strict_private_dacl(
        dacl: *const c_void,
        user_sid: *const c_void,
        is_dir: bool,
    ) -> Result<(), PrivateFsError> {
        if dacl.is_null() || unsafe { IsValidAcl(dacl) } == 0 {
            return Err(PrivateFsError::PermissionDenied(
                "missing or invalid DACL".into(),
            ));
        }
        let mut size_info = AclSizeInformation::default();
        if unsafe {
            GetAclInformation(
                dacl,
                (&mut size_info as *mut AclSizeInformation).cast::<c_void>(),
                std::mem::size_of_val(&size_info) as u32,
                ACL_SIZE_INFORMATION_CLASS,
            )
        } == 0
            || size_info.ace_count == 0
        {
            return Err(PrivateFsError::PermissionDenied(
                "empty or unreadable DACL".into(),
            ));
        }

        let allowed_flags: u8 = if is_dir {
            OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE | INHERIT_ONLY_ACE
        } else {
            0
        };
        let min_ace_size = 8 + unsafe { GetLengthSid(user_sid) } as usize;

        for idx in 0..size_info.ace_count {
            let mut ace: *mut c_void = null_mut();
            if unsafe { GetAce(dacl, idx, &mut ace) } == 0 || ace.is_null() {
                return Err(PrivateFsError::PermissionDenied("GetAce failed".into()));
            }
            let raw = ace.cast::<u8>();
            // ACE_HEADER: [0] AceType, [1] AceFlags, [2..4] AceSize
            // ACCESS_ALLOWED_ACE: [4..8] Mask, [8..] SidStart
            let (ace_type, ace_flags, ace_size) = unsafe {
                (
                    std::ptr::read_unaligned(raw),
                    std::ptr::read_unaligned(raw.add(1)),
                    std::ptr::read_unaligned(raw.add(2).cast::<u16>()),
                )
            };
            if ace_type != ACCESS_ALLOWED_ACE_TYPE
                || (ace_flags & INHERITED_ACE) != 0
                || (ace_flags & !allowed_flags) != 0
                || usize::from(ace_size) < min_ace_size
            {
                return Err(PrivateFsError::PermissionDenied(
                    "unexpected ACE type, inheritance, or size".into(),
                ));
            }
            let mask = unsafe { std::ptr::read_unaligned(raw.add(4).cast::<u32>()) };
            if !matches!(mask, GENERIC_ALL | FILE_ALL_ACCESS) {
                return Err(PrivateFsError::PermissionDenied(format!(
                    "unexpected access mask {mask:#x}"
                )));
            }
            let sid_ptr = unsafe { raw.add(8).cast::<c_void>() };
            if unsafe { IsValidSid(sid_ptr) == 0 || EqualSid(sid_ptr, user_sid) == 0 } {
                return Err(PrivateFsError::PermissionDenied(
                    "DACL grants access to non-owner principal".into(),
                ));
            }
        }
        Ok(())
    }

    /// Checks that an unprotected inherited DACL has no explicit non-user grants.
    unsafe fn check_upgradable_grants(
        dacl: *const c_void,
        user_sid: *const c_void,
    ) -> Result<(), PrivateFsError> {
        if dacl.is_null() || unsafe { IsValidAcl(dacl) } == 0 {
            return Err(PrivateFsError::PermissionDenied(
                "null or invalid DACL cannot be upgraded".into(),
            ));
        }
        let mut size_info = AclSizeInformation::default();
        if unsafe {
            GetAclInformation(
                dacl,
                (&mut size_info as *mut AclSizeInformation).cast::<c_void>(),
                std::mem::size_of_val(&size_info) as u32,
                ACL_SIZE_INFORMATION_CLASS,
            )
        } == 0
            || size_info.ace_count == 0
        {
            return Err(PrivateFsError::PermissionDenied("empty DACL".into()));
        }
        let min_ace_size = 8 + unsafe { GetLengthSid(user_sid) } as usize;
        for idx in 0..size_info.ace_count {
            let mut ace: *mut c_void = null_mut();
            if unsafe { GetAce(dacl, idx, &mut ace) } == 0 || ace.is_null() {
                return Err(PrivateFsError::PermissionDenied("GetAce failed".into()));
            }
            let raw = ace.cast::<u8>();
            let (ace_type, ace_flags, ace_size) = unsafe {
                (
                    std::ptr::read_unaligned(raw),
                    std::ptr::read_unaligned(raw.add(1)),
                    std::ptr::read_unaligned(raw.add(2).cast::<u16>()),
                )
            };
            if (ace_flags & INHERITED_ACE) != 0 || ace_type == ACCESS_DENIED_ACE_TYPE {
                continue;
            }
            if ace_type != ACCESS_ALLOWED_ACE_TYPE || usize::from(ace_size) < min_ace_size {
                return Err(PrivateFsError::PermissionDenied(
                    "non-user explicit ACE blocks upgrade".into(),
                ));
            }
            let sid_ptr = unsafe { raw.add(8).cast::<c_void>() };
            if unsafe { IsValidSid(sid_ptr) == 0 || EqualSid(sid_ptr, user_sid) == 0 } {
                return Err(PrivateFsError::PermissionDenied(
                    "explicit foreign principal grant blocks upgrade".into(),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn has_private_acl(file: &File, is_dir: bool) -> Result<bool, PrivateFsError> {
        with_acl(file, |user_sid, owner_sid, dacl, control| {
            if unsafe { EqualSid(owner_sid, user_sid) } == 0 {
                return Err(PrivateFsError::PermissionDenied(
                    "file owner does not match current user".into(),
                ));
            }
            if (control & SE_DACL_PROTECTED) == 0 {
                return Ok(false);
            }
            unsafe { inspect_strict_private_dacl(dacl, user_sid, is_dir)? };
            Ok(true)
        })
    }

    pub(super) fn verify_private_handle(
        file: &File,
        require_single_link: bool,
    ) -> Result<FileIdentity, PrivateFsError> {
        let info = disk_info(file)?;
        if info.attributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
            return Err(PrivateFsError::NotRegularFile(
                "handle is a directory".into(),
            ));
        }
        if require_single_link && info.number_of_links != 1 {
            return Err(PrivateFsError::MultipleHardLinks(info.number_of_links));
        }
        if !has_private_acl(file, false)? {
            return Err(PrivateFsError::PermissionDenied(
                "DACL is not SE_DACL_PROTECTED user-only".into(),
            ));
        }
        Ok(info)
    }

    pub(super) fn verify_owned_handle(file: &File) -> Result<FileIdentity, PrivateFsError> {
        let info = disk_info(file)?;
        if info.attributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
            return Err(PrivateFsError::NotRegularFile(
                "handle is a directory".into(),
            ));
        }
        with_acl(file, |user_sid, owner_sid, _, _| {
            let matches_user = unsafe { EqualSid(owner_sid, user_sid) != 0 };
            if matches_user {
                return Ok(());
            }
            // Elevated UAC tokens default newly created files to TokenOwner (e.g. Administrators).
            let matches_token_owner = with_token_sid(TOKEN_OWNER_CLASS, |tok_owner| {
                Ok(unsafe { EqualSid(owner_sid, tok_owner) != 0 })
            })?;
            if !matches_token_owner {
                return Err(PrivateFsError::PermissionDenied(
                    "file owner does not match user or token owner".into(),
                ));
            }
            Ok(())
        })?;
        Ok(info)
    }

    pub(super) fn set_dacl(
        file: &File,
        sd: &LocalAllocGuard,
        protection_flags: u32,
        new_owner: *const c_void,
    ) -> Result<(), PrivateFsError> {
        let mut dacl: *mut c_void = null_mut();
        let mut present = 0i32;
        let mut defaulted = 0i32;
        // SAFETY: `sd.0` is a valid security descriptor owned by `sd`.
        if unsafe { GetSecurityDescriptorDacl(sd.0, &mut present, &mut dacl, &mut defaulted) } == 0
        {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        if present == 0 || dacl.is_null() {
            return Err(PrivateFsError::PermissionDenied(
                "security descriptor missing DACL".into(),
            ));
        }
        let mut sec_info = DACL_SECURITY_INFORMATION | protection_flags;
        if !new_owner.is_null() {
            sec_info |= OWNER_SECURITY_INFORMATION;
        }
        let status = unsafe {
            SetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                sec_info,
                new_owner,
                null(),
                dacl,
                null(),
            )
        };
        if status != 0 {
            return Err(PrivateFsError::Io(io::Error::from_raw_os_error(
                status as i32,
            )));
        }
        Ok(())
    }

    fn upgrade_inherited_acl(
        path: &Path,
        file: &File,
        is_dir: bool,
        target_sd: &LocalAllocGuard,
    ) -> Result<(), PrivateFsError> {
        with_acl(file, |user_sid, owner_sid, dacl, control| {
            if (control & SE_DACL_PROTECTED) != 0 {
                return Ok(());
            }
            let user_owned = unsafe { EqualSid(owner_sid, user_sid) != 0 };
            if !user_owned {
                let token_owned = with_token_sid(TOKEN_OWNER_CLASS, |tok_owner| {
                    Ok(unsafe { EqualSid(owner_sid, tok_owner) != 0 })
                })?;
                if !token_owned {
                    return Err(PrivateFsError::PermissionDenied(
                        "object owned by another account".into(),
                    ));
                }
            }
            unsafe { check_upgradable_grants(dacl, user_sid)? };

            if user_owned {
                return set_dacl(file, target_sd, PROTECTED_DACL_SECURITY_INFORMATION, null());
            }

            // Reopen with WRITE_OWNER and verify volume serial + file index anti-TOCTOU.
            let dir_flag = if is_dir {
                FILE_FLAG_BACKUP_SEMANTICS
            } else {
                0
            };
            let owner_handle = File::options()
                .access_mode(FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC | WRITE_OWNER)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | dir_flag)
                .open(path)?;
            let original = disk_info(file)?;
            let reopened = disk_info(&owner_handle)?;
            if (reopened.attributes & FILE_ATTRIBUTE_DIRECTORY != 0) != is_dir
                || (!is_dir && reopened.number_of_links != 1)
                || reopened.volume_serial != original.volume_serial
                || reopened.file_index_high != original.file_index_high
                || reopened.file_index_low != original.file_index_low
            {
                return Err(PrivateFsError::IdentityMismatch);
            }
            set_dacl(
                &owner_handle,
                target_sd,
                PROTECTED_DACL_SECURITY_INFORMATION,
                user_sid,
            )
        })
    }

    pub(super) fn upgrade_file(path: &Path) -> Result<(), PrivateFsError> {
        let file = File::options()
            .access_mode(FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let info = disk_info(&file)?;
        if info.attributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
            return Err(PrivateFsError::NotRegularFile(path.display().to_string()));
        }
        if info.number_of_links != 1 {
            return Err(PrivateFsError::MultipleHardLinks(info.number_of_links));
        }
        upgrade_inherited_acl(path, &file, false, &private_file_sd()?)?;
        verify_private_handle(&file, true)?;
        Ok(())
    }

    pub(super) fn create_private_dir(path: &Path) -> Result<(), PrivateFsError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.is_dir()
        {
            Win32SecurityOps::create_private_dir(parent)?;
        }
        let wide = wide_path(path)?;
        let sd = private_dir_sd()?;
        let sa = security_attributes(&sd);
        let mut access = FILE_READ_ATTRIBUTES | READ_CONTROL;
        // SAFETY: `wide` and `sa`/`sd` outlive `CreateDirectoryW`.
        let existed = unsafe { CreateDirectoryW(wide.as_ptr(), &sa) } == 0;
        if existed {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::AlreadyExists {
                return Err(PrivateFsError::Io(err));
            }
            access |= WRITE_DAC;
        }
        let dir = File::options()
            .access_mode(access)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let info = disk_info(&dir)?;
        if info.attributes & FILE_ATTRIBUTE_DIRECTORY == 0 {
            return Err(PrivateFsError::InvalidPath(path.display().to_string()));
        }
        if existed {
            upgrade_inherited_acl(path, &dir, true, &sd)?;
        }
        if !has_private_acl(&dir, true)? {
            return Err(PrivateFsError::PermissionDenied(
                "directory DACL is not user-only protected".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn open_private(path: &Path, append: bool) -> Result<File, PrivateFsError> {
        match Win32SecurityOps::reject_reparse_point(path)? {
            Some(meta) if !meta.is_file() => {
                return Err(PrivateFsError::NotRegularFile(path.display().to_string()));
            }
            None if append => match create_private_file(path) {
                Ok(_) => {}
                Err(PrivateFsError::Io(e)) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            },
            _ => {}
        }
        let file = File::options()
            .read(true)
            .append(append)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        verify_private_handle(&file, true)?;
        Ok(file)
    }

    pub(super) fn move_file_replace(src: &Path, dst: &Path) -> Result<(), PrivateFsError> {
        let src_w = wide_path(src)?;
        let dst_w = wide_path(dst)?;
        // SAFETY: Both paths are NUL-terminated UTF-16 strings.
        let ok = unsafe {
            MoveFileExW(
                src_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            return Err(PrivateFsError::Io(io::Error::last_os_error()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "skystrike_pfs_test_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Builds a real valid PNG using an RFC 1950 stored-block zlib stream.
    fn build_valid_png(width: u32, height: u32, color_type: u8, bit_depth: u8) -> Vec<u8> {
        let raw_len = expected_png_scanline_bytes(width, height, bit_depth, color_type, 0).unwrap();
        let raw = vec![0u8; raw_len];
        let zlib = wrap_zlib_stored(&raw);
        assemble_png(width, height, bit_depth, color_type, 0, &zlib, None)
    }

    fn wrap_zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01u8]; // CMF=8/32K, FLG=no-dict, check passes (0x7801 % 31 == 0)
        let mut pos = 0usize;
        while pos < raw.len() || pos == 0 {
            let chunk_len = (raw.len() - pos).min(65535);
            let is_final = pos + chunk_len >= raw.len();
            out.push(if is_final { 1 } else { 0 });
            let len_u16 = chunk_len as u16;
            out.extend_from_slice(&len_u16.to_le_bytes());
            out.extend_from_slice(&(!len_u16).to_le_bytes());
            out.extend_from_slice(&raw[pos..pos + chunk_len]);
            pos += chunk_len;
            if is_final {
                break;
            }
        }
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        out
    }

    fn push_chunk(dst: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
        dst.extend_from_slice(chunk_type);
        dst.extend_from_slice(data);
        dst.extend_from_slice(&crc32_png(chunk_type, data).to_be_bytes());
    }

    fn assemble_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        idat: &[u8],
        extra_chunk: Option<(&[u8; 4], &[u8])>,
    ) -> Vec<u8> {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(bit_depth);
        ihdr.push(color_type);
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(interlace);
        push_chunk(&mut png, b"IHDR", &ihdr);
        if let Some((ct, data)) = extra_chunk {
            push_chunk(&mut png, ct, data);
        }
        push_chunk(&mut png, b"IDAT", idat);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn png_validator_accepts_valid_and_rejects_iend_apng_and_bombs() {
        // 1. Valid 8x8 RGBA PNG passes.
        let good = build_valid_png(8, 8, 6, 8);
        let info = validate_png(&good).expect("valid PNG should pass");
        assert_eq!(info.width, 8);
        assert_eq!(info.height, 8);
        assert_eq!(info.decompressed_scanline_bytes, 8 * (1 + 8 * 4));

        // 2. Trailing bytes after IEND (concatenated PNG polyglot) MUST fail.
        let mut trailing = good.clone();
        trailing.extend_from_slice(&good);
        assert!(matches!(
            validate_png(&trailing),
            Err(PrivateFsError::InvalidPng(_))
        ));

        // 3. Corrupted CRC MUST fail.
        let mut bad_crc = good.clone();
        let last_idx = bad_crc.len() - 1;
        bad_crc[last_idx] ^= 0xff;
        assert!(matches!(
            validate_png(&bad_crc),
            Err(PrivateFsError::InvalidPng(_))
        ));

        // 4. APNG acTL chunk MUST fail.
        let raw_len = expected_png_scanline_bytes(4, 4, 8, 6, 0).unwrap();
        let apng = assemble_png(
            4,
            4,
            8,
            6,
            0,
            &wrap_zlib_stored(&vec![0u8; raw_len]),
            Some((b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0])),
        );
        assert!(matches!(
            validate_png(&apng),
            Err(PrivateFsError::ApngNotAllowed)
        ));

        // 5. Dimension bomb in IHDR MUST fail before decompression.
        let dim_bomb = assemble_png(65535, 65535, 8, 6, 0, &wrap_zlib_stored(&[0]), None);
        assert!(matches!(
            validate_png(&dim_bomb),
            Err(PrivateFsError::PngTooLarge(_))
        ));

        // 6. True DEFLATE decompression bomb: tiny 2x2 RGBA IHDR (18 expected bytes),
        //    but IDAT fixed-Huffman stream emits 1 byte of 0x00 followed by ten 258-byte
        //    back-reference repeats (2,581 bytes total >> 18 byte budget)!
        let mut bits = Vec::<bool>::new();
        // BFINAL=1, BTYPE=01 (fixed Huffman -> bits 1, 0 in LSB order)
        bits.extend([true, true, false]);
        // Literal 0 -> 8-bit fixed code 00110000 (MSB-first in Huffman)
        bits.extend([false, false, true, true, false, false, false, false]);
        // Emit 5 repeats of length 258 (sym 285 -> 8-bit fixed code 11000101, distance 1 -> 5-bit 00000)
        for _ in 0..5 {
            // sym 285 = 280 + 5 -> 8-bit code 192 + 5 = 197 = 0b11000101
            bits.extend([true, true, false, false, false, true, false, true]);
            // dist code 0 (dist=1) -> 5 bits 00000
            bits.extend([false, false, false, false, false]);
        }
        // End-of-block sym 256 -> 7-bit fixed code 0000000
        bits.extend([false; 7]);
        let mut zlib_bomb = vec![0x78u8, 0x01u8];
        let mut cur = 0u8;
        let mut bit_idx = 0u8;
        for b in bits {
            if b {
                cur |= 1u8 << bit_idx;
            }
            bit_idx += 1;
            if bit_idx == 8 {
                zlib_bomb.push(cur);
                cur = 0;
                bit_idx = 0;
            }
        }
        if bit_idx > 0 {
            zlib_bomb.push(cur);
        }
        zlib_bomb.extend_from_slice(&[0, 0, 0, 0]); // dummy Adler (bomb aborts before trailer!)
        let bomb_png = assemble_png(2, 2, 8, 6, 0, &zlib_bomb, None);
        assert!(matches!(
            validate_png(&bomb_png),
            Err(PrivateFsError::DecompressionBomb { .. })
        ));

        // 7. Valid fixed-Huffman compressed 2x2 RGBA PNG (18 zero scanline bytes:
        //    literal 0x00 + LZ77 repeat len=17 dist=1) passes AND Adler-32 flip fails!
        let mut valid_bits = Vec::<bool>::new();
        valid_bits.extend([true, true, false]); // BFINAL=1, BTYPE=01 (fixed Huffman)
        // Literal 0x00 -> 8-bit fixed code 00110000
        valid_bits.extend([false, false, true, true, false, false, false, false]);
        // Length 17 -> sym 267 (base 15, 1 extra bit = 0? Wait: base 17 is sym 268 with 1 extra bit = 0!)
        // sym 268 = 256 + 12 -> 7-bit fixed code 0001100 (12 in 7 bits)
        valid_bits.extend([false, false, false, true, true, false, false]);
        valid_bits.push(false); // 1 extra bit = 0 -> length 17 (1 + 17 = 18 bytes!)
        valid_bits.extend([false, false, false, false, false]); // dist code 0 -> dist 1
        valid_bits.extend([false; 7]); // EOB sym 256
        let mut zlib_huff = vec![0x78u8, 0x01u8];
        let mut cur = 0u8;
        let mut bi = 0u8;
        for b in valid_bits {
            if b {
                cur |= 1u8 << bi;
            }
            bi += 1;
            if bi == 8 {
                zlib_huff.push(cur);
                cur = 0;
                bi = 0;
            }
        }
        if bi > 0 {
            zlib_huff.push(cur);
        }
        // Adler-32 of 18 zero bytes: s1 = 1, s2 = 18 -> (18 << 16) | 1
        zlib_huff.extend_from_slice(&((18u32 << 16) | 1u32).to_be_bytes());
        let huff_png = assemble_png(2, 2, 8, 6, 0, &zlib_huff, None);
        let huff_info = validate_png(&huff_png).expect("valid fixed-Huffman PNG should pass");
        assert_eq!(huff_info.decompressed_scanline_bytes, 18);

        // Corrupt Adler-32 by 1 bit -> rejected!
        *zlib_huff.last_mut().unwrap() ^= 1;
        let bad_adler_png = assemble_png(2, 2, 8, 6, 0, &zlib_huff, None);
        assert!(matches!(
            validate_png(&bad_adler_png),
            Err(PrivateFsError::InvalidPng(_))
        ));
    }

    #[cfg(windows)]
    #[test]
    fn windows_private_fs_dacl_hardlink_upgrade_and_atomic_edit() {
        let home = Win32SecurityOps::account_home_dir().expect("account home dir");
        assert!(home.is_absolute());

        let root = unique_temp_dir("acl");
        let dir = root.join("vault");
        Win32SecurityOps::create_private_dir(&dir).unwrap();

        // 1. Born-private file creation + exclusive CREATE_NEW + protected DACL check.
        let secret = dir.join("secret.bin");
        {
            let mut f = Win32SecurityOps::create_private_file(&secret).unwrap();
            f.write_all(b"initial").unwrap();
        }
        assert!(Win32SecurityOps::create_private_file(&secret).is_err());
        let opened = Win32SecurityOps::open_private_file(&secret).unwrap();
        let id = Win32SecurityOps::verify_private_handle(&opened, true).unwrap();
        assert_eq!(id.number_of_links, 1);

        // 2. Hardlink rejection (`nNumberOfLinks == 2`).
        let alias = dir.join("alias.bin");
        fs::hard_link(&secret, &alias).unwrap();
        assert!(matches!(
            Win32SecurityOps::verify_private_handle(&opened, true),
            Err(PrivateFsError::MultipleHardLinks(2))
        ));
        assert!(matches!(
            Win32SecurityOps::open_private_file(&secret),
            Err(PrivateFsError::MultipleHardLinks(2))
        ));
        assert!(matches!(
            safe_atomic_write(&secret, b"blocked"),
            Err(PrivateFsError::MultipleHardLinks(2))
        ));
        drop(opened);
        fs::remove_file(&alias).unwrap();

        // 3. Reject foreign ACE (Everyone read) even with SE_DACL_PROTECTED.
        let sid = Win32SecurityOps::current_user_sid().unwrap();
        let shared_sd =
            win_fs::descriptor_from_sddl(&format!("O:{sid}D:P(A;;GA;;;{sid})(A;;GR;;;WD)"))
                .unwrap();
        let shared_file = win_fs::create_file_with_sd(&dir.join("shared.bin"), &shared_sd).unwrap();
        assert!(matches!(
            Win32SecurityOps::verify_private_handle(&shared_file, true),
            Err(PrivateFsError::PermissionDenied(_))
        ));
        drop(shared_file);

        // 4. Inherited unprotected file upgrades cleanly while preserving bytes.
        let legacy = root.join("legacy.txt");
        fs::write(&legacy, b"keep-me").unwrap();
        assert!(matches!(
            Win32SecurityOps::open_private_file(&legacy),
            Err(PrivateFsError::PermissionDenied(_))
        ));
        let mut upgraded = Win32SecurityOps::open_private_upgrading(&legacy).unwrap();
        let mut text = String::new();
        upgraded.read_to_string(&mut text).unwrap();
        assert_eq!(text, "keep-me");
        drop(upgraded);

        // 5. safe_atomic_edit updates cleanly and preserves original on error.
        let cfg = dir.join("settings.json");
        safe_atomic_write(&cfg, br#"{"v":1}"#).unwrap();
        safe_atomic_edit(&cfg, |prev| {
            assert_eq!(prev, Some(&br#"{"v":1}"#[..]));
            Ok(br#"{"v":2}"#.to_vec())
        })
        .unwrap();
        assert_eq!(fs::read(&cfg).unwrap(), br#"{"v":2}"#);
        let err = safe_atomic_edit(&cfg, |_| {
            Err(PrivateFsError::PermissionDenied("abort".into()))
        });
        assert!(err.is_err());
        assert_eq!(fs::read(&cfg).unwrap(), br#"{"v":2}"#);

        // 6. PendingExport commits non-overwriting PNG and refuses duplicate overwrite.
        let png = build_valid_png(4, 4, 6, 8);
        let pending =
            PendingExport::stage_png(&dir, "shot.png", &png, PngLimits::default()).unwrap();
        let committed = pending.commit().unwrap();
        assert_eq!(fs::read(&committed).unwrap(), png);
        let dup = PendingExport::stage_png(&dir, "shot.png", &png, PngLimits::default()).unwrap();
        assert!(dup.commit().is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_rejects_ntfs_directory_junctions() {
        let root = unique_temp_dir("junction");
        let real_dir = root.join("real");
        fs::create_dir(&real_dir).unwrap();
        let junction = root.join("junc");

        // NTFS directory junctions (`mklink /J`) require zero admin privileges.
        let status = std::process::Command::new("cmd.exe")
            .args([
                "/D",
                "/C",
                "mklink",
                "/J",
                &junction.to_string_lossy(),
                &real_dir.to_string_lossy(),
            ])
            .status()
            .expect("invoke mklink /J");
        assert!(
            status.success(),
            "mklink /J should succeed without elevation"
        );

        assert!(matches!(
            Win32SecurityOps::reject_reparse_point(&junction),
            Err(PrivateFsError::ReparsePointRejected(_))
        ));
        assert!(matches!(
            Win32SecurityOps::create_private_dir(&junction),
            Err(PrivateFsError::ReparsePointRejected(_))
        ));
        assert!(matches!(
            safe_atomic_write(&junction.join("x.txt"), b"nope"),
            Err(PrivateFsError::ReparsePointRejected(_))
        ));

        // Clean up junction safely without recursing into real_dir.
        let _ = fs::remove_dir(&junction);
        let _ = fs::remove_dir_all(&root);
    }
}
