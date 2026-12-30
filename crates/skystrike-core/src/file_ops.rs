//! Shell-free filesystem primitives ([`FileOps`]) and NTFS/Windows-safe relative
//! path + transfer manifest validator ([`SafePath`]).
//!
//! Security & reliability invariants:
//! - [`FileOps::read_file`] reads directly from disk with a strict `1 MiB + 1`
//!   byte read cap (never reading oversized files into memory and never
//!   performing shell interpolation or newline translation).
//! - [`FileOps::save_file`] encodes text **before** touching disk so encoding
//!   errors never truncate existing files, refuses symlinks/reparse points, and
//!   commits via a unique sibling temp file + `sync_all()` + atomic replace.
//! - [`FileOps::stat`] uses `std::fs::symlink_metadata` (never following
//!   symlinks or invoking a shell).
//! - [`SafePath`] enforces portable/NTFS path safety: rejects traversal (`..`),
//!   drive letters, leading slashes, NUL/control characters, Windows reserved
//!   characters (`\ : * ? " < > |`), trailing dots/spaces, `.stage-`/`.backup-`
//!   reserved broker prefixes, NTFS reserved DOS device names (`CON`, `PRN`,
//!   `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM0..9`, `LPT0..9` with or without
//!   extensions), and case-colliding sibling paths in transfer manifests.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ledger::json_codec::sha256_hex;

/// Default maximum file read size (`1 MiB`).
pub const MAX_FILE_READ_BYTES: usize = 1024 * 1024;

/// Maximum allowed byte length of a [`SafePath`].
pub const MAX_SAFE_PATH_BYTES: usize = 1024;

/// Maximum allowed byte length of a single [`SafePath`] path component.
pub const MAX_SAFE_SEGMENT_BYTES: usize = 200;

/// Maximum number of entries permitted in a single validated transfer manifest.
pub const MAX_MANIFEST_ENTRIES: usize = 10_000;

/// Maximum cumulative byte size permitted across a transfer manifest (`1 GiB`).
pub const MAX_TRANSFER_BYTES: u64 = 1024 * 1024 * 1024;

/// Errors returned by [`SafePath`] validation and shell-free [`FileOps`].
#[derive(Debug, Error)]
pub enum FileOpsError {
    #[error("unsafe or invalid path `{path}`: {reason}")]
    UnsafePath { path: String, reason: String },
    #[error("case-insensitive path collision detected: `{path}` collides with `{existing}`")]
    CaseCollision { path: String, existing: String },
    #[error("transfer manifest invalid: {0}")]
    InvalidManifest(String),
    #[error("path escapes configured root `{root}`: `{path}`")]
    OutsideRoot { root: String, path: String },
    #[error("symlink or reparse point rejected: `{0}`")]
    SymlinkRejected(String),
    #[error("file `{path}` exceeds the {limit}-byte read limit")]
    FileTooLarge { path: String, limit: usize },
    #[error("invalid {encoding} text payload: {reason}")]
    EncodingError { encoding: String, reason: String },
    #[error("I/O error on `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: io::Error,
    },
}

// ============================================================================
// SafePath & Manifest Validation
// ============================================================================

/// A validated, normalized relative path using `/` separators guaranteed safe
/// on both NTFS (Windows) and POSIX filesystems.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SafePath(String);

impl SafePath {
    /// Parses and validates a relative path string.
    ///
    /// Accepts clean forward-slash relative paths without leading slashes,
    /// empty segments, `.`/`..` traversal, Windows reserved characters,
    /// trailing dots/spaces, `.stage-`/`.backup-` prefixes, or NTFS reserved
    /// DOS device names.
    pub fn parse(raw: &str) -> Result<Self, FileOpsError> {
        if raw.is_empty() {
            return Err(Self::err(raw, "path must not be empty"));
        }
        if raw.len() > MAX_SAFE_PATH_BYTES {
            return Err(Self::err(
                raw,
                &format!("path exceeds {MAX_SAFE_PATH_BYTES} bytes"),
            ));
        }
        if raw.starts_with('/') || raw.starts_with('\\') || raw.ends_with('/') {
            return Err(Self::err(
                raw,
                "path must be a clean relative path without leading/trailing slash",
            ));
        }
        if raw.contains('\\') {
            return Err(Self::err(raw, "backslashes are not permitted; use '/'"));
        }

        for segment in raw.split('/') {
            validate_safe_segment(raw, segment)?;
        }

        Ok(Self(raw.to_owned()))
    }

    /// Returns the validated forward-slash relative path string.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the lowercase collision-detection key for NTFS case-insensitivity checks.
    #[inline]
    pub fn case_fold_key(&self) -> String {
        self.0.to_lowercase()
    }

    /// Returns the parent directory path (or `None` for top-level entries).
    pub fn parent(&self) -> Option<&str> {
        self.0.rsplit_once('/').map(|(p, _)| p)
    }

    /// Resolves this validated relative path under `root`, refusing symlinks or
    /// reparse points on any existing intermediate or final component.
    pub fn resolve_under(&self, root: &Path) -> Result<PathBuf, FileOpsError> {
        if root.as_os_str().is_empty() {
            return Err(Self::err(&self.0, "root directory must not be empty"));
        }
        let mut current = root.to_path_buf();
        for part in self.0.split('/') {
            current.push(part);
            reject_symlink_or_reparse(&current)?;
        }
        Ok(current)
    }

    /// Validates an ordered list of transfer manifest entries:
    /// - Non-empty and `<= MAX_MANIFEST_ENTRIES`.
    /// - First entry must be the root directory `"."`.
    /// - Every non-root entry must satisfy [`SafePath::parse`].
    /// - Rejects NTFS case-insensitive path collisions (e.g., `Readme.md` vs `readme.md`).
    /// - Requires parent-before-child ordering with every parent marked `directory == true`.
    /// - Validates SHA-256 hex formatting and total byte ceiling (`<= 1 GiB`).
    pub fn validate_manifest(entries: &[TransferEntry]) -> Result<(), FileOpsError> {
        if entries.is_empty() || entries.len() > MAX_MANIFEST_ENTRIES {
            return Err(FileOpsError::InvalidManifest(format!(
                "manifest entry count {} out of bounds (1..={MAX_MANIFEST_ENTRIES})",
                entries.len()
            )));
        }

        let mut seen: BTreeMap<String, &TransferEntry> = BTreeMap::new();
        let mut total_bytes: u64 = 0;

        for (idx, entry) in entries.iter().enumerate() {
            if idx == 0 {
                if entry.path != "." || !entry.directory {
                    return Err(FileOpsError::InvalidManifest(
                        "first manifest entry must be root directory `.`".into(),
                    ));
                }
            } else {
                if entry.path == "." {
                    return Err(FileOpsError::InvalidManifest(
                        "duplicate root `.` entry".into(),
                    ));
                }
                Self::parse(&entry.path)?;
            }

            let fold_key = entry.path.to_lowercase();
            if let Some(existing) = seen.get(&fold_key) {
                return Err(FileOpsError::CaseCollision {
                    path: entry.path.clone(),
                    existing: existing.path.clone(),
                });
            }

            // Parent-before-child check.
            if idx > 0 {
                let parent_path = entry
                    .path
                    .rsplit_once('/')
                    .map_or(".", |(parent, _)| parent);
                let parent_key = parent_path.to_lowercase();
                match seen.get(&parent_key) {
                    Some(parent) if parent.directory => {}
                    _ => {
                        return Err(FileOpsError::InvalidManifest(format!(
                            "parent directory `{parent_path}` for `{}` missing or not a directory",
                            entry.path
                        )));
                    }
                }
            }

            // Size and SHA-256 checks.
            if entry.directory {
                if entry.size != 0 || !entry.sha256.is_empty() {
                    return Err(FileOpsError::InvalidManifest(format!(
                        "directory `{}` must have size 0 and empty sha256",
                        entry.path
                    )));
                }
            } else {
                if !is_valid_lower_sha256(&entry.sha256) {
                    return Err(FileOpsError::InvalidManifest(format!(
                        "file `{}` has invalid lowercase 64-hex sha256",
                        entry.path
                    )));
                }
                total_bytes = total_bytes
                    .checked_add(entry.size)
                    .filter(|&sum| sum <= MAX_TRANSFER_BYTES)
                    .ok_or_else(|| {
                        FileOpsError::InvalidManifest(format!(
                            "manifest exceeds {MAX_TRANSFER_BYTES}-byte transfer ceiling"
                        ))
                    })?;
            }

            seen.insert(fold_key, entry);
        }

        Ok(())
    }

    fn err(path: &str, reason: &str) -> FileOpsError {
        FileOpsError::UnsafePath {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }
    }
}

impl TryFrom<String> for SafePath {
    type Error = FileOpsError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<SafePath> for String {
    fn from(value: SafePath) -> Self {
        value.0
    }
}

impl AsRef<str> for SafePath {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Validates a single relative path component against POSIX + Windows/NTFS rules.
fn validate_safe_segment(full_path: &str, segment: &str) -> Result<(), FileOpsError> {
    if segment.is_empty() {
        return Err(SafePath::err(
            full_path,
            "empty path segment (double slash)",
        ));
    }
    if segment == "." || segment == ".." {
        return Err(SafePath::err(
            full_path,
            "dot/parent traversal segment rejected",
        ));
    }
    if segment.len() > MAX_SAFE_SEGMENT_BYTES {
        return Err(SafePath::err(
            full_path,
            &format!("segment exceeds {MAX_SAFE_SEGMENT_BYTES} bytes"),
        ));
    }
    if segment.starts_with(".stage-") || segment.starts_with(".backup-") {
        return Err(SafePath::err(
            full_path,
            "reserved staging/backup prefix rejected",
        ));
    }
    if segment.ends_with(' ') || segment.ends_with('.') {
        return Err(SafePath::err(
            full_path,
            "trailing space or dot is illegal on NTFS",
        ));
    }
    for ch in segment.chars() {
        if (ch as u32) < 0x20 || matches!(ch, '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
            return Err(SafePath::err(
                full_path,
                &format!(
                    "forbidden character `{}` in path segment",
                    ch.escape_default()
                ),
            ));
        }
    }
    if is_ntfs_reserved_name(segment) {
        return Err(SafePath::err(
            full_path,
            &format!("NTFS reserved device name `{segment}` rejected"),
        ));
    }
    Ok(())
}

/// Returns `true` if `segment` (ignoring any `.extension` suffix and case) is a
/// Windows/NTFS reserved DOS device name (`CON`, `PRN`, `AUX`, `NUL`, `CONIN$`,
/// `CONOUT$`, `COM0..=COM9`, `LPT0..=LPT9`, plus Windows superscript `¹`/`²`/`³`).
pub fn is_ntfs_reserved_name(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or(segment).trim_end();
    let upper = stem.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    if let Some(rest) = upper
        .strip_prefix("COM")
        .or_else(|| upper.strip_prefix("LPT"))
    {
        let mut chars = rest.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            return ch.is_ascii_digit() || matches!(ch, '\u{00B9}' | '\u{00B2}' | '\u{00B3}');
        }
    }
    false
}

fn is_valid_lower_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// One entry in a staged file-transfer manifest verified by [`SafePath::validate_manifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferEntry {
    pub path: String,
    pub directory: bool,
    pub size: u64,
    pub sha256: String,
}

/// Persist-before-publish lifecycle state for staged transfers.
///
/// Transitioning to `Publishing` MUST be persisted before mutating the target
/// destination; crash recovery converts interrupted `Publishing` transfers to
/// `Unknown` so they are never silently replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferState {
    Receiving,
    Publishing,
    Completed,
    Unknown,
    Cancelled,
}

impl TransferState {
    /// Returns `true` if cancellation is permitted in this state.
    pub const fn can_cancel(self) -> bool {
        matches!(self, Self::Receiving)
    }

    /// Crash-recovery transition: an interrupted `Publishing` state becomes
    /// `Unknown` because destination mutation may have already succeeded.
    pub const fn recover_after_crash(self) -> Self {
        match self {
            Self::Publishing => Self::Unknown,
            other => other,
        }
    }
}

// ============================================================================
// Shell-Free FileOps
// ============================================================================

/// Supported text encodings for [`FileOps::read_file_with_encoding`] and [`FileOps::save_file_with_encoding`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TextEncoding {
    #[default]
    Utf8,
    Ascii,
    Latin1,
    Utf16Le,
    Utf16Be,
    /// Requires a leading UTF-16 BOM (`FF FE` or `FE FF`).
    Utf16Bom,
}

impl TextEncoding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Ascii => "ascii",
            Self::Latin1 => "latin-1",
            Self::Utf16Le => "utf-16-le",
            Self::Utf16Be => "utf-16-be",
            Self::Utf16Bom => "utf-16",
        }
    }
}

/// Result returned by [`FileOps::read_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileResult {
    pub path: PathBuf,
    pub content: String,
    pub raw_bytes: usize,
    pub utf8_bytes: usize,
    pub sha256: String,
}

/// Result returned by [`FileOps::save_file`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveFileResult {
    pub path: PathBuf,
    pub bytes_written: usize,
    pub sha256: String,
}

/// Non-symlink-following metadata returned by [`FileOps::stat`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStat {
    pub path: PathBuf,
    pub exists: bool,
    pub is_file: bool,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub is_reparse_point: bool,
    pub size_bytes: u64,
    pub readonly: bool,
    pub modified_epoch_ms: Option<u64>,
}

/// Shell-free, bounded, crash-safe file operations scoped to a working directory
/// (and optional root confinement boundary).
#[derive(Debug, Clone)]
pub struct FileOps {
    working_directory: PathBuf,
    root_jail: Option<PathBuf>,
    max_read_bytes: usize,
}

impl FileOps {
    /// Creates a [`FileOps`] instance resolving relative paths against `working_directory`.
    pub fn new(working_directory: impl Into<PathBuf>) -> Self {
        Self {
            working_directory: working_directory.into(),
            root_jail: None,
            max_read_bytes: MAX_FILE_READ_BYTES,
        }
    }

    /// Restricts all operations to remain strictly inside `root` (rejecting
    /// traversal or absolute paths outside `root`).
    pub fn with_root_jail(mut self, root: impl Into<PathBuf>) -> Self {
        self.root_jail = Some(root.into());
        self
    }

    /// Overrides the maximum read byte cap (default `1 MiB`).
    pub fn with_max_read_bytes(mut self, limit: usize) -> Self {
        self.max_read_bytes = limit;
        self
    }

    #[inline]
    pub fn working_directory(&self) -> &Path {
        &self.working_directory
    }

    pub fn set_working_directory(&mut self, dir: impl Into<PathBuf>) {
        self.working_directory = dir.into();
    }

    /// Resolves `path` against `self.working_directory`, rejecting embedded NULs
    /// and enforcing `root_jail` (if configured).
    pub fn resolve_path(&self, path: impl AsRef<Path>) -> Result<PathBuf, FileOpsError> {
        let raw = path.as_ref();
        let display = raw.display().to_string();
        if raw.as_os_str().is_empty() || display.contains('\0') {
            return Err(FileOpsError::UnsafePath {
                path: display,
                reason: "path is empty or contains NUL".into(),
            });
        }

        // Validate individual normal segments for NTFS reserved names.
        for comp in raw.components() {
            if let Component::Normal(seg) = comp {
                let s = seg.to_string_lossy();
                if is_ntfs_reserved_name(&s) {
                    return Err(FileOpsError::UnsafePath {
                        path: display,
                        reason: format!("NTFS reserved device name `{s}` rejected"),
                    });
                }
            }
        }

        let joined = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            self.working_directory.join(raw)
        };
        let normalized = lexical_normalize(&joined);

        if let Some(jail) = &self.root_jail {
            let norm_jail = lexical_normalize(jail);
            let canon_jail = fs::canonicalize(&norm_jail)
                .ok()
                .map(|p| strip_windows_verbatim_prefix(&p));

            // 1. Lexical containment check (normalizing Windows `\\?\` verbatim prefixes
            // and safely remapping non-reparse 8.3 short-path aliases of `canon_jail`).
            let (effective_jail, candidate) =
                if path_starts_with_case_aware(&normalized, &norm_jail) {
                    (norm_jail.clone(), normalized)
                } else if let Some(ref cj) = canon_jail
                    && path_starts_with_case_aware(&normalized, cj)
                {
                    (cj.clone(), normalized)
                } else if let Some(ref cj) = canon_jail
                    && let Some(rewritten) = remap_non_reparse_jail_alias(&normalized, cj)
                {
                    (cj.clone(), rewritten)
                } else {
                    return Err(FileOpsError::OutsideRoot {
                        root: norm_jail.display().to_string(),
                        path: normalized.display().to_string(),
                    });
                };

            // 2. Walk EVERY existing component from `effective_jail` down to `candidate`
            // and reject ANY intermediate or leaf symlink / Windows NTFS reparse point (junction).
            let jail_comp_count = effective_jail.components().count();
            let mut cursor = effective_jail;
            for comp in candidate.components().skip(jail_comp_count) {
                cursor.push(comp.as_os_str());
                reject_symlink_or_reparse(&cursor)?;
            }

            // 3. Defense-in-depth: canonicalize the deepest existing ancestor of `candidate`
            // and verify it physically remains inside canonicalized `root_jail`.
            if let Some(ref cj) = canon_jail {
                let mut existing = candidate.as_path();
                loop {
                    match fs::symlink_metadata(existing) {
                        Ok(_) => {
                            let canon_anc =
                                fs::canonicalize(existing).map_err(|source| FileOpsError::Io {
                                    path: existing.display().to_string(),
                                    source,
                                })?;
                            let canon_anc = strip_windows_verbatim_prefix(&canon_anc);
                            if !path_starts_with_case_aware(&canon_anc, cj) {
                                return Err(FileOpsError::OutsideRoot {
                                    root: cj.display().to_string(),
                                    path: candidate.display().to_string(),
                                });
                            }
                            break;
                        }
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            match existing.parent() {
                                Some(parent) if !parent.as_os_str().is_empty() => {
                                    existing = parent;
                                }
                                _ => break,
                            }
                        }
                        Err(source) => {
                            return Err(FileOpsError::Io {
                                path: existing.display().to_string(),
                                source,
                            });
                        }
                    }
                }
            }

            return Ok(candidate);
        }

        Ok(normalized)
    }

    /// Reads a UTF-8 file without shell interpolation or newline conversion,
    /// capped strictly at `self.max_read_bytes` (`1 MiB` by default).
    pub fn read_file(&self, path: impl AsRef<Path>) -> Result<ReadFileResult, FileOpsError> {
        self.read_file_with_encoding(path, TextEncoding::Utf8)
    }

    /// Reads a file using `encoding`, bounding BOTH raw file bytes and decoded
    /// UTF-8 byte length to `self.max_read_bytes` without returning partial text.
    pub fn read_file_with_encoding(
        &self,
        path: impl AsRef<Path>,
        encoding: TextEncoding,
    ) -> Result<ReadFileResult, FileOpsError> {
        let resolved = self.resolve_path(path)?;
        reject_symlink_or_reparse(&resolved)?;

        let file = File::open(&resolved).map_err(|source| FileOpsError::Io {
            path: resolved.display().to_string(),
            source,
        })?;
        let mut raw = Vec::new();
        let cap = (self.max_read_bytes as u64).saturating_add(1);
        file.take(cap)
            .read_to_end(&mut raw)
            .map_err(|source| FileOpsError::Io {
                path: resolved.display().to_string(),
                source,
            })?;

        if raw.len() > self.max_read_bytes {
            return Err(FileOpsError::FileTooLarge {
                path: resolved.display().to_string(),
                limit: self.max_read_bytes,
            });
        }

        let raw_bytes = raw.len();
        let digest = sha256_hex(&raw);
        let content = decode_text(&raw, encoding)?;
        if content.len() > self.max_read_bytes {
            return Err(FileOpsError::FileTooLarge {
                path: resolved.display().to_string(),
                limit: self.max_read_bytes,
            });
        }
        let utf8_bytes = content.len();

        Ok(ReadFileResult {
            path: resolved,
            content,
            raw_bytes,
            utf8_bytes,
            sha256: digest,
        })
    }

    /// Atomically writes UTF-8 `content` to `path` via sibling temp file + `sync_all` + rename.
    pub fn save_file(
        &self,
        path: impl AsRef<Path>,
        content: &str,
    ) -> Result<SaveFileResult, FileOpsError> {
        self.save_file_with_encoding(path, content, TextEncoding::Utf8)
    }

    /// Encodes `content` in memory first (so encoding failures never truncate an
    /// existing file), refuses symlinks/reparse points, writes to a unique
    /// `create_new` sibling temp file, calls `sync_all()`, and atomically replaces `path`.
    pub fn save_file_with_encoding(
        &self,
        path: impl AsRef<Path>,
        content: &str,
        encoding: TextEncoding,
    ) -> Result<SaveFileResult, FileOpsError> {
        let resolved = self.resolve_path(path)?;
        // Encode BEFORE touching the filesystem so invalid encoding never truncates target.
        let bytes = encode_text(content, encoding)?;

        let Some(parent) = resolved.parent() else {
            return Err(FileOpsError::UnsafePath {
                path: resolved.display().to_string(),
                reason: "target path has no parent directory".into(),
            });
        };
        if !parent.as_os_str().is_empty() {
            reject_symlink_or_reparse(parent)?;
            if !parent.exists() {
                fs::create_dir_all(parent).map_err(|source| FileOpsError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
        }
        reject_symlink_or_reparse(&resolved)?;

        let tmp_path = unique_sibling_temp(&resolved);
        let write_res = (|| -> Result<(), FileOpsError> {
            let mut tmp = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|source| FileOpsError::Io {
                    path: tmp_path.display().to_string(),
                    source,
                })?;
            tmp.write_all(&bytes).map_err(|source| FileOpsError::Io {
                path: tmp_path.display().to_string(),
                source,
            })?;
            tmp.sync_all().map_err(|source| FileOpsError::Io {
                path: tmp_path.display().to_string(),
                source,
            })?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        // Re-check target is not a symlink right before atomic rename.
        if let Err(err) = reject_symlink_or_reparse(&resolved) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_path, &resolved) {
            let _ = fs::remove_file(&tmp_path);
            return Err(FileOpsError::Io {
                path: resolved.display().to_string(),
                source,
            });
        }

        Ok(SaveFileResult {
            path: resolved,
            bytes_written: bytes.len(),
            sha256: sha256_hex(&bytes),
        })
    }

    /// Inspects filesystem metadata using `std::fs::symlink_metadata` without
    /// following symlinks or invoking a shell.
    pub fn stat(&self, path: impl AsRef<Path>) -> Result<FileStat, FileOpsError> {
        let resolved = self.resolve_path(path)?;
        match fs::symlink_metadata(&resolved) {
            Ok(meta) => {
                let is_reparse_point = metadata_is_reparse_point(&meta);
                let modified_epoch_ms = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_millis().min(u64::MAX as u128) as u64);
                Ok(FileStat {
                    path: resolved,
                    exists: true,
                    is_file: meta.is_file(),
                    is_dir: meta.is_dir(),
                    is_symlink: meta.file_type().is_symlink(),
                    is_reparse_point,
                    size_bytes: meta.len(),
                    readonly: meta.permissions().readonly(),
                    modified_epoch_ms,
                })
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(FileStat {
                path: resolved,
                exists: false,
                is_file: false,
                is_dir: false,
                is_symlink: false,
                is_reparse_point: false,
                size_bytes: 0,
                readonly: false,
                modified_epoch_ms: None,
            }),
            Err(source) => Err(FileOpsError::Io {
                path: resolved.display().to_string(),
                source,
            }),
        }
    }

    /// Returns `true` iff `path` exists (via `symlink_metadata`).
    pub fn exists(&self, path: impl AsRef<Path>) -> Result<bool, FileOpsError> {
        Ok(self.stat(path)?.exists)
    }

    /// Returns `true` iff `path` exists and is a directory (not a symlink).
    pub fn is_directory(&self, path: impl AsRef<Path>) -> Result<bool, FileOpsError> {
        let st = self.stat(path)?;
        Ok(st.exists && st.is_dir && !st.is_symlink && !st.is_reparse_point)
    }
}

// ============================================================================
// Pure-Rust Text Encoding & Filesystem Helpers
// ============================================================================

fn decode_text(raw: &[u8], encoding: TextEncoding) -> Result<String, FileOpsError> {
    match encoding {
        TextEncoding::Utf8 => {
            String::from_utf8(raw.to_vec()).map_err(|e| FileOpsError::EncodingError {
                encoding: encoding.as_str().into(),
                reason: e.to_string(),
            })
        }
        TextEncoding::Ascii => {
            if let Some(pos) = raw.iter().position(|&b| b >= 0x80) {
                return Err(FileOpsError::EncodingError {
                    encoding: encoding.as_str().into(),
                    reason: format!("non-ASCII byte 0x{:02x} at offset {pos}", raw[pos]),
                });
            }
            Ok(String::from_utf8(raw.to_vec()).expect("ASCII is valid UTF-8"))
        }
        TextEncoding::Latin1 => Ok(raw.iter().map(|&b| b as char).collect()),
        TextEncoding::Utf16Le => decode_utf16(raw, false, encoding),
        TextEncoding::Utf16Be => decode_utf16(raw, true, encoding),
        TextEncoding::Utf16Bom => {
            if raw.len() < 2 {
                return Err(FileOpsError::EncodingError {
                    encoding: encoding.as_str().into(),
                    reason: "missing UTF-16 BOM".into(),
                });
            }
            match (raw[0], raw[1]) {
                (0xFF, 0xFE) => decode_utf16(&raw[2..], false, encoding),
                (0xFE, 0xFF) => decode_utf16(&raw[2..], true, encoding),
                _ => Err(FileOpsError::EncodingError {
                    encoding: encoding.as_str().into(),
                    reason: "missing UTF-16 BOM (expected FF FE or FE FF)".into(),
                }),
            }
        }
    }
}

fn decode_utf16(
    raw: &[u8],
    big_endian: bool,
    encoding: TextEncoding,
) -> Result<String, FileOpsError> {
    if !raw.len().is_multiple_of(2) {
        return Err(FileOpsError::EncodingError {
            encoding: encoding.as_str().into(),
            reason: "odd byte length for UTF-16 input".into(),
        });
    }
    let units: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            if big_endian {
                u16::from_be_bytes(*pair)
            } else {
                u16::from_le_bytes(*pair)
            }
        })
        .collect();
    String::from_utf16(&units).map_err(|e| FileOpsError::EncodingError {
        encoding: encoding.as_str().into(),
        reason: e.to_string(),
    })
}

fn encode_text(text: &str, encoding: TextEncoding) -> Result<Vec<u8>, FileOpsError> {
    match encoding {
        TextEncoding::Utf8 => Ok(text.as_bytes().to_vec()),
        TextEncoding::Ascii => {
            if let Some(ch) = text.chars().find(|c| !c.is_ascii()) {
                return Err(FileOpsError::EncodingError {
                    encoding: encoding.as_str().into(),
                    reason: format!("character `{ch}` cannot be encoded as ASCII"),
                });
            }
            Ok(text.as_bytes().to_vec())
        }
        TextEncoding::Latin1 => {
            let mut out = Vec::with_capacity(text.len());
            for ch in text.chars() {
                if (ch as u32) > 0xFF {
                    return Err(FileOpsError::EncodingError {
                        encoding: encoding.as_str().into(),
                        reason: format!("character `{ch}` cannot be encoded as Latin-1"),
                    });
                }
                out.push(ch as u8);
            }
            Ok(out)
        }
        TextEncoding::Utf16Le => {
            let mut out = Vec::with_capacity(text.len() * 2);
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_le_bytes());
            }
            Ok(out)
        }
        TextEncoding::Utf16Be => {
            let mut out = Vec::with_capacity(text.len() * 2);
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_be_bytes());
            }
            Ok(out)
        }
        TextEncoding::Utf16Bom => {
            let mut out = Vec::with_capacity(2 + text.len() * 2);
            out.extend_from_slice(&[0xFF, 0xFE]);
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_le_bytes());
            }
            Ok(out)
        }
    }
}

fn reject_symlink_or_reparse(path: &Path) -> Result<(), FileOpsError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || metadata_is_reparse_point(&meta) {
                return Err(FileOpsError::SymlinkRejected(path.display().to_string()));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(FileOpsError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

#[cfg(windows)]
fn metadata_is_reparse_point(meta: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn metadata_is_reparse_point(_meta: &fs::Metadata) -> bool {
    false
}

/// Strips Windows verbatim disk (`\\?\C:\...`) and verbatim UNC (`\\?\UNC\server\share\...`)
/// prefixes into standard paths (`C:\...` and `\\server\share\...`) without lossy UTF-8 conversion.
#[cfg(windows)]
pub fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    #[inline]
    fn eq_ascii_icase(unit: u16, ascii: u8) -> bool {
        unit <= 0x7F && (unit as u8).eq_ignore_ascii_case(&ascii)
    }

    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    const VERBATIM: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
    if wide.len() >= 8
        && wide[..4] == VERBATIM
        && eq_ascii_icase(wide[4], b'u')
        && eq_ascii_icase(wide[5], b'n')
        && eq_ascii_icase(wide[6], b'c')
        && wide[7] == b'\\' as u16
    {
        let mut out = Vec::with_capacity(wide.len() - 6);
        out.push(b'\\' as u16);
        out.push(b'\\' as u16);
        out.extend_from_slice(&wide[8..]);
        return PathBuf::from(OsString::from_wide(&out));
    }
    if wide.len() >= 6
        && wide[..4] == VERBATIM
        && wide[4] <= 0x7F
        && (wide[4] as u8).is_ascii_alphabetic()
        && wide[5] == b':' as u16
    {
        return PathBuf::from(OsString::from_wide(&wide[4..]));
    }
    path.to_path_buf()
}

/// No-op on non-Windows platforms.
#[cfg(not(windows))]
pub fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    path.to_path_buf()
}

#[cfg(target_os = "macos")]
fn is_macos_sip_root_symlink(path: &Path) -> bool {
    matches!(path.to_str(), Some("/var" | "/tmp" | "/etc"))
        && fs::read_link(path)
            .ok()
            .and_then(|t| t.to_str().map(|s| s.starts_with("private/")))
            .unwrap_or(false)
}

#[cfg(not(target_os = "macos"))]
fn is_macos_sip_root_symlink(_path: &Path) -> bool {
    false
}

fn remap_non_reparse_jail_alias(normalized: &Path, canon_jail: &Path) -> Option<PathBuf> {
    if !normalized.is_absolute() {
        return None;
    }
    let mut prefix = PathBuf::new();
    let comps: Vec<Component<'_>> = normalized.components().collect();
    for (idx, comp) in comps.iter().enumerate() {
        prefix.push(comp.as_os_str());
        if matches!(comp, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        // Never follow a user symlink or Windows NTFS junction/reparse point as a jail alias
        // (allow only Apple's immutable SIP-protected root symlinks `/var`, `/tmp`, `/etc` on macOS).
        match fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if (meta.file_type().is_symlink() || metadata_is_reparse_point(&meta))
                    && !is_macos_sip_root_symlink(&prefix)
                {
                    return None;
                }
            }
            Err(_) => return None,
        }
        if let Ok(canon_prefix) = fs::canonicalize(&prefix) {
            let canon_prefix = strip_windows_verbatim_prefix(&canon_prefix);
            if path_starts_with_case_aware(&canon_prefix, canon_jail)
                && path_starts_with_case_aware(canon_jail, &canon_prefix)
            {
                let mut rebuilt = canon_jail.to_path_buf();
                for tail in &comps[idx + 1..] {
                    rebuilt.push(tail.as_os_str());
                }
                return Some(rebuilt);
            }
        }
    }
    None
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let stripped = strip_windows_verbatim_prefix(path);
    let mut out = PathBuf::new();
    for comp in stripped.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if out.file_name().is_some() {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_starts_with_case_aware(path: &Path, root: &Path) -> bool {
    #[cfg(windows)]
    {
        let p_norm = strip_windows_verbatim_prefix(path);
        let r_norm = strip_windows_verbatim_prefix(root);
        let p_comps: Vec<String> = p_norm
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect();
        let r_comps: Vec<String> = r_norm
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect();
        !r_comps.is_empty()
            && p_comps.len() >= r_comps.len()
            && p_comps[..r_comps.len()] == r_comps[..]
    }
    #[cfg(not(windows))]
    {
        path.starts_with(root)
    }
}

fn unique_sibling_temp(target: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    target.with_file_name(format!(
        ".skystrike-tmp-{name}-{}-{seq}-{nanos}",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        static DIR_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike_file_ops_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn safe_path_rejects_ntfs_reserved_names_traversal_and_illegal_chars() {
        let bad_paths = [
            "",
            "/",
            "/abs/path",
            "trailing/",
            "a//b",
            ".",
            "..",
            "a/../b",
            "a/./b",
            r"a\b",
            "C:/Windows",
            "con",
            "CON.txt",
            "prn.log",
            "aux",
            "nul.tar.gz",
            "CONIN$",
            "conout$.txt",
            "COM1",
            "com9.bin",
            "com0",
            "LPT1.txt",
            "lpt9",
            "com\u{00B2}.txt",
            "trailing-dot.",
            "trailing-space ",
            "bad:name",
            "bad*name",
            "bad?name",
            "bad\"name",
            "bad<name",
            "bad>name",
            "bad|name",
            "ctrl\x07char",
            ".stage-abc",
            "sub/.backup-123",
        ];
        for bad in bad_paths {
            assert!(
                SafePath::parse(bad).is_err(),
                "expected SafePath::parse to reject {bad:?}"
            );
        }

        let good_paths = [
            "report.txt",
            "src/main.rs",
            "nested/dir/console.txt",
            "data/com10.bin",
            "data/null.json",
            "café/naïve-file.md",
        ];
        for good in good_paths {
            let parsed = SafePath::parse(good).expect(good);
            assert_eq!(parsed.as_str(), good);
        }
    }

    #[test]
    fn safe_path_manifest_detects_case_collisions_and_missing_parents() {
        let empty_hash = sha256_hex(b"");

        // Case-colliding siblings must fail.
        let collision = vec![
            TransferEntry {
                path: ".".into(),
                directory: true,
                size: 0,
                sha256: String::new(),
            },
            TransferEntry {
                path: "README.md".into(),
                directory: false,
                size: 0,
                sha256: empty_hash.clone(),
            },
            TransferEntry {
                path: "readme.md".into(),
                directory: false,
                size: 0,
                sha256: empty_hash.clone(),
            },
        ];
        assert!(matches!(
            SafePath::validate_manifest(&collision),
            Err(FileOpsError::CaseCollision { .. })
        ));

        // Child before parent must fail.
        let missing_parent = vec![
            TransferEntry {
                path: ".".into(),
                directory: true,
                size: 0,
                sha256: String::new(),
            },
            TransferEntry {
                path: "sub/file.txt".into(),
                directory: false,
                size: 0,
                sha256: empty_hash.clone(),
            },
        ];
        assert!(matches!(
            SafePath::validate_manifest(&missing_parent),
            Err(FileOpsError::InvalidManifest(_))
        ));

        // Valid manifest passes.
        let valid = vec![
            TransferEntry {
                path: ".".into(),
                directory: true,
                size: 0,
                sha256: String::new(),
            },
            TransferEntry {
                path: "sub".into(),
                directory: true,
                size: 0,
                sha256: String::new(),
            },
            TransferEntry {
                path: "sub/file.txt".into(),
                directory: false,
                size: 0,
                sha256: empty_hash,
            },
        ];
        SafePath::validate_manifest(&valid).expect("valid manifest");
    }

    #[test]
    fn file_ops_exact_unicode_roundtrip_atomic_overwrite_and_stat() {
        let dir = temp_test_dir("roundtrip");
        let ops = FileOps::new(&dir).with_root_jail(&dir);

        let content = "café ✓ \"quoted\" $HOME $(echo danger)\r\nnext\n";
        let saved = ops.save_file("unicode.txt", content).expect("save_file");
        assert_eq!(saved.bytes_written, content.len());
        assert_eq!(saved.sha256, sha256_hex(content.as_bytes()));

        let read = ops.read_file("unicode.txt").expect("read_file");
        assert_eq!(read.content, content);
        assert_eq!(read.sha256, saved.sha256);

        let st = ops.stat("unicode.txt").expect("stat");
        assert!(st.exists && st.is_file && !st.is_dir && !st.is_symlink);
        assert_eq!(st.size_bytes, content.len() as u64);

        let missing = ops.stat("does_not_exist.txt").expect("stat missing");
        assert!(!missing.exists && !missing.is_file && !missing.is_dir);

        // Encoding error must NOT truncate an existing file.
        let err = ops
            .save_file_with_encoding("unicode.txt", "✓", TextEncoding::Ascii)
            .unwrap_err();
        assert!(matches!(err, FileOpsError::EncodingError { .. }));
        assert_eq!(ops.read_file("unicode.txt").unwrap().content, content);

        // Traversal outside root jail must fail.
        let escape = ops.read_file("../outside.txt").unwrap_err();
        assert!(matches!(escape, FileOpsError::OutsideRoot { .. }));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_ops_read_enforces_source_and_decoded_utf8_byte_cap() {
        let dir = temp_test_dir("cap");
        let ops = FileOps::new(&dir).with_max_read_bytes(4);

        // Exactly 4 UTF-8 bytes ("é\r\n" = 2 + 1 + 1 = 4) succeeds.
        ops.save_file("exact.txt", "é\r\n").unwrap();
        assert_eq!(ops.read_file("exact.txt").unwrap().content, "é\r\n");

        // 5 raw UTF-8 bytes fails with FileTooLarge.
        ops.save_file("big.txt", "12345").unwrap();
        assert!(matches!(
            ops.read_file("big.txt"),
            Err(FileOpsError::FileTooLarge { limit: 4, .. })
        ));

        // 3 Latin-1 bytes "ééé" expand to 6 UTF-8 bytes (> 4) -> rejected without partial text!
        ops.save_file_with_encoding("latin1.txt", "ééé", TextEncoding::Latin1)
            .unwrap();
        assert!(matches!(
            ops.read_file_with_encoding("latin1.txt", TextEncoding::Latin1),
            Err(FileOpsError::FileTooLarge { limit: 4, .. })
        ));

        // UTF-16 BOM validation: "A" = 2-byte BOM + 2-byte char = 4 bytes (fits cap),
        // while "ok" = 6 raw bytes (rejected by 4-byte raw cap).
        ops.save_file_with_encoding("u16_ok.txt", "A", TextEncoding::Utf16Bom)
            .unwrap();
        assert_eq!(
            ops.read_file_with_encoding("u16_ok.txt", TextEncoding::Utf16Bom)
                .unwrap()
                .content,
            "A"
        );
        ops.save_file_with_encoding("u16_big.txt", "ok", TextEncoding::Utf16Bom)
            .unwrap();
        assert!(matches!(
            ops.read_file_with_encoding("u16_big.txt", TextEncoding::Utf16Bom),
            Err(FileOpsError::FileTooLarge { limit: 4, .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn transfer_state_crash_recovery_marks_publishing_as_unknown() {
        assert!(TransferState::Receiving.can_cancel());
        assert!(!TransferState::Publishing.can_cancel());
        assert!(!TransferState::Completed.can_cancel());
        assert_eq!(
            TransferState::Publishing.recover_after_crash(),
            TransferState::Unknown
        );
        assert_eq!(
            TransferState::Receiving.recover_after_crash(),
            TransferState::Receiving
        );
    }

    #[cfg(windows)]
    #[test]
    fn file_ops_jail_rejects_windows_ntfs_junction_and_accepts_non_verbatim_abs_paths() {
        let workspace = temp_test_dir("junction_ws");
        let outside = temp_test_dir("junction_out");
        let secret_path = outside.join("secret.txt");
        fs::write(&secret_path, "top-secret").unwrap();
        let inside_path = workspace.join("inside.txt");
        fs::write(&inside_path, "allowed-inside").unwrap();

        // Create a real Windows NTFS directory junction inside `workspace` -> `outside`.
        let junction = workspace.join("junc");
        let status = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junction.to_string_lossy(),
                &outside.to_string_lossy(),
            ])
            .status()
            .expect("mklink /J must run on Windows");
        assert!(status.success(), "mklink /J failed: {status}");

        // Canonicalize jail (producing `\\?\C:\...`) to mirror `LiveMcpBackend::new`.
        let canon_ws = fs::canonicalize(&workspace).unwrap();
        let ops = FileOps::new(&canon_ws).with_root_jail(&canon_ws);

        // 1. Legitimate non-verbatim absolute path inside canonical `\\?\` workspace MUST succeed!
        let non_verbatim_inside = strip_windows_verbatim_prefix(&inside_path);
        let read_ok = ops
            .read_file(&non_verbatim_inside)
            .expect("non-verbatim absolute path inside canonical \\\\?\\ root must succeed");
        assert_eq!(read_ok.content, "allowed-inside");

        // 2. Intermediate NTFS junction escape MUST fail closed on read_file, save_file, stat, AND resolve_path!
        assert!(
            matches!(
                ops.read_file("junc/secret.txt"),
                Err(FileOpsError::SymlinkRejected(_))
            ),
            "read_file through NTFS junction must fail closed"
        );
        assert!(
            matches!(
                ops.save_file("junc/sub/pwn.txt", "escape"),
                Err(FileOpsError::SymlinkRejected(_))
            ),
            "save_file through NTFS junction must fail closed"
        );
        assert!(!outside.join("sub").exists());
        assert!(
            matches!(
                ops.stat("junc/secret.txt"),
                Err(FileOpsError::SymlinkRejected(_))
            ),
            "stat through NTFS junction must fail closed"
        );
        assert!(
            matches!(
                ops.resolve_path("junc"),
                Err(FileOpsError::SymlinkRejected(_))
            ),
            "resolve_path targeting NTFS junction directory must fail closed"
        );

        let _ = fs::remove_dir(&junction);
        let _ = fs::remove_dir_all(&workspace);
        let _ = fs::remove_dir_all(&outside);
    }
}
