//! Freefall per-app learned hints (`app-notes.json`) and local session memory
//! (`memory.json`), cleanly rewritten in pure Rust with zero external crates
//! beyond `serde` and `thiserror`.
//!
//! # Security & Privacy Invariants
//! - **Per-app notes** (`AppNotes`) are short, user-authored instructions scoped
//!   to one application. They are capped (`MAX_APPS = 10`, `MAX_LINES_PER_APP = 5`,
//!   `MAX_NOTE_CHARS = 200`) so they cannot crowd the planner prompt, and they
//!   never alter safety rules.
//! - **Session memory** (`MemoryStore`) stores recent user-initiated tasks and
//!   stated preferences (`MAX_MEMORY_TASKS = 12`, `MAX_MEMORY_PREFERENCES = 12`,
//!   `MAX_MEMORY_ENTRY_CHARS = 200`, `MAX_MEMORY_CONTEXT_CHARS = 1_500`).
//!   Anything containing secret keywords or high-entropy token-like strings is
//!   scrubbed before storage, and `MemoryPolicy::remembers` refuses model-added
//!   tasks so prompt injection cannot poison persistent memory.
//! - Both stores persist via atomic unique temp-file writes with owner-only
//!   permissions (`0o700` dir / `0o600` file on Unix) and Windows sharing-violation
//!   retries (`ERROR_ACCESS_DENIED` / `ERROR_SHARING_VIOLATION`).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Public constants
// ---------------------------------------------------------------------------

/// Default filename for per-app notes inside the Freefall data directory.
pub const APP_NOTES_FILE_NAME: &str = "app-notes.json";
/// Maximum number of distinct applications stored in `app-notes.json`.
pub const MAX_APPS: usize = 10;
/// Maximum number of note lines stored per application.
pub const MAX_LINES_PER_APP: usize = 5;
/// Maximum Unicode scalar length of a single per-app note line.
pub const MAX_NOTE_CHARS: usize = 200;
/// Maximum Unicode scalar length of an application name.
pub const MAX_APP_NAME_CHARS: usize = 256;
/// Maximum duration a writer waits to acquire the exclusive notes lock.
pub const LOCK_WAIT: Duration = Duration::from_secs(10);
/// Backoff delays (milliseconds) when retrying Windows sharing violations.
pub const SHARING_RETRY_DELAYS_MS: &[u64] = &[1, 4, 16, 32, 64];

/// Default filename for local session memory inside the Freefall data directory.
pub const MEMORY_FILE_NAME: &str = "memory.json";
/// Maximum number of recent tasks retained in session memory.
pub const MAX_MEMORY_TASKS: usize = 12;
/// Maximum number of stated preferences retained in session memory.
pub const MAX_MEMORY_PREFERENCES: usize = 12;
/// Maximum Unicode scalar length of a single memory entry.
pub const MAX_MEMORY_ENTRY_CHARS: usize = 200;
/// Maximum Unicode scalar length of the formatted planner memory context.
pub const MAX_MEMORY_CONTEXT_CHARS: usize = 1_500;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced by [`AppNotes`] validation, locking, or persistence.
#[derive(Debug, Error)]
pub enum AppNotesError {
    #[error("app name is empty")]
    EmptyAppName,
    #[error("app name must be printable and at most {max} characters")]
    InvalidAppName { max: usize },
    #[error("note is empty")]
    EmptyNote,
    #[error("a note is one line of plain text")]
    NonPrintableNote,
    #[error("a note is at most {max} characters")]
    NoteTooLong { max: usize },
    #[error("notes are kept for at most {max} apps; remove one first")]
    MaxAppsReached { max: usize },
    #[error("{app} already has that note")]
    DuplicateNote { app: String },
    #[error("{app} already has {max} notes; remove some first")]
    MaxLinesReached { app: String, max: usize },
    #[error("another program kept the per-app notes locked; try again")]
    LockTimeout,
    #[error("cannot read {}: {reason}", path.display())]
    ReadFailed { path: PathBuf, reason: String },
    #[error("cannot read {}: no apps table", path.display())]
    MissingAppsTable { path: PathBuf },
    #[error("cannot read {}: unsupported app-notes version", path.display())]
    UnsupportedVersion { path: PathBuf },
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Errors produced by [`MemoryStore`] persistence or privacy checks.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error(
        "memory folder is not private (must be owned by current user with no group/other write)"
    )]
    FolderNotPrivate,
    #[error("failed to write memory store: {0}")]
    WriteFailed(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

// ---------------------------------------------------------------------------
// Per-app notes helpers
// ---------------------------------------------------------------------------

/// Canonical comparison key for application names.
///
/// Leading/trailing whitespace, case, and trailing `.app` or `.exe` suffixes
/// are ignored (`"Mail"`, `"mail.app"`, `"MAIL.EXE"` all normalize to `"mail"`).
/// Matching is exact otherwise, so notes for `"Mail"` never reach `"Mailspring"`.
pub fn app_key(name: &str) -> String {
    let mut key = name.trim().to_lowercase();
    for suffix in [".app", ".exe"] {
        if let Some(stripped) = key.strip_suffix(suffix) {
            let new_len = stripped.len();
            key.truncate(new_len);
        }
    }
    let trimmed = key.trim();
    if trimmed.len() == key.len() {
        key
    } else {
        trimmed.to_string()
    }
}

/// Returns the localized display name of a running app when `app` names it
/// only by bundle name (for example, `"Mail"` typed while `"Mail.app"` is
/// shown as `"Courrier"` on a French macOS system).
///
/// `running` is an iterable of `(bundle_file_name, shown_name)` pairs.
pub fn shown_name_hint<'a, S1, S2>(app: &str, running: &'a [(S1, S2)]) -> Option<&'a str>
where
    S1: AsRef<str>,
    S2: AsRef<str>,
{
    let key = app_key(app);
    if key.is_empty() {
        return None;
    }
    for (bundle, shown) in running {
        let shown_str = shown.as_ref();
        if app_key(bundle.as_ref()) == key && app_key(shown_str) != key {
            return Some(shown_str);
        }
    }
    None
}

/// Checks whether `s` consists solely of printable single-line characters
/// (matching Python's `str.isprintable()` for plain single-line text).
fn is_printable_plain_text(s: &str) -> bool {
    s.chars()
        .all(|c| !c.is_control() && (c == ' ' || !c.is_whitespace()))
}

/// Validates and trims an application name for [`AppNotes`].
pub fn validate_app_name(name: &str) -> Result<String, AppNotesError> {
    if app_key(name).is_empty() {
        return Err(AppNotesError::EmptyAppName);
    }
    let trimmed = name.trim();
    if trimmed.chars().count() > MAX_APP_NAME_CHARS || !is_printable_plain_text(trimmed) {
        return Err(AppNotesError::InvalidAppName {
            max: MAX_APP_NAME_CHARS,
        });
    }
    Ok(trimmed.to_string())
}

/// Validates and trims a single note line for [`AppNotes`].
pub fn validate_note_line(line: &str) -> Result<String, AppNotesError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(AppNotesError::EmptyNote);
    }
    if !is_printable_plain_text(trimmed) {
        return Err(AppNotesError::NonPrintableNote);
    }
    if trimmed.chars().count() > MAX_NOTE_CHARS {
        return Err(AppNotesError::NoteTooLong {
            max: MAX_NOTE_CHARS,
        });
    }
    Ok(trimmed.to_string())
}

/// Cross-platform check matching Python's `ntpath.isabs`.
fn is_windows_abs_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    // Leading slash/backslash (including UNC `\\server\share`)
    if bytes[0] == b'\\' || bytes[0] == b'/' {
        return true;
    }
    // Drive letter followed by `:\` or `:/`
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

/// Cross-platform basename extraction matching Python's `ntpath.basename`.
fn windows_basename(path: &str) -> &str {
    let stripped = path.trim_end_matches(['\\', '/']);
    match stripped.rfind(['\\', '/']) {
        Some(idx) => &stripped[idx + 1..],
        None => stripped,
    }
}

// ---------------------------------------------------------------------------
// File locking & atomic persistence helpers
// ---------------------------------------------------------------------------

struct FileLockGuard {
    file: File,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn acquire_lock(lock_path: &Path, timeout: Duration) -> Result<FileLockGuard, AppNotesError> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(lock_path)?;
    let deadline = Instant::now() + timeout;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(FileLockGuard { file }),
            Err(fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(AppNotesError::LockTimeout);
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(fs::TryLockError::Error(err)) => return Err(AppNotesError::Io(err)),
        }
    }
}

/// Retries `op` on Windows sharing/access violations (winerror 5 or 32) using
/// [`SHARING_RETRY_DELAYS_MS`]; any other error is returned immediately.
fn while_shared<T, F>(mut op: F) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
{
    for &delay_ms in SHARING_RETRY_DELAYS_MS {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) if is_windows_sharing_error(&err) => {
                thread::sleep(Duration::from_millis(delay_ms));
            }
            Err(err) => return Err(err),
        }
    }
    op()
}

fn is_windows_sharing_error(err: &io::Error) -> bool {
    #[cfg(windows)]
    {
        matches!(err.raw_os_error(), Some(5) | Some(32))
    }
    #[cfg(not(windows))]
    {
        let _ = err;
        false
    }
}

/// Creates `dir` (and parents) with `0o700` permissions on Unix.
fn make_private_dir(dir: &Path) -> io::Result<()> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(dir)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

/// Verifies that an existing directory is private (owned by current user and
/// not writable by group or others on Unix).
fn verify_private_dir(dir: &Path) -> Result<(), MemoryError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        unsafe extern "C" {
            fn getuid() -> u32;
        }
        let meta = fs::metadata(dir)?;
        let owner = meta.uid();
        let mode = meta.mode();
        let current_uid = unsafe { getuid() };
        if owner != current_uid || (mode & 0o022) != 0 {
            return Err(MemoryError::FolderNotPrivate);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Writes `bytes` to a unique temp file in `target.parent()` (mode `0o600` on
/// Unix) and atomically renames it over `target`.
fn atomic_write_private(target: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("store.json");
    let pid = std::process::id();

    let (tmp_path, mut tmp_file) = loop {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let candidate = parent.join(format!(".{file_name}.{pid}.{seq}.{nanos}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    let write_res = (|| -> io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        Ok(())
    })();
    drop(tmp_file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = while_shared(|| fs::rename(&tmp_path, target)) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(target, fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

fn unlink_if_exists(path: &Path) -> io::Result<()> {
    match while_shared(|| fs::remove_file(path)) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

// ---------------------------------------------------------------------------
// AppNotes store
// ---------------------------------------------------------------------------

/// Persistent per-app notes store backed by `app-notes.json`.
#[derive(Debug, Clone)]
pub struct AppNotes {
    path: PathBuf,
    lock_wait: Duration,
}

impl AppNotes {
    /// Creates a store pointing directly at `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            lock_wait: LOCK_WAIT,
        }
    }

    /// Creates a store for `app-notes.json` inside `data_dir`.
    pub fn in_data_dir(data_dir: impl AsRef<Path>) -> Self {
        Self::new(data_dir.as_ref().join(APP_NOTES_FILE_NAME))
    }

    /// Overrides the exclusive lock timeout (useful for tests).
    pub fn with_lock_wait(mut self, timeout: Duration) -> Self {
        self.lock_wait = timeout;
        self
    }

    /// Returns the backing JSON file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn lock_path(&self) -> PathBuf {
        let mut name = self
            .path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| APP_NOTES_FILE_NAME.into());
        name.push(".lock");
        self.path.with_file_name(name)
    }

    fn lock(&self) -> Result<FileLockGuard, AppNotesError> {
        if let Some(parent) = self.path.parent() {
            make_private_dir(parent)?;
        }
        acquire_lock(&self.lock_path(), self.lock_wait)
    }

    /// Reads and sanitizes the stored per-app notes, preserving app insertion order.
    fn read_ordered(&self) -> Result<Vec<(String, Vec<String>)>, AppNotesError> {
        let text = match fs::read_to_string(&self.path) {
            Ok(s) => s,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(AppNotesError::ReadFailed {
                    path: self.path.clone(),
                    reason: err.to_string(),
                });
            }
        };

        let parsed = mini_json::parse(&text).map_err(|reason| AppNotesError::ReadFailed {
            path: self.path.clone(),
            reason,
        })?;

        let root = match parsed {
            mini_json::JsonValue::Object(entries) => entries,
            _ => {
                return Err(AppNotesError::MissingAppsTable {
                    path: self.path.clone(),
                });
            }
        };

        let apps_val = root.iter().rev().find(|(k, _)| k == "apps").map(|(_, v)| v);
        let apps_entries = match apps_val {
            Some(mini_json::JsonValue::Object(entries)) => entries,
            _ => {
                return Err(AppNotesError::MissingAppsTable {
                    path: self.path.clone(),
                });
            }
        };

        // Default version is 1 when absent; if present, must be integer 1 (not bool or float).
        if let Some((_, ver_val)) = root.iter().rev().find(|(k, _)| k == "version") {
            match ver_val {
                mini_json::JsonValue::Int(1) => {}
                _ => {
                    return Err(AppNotesError::UnsupportedVersion {
                        path: self.path.clone(),
                    });
                }
            }
        }

        // Hand-edited files are sanitized to enforce all caps.
        let mut out: Vec<(String, Vec<String>)> = Vec::new();
        for (raw_name, raw_lines) in apps_entries {
            if out.len() >= MAX_APPS {
                break;
            }
            let mini_json::JsonValue::Array(items) = raw_lines else {
                continue;
            };
            let Ok(name) = validate_app_name(raw_name) else {
                continue;
            };
            let mut kept: Vec<String> = Vec::new();
            for item in items {
                if let mini_json::JsonValue::Str(s) = item
                    && let Ok(line) = validate_note_line(s)
                {
                    kept.push(line);
                }
            }
            if !kept.is_empty() {
                kept.truncate(MAX_LINES_PER_APP);
                if let Some((_, existing)) = out.iter_mut().find(|(k, _)| k == &name) {
                    *existing = kept;
                } else {
                    out.push((name, kept));
                }
            }
        }

        Ok(out)
    }

    fn write_ordered(&self, notes: &[(String, Vec<String>)]) -> Result<(), AppNotesError> {
        if notes.is_empty() {
            unlink_if_exists(&self.path)?;
            return Ok(());
        }
        let apps_obj: Vec<(String, mini_json::JsonValue)> = notes
            .iter()
            .map(|(app, lines)| {
                let arr = lines
                    .iter()
                    .map(|l| mini_json::JsonValue::Str(l.clone()))
                    .collect();
                (app.clone(), mini_json::JsonValue::Array(arr))
            })
            .collect();
        let root = mini_json::JsonValue::Object(vec![
            ("version".to_string(), mini_json::JsonValue::Int(1)),
            ("apps".to_string(), mini_json::JsonValue::Object(apps_obj)),
        ]);
        let payload = mini_json::to_pretty_string(&root);
        atomic_write_private(&self.path, payload.as_bytes())?;
        Ok(())
    }

    /// Returns all stored per-app notes in stored order.
    pub fn all(&self) -> Result<Vec<(String, Vec<String>)>, AppNotesError> {
        self.read_ordered()
    }

    /// Returns all stored per-app notes as a sorted map.
    pub fn all_map(&self) -> Result<BTreeMap<String, Vec<String>>, AppNotesError> {
        Ok(self.read_ordered()?.into_iter().collect())
    }

    /// Returns `(stored_app_name, notes)` for `name`, or `None`.
    ///
    /// Never fails: a missing or corrupt file yields `None` so broken notes
    /// never abort a task. When `windows` is true and `name` is an absolute
    /// `.exe` path, notes stored for the full path are preferred, falling back
    /// to notes stored for the executable basename.
    pub fn for_app(&self, name: Option<&str>, windows: bool) -> Option<(String, Vec<String>)> {
        let name = name?;
        let primary = app_key(name);
        if primary.is_empty() {
            return None;
        }
        let notes = self.read_ordered().ok()?;
        let ends_with_exe = name
            .len()
            .checked_sub(4)
            .and_then(|start| name.get(start..))
            .is_some_and(|tail| tail.eq_ignore_ascii_case(".exe"));
        let fallback = if windows && ends_with_exe && is_windows_abs_path(name) {
            let base_key = app_key(windows_basename(name));
            if !base_key.is_empty() && base_key != primary {
                Some(base_key)
            } else {
                None
            }
        } else {
            None
        };
        for key in std::iter::once(&primary).chain(fallback.as_ref()) {
            for (app, lines) in &notes {
                if app_key(app) == *key {
                    return Some((app.clone(), lines.clone()));
                }
            }
        }
        None
    }

    /// Appends one note for `app`, returning `(stored_app_name, notes)`.
    ///
    /// Preserves the first-added casing of `app` (e.g. adding under `"mail.app"`
    /// appends to an existing `"Mail"` entry).
    pub fn add(&self, app: &str, line: &str) -> Result<(String, Vec<String>), AppNotesError> {
        let app = validate_app_name(app)?;
        let line = validate_note_line(line)?;
        let _guard = self.lock()?;

        let mut notes = self.read_ordered()?;
        let target_key = app_key(&app);
        let idx = notes.iter().position(|(a, _)| app_key(a) == target_key);

        let pos = match idx {
            Some(i) => i,
            None => {
                if notes.len() >= MAX_APPS {
                    return Err(AppNotesError::MaxAppsReached { max: MAX_APPS });
                }
                notes.push((app, Vec::new()));
                notes.len() - 1
            }
        };

        let (stored_name, lines) = &mut notes[pos];
        if lines.iter().any(|existing| existing == &line) {
            return Err(AppNotesError::DuplicateNote {
                app: stored_name.clone(),
            });
        }
        if lines.len() >= MAX_LINES_PER_APP {
            return Err(AppNotesError::MaxLinesReached {
                app: stored_name.clone(),
                max: MAX_LINES_PER_APP,
            });
        }

        lines.push(line);
        let result = (stored_name.clone(), lines.clone());
        self.write_ordered(&notes)?;
        Ok(result)
    }

    /// Removes every note for `app`, returning its stored name if present.
    pub fn remove(&self, app: &str) -> Result<Option<String>, AppNotesError> {
        let target_key = app_key(app);
        if target_key.is_empty() {
            return Ok(None);
        }
        let _guard = self.lock()?;

        let mut notes = self.read_ordered()?;
        let Some(pos) = notes.iter().position(|(a, _)| app_key(a) == target_key) else {
            return Ok(None);
        };
        let (stored, _) = notes.remove(pos);
        self.write_ordered(&notes)?;
        Ok(Some(stored))
    }

    /// Deletes the notes file (forgetting all apps).
    pub fn clear(&self) -> Result<(), AppNotesError> {
        let _guard = self.lock()?;
        unlink_if_exists(&self.path)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Session memory store (ported from FreefallCore/Memory.swift)
// ---------------------------------------------------------------------------

/// A single timestamped entry in [`MemoryContents`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub text: String,
    /// UTC Unix timestamp in whole seconds (serialized as ISO-8601 in `memory.json`).
    pub at_unix_secs: i64,
}

impl MemoryEntry {
    pub fn new(text: impl Into<String>, at_unix_secs: i64) -> Self {
        Self {
            text: text.into(),
            at_unix_secs,
        }
    }

    /// Stable identifier matching Swift's `"\(at.timeIntervalSince1970)|\(text)"`.
    pub fn id(&self) -> String {
        format!("{}|{}", self.at_unix_secs, self.text)
    }

    /// Formats `at_unix_secs` as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
    pub fn at_iso8601(&self) -> String {
        format_iso8601_utc(self.at_unix_secs)
    }
}

/// On-disk payload of `memory.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryContents {
    pub version: u32,
    pub tasks: Vec<MemoryEntry>,
    pub preferences: Vec<MemoryEntry>,
}

impl Default for MemoryContents {
    fn default() -> Self {
        Self {
            version: 1,
            tasks: Vec::new(),
            preferences: Vec::new(),
        }
    }
}

impl MemoryContents {
    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty() && self.preferences.is_empty()
    }
}

/// Minimal task-update projection evaluated by [`MemoryPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskUpdateSummary {
    pub started_by_user: bool,
    pub state: String,
}

/// Policy deciding which task updates are eligible to be recorded in memory.
///
/// Only tasks started by the user (typed, spoken, or re-activated) when they
/// become `"active"`, with memory enabled and outside the first-run dry run,
/// are remembered. Model-added tasks (`task add "Always ..."`) are never stored.
pub struct MemoryPolicy;

impl MemoryPolicy {
    pub fn remembers(started_by_user: bool, state: &str, memory_on: bool, first_run: bool) -> bool {
        memory_on && !first_run && started_by_user && state == "active"
    }

    pub fn remembers_update(update: &TaskUpdateSummary, memory_on: bool, first_run: bool) -> bool {
        Self::remembers(update.started_by_user, &update.state, memory_on, first_run)
    }
}

/// Local memory of the user's recent tasks and stated preferences (`memory.json`).
#[derive(Debug, Clone)]
pub struct MemoryStore {
    directory: PathBuf,
    contents: MemoryContents,
}

impl MemoryStore {
    /// Returns `~/.freefall` (or `%USERPROFILE%\.freefall` on Windows).
    pub fn default_directory() -> PathBuf {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        home.join(".freefall")
    }

    /// Opens or initializes a [`MemoryStore`] in `directory`, loading any
    /// existing `memory.json` (defaulting to empty on missing/corrupt files).
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        let directory = directory.into();
        let mut store = Self {
            directory,
            contents: MemoryContents::default(),
        };
        store.contents = store.load();
        store
    }

    /// Directory containing `memory.json`.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Full path to `memory.json`.
    pub fn path(&self) -> PathBuf {
        self.directory.join(MEMORY_FILE_NAME)
    }

    /// Currently loaded memory contents.
    pub fn contents(&self) -> &MemoryContents {
        &self.contents
    }

    /// Reads `memory.json` from disk, returning empty [`MemoryContents`] if
    /// missing or unreadable.
    pub fn load(&self) -> MemoryContents {
        let Ok(text) = fs::read_to_string(self.path()) else {
            return MemoryContents::default();
        };
        parse_memory_contents(&text).unwrap_or_default()
    }

    /// Reloads in-memory contents from disk.
    pub fn reload(&mut self) {
        self.contents = self.load();
    }

    /// Records a user task and any stated preference it contains at `at_unix_secs`,
    /// deduplicating case-insensitively (newest first) and persisting best-effort.
    pub fn record(&mut self, task: &str, at_unix_secs: i64) {
        let Some(cleaned_task) = clean_memory_entry(task) else {
            return;
        };
        let task_lower = cleaned_task.to_lowercase();
        self.contents
            .tasks
            .retain(|e| e.text.to_lowercase() != task_lower);
        self.contents
            .tasks
            .insert(0, MemoryEntry::new(cleaned_task, at_unix_secs));
        self.contents.tasks.truncate(MAX_MEMORY_TASKS);

        if let Some(pref) = stated_preference(task).and_then(clean_memory_entry) {
            let pref_lower = pref.to_lowercase();
            self.contents
                .preferences
                .retain(|e| e.text.to_lowercase() != pref_lower);
            self.contents
                .preferences
                .insert(0, MemoryEntry::new(pref, at_unix_secs));
            self.contents.preferences.truncate(MAX_MEMORY_PREFERENCES);
        }

        let _ = self.save();
    }

    /// Convenience wrapper around [`Self::record`] using the current wall clock.
    pub fn record_now(&mut self, task: &str) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.record(task, now);
    }

    /// Clears all stored tasks and preferences and deletes `memory.json`.
    pub fn clear(&mut self) -> Result<(), MemoryError> {
        self.contents = MemoryContents::default();
        unlink_if_exists(&self.path())?;
        Ok(())
    }

    /// Persists `memory.json` atomically (`0o600` inside a `0o700` folder on Unix).
    ///
    /// Refuses to write into a directory owned by another user or writable by
    /// group/others on Unix ([`MemoryError::FolderNotPrivate`]).
    pub fn save(&self) -> Result<(), MemoryError> {
        if !self.directory.exists() {
            make_private_dir(&self.directory)?;
        }
        verify_private_dir(&self.directory)?;

        let payload = serialize_memory_contents(&self.contents);
        atomic_write_private(&self.path(), payload.as_bytes())
            .map_err(|e| MemoryError::WriteFailed(e.to_string()))?;
        Ok(())
    }

    /// Formats the short planner context string (`""` when empty).
    pub fn context(&self) -> String {
        Self::format_context(&self.contents)
    }

    /// Formats a [`MemoryContents`] snapshot into the bounded planner context.
    pub fn format_context(contents: &MemoryContents) -> String {
        if contents.is_empty() {
            return String::new();
        }
        let mut out = String::with_capacity(MAX_MEMORY_CONTEXT_CHARS.min(256));
        if !contents.preferences.is_empty() {
            out.push_str("Stated preferences: ");
            for (i, e) in contents.preferences.iter().enumerate() {
                if i > 0 {
                    out.push_str(" | ");
                }
                out.push_str(&e.text);
            }
        }
        if !contents.tasks.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("Recent tasks (newest first): ");
            for (i, e) in contents.tasks.iter().enumerate() {
                if i > 0 {
                    out.push_str(" | ");
                }
                out.push_str(&e.text);
            }
        }
        if let Some((byte_idx, _)) = out.char_indices().nth(MAX_MEMORY_CONTEXT_CHARS) {
            out.truncate(byte_idx);
        }
        out
    }
}

/// Extracts a stated user preference from a task string, if any.
///
/// Examples: `"Remember that I use Arc"` -> `Some("I use Arc")`,
/// `"I prefer dark mode"` -> `Some("I prefer dark mode")`,
/// `"always reply in French"` -> `Some("always reply in French")`.
pub fn stated_preference(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    for prefix in ["remember that ", "remember: ", "remember "] {
        if let Some(head) = trimmed.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
        {
            return Some(&trimmed[prefix.len()..]);
        }
    }
    for prefix in [
        "i prefer ",
        "i always ",
        "i never ",
        "i like ",
        "i use ",
        "call me ",
        "always ",
        "never ",
        "my name is ",
    ] {
        if let Some(head) = trimmed.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
        {
            return Some(trimmed);
        }
    }
    None
}

/// Cleans a candidate memory entry into one capped line, dropping entries that
/// mention secret keywords or stripping individual token-like words.
pub fn clean_memory_entry(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    if ["password", "passcode", "api key", "secret", "token"]
        .iter()
        .any(|kw| lower.contains(kw))
    {
        return None;
    }
    let mut out = String::with_capacity(text.len().min(MAX_MEMORY_ENTRY_CHARS * 4));
    let mut count = 0usize;
    for word in text.split_whitespace() {
        if looks_secret(word) {
            continue;
        }
        if count >= MAX_MEMORY_ENTRY_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
            count += 1;
        }
        for c in word.chars() {
            if count >= MAX_MEMORY_ENTRY_CHARS {
                break;
            }
            out.push(c);
            count += 1;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Heuristic detector for API keys, bearer tokens, and high-entropy secrets.
///
/// Matches Swift's `MemoryStore.looksSecret`: strips surrounding punctuation,
/// requires at least 20 characters drawn exclusively from alphanumerics and
/// `-_./+=`, with at least one letter and at least one digit.
pub fn looks_secret(word: &str) -> bool {
    let core = word.trim_matches(is_trim_punctuation);
    if core.len() < 20 {
        return false;
    }
    let mut count = 0usize;
    let mut has_letter = false;
    let mut has_digit = false;
    for c in core.chars() {
        count += 1;
        if c.is_alphabetic() {
            has_letter = true;
        } else if c.is_numeric() {
            has_digit = true;
        } else if !matches!(c, '-' | '_' | '.' | '/' | '+' | '=') {
            return false;
        }
    }
    count >= 20 && has_letter && has_digit
}

/// Punctuation trimmed around candidate secret tokens (matches Swift's
/// `CharacterSet.punctuationCharacters`, leaving math symbols `+` and `=` intact).
fn is_trim_punctuation(c: char) -> bool {
    if c.is_ascii_punctuation() {
        return !matches!(c, '+' | '=' | '$' | '<' | '>' | '^' | '`' | '|' | '~');
    }
    matches!(
        c,
        '\u{2018}'
            | '\u{2019}'
            | '\u{201C}'
            | '\u{201D}'
            | '\u{2013}'
            | '\u{2014}'
            | '\u{2026}'
            | '\u{00AB}'
            | '\u{00BB}'
    )
}

fn serialize_memory_contents(contents: &MemoryContents) -> String {
    let encode_entries = |entries: &[MemoryEntry]| -> mini_json::JsonValue {
        mini_json::JsonValue::Array(
            entries
                .iter()
                .map(|e| {
                    // Sorted keys: "at", "text"
                    mini_json::JsonValue::Object(vec![
                        ("at".to_string(), mini_json::JsonValue::Str(e.at_iso8601())),
                        (
                            "text".to_string(),
                            mini_json::JsonValue::Str(e.text.clone()),
                        ),
                    ])
                })
                .collect(),
        )
    };
    // Sorted keys: "preferences", "tasks", "version"
    let root = mini_json::JsonValue::Object(vec![
        (
            "preferences".to_string(),
            encode_entries(&contents.preferences),
        ),
        ("tasks".to_string(), encode_entries(&contents.tasks)),
        (
            "version".to_string(),
            mini_json::JsonValue::Int(i64::from(contents.version)),
        ),
    ]);
    mini_json::to_pretty_string(&root)
}

fn parse_memory_contents(text: &str) -> Option<MemoryContents> {
    let mini_json::JsonValue::Object(root) = mini_json::parse(text).ok()? else {
        return None;
    };
    let version = match root
        .iter()
        .rev()
        .find(|(k, _)| k == "version")
        .map(|(_, v)| v)
    {
        Some(mini_json::JsonValue::Int(v)) if *v >= 0 => u32::try_from(*v).ok()?,
        None => 1,
        _ => return None,
    };
    let parse_entries = |key: &str| -> Option<Vec<MemoryEntry>> {
        let Some((_, val)) = root.iter().rev().find(|(k, _)| k == key) else {
            return Some(Vec::new());
        };
        let mini_json::JsonValue::Array(items) = val else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let mini_json::JsonValue::Object(obj) = item else {
                return None;
            };
            let text_val =
                obj.iter()
                    .rev()
                    .find(|(k, _)| k == "text")
                    .and_then(|(_, v)| match v {
                        mini_json::JsonValue::Str(s) => Some(s.clone()),
                        _ => None,
                    })?;
            let at_unix_secs =
                obj.iter()
                    .rev()
                    .find(|(k, _)| k == "at")
                    .and_then(|(_, v)| match v {
                        mini_json::JsonValue::Str(s) => parse_iso8601_utc(s),
                        mini_json::JsonValue::Int(n) => Some(*n),
                        mini_json::JsonValue::Float(f) if f.is_finite() => Some(*f as i64),
                        _ => None,
                    })?;
            out.push(MemoryEntry::new(text_val, at_unix_secs));
        }
        Some(out)
    };
    let tasks = parse_entries("tasks")?;
    let preferences = parse_entries("preferences")?;
    Some(MemoryContents {
        version,
        tasks,
        preferences,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust ISO-8601 UTC timestamp formatting & parsing
// ---------------------------------------------------------------------------

/// Formats a Unix timestamp (seconds since 1970-01-01T00:00:00Z) as ISO-8601 UTC.
pub fn format_iso8601_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Parses an RFC 3339 / ISO-8601 timestamp (e.g. `2026-04-01T12:34:56Z`,
/// with optional fractional seconds and `Z` / `±HH:MM` offset) into UTC Unix seconds.
pub fn parse_iso8601_utc(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 20 {
        return None;
    }
    if b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't' | b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: u32 = s.get(5..7)?.parse().ok()?;
    let day: u32 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let minute: i64 = s.get(14..16)?.parse().ok()?;
    let second: i64 = s.get(17..19)?.parse().ok()?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let mut rest = &s[19..];
    // Optional fractional seconds (`.123456`)
    if let Some(after_dot) = rest.strip_prefix('.') {
        let digits = after_dot.bytes().take_while(|c| c.is_ascii_digit()).count();
        if digits == 0 {
            return None;
        }
        rest = &after_dot[digits..];
    }

    let offset_secs: i64 = if rest == "Z" || rest == "z" {
        0
    } else if rest.len() == 6
        && matches!(rest.as_bytes()[0], b'+' | b'-')
        && rest.as_bytes()[3] == b':'
    {
        let sign: i64 = if rest.as_bytes()[0] == b'+' { 1 } else { -1 };
        let oh: i64 = rest.get(1..3)?.parse().ok()?;
        let om: i64 = rest.get(4..6)?.parse().ok()?;
        if !(0..=23).contains(&oh) || !(0..=59).contains(&om) {
            return None;
        }
        sign * (oh * 3_600 + om * 60)
    } else {
        return None;
    };

    let days = days_from_civil(year, month, day)?;
    let clamped_sec = second.min(59);
    Some(days * 86_400 + hour * 3_600 + minute * 60 + clamped_sec - offset_secs)
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01 -> (Y, M, D)).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm with calendar-date validation.
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    // Validate calendar day (rejects e.g. Feb 30)
    if civil_from_days(days) != (year, month, day) {
        return None;
    }
    Some(days)
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 8259 JSON parser & pretty-printer
// ---------------------------------------------------------------------------

mod mini_json {
    use std::fmt::Write as _;

    const MAX_DEPTH: usize = 64;

    #[derive(Debug, Clone, PartialEq)]
    pub enum JsonValue {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        Str(String),
        Array(Vec<JsonValue>),
        Object(Vec<(String, JsonValue)>),
    }

    pub fn parse(input: &str) -> Result<JsonValue, String> {
        // Strip leading UTF-8 BOM (PowerShell 5.1 `-Encoding UTF8` writes one).
        let stripped = input.strip_prefix('\u{FEFF}').unwrap_or(input);
        let mut parser = Parser {
            bytes: stripped.as_bytes(),
            pos: 0,
        };
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!("trailing characters at byte {}", parser.pos));
        }
        Ok(value)
    }

    pub fn to_pretty_string(value: &JsonValue) -> String {
        let mut out = String::new();
        write_pretty(value, 0, &mut out);
        out
    }

    fn write_pretty(value: &JsonValue, indent: usize, out: &mut String) {
        match value {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(n) => {
                let _ = write!(out, "{n}");
            }
            JsonValue::Float(f) => {
                if f.is_finite() {
                    let _ = write!(out, "{f}");
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::Str(s) => write_escaped_str(s, out),
            JsonValue::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                let child_indent = indent + 2;
                for (i, item) in items.iter().enumerate() {
                    push_spaces(out, child_indent);
                    write_pretty(item, child_indent, out);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_spaces(out, indent);
                out.push(']');
            }
            JsonValue::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let child_indent = indent + 2;
                for (i, (k, v)) in entries.iter().enumerate() {
                    push_spaces(out, child_indent);
                    write_escaped_str(k, out);
                    out.push_str(": ");
                    write_pretty(v, child_indent, out);
                    if i + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_spaces(out, indent);
                out.push('}');
            }
        }
    }

    fn push_spaces(out: &mut String, mut count: usize) {
        const SPACES: &str = "                                ";
        while count >= SPACES.len() {
            out.push_str(SPACES);
            count -= SPACES.len();
        }
        if count > 0 {
            out.push_str(&SPACES[..count]);
        }
    }

    fn write_escaped_str(s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\x08' => out.push_str("\\b"),
                '\x0C' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
            if depth > MAX_DEPTH {
                return Err("JSON nesting depth exceeded".to_string());
            }
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_object(depth + 1),
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'"') => self.parse_string().map(JsonValue::Str),
                Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
                Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
                Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                Some(other) => Err(format!(
                    "unexpected byte 0x{other:02x} at offset {}",
                    self.pos
                )),
                None => Err("unexpected end of JSON input".to_string()),
            }
        }

        fn parse_literal(&mut self, expected: &[u8], val: JsonValue) -> Result<JsonValue, String> {
            if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
                self.pos += expected.len();
                Ok(val)
            } else {
                Err(format!("invalid literal at offset {}", self.pos))
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.pos += 1; // '{'
            self.skip_ws();
            let mut entries = Vec::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(format!("expected object key at offset {}", self.pos));
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' at offset {}", self.pos));
                }
                self.pos += 1;
                let value = self.parse_value(depth)?;
                entries.push((key, value));
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonValue::Object(entries));
                    }
                    _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
                }
            }
        }

        fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.pos += 1; // '['
            self.skip_ws();
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                let value = self.parse_value(depth)?;
                items.push(value);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonValue::Array(items));
                    }
                    _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
                }
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.pos += 1; // opening '"'
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape sequence".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0C'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate: must be followed by `\u` + low surrogate.
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(
                                        "unpaired high surrogate in JSON string".to_string()
                                    );
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in JSON string".to_string());
                                }
                                let cp = 0x10000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "invalid unicode scalar".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("unpaired low surrogate in JSON string".to_string());
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid unicode scalar".to_string())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(format!("invalid escape '\\{}'", esc as char)),
                    }
                    continue;
                }
                if b < 0x20 {
                    return Err(format!("unescaped control byte 0x{b:02x} in JSON string"));
                }
                // Copy raw UTF-8 slice up to the next `"` or `\` or control byte.
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                out.push_str(slice);
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| "truncated \\u escape".to_string())?;
            let hex = std::str::from_utf8(slice)
                .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
            let val = u16::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid hex in \\u escape: {hex}"))?;
            self.pos += 4;
            Ok(val)
        }

        fn parse_number(&mut self) -> Result<JsonValue, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number at offset {start}")),
            }
            let mut is_float = false;
            if self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected fractional digit at offset {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                is_float = true;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected exponent digit at offset {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid UTF-8 in number".to_string())?;
            if !is_float && let Ok(i) = raw.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
            let f = raw
                .parse::<f64>()
                .map_err(|_| format!("invalid float '{raw}'"))?;
            Ok(JsonValue::Float(f))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "skystrike-ff-memory-notes-{}-{}-{}",
            label,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    // ---- app_key & shown_name_hint ----

    #[test]
    fn app_key_normalizes_case_spaces_and_suffixes() {
        assert_eq!(app_key("Mail"), "mail");
        assert_eq!(app_key("  mail.app  "), "mail");
        assert_eq!(app_key("Notepad.EXE"), "notepad");
        assert_eq!(app_key("Foo.app.exe"), "foo.app");
        assert_eq!(app_key("  "), "");
        assert_eq!(app_key(".app"), "");
        assert_ne!(app_key("Mail"), app_key("Mailspring"));
    }

    #[test]
    fn shown_name_hint_detects_localized_bundle_name() {
        let running = vec![
            ("Mail.app".to_string(), "Courrier".to_string()),
            ("Safari.app".to_string(), "Safari".to_string()),
        ];
        assert_eq!(shown_name_hint("Mail", &running), Some("Courrier"));
        assert_eq!(shown_name_hint("mail.app", &running), Some("Courrier"));
        assert_eq!(shown_name_hint("Safari", &running), None);
        assert_eq!(shown_name_hint("Notes", &running), None);
        assert_eq!(shown_name_hint("  ", &running), None);
    }

    // ---- AppNotes CRUD, limits, and Windows path fallback ----

    #[test]
    fn app_notes_add_lookup_remove_clear() {
        let dir = temp_dir("crud");
        let store = AppNotes::in_data_dir(&dir);

        assert!(store.all().unwrap().is_empty());
        assert_eq!(store.for_app(Some("Mail"), false), None);

        let (name, lines) = store.add("Mail", "Sign emails with 'Best, Sam'").unwrap();
        assert_eq!(name, "Mail");
        assert_eq!(lines, vec!["Sign emails with 'Best, Sam'"]);

        // Adding via `.app` alias appends to existing `"Mail"` casing.
        let (name2, lines2) = store.add("mail.app", "Use plain text").unwrap();
        assert_eq!(name2, "Mail");
        assert_eq!(
            lines2,
            vec!["Sign emails with 'Best, Sam'", "Use plain text"]
        );

        // Exact matching: Mail does not match Mailspring.
        assert_eq!(store.for_app(Some("Mailspring"), false), None);
        assert_eq!(
            store.for_app(Some("MAIL"), false),
            Some((
                "Mail".to_string(),
                vec![
                    "Sign emails with 'Best, Sam'".to_string(),
                    "Use plain text".to_string()
                ]
            ))
        );

        // Remove returns stored name and unlinks file when empty.
        assert_eq!(store.remove("mail.app").unwrap(), Some("Mail".to_string()));
        assert!(!store.path().exists());
        assert_eq!(store.remove("Mail").unwrap(), None);

        // Clear removes everything.
        store.add("Slack", "Reply in thread").unwrap();
        assert!(store.path().exists());
        store.clear().unwrap();
        assert!(!store.path().exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_notes_windows_exe_path_fallback() {
        let dir = temp_dir("win-fallback");
        let store = AppNotes::in_data_dir(&dir);

        store.add("Notepad", "Use UTF-8").unwrap();
        // Without windows=true, full path does not match basename.
        assert_eq!(
            store.for_app(Some(r"C:\Windows\System32\notepad.exe"), false),
            None
        );
        // With windows=true, falls back to basename.
        assert_eq!(
            store.for_app(Some(r"C:\Windows\System32\notepad.exe"), true),
            Some(("Notepad".to_string(), vec!["Use UTF-8".to_string()]))
        );

        // Exact full-path note takes precedence over basename note.
        store
            .add(r"C:\Windows\System32\notepad.exe", "System notepad note")
            .unwrap();
        assert_eq!(
            store.for_app(Some(r"C:\Windows\System32\notepad.exe"), true),
            Some((
                r"C:\Windows\System32\notepad.exe".to_string(),
                vec!["System notepad note".to_string()]
            ))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_notes_enforces_validation_and_caps() {
        let dir = temp_dir("caps");
        let store = AppNotes::in_data_dir(&dir);

        assert!(matches!(
            store.add("   ", "hi"),
            Err(AppNotesError::EmptyAppName)
        ));
        assert!(matches!(
            store.add("Bad\nApp", "hi"),
            Err(AppNotesError::InvalidAppName { .. })
        ));
        assert!(matches!(
            store.add(&"a".repeat(MAX_APP_NAME_CHARS + 1), "hi"),
            Err(AppNotesError::InvalidAppName { .. })
        ));
        assert!(matches!(
            store.add("Mail", "   "),
            Err(AppNotesError::EmptyNote)
        ));
        assert!(matches!(
            store.add("Mail", "line1\nline2"),
            Err(AppNotesError::NonPrintableNote)
        ));
        assert!(matches!(
            store.add("Mail", &"x".repeat(MAX_NOTE_CHARS + 1)),
            Err(AppNotesError::NoteTooLong { .. })
        ));

        // Exact duplicate check (case-sensitive).
        store.add("Mail", "Be brief").unwrap();
        assert!(matches!(
            store.add("Mail", "Be brief"),
            Err(AppNotesError::DuplicateNote { .. })
        ));
        store.add("Mail", "be brief").unwrap();

        // Fill up to MAX_LINES_PER_APP (5) then reject 6th.
        store.add("Mail", "line 3").unwrap();
        store.add("Mail", "line 4").unwrap();
        store.add("Mail", "line 5").unwrap();
        assert!(matches!(
            store.add("Mail", "line 6"),
            Err(AppNotesError::MaxLinesReached { .. })
        ));

        // Fill up to MAX_APPS (10) then reject 11th.
        for i in 2..=MAX_APPS {
            store.add(&format!("App{i}"), "hint").unwrap();
        }
        assert!(matches!(
            store.add("App11", "hint"),
            Err(AppNotesError::MaxAppsReached { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_notes_handles_bom_sanitization_and_corrupt_files() {
        let dir = temp_dir("bom-corrupt");
        let store = AppNotes::in_data_dir(&dir);

        // UTF-8 BOM + hand-edited over-cap lines + invalid entries.
        let raw = "\u{FEFF}{\"version\": 1, \"apps\": {\"Mail\": [\"a\", \"bad\\nline\", \"b\", \"c\", \"d\", \"e\", \"f\"], \"\": [\"x\"], \"Empty\": []}}";
        fs::write(store.path(), raw).unwrap();
        let all = store.all().unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0, "Mail");
        assert_eq!(all[0].1, vec!["a", "b", "c", "d", "e"]);

        // Boolean version must be rejected (matches Python `type(version) is not int`).
        fs::write(store.path(), r#"{"version": true, "apps": {}}"#).unwrap();
        assert!(matches!(
            store.all(),
            Err(AppNotesError::UnsupportedVersion { .. })
        ));
        // for_app never raises on corrupt file.
        assert_eq!(store.for_app(Some("Mail"), false), None);

        // Unsupported version 2.
        fs::write(store.path(), r#"{"version": 2, "apps": {}}"#).unwrap();
        assert!(matches!(
            store.all(),
            Err(AppNotesError::UnsupportedVersion { .. })
        ));

        // Missing apps table.
        fs::write(store.path(), r#"{"version": 1}"#).unwrap();
        assert!(matches!(
            store.all(),
            Err(AppNotesError::MissingAppsTable { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn app_notes_lock_timeout_when_held() {
        let dir = temp_dir("lock-timeout");
        let store = AppNotes::in_data_dir(&dir).with_lock_wait(Duration::from_millis(60));
        let _held = store.lock().unwrap();

        let err = store.add("Mail", "Should time out").unwrap_err();
        assert!(matches!(err, AppNotesError::LockTimeout));

        drop(_held);
        let (app, _) = store.add("Mail", "Works after unlock").unwrap();
        assert_eq!(app, "Mail");

        let _ = fs::remove_dir_all(&dir);
    }

    // ---- MemoryStore, preference extraction, secret scrubbing, policy ----

    #[test]
    fn stated_preference_matches_all_prefixes() {
        assert_eq!(
            stated_preference("Remember that I use Arc"),
            Some("I use Arc")
        );
        assert_eq!(
            stated_preference("  REMEMBER: dark mode  "),
            Some("dark mode")
        );
        assert_eq!(
            stated_preference("remember my timezone is PST"),
            Some("my timezone is PST")
        );
        assert_eq!(
            stated_preference("I prefer dark mode"),
            Some("I prefer dark mode")
        );
        assert_eq!(
            stated_preference("Always reply in French"),
            Some("Always reply in French")
        );
        assert_eq!(stated_preference("my name is Sam"), Some("my name is Sam"));
        assert_eq!(stated_preference("Open Safari"), None);
    }

    #[test]
    fn secret_scrubbing_drops_keywords_and_high_entropy_tokens() {
        // Secret keywords drop the entire entry.
        assert_eq!(clean_memory_entry("My password is hunter2"), None);
        assert_eq!(clean_memory_entry("Set API KEY for prod"), None);
        assert_eq!(clean_memory_entry("Save bearer token"), None);
        assert_eq!(clean_memory_entry("Enter passcode 1234"), None);
        assert_eq!(clean_memory_entry("Top secret project"), None);

        // Token-like words (>= 20 chars, alnum + `-_./+=`, mixed letter & digit) are stripped.
        assert!(looks_secret("sk_live_1234567890abcdef1234"));
        assert!(looks_secret("\"ghp_AbCdEf1234567890GhIj.\""));
        assert!(!looks_secret("supercalifragilisticexpialidocious")); // no digits
        assert!(!looks_secret("1234567890123456789012345")); // no letters
        assert!(!looks_secret("short12345")); // < 20 chars

        assert_eq!(
            clean_memory_entry("Deploy using sk_live_1234567890abcdef1234 to staging"),
            Some("Deploy using to staging".to_string())
        );

        // Whitespace collapsed and capped at MAX_MEMORY_ENTRY_CHARS.
        let long = "a ".repeat(150);
        let cleaned = clean_memory_entry(&long).unwrap();
        assert_eq!(cleaned.chars().count(), MAX_MEMORY_ENTRY_CHARS);
    }

    #[test]
    fn memory_store_record_dedup_caps_persistence_and_context() {
        let dir = temp_dir("memory");
        let mut store = MemoryStore::new(&dir);
        assert!(store.contents().is_empty());
        assert_eq!(store.context(), "");

        let t0 = 1_775_046_896; // 2026-04-01T12:34:56Z
        store.record("Remember that I use Arc", t0);
        store.record("Open Mail", t0 + 10);
        // Case-insensitive dedup moves existing task to front.
        store.record("open mail", t0 + 20);

        assert_eq!(store.contents().tasks.len(), 2);
        assert_eq!(store.contents().tasks[0].text, "open mail");
        assert_eq!(store.contents().tasks[1].text, "Remember that I use Arc");
        assert_eq!(store.contents().preferences.len(), 1);
        assert_eq!(store.contents().preferences[0].text, "I use Arc");

        let ctx = store.context();
        assert!(ctx.contains("Stated preferences: I use Arc"));
        assert!(ctx.contains("Recent tasks (newest first): open mail | Remember that I use Arc"));

        // Verify persisted JSON has ISO-8601 dates and roundtrips cleanly.
        let raw = fs::read_to_string(store.path()).unwrap();
        assert!(raw.contains("2026-04-01T12:34:56Z"));
        let reloaded = MemoryStore::new(&dir);
        assert_eq!(reloaded.contents(), store.contents());

        // Cap at MAX_MEMORY_TASKS (12) and MAX_MEMORY_PREFERENCES (12).
        for i in 0..20 {
            store.record(&format!("I prefer option {i}"), t0 + 100 + i);
        }
        assert_eq!(store.contents().tasks.len(), MAX_MEMORY_TASKS);
        assert_eq!(store.contents().preferences.len(), MAX_MEMORY_PREFERENCES);
        assert_eq!(store.contents().tasks[0].text, "I prefer option 19");

        // Context length never exceeds MAX_MEMORY_CONTEXT_CHARS.
        assert!(store.context().chars().count() <= MAX_MEMORY_CONTEXT_CHARS);

        // Clear removes file.
        store.clear().unwrap();
        assert!(store.contents().is_empty());
        assert!(!store.path().exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_policy_matches_freefall_rules() {
        assert!(MemoryPolicy::remembers(true, "active", true, false));
        assert!(!MemoryPolicy::remembers(false, "active", true, false));
        assert!(!MemoryPolicy::remembers(true, "queued", true, false));
        assert!(!MemoryPolicy::remembers(true, "active", false, false));
        assert!(!MemoryPolicy::remembers(true, "active", true, true));

        let summary = TaskUpdateSummary {
            started_by_user: true,
            state: "active".to_string(),
        };
        assert!(MemoryPolicy::remembers_update(&summary, true, false));
    }

    // ---- ISO-8601 & mini_json ----

    #[test]
    fn iso8601_roundtrip_and_offsets() {
        assert_eq!(format_iso8601_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(parse_iso8601_utc("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_iso8601_utc("2024-02-29T23:59:59.999Z"),
            parse_iso8601_utc("2024-02-29T23:59:59Z")
        );
        assert_eq!(parse_iso8601_utc("2023-02-29T00:00:00Z"), None);
        assert_eq!(
            parse_iso8601_utc("2026-04-01T14:34:56+02:00"),
            parse_iso8601_utc("2026-04-01T12:34:56Z")
        );
        for ts in [-86_400, 0, 951_782_400, 1_775_046_896, 2_147_483_647] {
            let formatted = format_iso8601_utc(ts);
            assert_eq!(parse_iso8601_utc(&formatted), Some(ts));
        }
    }

    #[test]
    fn mini_json_handles_escapes_and_surrogate_pairs() {
        let v = mini_json::parse(r#"{"emoji": "\uD83D\uDE80", "quote": "a\"b\\c\n"}"#).unwrap();
        let mini_json::JsonValue::Object(entries) = v else {
            panic!("expected object");
        };
        assert_eq!(entries[0].1, mini_json::JsonValue::Str("🚀".to_string()));
        assert_eq!(
            entries[1].1,
            mini_json::JsonValue::Str("a\"b\\c\n".to_string())
        );
    }
}
