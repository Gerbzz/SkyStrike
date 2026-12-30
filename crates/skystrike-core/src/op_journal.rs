//! Monotonic, hash-chained, replayable JSONL operation journal with atomic `create_new`
//! creation semantics and exclusive per-resource guard files.
//!
//! Pure-Rust with zero `unsafe`, rejecting symlink traversal and validating strict
//! sequence monotonicity, immutable operation metadata, and non-decreasing timestamps
//! on every replay.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::authority::{StrikeError, serde_decimal};
use crate::ledger::json_codec::{
    self, JsonValue, from_json_str, reject_symlink, sha256_hex, to_canonical_json_string,
};

/// Wire schema version for [`OperationEntry`] records.
pub const OPERATION_JOURNAL_SCHEMA: u8 = 1;

/// Genesis chain hash placed in `prev_hash` for `seq == 1`.
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Lifecycle status of a journaled operation entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationStatus {
    InProgress,
    Completed,
    Failed,
    Aborted,
}

impl OperationStatus {
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Aborted)
    }
}

/// Identifies the resource targeted by a journaled operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OperationResource {
    pub kind: String,
    pub id: String,
}

impl OperationResource {
    /// Constructs and validates a safe [`OperationResource`].
    pub fn new(kind: impl Into<String>, id: impl Into<String>) -> Result<Self, StrikeError> {
        let kind = kind.into();
        let id = id.into();
        validate_kind(&kind, "resource.kind")?;
        validate_resource_id(&id)?;
        Ok(Self { kind, id })
    }
}

/// One immutable, hash-chained JSONL record in [`OperationJournalStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperationEntry {
    pub schema_version: u8,
    #[serde(with = "serde_decimal")]
    pub seq: u64,
    pub operation_id: String,
    pub resource: OperationResource,
    pub action: String,
    pub phase: String,
    pub status: OperationStatus,
    #[serde(with = "serde_decimal")]
    pub timestamp_ms: u64,
    pub payload: JsonValue,
    pub prev_hash: String,
    pub entry_hash: String,
}

#[derive(Serialize)]
struct EntryHashInput<'a> {
    schema_version: u8,
    #[serde(with = "serde_decimal")]
    seq: u64,
    operation_id: &'a str,
    resource: &'a OperationResource,
    action: &'a str,
    phase: &'a str,
    status: OperationStatus,
    #[serde(with = "serde_decimal")]
    timestamp_ms: u64,
    payload: &'a JsonValue,
    prev_hash: &'a str,
}

impl OperationEntry {
    fn compute_hash(&self) -> Result<String, StrikeError> {
        let input = EntryHashInput {
            schema_version: self.schema_version,
            seq: self.seq,
            operation_id: &self.operation_id,
            resource: &self.resource,
            action: &self.action,
            phase: &self.phase,
            status: self.status,
            timestamp_ms: self.timestamp_ms,
            payload: &self.payload,
            prev_hash: &self.prev_hash,
        };
        let canonical = to_canonical_json_string(&input)?;
        Ok(sha256_hex(canonical.as_bytes()))
    }

    /// Validates schema version, identifiers, payload shape, and hash digest.
    pub fn validate(&self) -> Result<(), StrikeError> {
        if self.schema_version != OPERATION_JOURNAL_SCHEMA {
            return Err(StrikeError::ValidationFailed {
                field: "schema_version".into(),
                reason: format!("unsupported schema version {}", self.schema_version),
            });
        }
        if self.seq == 0 {
            return Err(StrikeError::ValidationFailed {
                field: "seq".into(),
                reason: "sequence number must start at 1".into(),
            });
        }
        validate_operation_id(&self.operation_id)?;
        validate_kind(&self.resource.kind, "resource.kind")?;
        validate_resource_id(&self.resource.id)?;
        validate_kind(&self.action, "action")?;
        validate_kind(&self.phase, "phase")?;
        if !matches!(self.payload, JsonValue::Object(_)) {
            return Err(StrikeError::ValidationFailed {
                field: "payload".into(),
                reason: "operation payload must be a JSON object".into(),
            });
        }
        let expected_hash = self.compute_hash()?;
        if self.entry_hash != expected_hash {
            return Err(StrikeError::StorageCorrupt {
                path: self.operation_id.clone(),
                detail: format!("entry hash mismatch at seq {}", self.seq),
            });
        }
        Ok(())
    }
}

/// Reconstructed state of one operation produced during journal replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperationSnapshot {
    pub operation_id: String,
    pub resource: OperationResource,
    pub action: String,
    pub phase: String,
    pub status: OperationStatus,
    #[serde(with = "serde_decimal")]
    pub first_seq: u64,
    #[serde(with = "serde_decimal")]
    pub last_seq: u64,
    #[serde(with = "serde_decimal")]
    pub created_at_ms: u64,
    #[serde(with = "serde_decimal")]
    pub updated_at_ms: u64,
    pub payload: JsonValue,
}

/// Full replay result returned by [`OperationJournalStore::replay`] and
/// [`OperationJournalStore::replay_recovering_tail`].
#[derive(Debug, Clone, PartialEq)]
pub struct JournalReplay {
    pub entries: Vec<OperationEntry>,
    pub last_seq: u64,
    pub last_hash: String,
    pub active_operations: BTreeMap<String, OperationSnapshot>,
    pub terminal_operations: BTreeMap<String, OperationSnapshot>,
    pub truncated_tail_bytes: usize,
}

/// Monotonic, crash-safe JSONL operation journal store supporting atomic `create_new`
/// creation, hash-chained appends, strict replay verification, and optional tail recovery.
#[derive(Debug)]
pub struct OperationJournalStore {
    path: PathBuf,
    file: File,
    last_seq: u64,
    last_hash: String,
    active: BTreeMap<String, OperationSnapshot>,
    terminal: BTreeMap<String, OperationSnapshot>,
}

impl OperationJournalStore {
    /// Atomically creates a brand-new JSONL journal file using `O_CREAT | O_EXCL` (`create_new`).
    ///
    /// Fails with [`StrikeError::AlreadyExists`] if a file already exists at `path`.
    pub fn create_new(path: impl AsRef<Path>) -> Result<Self, StrikeError> {
        let path = path.as_ref().to_path_buf();
        reject_symlink(&path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| StrikeError::StorageIo {
                operation: "create_journal_dir".into(),
                detail: e.to_string(),
            })?;
            reject_symlink(parent)?;
        }
        let file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    StrikeError::AlreadyExists {
                        entity: "operation_journal".into(),
                        id: path.display().to_string(),
                    }
                } else {
                    StrikeError::StorageIo {
                        operation: "create_new_journal".into(),
                        detail: e.to_string(),
                    }
                }
            })?;
        file.sync_all().map_err(|e| StrikeError::StorageIo {
            operation: "sync_new_journal".into(),
            detail: e.to_string(),
        })?;
        Ok(Self {
            path,
            file,
            last_seq: 0,
            last_hash: GENESIS_HASH.to_owned(),
            active: BTreeMap::new(),
            terminal: BTreeMap::new(),
        })
    }

    /// Opens an existing JSONL journal, strictly replaying and verifying every record.
    pub fn open_existing(path: impl AsRef<Path>) -> Result<Self, StrikeError> {
        Self::open_internal(path.as_ref(), false)
    }

    /// Opens an existing JSONL journal, cleanly recovering from a torn partial final line
    /// left by a crash while still rejecting mid-file corruption.
    pub fn open_recovering(path: impl AsRef<Path>) -> Result<(Self, usize), StrikeError> {
        let path = path.as_ref();
        reject_symlink(path)?;
        let (replay, valid_len) = replay_file(path, true)?;
        if replay.truncated_tail_bytes > 0 {
            let f =
                OpenOptions::new()
                    .write(true)
                    .open(path)
                    .map_err(|e| StrikeError::StorageIo {
                        operation: "truncate_journal_tail".into(),
                        detail: e.to_string(),
                    })?;
            f.set_len(valid_len).map_err(|e| StrikeError::StorageIo {
                operation: "set_len_journal".into(),
                detail: e.to_string(),
            })?;
            f.sync_all().map_err(|e| StrikeError::StorageIo {
                operation: "sync_journal_tail".into(),
                detail: e.to_string(),
            })?;
        }
        let file =
            OpenOptions::new()
                .append(true)
                .open(path)
                .map_err(|e| StrikeError::StorageIo {
                    operation: "open_journal_append".into(),
                    detail: e.to_string(),
                })?;
        let truncated = replay.truncated_tail_bytes;
        Ok((
            Self {
                path: path.to_path_buf(),
                file,
                last_seq: replay.last_seq,
                last_hash: replay.last_hash,
                active: replay.active_operations,
                terminal: replay.terminal_operations,
            },
            truncated,
        ))
    }

    /// Opens an existing journal or atomically creates a new one if absent.
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, StrikeError> {
        match Self::create_new(path.as_ref()) {
            Ok(store) => Ok(store),
            Err(StrikeError::AlreadyExists { .. }) => Self::open_existing(path.as_ref()),
            Err(other) => Err(other),
        }
    }

    fn open_internal(path: &Path, recover_tail: bool) -> Result<Self, StrikeError> {
        reject_symlink(path)?;
        let (replay, _) = replay_file(path, recover_tail)?;
        let file =
            OpenOptions::new()
                .append(true)
                .open(path)
                .map_err(|e| StrikeError::StorageIo {
                    operation: "open_journal_append".into(),
                    detail: e.to_string(),
                })?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            last_seq: replay.last_seq,
            last_hash: replay.last_hash,
            active: replay.active_operations,
            terminal: replay.terminal_operations,
        })
    }

    /// Path of the backing JSONL journal file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Highest durably appended monotonic sequence number (`0` when empty).
    pub const fn last_seq(&self) -> u64 {
        self.last_seq
    }

    /// Hash of the latest appended entry (or [`GENESIS_HASH`] when empty).
    pub fn last_hash(&self) -> &str {
        &self.last_hash
    }

    /// Currently active (in-progress, non-terminal) operations.
    pub fn active_operations(&self) -> &BTreeMap<String, OperationSnapshot> {
        &self.active
    }

    /// Completed, failed, or aborted operations.
    pub fn terminal_operations(&self) -> &BTreeMap<String, OperationSnapshot> {
        &self.terminal
    }

    /// Begins a new tracked operation at the next monotonic sequence number.
    #[allow(clippy::too_many_arguments)]
    pub fn append_begin(
        &mut self,
        operation_id: impl Into<String>,
        resource: OperationResource,
        action: impl Into<String>,
        phase: impl Into<String>,
        payload: JsonValue,
        timestamp_ms: u64,
    ) -> Result<OperationEntry, StrikeError> {
        let operation_id = operation_id.into();
        let action = action.into();
        let phase = phase.into();
        if self.active.contains_key(&operation_id) || self.terminal.contains_key(&operation_id) {
            return Err(StrikeError::AlreadyExists {
                entity: "operation".into(),
                id: operation_id,
            });
        }
        let entry = self.build_and_append(
            operation_id,
            resource,
            action,
            phase,
            OperationStatus::InProgress,
            payload,
            timestamp_ms,
        )?;
        Ok(entry)
    }

    /// Appends a monotonic phase transition for an active `InProgress` operation.
    pub fn append_phase(
        &mut self,
        operation_id: &str,
        next_phase: impl Into<String>,
        payload: JsonValue,
        timestamp_ms: u64,
    ) -> Result<OperationEntry, StrikeError> {
        let existing =
            self.active
                .get(operation_id)
                .cloned()
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "active_operation".into(),
                    id: operation_id.to_owned(),
                })?;
        if timestamp_ms < existing.updated_at_ms {
            return Err(StrikeError::ValidationFailed {
                field: "timestamp_ms".into(),
                reason: "operation timestamp cannot move backward".into(),
            });
        }
        self.build_and_append(
            existing.operation_id,
            existing.resource,
            existing.action,
            next_phase.into(),
            OperationStatus::InProgress,
            payload,
            timestamp_ms,
        )
    }

    /// Appends a terminal status (`Completed`, `Failed`, or `Aborted`) for an active operation.
    pub fn append_terminal(
        &mut self,
        operation_id: &str,
        phase: impl Into<String>,
        status: OperationStatus,
        payload: JsonValue,
        timestamp_ms: u64,
    ) -> Result<OperationEntry, StrikeError> {
        if !status.is_terminal() {
            return Err(StrikeError::InvalidRequest {
                reason: "append_terminal requires a terminal OperationStatus".into(),
            });
        }
        let existing =
            self.active
                .get(operation_id)
                .cloned()
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "active_operation".into(),
                    id: operation_id.to_owned(),
                })?;
        if timestamp_ms < existing.updated_at_ms {
            return Err(StrikeError::ValidationFailed {
                field: "timestamp_ms".into(),
                reason: "operation timestamp cannot move backward".into(),
            });
        }
        self.build_and_append(
            existing.operation_id,
            existing.resource,
            existing.action,
            phase.into(),
            status,
            payload,
            timestamp_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_and_append(
        &mut self,
        operation_id: String,
        resource: OperationResource,
        action: String,
        phase: String,
        status: OperationStatus,
        payload: JsonValue,
        timestamp_ms: u64,
    ) -> Result<OperationEntry, StrikeError> {
        let seq = self
            .last_seq
            .checked_add(1)
            .ok_or_else(|| StrikeError::BudgetExceeded {
                metric: "operation_journal_seq".into(),
                requested: u64::MAX,
                limit: u64::MAX,
            })?;
        let mut entry = OperationEntry {
            schema_version: OPERATION_JOURNAL_SCHEMA,
            seq,
            operation_id,
            resource,
            action,
            phase,
            status,
            timestamp_ms,
            payload,
            prev_hash: self.last_hash.clone(),
            entry_hash: String::new(),
        };
        entry.entry_hash = entry.compute_hash()?;
        entry.validate()?;

        let mut line = to_canonical_json_string(&entry)?;
        line.push('\n');
        self.file
            .write_all(line.as_bytes())
            .map_err(|e| StrikeError::StorageIo {
                operation: "journal_append".into(),
                detail: e.to_string(),
            })?;
        self.file.sync_data().map_err(|e| StrikeError::StorageIo {
            operation: "journal_sync".into(),
            detail: e.to_string(),
        })?;

        self.last_seq = seq;
        self.last_hash = entry.entry_hash.clone();
        apply_snapshot_entry(&mut self.active, &mut self.terminal, &entry)?;
        Ok(entry)
    }

    /// Replays the backing JSONL file from disk with strict verification.
    pub fn replay(&self) -> Result<JournalReplay, StrikeError> {
        let (replay, _) = replay_file(&self.path, false)?;
        Ok(replay)
    }

    /// Replays the backing JSONL file from disk, tolerating a torn incomplete trailing line.
    pub fn replay_recovering_tail(&self) -> Result<JournalReplay, StrikeError> {
        let (replay, _) = replay_file(&self.path, true)?;
        Ok(replay)
    }

    /// Atomically creates an exclusive per-resource lock sentinel file via `create_new`
    /// inside `lock_dir`, returning its path on success or `AlreadyExists` if contended.
    pub fn create_resource_lock(
        lock_dir: impl AsRef<Path>,
        resource: &OperationResource,
        operation_id: &str,
    ) -> Result<PathBuf, StrikeError> {
        validate_kind(&resource.kind, "resource.kind")?;
        validate_resource_id(&resource.id)?;
        validate_operation_id(operation_id)?;
        let dir = lock_dir.as_ref().join(&resource.kind);
        fs::create_dir_all(&dir).map_err(|e| StrikeError::StorageIo {
            operation: "create_lock_dir".into(),
            detail: e.to_string(),
        })?;
        reject_symlink(&dir)?;
        let lock_path = dir.join(format!("{}.op.lock", resource.id));
        reject_symlink(&lock_path)?;
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    StrikeError::AlreadyExists {
                        entity: "operation_lock".into(),
                        id: format!("{}:{}", resource.kind, resource.id),
                    }
                } else {
                    StrikeError::StorageIo {
                        operation: "create_resource_lock".into(),
                        detail: e.to_string(),
                    }
                }
            })?;
        let marker = json_codec::to_canonical_json_string(&JsonValue::object([
            ("operation_id", JsonValue::String(operation_id.to_owned())),
            ("kind", JsonValue::String(resource.kind.clone())),
            ("id", JsonValue::String(resource.id.clone())),
        ]))?;
        f.write_all(marker.as_bytes())
            .and_then(|_| f.sync_all())
            .map_err(|e| StrikeError::StorageIo {
                operation: "write_resource_lock".into(),
                detail: e.to_string(),
            })?;
        Ok(lock_path)
    }
}

fn replay_file(path: &Path, recover_tail: bool) -> Result<(JournalReplay, u64), StrikeError> {
    let file = File::open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            StrikeError::NotFound {
                entity: "operation_journal".into(),
                id: path.display().to_string(),
            }
        } else {
            StrikeError::StorageIo {
                operation: "open_journal".into(),
                detail: e.to_string(),
            }
        }
    })?;
    let mut reader = BufReader::new(file);
    let mut entries = Vec::new();
    let mut active = BTreeMap::new();
    let mut terminal = BTreeMap::new();
    let mut expected_seq = 1u64;
    let mut expected_prev_hash = GENESIS_HASH.to_owned();
    let mut valid_len = 0u64;
    let mut truncated_tail_bytes = 0usize;
    let mut line = String::new();
    let mut line_no = 0usize;

    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| StrikeError::StorageIo {
                operation: "read_journal".into(),
                detail: e.to_string(),
            })?;
        if read == 0 {
            break;
        }
        line_no += 1;
        let ended_with_nl = line.ends_with('\n');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            valid_len += read as u64;
            continue;
        }
        let parsed = from_json_str::<OperationEntry>(trimmed);
        let entry = match parsed {
            Ok(e) => e,
            Err(err) => {
                if recover_tail && !ended_with_nl {
                    truncated_tail_bytes = read;
                    break;
                }
                return Err(StrikeError::StorageCorrupt {
                    path: path.display().to_string(),
                    detail: format!("invalid JSONL entry at line {line_no}: {err}"),
                });
            }
        };
        if let Err(err) = entry.validate() {
            if recover_tail && !ended_with_nl {
                truncated_tail_bytes = read;
                break;
            }
            return Err(StrikeError::StorageCorrupt {
                path: path.display().to_string(),
                detail: format!("validation failed at line {line_no}: {err}"),
            });
        }
        if entry.seq != expected_seq {
            return Err(StrikeError::StorageCorrupt {
                path: path.display().to_string(),
                detail: format!(
                    "non-monotonic sequence at line {line_no}: expected {expected_seq}, got {}",
                    entry.seq
                ),
            });
        }
        if entry.prev_hash != expected_prev_hash {
            return Err(StrikeError::StorageCorrupt {
                path: path.display().to_string(),
                detail: format!("hash chain broken at seq {}", entry.seq),
            });
        }

        apply_snapshot_entry(&mut active, &mut terminal, &entry)?;
        expected_prev_hash = entry.entry_hash.clone();
        expected_seq = expected_seq.saturating_add(1);
        valid_len += read as u64;
        entries.push(entry);
    }

    let last_seq = entries.last().map_or(0, |e| e.seq);
    Ok((
        JournalReplay {
            entries,
            last_seq,
            last_hash: expected_prev_hash,
            active_operations: active,
            terminal_operations: terminal,
            truncated_tail_bytes,
        },
        valid_len,
    ))
}

fn apply_snapshot_entry(
    active: &mut BTreeMap<String, OperationSnapshot>,
    terminal: &mut BTreeMap<String, OperationSnapshot>,
    entry: &OperationEntry,
) -> Result<(), StrikeError> {
    if terminal.contains_key(&entry.operation_id) {
        return Err(StrikeError::StorageCorrupt {
            path: entry.operation_id.clone(),
            detail: format!(
                "operation '{}' mutated after terminal entry",
                entry.operation_id
            ),
        });
    }
    if let Some(prev) = active.remove(&entry.operation_id) {
        if prev.resource != entry.resource || prev.action != entry.action {
            return Err(StrikeError::StorageCorrupt {
                path: entry.operation_id.clone(),
                detail: "immutable operation resource/action changed across journal entries".into(),
            });
        }
        if entry.timestamp_ms < prev.updated_at_ms {
            return Err(StrikeError::StorageCorrupt {
                path: entry.operation_id.clone(),
                detail: "operation timestamp regressed in journal".into(),
            });
        }
        let updated = OperationSnapshot {
            operation_id: prev.operation_id,
            resource: prev.resource,
            action: prev.action,
            phase: entry.phase.clone(),
            status: entry.status,
            first_seq: prev.first_seq,
            last_seq: entry.seq,
            created_at_ms: prev.created_at_ms,
            updated_at_ms: entry.timestamp_ms,
            payload: entry.payload.clone(),
        };
        if entry.status.is_terminal() {
            terminal.insert(entry.operation_id.clone(), updated);
        } else {
            active.insert(entry.operation_id.clone(), updated);
        }
    } else {
        if entry.status.is_terminal() {
            return Err(StrikeError::StorageCorrupt {
                path: entry.operation_id.clone(),
                detail: "terminal entry encountered without prior begin entry".into(),
            });
        }
        let snap = OperationSnapshot {
            operation_id: entry.operation_id.clone(),
            resource: entry.resource.clone(),
            action: entry.action.clone(),
            phase: entry.phase.clone(),
            status: entry.status,
            first_seq: entry.seq,
            last_seq: entry.seq,
            created_at_ms: entry.timestamp_ms,
            updated_at_ms: entry.timestamp_ms,
            payload: entry.payload.clone(),
        };
        active.insert(entry.operation_id.clone(), snap);
    }
    Ok(())
}

fn validate_kind(value: &str, field: &str) -> Result<(), StrikeError> {
    let bytes = value.as_bytes();
    let valid = (1..=64).contains(&bytes.len())
        && is_lower_alnum(bytes[0])
        && is_lower_alnum(bytes[bytes.len() - 1])
        && bytes.iter().all(|&b| is_lower_alnum(b) || b == b'-');
    if !valid {
        return Err(StrikeError::ValidationFailed {
            field: field.into(),
            reason: "must be 1..=64 lowercase ASCII alphanumerics or hyphens".into(),
        });
    }
    Ok(())
}

fn validate_resource_id(value: &str) -> Result<(), StrikeError> {
    let bytes = value.as_bytes();
    let valid = (1..=128).contains(&bytes.len())
        && value != "."
        && value != ".."
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if !valid {
        return Err(StrikeError::ValidationFailed {
            field: "resource.id".into(),
            reason: "must be 1..=128 safe path characters [A-Za-z0-9._-] and not '.'/'..'".into(),
        });
    }
    Ok(())
}

fn validate_operation_id(value: &str) -> Result<(), StrikeError> {
    let bytes = value.as_bytes();
    let valid = (1..=128).contains(&bytes.len())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    if !valid {
        return Err(StrikeError::ValidationFailed {
            field: "operation_id".into(),
            reason: "must be 1..=128 ASCII [A-Za-z0-9_-] characters".into(),
        });
    }
    Ok(())
}

const fn is_lower_alnum(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::StrikeErrorCode;

    fn temp_journal_path(tag: &str) -> (PathBuf, PathBuf) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "skystrike_op_journal_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let path = dir.join("operations.jsonl");
        (dir, path)
    }

    #[test]
    fn create_new_rejects_existing_and_replays_monotonic_hash_chain() {
        let (dir, path) = temp_journal_path("basic");
        let mut store = OperationJournalStore::create_new(&path).unwrap();
        assert_eq!(store.last_seq(), 0);

        // Second create_new on same path MUST fail with AlreadyExists.
        assert_eq!(
            OperationJournalStore::create_new(&path).unwrap_err().code(),
            StrikeErrorCode::AlreadyExists
        );

        let res = OperationResource::new("desktop-window", "win_42").unwrap();
        let e1 = store
            .append_begin(
                "op-001",
                res.clone(),
                "focus-click",
                "preflight",
                JsonValue::object([("attempt", JsonValue::UInt(1))]),
                1000,
            )
            .unwrap();
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.prev_hash, GENESIS_HASH);

        // Timestamp regression rejected.
        assert_eq!(
            store
                .append_phase(
                    "op-001",
                    "dispatch",
                    JsonValue::object([] as [(&str, JsonValue); 0]),
                    999
                )
                .unwrap_err()
                .code(),
            StrikeErrorCode::ValidationFailed
        );

        let e2 = store
            .append_phase(
                "op-001",
                "dispatch",
                JsonValue::object([("sent", JsonValue::Bool(true))]),
                1010,
            )
            .unwrap();
        assert_eq!(e2.seq, 2);
        assert_eq!(e2.prev_hash, e1.entry_hash);

        let e3 = store
            .append_terminal(
                "op-001",
                "verified",
                OperationStatus::Completed,
                JsonValue::object([("ok", JsonValue::Bool(true))]),
                1020,
            )
            .unwrap();
        assert_eq!(e3.seq, 3);
        assert_eq!(e3.prev_hash, e2.entry_hash);

        // Start a second operation left in-progress to verify active reconstruction.
        let res2 = OperationResource::new("browser-tab", "tab-7").unwrap();
        let e4 = store
            .append_begin(
                "op-002",
                res2,
                "navigate",
                "loading",
                JsonValue::object([("url_host", JsonValue::String("example.com".into()))]),
                1030,
            )
            .unwrap();
        assert_eq!(e4.seq, 4);

        drop(store);

        // Reopen existing & replay from disk.
        let reopened = OperationJournalStore::open_existing(&path).unwrap();
        assert_eq!(reopened.last_seq(), 4);
        let replay = reopened.replay().unwrap();
        assert_eq!(replay.entries.len(), 4);
        assert_eq!(replay.terminal_operations.len(), 1);
        assert_eq!(replay.active_operations.len(), 1);
        assert!(replay.terminal_operations.contains_key("op-001"));
        assert!(replay.active_operations.contains_key("op-002"));
        assert_eq!(replay.active_operations["op-002"].phase, "loading");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_detects_tampering_and_recovers_torn_tail() {
        let (dir, path) = temp_journal_path("tamper_tail");
        let mut store = OperationJournalStore::create_new(&path).unwrap();
        let res = OperationResource::new("terminal", "pty-1").unwrap();
        store
            .append_begin(
                "op-tail",
                res,
                "exec",
                "running",
                JsonValue::object([("cmd_id", JsonValue::UInt(7))]),
                500,
            )
            .unwrap();
        drop(store);

        // Append a torn partial write simulating sudden power loss.
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(br#"{"schema_version":1,"seq":"2","operation_id":"op-tail"#)
                .unwrap();
            f.sync_all().unwrap();
        }
        // Strict open rejects torn tail; open_recovering cleanly truncates it.
        assert_eq!(
            OperationJournalStore::open_existing(&path)
                .unwrap_err()
                .code(),
            StrikeErrorCode::StorageCorrupt
        );
        let (recovered, dropped_bytes) = OperationJournalStore::open_recovering(&path).unwrap();
        assert!(dropped_bytes > 0);
        assert_eq!(recovered.last_seq(), 1);
        drop(recovered);

        // Tampering with a committed line causes hash-chain verification to fail closed.
        let contents = fs::read_to_string(&path).unwrap();
        let tampered = contents.replace("running", "hacked1");
        fs::write(&path, tampered).unwrap();
        assert_eq!(
            OperationJournalStore::open_existing(&path)
                .unwrap_err()
                .code(),
            StrikeErrorCode::StorageCorrupt
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resource_lock_create_new_and_path_traversal_validation() {
        assert!(OperationResource::new("BadKind", "ok").is_err());
        assert!(OperationResource::new("desktop", "../escape").is_err());
        assert!(OperationResource::new("desktop", "..").is_err());

        let (dir, _) = temp_journal_path("lock");
        let res = OperationResource::new("clipboard", "primary").unwrap();
        let lock_path =
            OperationJournalStore::create_resource_lock(&dir, &res, "op-lock-1").unwrap();
        assert!(lock_path.exists());
        assert_eq!(
            OperationJournalStore::create_resource_lock(&dir, &res, "op-lock-2")
                .unwrap_err()
                .code(),
            StrikeErrorCode::AlreadyExists
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_or_create_and_post_terminal_mutation_rejected() {
        let (dir, path) = temp_journal_path("open_or_create");
        let mut store = OperationJournalStore::open_or_create(&path).unwrap();
        let res = OperationResource::new("window", "hwnd-9").unwrap();
        store
            .append_begin(
                "op-term",
                res.clone(),
                "close",
                "init",
                JsonValue::object([] as [(&str, JsonValue); 0]),
                10,
            )
            .unwrap();
        // Duplicate operation_id rejected.
        assert_eq!(
            store
                .append_begin(
                    "op-term",
                    res,
                    "close",
                    "init",
                    JsonValue::object([] as [(&str, JsonValue); 0]),
                    11,
                )
                .unwrap_err()
                .code(),
            StrikeErrorCode::AlreadyExists
        );
        store
            .append_terminal(
                "op-term",
                "done",
                OperationStatus::Aborted,
                JsonValue::object([] as [(&str, JsonValue); 0]),
                12,
            )
            .unwrap();
        // Cannot append another phase once terminal.
        assert_eq!(
            store
                .append_phase(
                    "op-term",
                    "late",
                    JsonValue::object([] as [(&str, JsonValue); 0]),
                    13,
                )
                .unwrap_err()
                .code(),
            StrikeErrorCode::NotFound
        );
        drop(store);

        let reopened = OperationJournalStore::open_or_create(&path).unwrap();
        assert_eq!(reopened.last_seq(), 2);
        assert!(reopened.active_operations().is_empty());
        assert_eq!(
            reopened.terminal_operations()["op-term"].status,
            OperationStatus::Aborted
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
