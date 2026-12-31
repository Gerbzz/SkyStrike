//! Each write compares the durable head and commits the row and new head
//! together. A stale session must reopen rather than overwrite newer work.
use super::*;
use redb::{Database, ReadableTable, TableDefinition};
use std::sync::{Arc, Mutex, OnceLock, Weak};
const ROWS: TableDefinition<u64, &str> = TableDefinition::new("skystrike.v1");
const HEAD: u64 = u64::MAX;
fn storage(e: impl std::fmt::Display) -> StrikeError {
    StrikeError::StorageIo {
        operation: "redb".into(),
        detail: e.to_string(),
    }
}
fn corrupt(detail: &str) -> StrikeError {
    StrikeError::StorageCorrupt {
        path: "redb".into(),
        detail: detail.into(),
    }
}
fn safe(path: &Path) -> Result<(), StrikeError> {
    crate::connect::ensure_safe_regular_file(path).map_err(|e| StrikeError::PolicyRefused {
        category: "ledger".into(),
        reason: e.to_string(),
    })?;
    Ok(())
}
type Pool = Mutex<BTreeMap<PathBuf, Weak<Database>>>;
fn database(path: &Path) -> Result<Arc<Database>, StrikeError> {
    static OPEN: OnceLock<Pool> = OnceLock::new();
    let mut pool = OPEN
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| storage("database pool unavailable"))?;
    safe(path)?;
    if let Some(db) = pool.get(path).and_then(Weak::upgrade) {
        return Ok(db);
    }
    pool.retain(|_, db| db.strong_count() > 0);
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x00200000);
    }
    let file = options.open(path).map_err(storage)?;
    safe(path)?;
    let db = Arc::new(
        Database::builder()
            .set_cache_size(2 * 1024 * 1024)
            .create_file(file)
            .map_err(storage)?,
    );
    pool.insert(path.to_owned(), Arc::downgrade(&db));
    Ok(db)
}
#[derive(Debug)]
pub(super) struct DiskJournal(Arc<Database>);
impl DiskJournal {
    pub(super) fn open<S, Op>(
        dir: &Path,
        stem: &str,
        mut apply: impl FnMut(&mut S, Op),
    ) -> Result<(Self, u64, S), StrikeError>
    where
        S: Default + Serialize + DeserializeOwned,
        Op: Serialize + DeserializeOwned,
    {
        let (wal, snapshot) = JsonWalFiles::open_dir(dir, stem)?;
        let path = dir.join(format!("{stem}.redb"));
        let db = database(&path)?;
        let tx = db.begin_write().map_err(storage)?;
        let mut rows = tx.open_table(ROWS).map_err(storage)?;
        let last = rows
            .get(HEAD)
            .map_err(storage)?
            .map(|v| v.value().to_owned());
        let (seq, state) = if let Some(last) = last {
            let base = rows
                .get(0)
                .map_err(storage)?
                .ok_or_else(|| corrupt("snapshot missing"))?;
            let snap: SnapshotEnvelope<S> = from_json_str(base.value())?;
            if snap.schema_version != 1 || canonical_request_hash(&snap.state)? != snap.checksum {
                return Err(corrupt("invalid snapshot"));
            }
            let (mut seq, mut state) = (snap.wal_seq, snap.state);
            for pair in rows.range(1..HEAD).map_err(storage)? {
                let (key, value) = pair.map_err(storage)?;
                let frame: WalFrame<Op> = from_json_str(value.value())?;
                if Some(key.value()) != seq.checked_add(1)
                    || frame.seq != key.value()
                    || canonical_request_hash(&frame.op)? != frame.checksum
                {
                    return Err(corrupt("invalid sequence or checksum"));
                }
                seq = frame.seq;
                apply(&mut state, frame.op)
            }
            if last != seq.to_string() {
                return Err(corrupt("incomplete journal"));
            }
            (seq, state)
        } else {
            if rows.iter().map_err(storage)?.next().is_some() {
                return Err(corrupt("transaction head missing"));
            }
            // Import the existing SkyStrike format once. Keep the files for rollback.
            safe(&wal)?;
            safe(&snapshot)?;
            let (base, mut state) =
                JsonWalFiles::load_snapshot::<S>(&snapshot)?.unwrap_or_default();
            let seq = JsonWalFiles::replay_wal::<Op>(&wal, base, |op| apply(&mut state, op))?;
            Self::snapshot(&mut rows, seq, &state)?;
            (seq, state)
        };
        drop(rows);
        tx.commit().map_err(storage)?;
        Ok((Self(db), seq, state))
    }
    fn snapshot<S: Serialize>(
        rows: &mut redb::Table<'_, u64, &str>,
        seq: u64,
        state: &S,
    ) -> Result<(), StrikeError> {
        let value = to_canonical_json_string(&SnapshotEnvelope {
            schema_version: 1,
            wal_seq: seq,
            checksum: canonical_request_hash(state)?,
            state,
        })?;
        rows.retain(|_, _| false).map_err(storage)?;
        rows.insert(0, value.as_str()).map_err(storage)?;
        rows.insert(HEAD, seq.to_string().as_str())
            .map_err(storage)?;
        Ok(())
    }
    fn write(
        &self,
        expected: u64,
        apply: impl FnOnce(&mut redb::Table<'_, u64, &str>, u64) -> Result<(), StrikeError>,
    ) -> Result<u64, StrikeError> {
        let mut tx = self.0.begin_write().map_err(storage)?;
        tx.set_durability(redb::Durability::Immediate)
            .map_err(storage)?;
        let seq = expected
            .checked_add(1)
            .filter(|v| *v < HEAD)
            .ok_or_else(|| corrupt("sequence exhausted"))?;
        {
            let mut rows = tx.open_table(ROWS).map_err(storage)?;
            let head = rows
                .get(HEAD)
                .map_err(storage)?
                .ok_or_else(|| corrupt("head missing"))?
                .value()
                .parse::<u64>()
                .map_err(storage)?;
            if head != expected {
                return Err(StrikeError::RevisionConflict {
                    entity: "store".into(),
                    id: "head".into(),
                    expected_revision: expected,
                    actual_revision: head,
                });
            }
            apply(&mut rows, seq)?;
        }
        tx.commit().map_err(storage)?;
        Ok(seq)
    }
    pub(super) fn append_op<Op: Serialize>(
        &self,
        expected: u64,
        op: &Op,
    ) -> Result<u64, StrikeError> {
        self.write(expected, |rows, seq| {
            let value = to_canonical_json_string(&WalFrame {
                seq,
                checksum: canonical_request_hash(op)?,
                op,
            })?;
            rows.insert(seq, value.as_str()).map_err(storage)?;
            rows.insert(HEAD, seq.to_string().as_str())
                .map_err(storage)?;
            Ok(())
        })
    }
    pub(super) fn compact<S: Serialize>(
        &self,
        expected: u64,
        state: &S,
    ) -> Result<u64, StrikeError> {
        self.write(expected, |rows, seq| Self::snapshot(rows, seq, state))
    }
}
