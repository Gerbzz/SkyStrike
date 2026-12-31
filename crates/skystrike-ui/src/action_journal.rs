use skystrike_core::{
    authority::ExecutionEpoch,
    ledger::{
        ActionLedger, ActionRecord,
        json_codec::{JsonValue, canonical_request_hash},
    },
};
use std::{
    fs::File,
    time::{SystemTime, UNIX_EPOCH},
};

/// Local write-ahead log. No command text, screenshots, provider output or error
/// strings are written. Recovery marks interrupted dispatches unknown, never replays.
pub(crate) struct Journal {
    ledger: Option<ActionLedger>,
    lock: Option<File>,
    pending: Option<ActionRecord>,
    failed: bool,
    session_id: String,
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

impl Journal {
    pub fn new(live: bool) -> Self {
        let durable = live && cfg!(all(windows, not(feature = "portable-backend")));
        Self {
            ledger: (!durable).then(ActionLedger::in_memory),
            lock: None,
            pending: None,
            failed: false,
            session_id: format!("{}-{}", std::process::id(), timestamp()),
        }
    }
    #[cfg(all(windows, not(feature = "portable-backend")))]
    fn open(&mut self, dir: &std::path::Path) -> Result<(), ()> {
        use skystrike_win::private_fs::Win32SecurityOps;
        Win32SecurityOps::create_private_dir(dir).map_err(|_| ())?;
        let path = dir.join("session.lock");
        Win32SecurityOps::reject_reparse_point(&path).map_err(|_| ())?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|_| ())?;
        lock.try_lock().map_err(|_| ())?;
        let db_path = dir.join("action_ledger.redb");
        if Win32SecurityOps::reject_reparse_point(&db_path)
            .map_err(|_| ())?
            .is_some()
        {
            Win32SecurityOps::open_private_upgrading(&db_path).map_err(|_| ())?;
        } else {
            Win32SecurityOps::create_private_file(&db_path).map_err(|_| ())?;
        }
        let mut ledger = ActionLedger::open(dir).map_err(|_| ())?;
        let unknown = ledger.recover_in_flight(timestamp()).map_err(|_| ())?;
        if !unknown.is_empty() {
            tracing::warn!(
                count = unknown.len(),
                "Interrupted actions will not be replayed"
            );
        }
        self.lock = Some(lock);
        self.ledger = Some(ledger);
        Ok(())
    }
    pub fn begin(
        &mut self,
        turn: u64,
        seq: u64,
        epoch: ExecutionEpoch,
        cmd: &impl serde::Serialize,
    ) -> Result<(), ()> {
        if self.failed || self.pending.is_some() {
            return Err(());
        }
        #[cfg(all(windows, not(feature = "portable-backend")))]
        if self.ledger.is_none() {
            self.open(&super::session::default_settings_path().with_file_name("dispatch"))?;
        }
        let ledger = self.ledger.as_mut().ok_or(())?;
        let task = format!("{}-{turn}", self.session_id);
        let id = format!("{task}-{seq}");
        let now = timestamp();
        let hash = canonical_request_hash(&(&id, cmd)).map_err(|_| ())?;
        let r = ledger
            .create(&id, task, None, "desktop_act", &hash, epoch, now)
            .map_err(|_| ())?;
        let r = ledger.authorize(&id, r.revision, now).map_err(|_| ())?;
        self.pending = Some(
            ledger
                .begin_dispatch(&id, r.revision, &hash, now)
                .map_err(|_| ())?,
        );
        Ok(())
    }
    pub fn settle(&mut self, ok: bool) {
        let Some(r) = self.pending.take() else {
            return;
        };
        let Some(ledger) = self.ledger.as_mut() else {
            self.failed = true;
            return;
        };
        let now = timestamp();
        let result = if ok {
            ledger.complete(
                &r.action_id,
                r.revision,
                JsonValue::String("dispatched".into()),
                now,
            )
        } else {
            ledger.mark_unknown(&r.action_id, r.revision, "dispatch interrupted", now)
        };
        self.failed = result.is_err();
        if self.lock.is_some() && self.failed {
            tracing::error!("Private log settlement failed. Dispatch paused.");
        }
    }
}
#[cfg(all(test, windows, not(feature = "portable-backend")))]
mod tests {
    use super::*;
    #[test]
    fn private_dispatch_exclusive_redacted_recoverable() {
        let dir = std::env::temp_dir().join(format!(
            "sky-journal-{}-{}",
            std::process::id(),
            timestamp()
        ));
        let mut one = Journal::new(true);
        one.open(&dir).unwrap();
        let mut two = Journal::new(true);
        assert!(two.open(&dir).is_err());
        one.begin(
            1,
            1,
            ExecutionEpoch(2),
            &skystrike_core::ActionCommand::Type {
                text: "redacted-fixture".into(),
            },
        )
        .unwrap();
        let id = one.pending.as_ref().unwrap().action_id.clone();
        drop(one);
        two.open(&dir).unwrap();
        assert_eq!(
            two.ledger.as_ref().unwrap().get(&id).unwrap().state,
            skystrike_core::ledger::ActionState::Unknown
        );
        drop(two);
        skystrike_win::private_fs::Win32SecurityOps::open_private_file(
            &dir.join("action_ledger.redb"),
        )
        .unwrap();
        let forbidden = b"redacted-fixture";
        for f in std::fs::read_dir(&dir).unwrap() {
            let raw = std::fs::read(f.unwrap().path()).unwrap();
            assert!(!raw.windows(forbidden.len()).any(|part| part == forbidden));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
