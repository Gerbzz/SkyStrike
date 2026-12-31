//! Operator task ownership is claimed at the user's review click, never on IPC receipt.
use skystrike_core::ledger::{TaskProgressUpdate, TaskRecord, TaskStatus, TaskStore};
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn store(dir: &Path) -> Result<(TaskStore, File), ()> {
    let file = dir.join("operator.lock");
    if dir.is_symlink() || file.is_symlink() || !dir.is_dir() || !file.is_file() {
        return Err(());
    }
    #[cfg(all(windows, not(feature = "portable-backend")))]
    {
        use skystrike_win::private_fs::Win32SecurityOps;
        for path in [dir, &file] {
            Win32SecurityOps::reject_reparse_point(path).map_err(|_| ())?;
        }
    }
    let lock = File::options()
        .read(true)
        .write(true)
        .open(file)
        .map_err(|_| ())?;
    lock.try_lock().map_err(|_| ())?;
    Ok((TaskStore::open(dir).map_err(|_| ())?, lock))
}
pub fn recover(dir: &Path) {
    if let Ok((mut state, _guard)) = store(dir) {
        let _ = state.recover_in_flight(now());
    }
}
pub struct Run {
    dir: PathBuf,
    id: String,
    token: String,
    revision: u64,
}
impl Run {
    fn update(
        &mut self,
        db: &mut TaskStore,
        status: TaskStatus,
        summary: Option<&str>,
    ) -> Result<TaskRecord, ()> {
        let next = db
            .save_progress(TaskProgressUpdate {
                task_id: self.id.clone(),
                owner_token: self.token.clone(),
                expected_revision: self.revision,
                status,
                reason: "reviewed HUD turn".into(),
                model_requests_delta: 0,
                plan_revision: None,
                final_summary: summary.map(str::to_owned),
                now_ms: now(),
            })
            .map_err(|_| ())?;
        self.revision = next.revision;
        Ok(next)
    }
    pub fn claim(dir: PathBuf, id: &str, reviewed: &str) -> Result<Self, ()> {
        let (mut db, _guard) = store(&dir)?;
        let row = db.get_task(id).ok_or(())?;
        if row.query != reviewed
            || row.status != TaskStatus::AwaitingInput
            || row.owner_token.is_some()
        {
            return Err(());
        }
        let token = format!("hud-{}-{}", std::process::id(), now());
        let row = db
            .claim_runner(id, row.revision, &token, now())
            .map_err(|_| ())?;
        let mut run = Self {
            dir,
            id: id.to_owned(),
            token,
            revision: row.revision,
        };
        run.update(&mut db, TaskStatus::Running, None)?;
        Ok(run)
    }
    pub fn finish(mut self, status: TaskStatus, summary: &str) -> Result<(), ()> {
        let (mut db, _guard) = {
            let mut attempt = store(&self.dir);
            for _ in 0..8 {
                if attempt.is_ok() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(4));
                attempt = store(&self.dir);
            }
            attempt?
        };
        let row = self.update(&mut db, status, Some(summary))?;
        if row.owner_token.is_some() {
            db.release_runner(&self.id, &self.token, now())
                .map_err(|_| ())?;
        }
        Ok(())
    }
}
#[test]
fn review_claim_rejects_edits_and_crashed_tasks_never_replay() {
    let dir = std::env::temp_dir().join(format!("sky-reviewed-{}-{}", std::process::id(), now()));
    std::fs::create_dir_all(&dir).unwrap();
    File::create_new(dir.join("operator.lock")).unwrap();
    let (mut db, guard) = store(&dir).unwrap();
    let row = db
        .create_task("review", "scroll down", "sequential", now())
        .unwrap();
    db.edit_draft(
        "review",
        row.revision,
        None,
        TaskStatus::AwaitingInput,
        "test",
        now(),
    )
    .unwrap();
    drop((db, guard));
    assert!(Run::claim(dir.clone(), "review", "changed").is_err());
    let r = Run::claim(dir.clone(), "review", "scroll down").unwrap();
    assert!(Run::claim(dir.clone(), "review", "scroll down").is_err());
    r.finish(TaskStatus::AwaitingInput, "applied, unverified")
        .unwrap();
    drop(Run::claim(dir.clone(), "review", "scroll down").unwrap());
    recover(&dir);
    assert_eq!(
        store(&dir).unwrap().0.get_task("review").unwrap().status,
        TaskStatus::Interrupted
    );
    std::fs::remove_dir_all(dir).unwrap();
}
