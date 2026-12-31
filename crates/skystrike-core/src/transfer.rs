//! Stage an exact manifest as a new directory. A durable claim is never recycled.
//! On interruption the claim without a completion receipt means Unknown.
use crate::{
    connect::ensure_safe_regular_file,
    file_ops::{SafePath, TransferEntry, TransferState},
    ledger::json_codec::sha256_hex,
};
use ring::digest::{Context, SHA256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
fn check(ok: bool) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid transfer, stale authorization or hash mismatch",
        ))
    }
}
fn safe(p: &Path) -> io::Result<bool> {
    ensure_safe_regular_file(p)
        .map(|v| v.is_some())
        .map_err(io::Error::other)
}
fn write_receipt(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut f = File::create_new(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    #[cfg(unix)]
    File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}
pub fn hash_copy(source: &Path, max: u64, mut output: impl Write) -> io::Result<(u64, String)> {
    check(safe(source)?)?;
    let mut f = File::open(source)?;
    check(f.metadata()?.len() <= max)?;
    let mut h = Context::new(&SHA256);
    let mut buf = [0u8; 32 * 1024];
    let mut n = 0;
    loop {
        let len = f.read(&mut buf)?;
        if len == 0 {
            break;
        }
        n += len as u64;
        check(n <= max)?;
        h.update(&buf[..len]);
        output.write_all(&buf[..len])?;
    }
    Ok((
        n,
        h.finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    ))
}
pub struct TransferBroker {
    parent: PathBuf,
    target: PathBuf,
    claim: PathBuf,
    done: PathBuf,
    stage: PathBuf,
}
impl TransferBroker {
    pub fn new(dest: &Path) -> io::Result<Self> {
        let dest = std::path::absolute(dest)?;
        let parent = dest.parent().ok_or(io::ErrorKind::InvalidInput)?.to_owned();
        let name = dest
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(io::ErrorKind::InvalidInput)?;
        SafePath::parse(name).map_err(io::Error::other)?;
        let key = sha256_hex(name.to_lowercase().as_bytes());
        let claim = parent.join(format!(".stage-{key}.publishing"));
        let done = parent.join(format!(".stage-{key}.completed"));
        let stage = parent.join(format!(".stage-{key}"));
        check(parent.is_dir())?;
        safe(&claim)?;
        safe(&done)?;
        Ok(Self {
            parent,
            target: dest,
            claim,
            done,
            stage,
        })
    }
    pub fn status(&self) -> io::Result<TransferState> {
        if safe(&self.claim)? {
            if safe(&self.done)?
                && fs::metadata(&self.done)?.len() == 64
                && fs::metadata(&self.claim)?.len() == 64
                && fs::read(&self.done)? == fs::read(&self.claim)?
            {
                return Ok(TransferState::Completed);
            }
            return Ok(TransferState::Publishing.recover_after_crash());
        }
        check(!safe(&self.done)?)?;
        Ok(TransferState::Receiving)
    }
    pub fn publish(
        &self,
        source: &Path,
        entries: &[TransferEntry],
        authorized: impl Fn() -> bool,
    ) -> io::Result<()> {
        SafePath::validate_manifest(entries).map_err(io::Error::other)?;
        check(
            authorized()
                && self.status()? == TransferState::Receiving
                && !self.target.try_exists()?
                && source.is_dir(),
        )?;
        safe(&source.join(".stage-guard"))?;
        let digest = crate::ledger::json_codec::canonical_request_hash(&entries)
            .map_err(io::Error::other)?;
        fs::create_dir(&self.stage)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&self.stage, fs::Permissions::from_mode(0o700))?;
        }
        let result = (|| {
            for e in entries.iter().skip(1) {
                let p = SafePath::parse(&e.path).map_err(io::Error::other)?;
                let from = p.resolve_under(source).map_err(io::Error::other)?;
                let to = p.resolve_under(&self.stage).map_err(io::Error::other)?;
                if e.directory {
                    check(from.is_dir())?;
                    fs::create_dir(to)?;
                    continue;
                }
                let mut f = File::create_new(&to)?;
                let (n, h) = hash_copy(&from, e.size, &mut f)?;
                check(n == e.size && h.eq_ignore_ascii_case(&e.sha256))?;
                f.sync_all()?;
            }
            check(authorized() && !self.target.try_exists()?)?;
            write_receipt(&self.claim, digest.as_bytes())?;
            check(safe(&self.claim)? && !self.target.try_exists()? && authorized())?;
            fs::rename(&self.stage, &self.target)?;
            #[cfg(unix)]
            File::open(&self.parent)?.sync_all()?;
            write_receipt(&self.done, digest.as_bytes())
        })();
        if result.is_err()
            && self.stage.parent() == Some(self.parent.as_path())
            && self.stage.is_dir()
            && safe(&self.stage.join(".stage-guard")).is_ok()
        {
            let _ = fs::remove_dir_all(&self.stage);
        }
        result
    }
}
#[test]
fn publish_rechecks_consent_hash_and_never_repeats_claim() {
    let root = std::env::temp_dir().join(format!("skystrike-transfer-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("x"), b"verified").unwrap();
    let mut entries = vec![
        TransferEntry {
            path: ".".into(),
            size: 0,
            sha256: String::new(),
            directory: true,
        },
        TransferEntry {
            path: "x".into(),
            size: 8,
            sha256: "0".repeat(64),
            directory: false,
        },
    ];
    let dst = root.join("destination");
    let broker = TransferBroker::new(&dst).unwrap();
    assert!(broker.publish(&root, &entries, || true).is_err());
    assert!(!dst.exists());
    entries[1].sha256 = sha256_hex(b"verified");
    let checks = std::cell::Cell::new(0);
    assert!(
        broker
            .publish(&root, &entries, || {
                checks.set(checks.get() + 1);
                checks.get() == 1
            })
            .is_err()
    );
    assert!(!dst.exists());
    broker.publish(&root, &entries, || true).unwrap();
    assert_eq!(fs::read(dst.join("x")).unwrap(), b"verified");
    assert_eq!(broker.status().unwrap(), TransferState::Completed);
    assert!(broker.publish(&root, &entries, || true).is_err());
    fs::remove_file(&broker.done).unwrap();
    assert_eq!(
        TransferBroker::new(&dst).unwrap().status().unwrap(),
        TransferState::Unknown
    );
    fs::remove_dir_all(root).unwrap();
}
