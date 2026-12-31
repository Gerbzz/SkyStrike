//! Bounded data-only handoff. Paths are relative to fixed roots, never to cwd.
//! Only exact bytes reviewed by the user may become a new visible document.
use crate::{
    connect::ensure_safe_regular_file, file_ops::SafePath, ledger::json_codec::sha256_hex,
};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, &'static str>;
const BAD: &str = "Expected a new data file in an existing Documents subfolder and a complete ordinary file under Downloads.";
const LIMIT: u64 = 4 * 1024 * 1024;
fn path(root: &Path, name: &str, present: bool) -> Result<PathBuf> {
    if !root.is_absolute()
        || name.len() > 128
        || !name.split('/').all(|s| {
            !s.starts_with('.')
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b" _-.()".contains(&b))
        })
    {
        return Err(BAD);
    }
    let p = SafePath::parse(name)
        .and_then(|s| s.resolve_under(root))
        .map_err(|_| BAD)?;
    if !p.parent().is_some_and(Path::is_dir)
        || ensure_safe_regular_file(&p).map_err(|_| BAD)?.is_some() != present
    {
        return Err(BAD);
    }
    Ok(p)
}
fn read(p: &Path) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(p)
        .and_then(|f| f.take(LIMIT + 1).read_to_end(&mut data))
        .map_err(|_| BAD)?;
    if data.is_empty() || data.len() as u64 > LIMIT {
        return Err(BAD);
    }
    Ok(data)
}
pub fn artifact_folder(sha: &str) -> Result<String> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Missing expected SHA-256");
    }
    Ok(format!("SkyStrike-{}", sha[..16].to_ascii_lowercase()))
}
#[derive(Clone, Debug)]
pub struct Delivery {
    from: String,
    to: String,
    pub digest: String,
    pub size: usize,
}
impl Delivery {
    pub fn inspect(downloads: &Path, documents: &Path, from: &str, to: &str) -> Result<Self> {
        let src = path(downloads, from, true)?;
        let dest = path(documents, to, false)?;
        if !to.contains('/') {
            return Err(BAD);
        }
        let data = read(&src)?;
        let digest = sha256_hex(&data);
        let ext = dest
            .extension()
            .and_then(|x| x.to_str())
            .ok_or(BAD)?
            .to_ascii_lowercase();
        if from.contains('/') {
            if from != format!("{}/download.bin", artifact_folder(&digest)?) {
                return Err(BAD);
            }
        } else if src.extension() != dest.extension() {
            return Err(BAD);
        }
        // No programs, scripts, archives, shortcuts or executable configuration.
        match ext.as_str() {
            "txt" | "md" => {
                if std::str::from_utf8(&data).map_err(|_| BAD)?.contains('\0') {
                    return Err(BAD);
                }
            }
            "png" if data.starts_with(b"\x89PNG\r\n\x1a\n") => {}
            "jpg" | "jpeg"
                if data.starts_with(&[0xff, 0xd8, 0xff]) && data.ends_with(&[0xff, 0xd9]) => {}
            "json" | "build" => {
                use crate::ledger::json_codec::{JsonValue, parse_json_str};
                let value = parse_json_str(std::str::from_utf8(&data).map_err(|_| BAD)?)
                    .map_err(|_| BAD)?;
                if !matches!(value, JsonValue::Array(_) | JsonValue::Object(_)) {
                    return Err(BAD);
                }
            }
            _ => return Err(BAD),
        }
        Ok(Self {
            from: from.into(),
            to: to.into(),
            digest,
            size: data.len(),
        })
    }
    pub fn matches(&self, from: &str, to: &str) -> bool {
        self.from == from && self.to == to
    }
    pub fn publish(
        &self,
        downloads: &Path,
        documents: &Path,
        authorized: impl Fn() -> bool,
    ) -> Result<()> {
        if !authorized() {
            return Err("Cancelled");
        }
        let src = path(downloads, &self.from, true)?;
        let dest = path(documents, &self.to, false)?;
        let bytes = read(&src)?;
        if sha256_hex(&bytes) != self.digest {
            return Err("Source changed since review. Nothing copied.");
        }
        let stage = dest.with_file_name(format!(
            ".sky-{}-{}.partial",
            &self.digest[..16],
            std::process::id()
        ));
        let mut f = File::create_new(&stage).map_err(|_| BAD)?;
        let result = (|| {
            f.write_all(&bytes)
                .and_then(|_| f.sync_all())
                .map_err(|_| BAD)?;
            drop(f);
            if ensure_safe_regular_file(&stage).map_err(|_| BAD)?.is_none()
                || sha256_hex(&read(&stage)?) != self.digest
                || path(documents, &self.to, false)? != dest
                || !authorized()
            {
                return Err(BAD);
            }
            // Atomically publish without overwriting even a racing creator.
            fs::hard_link(&stage, &dest).map_err(|_| BAD)
        })();
        let cleanup = fs::remove_file(stage);
        result?;
        if cleanup.is_err()
            || path(documents, &self.to, true)? != dest
            || sha256_hex(&read(&dest)?) != self.digest
        {
            return Err("Copy may exist. Inspect the destination before retrying.");
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn documents_require_bound_content_new_destination_and_fresh_authority() {
        let root = std::env::temp_dir().join(format!(
            "data-review-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("target")).unwrap();
        let paths = ("item.json", "target/my file.json");
        let inspect = || Delivery::inspect(&root, &root, paths.0, paths.1);
        fs::write(root.join(paths.0), b"{}").unwrap();
        let d = inspect().unwrap();
        assert!(d.publish(&root, &root, || false).is_err());
        fs::write(root.join(paths.0), b"[]").unwrap();
        assert!(d.publish(&root, &root, || true).is_err());
        for to in [
            "../foo.json",
            "target/../x.json",
            "target/data.exe",
            "target/data.json:ads",
            "target/CON.json",
        ] {
            assert!(Delivery::inspect(&root, &root, paths.0, to).is_err());
        }
        let d = inspect().unwrap();
        d.publish(&root, &root, || true).unwrap();
        assert_eq!(fs::read(root.join(paths.1)).unwrap(), b"[]");
        assert!(inspect().is_err());
        assert!(d.publish(&root, &root, || true).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
