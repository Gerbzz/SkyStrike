//! Crash-safe atomic file replacement and flushing
//! (clean-room Rust port of `opensky/app/save-file.js`).
//!
//! Operating systems buffer newly written file data in memory, yet can make a
//! rename visible immediately. After a sudden power loss, a renamed file that
//! was never flushed can retain its final name while containing only zeros.
//! Every rename performed by [`save_file`] flushes the temporary file first.
//!
//! Some network filesystems do not support flushing (`EINVAL`, `ENOTSUP`,
//! `ENOSYS`, `EPERM`). On those drives, flush errors are ignored so saving
//! continues to work without blocking the user.
//!
//! Note: [`flush`], [`flush_file`], and [`save_file`] perform synchronous
//! `std::fs` I/O because `skystrike-core` does not depend on an async runtime.
//! Async callers should invoke them inside a blocking worker pool.

use std::collections::hash_map::RandomState;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Monotonic per-process counter mixed into temporary file suffixes so rapid
/// consecutive saves never produce the same candidate filename.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if `error` represents an unsupported flush operation that
/// should be ignored on network or virtual filesystems.
///
/// Mirrors OpenSky's `unsupported` set (`EINVAL`, `ENOTSUP`, `ENOSYS`, `EPERM`):
/// - `EINVAL` -> [`io::ErrorKind::InvalidInput`]
/// - `ENOTSUP` / `EOPNOTSUPP` / `ENOSYS` -> [`io::ErrorKind::Unsupported`]
/// - `EPERM` -> [`io::ErrorKind::PermissionDenied`] (excluding POSIX `EACCES`)
#[must_use]
pub fn is_unsupported_flush_error(error: &io::Error) -> bool {
    #[cfg(unix)]
    {
        // POSIX `EACCES` (13) is distinct from `EPERM` (1) and is not ignored.
        if error.raw_os_error() == Some(13) {
            return false;
        }
    }
    matches!(
        error.kind(),
        io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
    )
}

/// Converts unsupported flush errors into `Ok(())`, propagating all other I/O
/// errors (such as `EIO` or `ENOSPC`).
pub fn ignore_unsupported_flush(result: io::Result<()>) -> io::Result<()> {
    match result {
        Ok(()) => Ok(()),
        Err(err) if is_unsupported_flush_error(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

/// Flushes an already-open file handle to durable storage, ignoring
/// unsupported-flush errors from network filesystems.
pub fn flush_file(file: &File) -> io::Result<()> {
    ignore_unsupported_flush(file.sync_all())
}

/// Opens an existing file read-write (equivalent to Node's `"r+"`) and flushes
/// its contents to durable storage, ignoring unsupported-flush errors.
///
/// Opening with both read and write access matches OpenSky's `flush(file)` and
/// ensures `FlushFileBuffers` succeeds on Windows.
pub fn flush(file: impl AsRef<Path>) -> io::Result<()> {
    let handle = OpenOptions::new()
        .read(true)
        .write(true)
        .open(file.as_ref())?;
    flush_file(&handle)
}

/// Atomically replaces a small private file with `data`.
///
/// The replacement is written to a sibling temporary file `<file>.<uuid>` on
/// the same volume using exclusive creation (`create_new(true)`), flushed to
/// storage (ignoring unsupported-flush errors), closed before renaming, and
/// moved into place. If any step fails, the temporary file is removed and the
/// previous file at `file` remains intact.
///
/// On Unix platforms, the temporary file is created with mode `0o600` (owner
/// read/write only). On Windows, file visibility follows the parent
/// directory's ACL because `skystrike-core` avoids `unsafe` Win32 ACL calls.
pub fn save_file(file: impl AsRef<Path>, data: impl AsRef<[u8]>) -> io::Result<()> {
    save_file_with(
        file.as_ref(),
        data.as_ref(),
        &generate_uuid_v4(),
        |handle| handle.sync_all(),
        |from, to| fs::rename(from, to),
    )
}

/// Core implementation parameterized by temp suffix, sync function, and rename
/// function so unit tests can simulate power cuts and inject OS errors.
fn save_file_with<S, R>(
    file: &Path,
    data: &[u8],
    suffix: &str,
    mut sync_fn: S,
    mut rename_fn: R,
) -> io::Result<()>
where
    S: FnMut(&File) -> io::Result<()>,
    R: FnMut(&Path, &Path) -> io::Result<()>,
{
    let next = temp_path(file, suffix);
    let mut handle = open_private_new(&next)?;

    let write_and_sync = (|| -> io::Result<()> {
        handle.write_all(data)?;
        ignore_unsupported_flush(sync_fn(&handle))?;
        Ok(())
    })();

    // Close the handle before renaming or removing so Windows does not fail on
    // an open file descriptor.
    drop(handle);

    if let Err(err) = write_and_sync {
        let _ = remove_if_exists(&next);
        return Err(err);
    }

    if let Err(err) = rename_fn(&next, file) {
        let _ = remove_if_exists(&next);
        return Err(err);
    }

    Ok(())
}

/// Opens a brand-new temporary file exclusively (`O_CREAT | O_EXCL | O_WRONLY`),
/// restricting permissions to owner read/write (`0o600`) on Unix.
fn open_private_new(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Builds `<file>.<suffix>` without requiring UTF-8 paths.
fn temp_path(file: &Path, suffix: &str) -> PathBuf {
    let mut name = OsString::from(file.as_os_str());
    name.push(".");
    name.push(suffix);
    PathBuf::from(name)
}

/// Removes `path` if it exists, ignoring `NotFound` (`rmSync(..., { force: true })`).
fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

/// Generates a random RFC 4122 version-4 UUID string using only `std` entropy
/// (`RandomState`, which is seeded by the OS CSPRNG) mixed with timestamp, PID,
/// and a monotonic atomic counter.
fn generate_uuid_v4() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = u64::from(std::process::id());
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);

    let hi = mix_random_u64(nanos, pid, seq, 0);
    let lo = mix_random_u64(nanos, pid, seq, 1);

    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_ne_bytes());
    bytes[8..].copy_from_slice(&lo.to_ne_bytes());
    // Set UUID version 4 (0100) and RFC 4122 variant 1 (10).
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

fn mix_random_u64(nanos: u128, pid: u64, seq: u64, lane: u64) -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u128(nanos);
    hasher.write_u64(pid);
    hasher.write_u64(seq);
    hasher.write_u64(lane);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::rc::Rc;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("skystrike-save-file-{}", generate_uuid_v4()));
            fs::create_dir_all(&path).expect("create temp test directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn entries(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(&self.path)
                .expect("read temp dir")
                .map(|entry| {
                    entry
                        .expect("dir entry")
                        .file_name()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Simulates a filesystem whose unflushed writes turn to zeros on power loss.
    #[derive(Default)]
    struct PowerCutDisk {
        unsafe_files: HashSet<PathBuf>,
    }

    impl PowerCutDisk {
        fn mark_written(&mut self, path: &Path) {
            self.unsafe_files.insert(path.to_path_buf());
        }

        fn mark_synced(&mut self, path: &Path) {
            self.unsafe_files.remove(path);
        }

        fn mark_renamed(&mut self, from: &Path, to: &Path) {
            if self.unsafe_files.remove(from) {
                self.unsafe_files.insert(to.to_path_buf());
            } else {
                self.unsafe_files.remove(to);
            }
        }

        fn cut_power(&self) {
            for path in &self.unsafe_files {
                if let Ok(meta) = fs::metadata(path) {
                    fs::write(path, vec![0u8; meta.len() as usize]).expect("zero unflushed file");
                }
            }
        }
    }

    #[test]
    fn simulated_power_cut_wipes_unflushed_file() {
        let dir = TempDir::new();
        let target = dir.path().join("file");
        let staged = temp_path(&target, "new");
        let mut disk = PowerCutDisk::default();

        fs::write(&staged, b"data").expect("write staged");
        disk.mark_written(&staged);
        fs::rename(&staged, &target).expect("rename");
        disk.mark_renamed(&staged, &target);
        disk.cut_power();

        assert_eq!(fs::read(&target).expect("read target"), vec![0u8; 4]);
    }

    #[test]
    fn saved_file_survives_power_cut_right_after_save() {
        let dir = TempDir::new();
        let target = dir.path().join("preferences.json");
        let disk = Rc::new(RefCell::new(PowerCutDisk::default()));

        for (idx, text) in ["first", "second"].into_iter().enumerate() {
            let suffix = format!("step-{idx}");
            let staged = temp_path(&target, &suffix);
            disk.borrow_mut().mark_written(&staged);

            let disk_sync = Rc::clone(&disk);
            let staged_sync = staged.clone();
            let disk_rename = Rc::clone(&disk);
            save_file_with(
                &target,
                text.as_bytes(),
                &suffix,
                move |handle| {
                    handle.sync_all()?;
                    disk_sync.borrow_mut().mark_synced(&staged_sync);
                    Ok(())
                },
                move |from, to| {
                    fs::rename(from, to)?;
                    disk_rename.borrow_mut().mark_renamed(from, to);
                    Ok(())
                },
            )
            .expect("save_file_with");

            disk.borrow().cut_power();
            assert_eq!(fs::read_to_string(&target).expect("read"), text);
        }

        assert_eq!(dir.entries(), vec!["preferences.json"]);
    }

    #[test]
    fn save_file_replaces_existing_and_leaves_no_temp_files() {
        let dir = TempDir::new();
        let target = dir.path().join("settings.json");

        save_file(&target, "{\"step\":1}").expect("first save");
        assert_eq!(fs::read_to_string(&target).expect("read 1"), "{\"step\":1}");
        save_file(&target, b"{\"step\":2}").expect("second save");
        assert_eq!(fs::read_to_string(&target).expect("read 2"), "{\"step\":2}");
        assert_eq!(dir.entries(), vec!["settings.json"]);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&target)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn flush_succeeds_on_existing_file_and_errors_on_missing_file() {
        let dir = TempDir::new();
        let target = dir.path().join("model.gguf");
        let missing = dir.path().join("missing.gguf");

        fs::write(&target, b"weights").expect("write target");
        flush(&target).expect("flush existing file");
        assert_eq!(fs::read(&target).expect("read"), b"weights");

        let err = flush(&missing).expect_err("flush missing file should fail");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn failed_flush_keeps_old_file_unless_unsupported() {
        let dir = TempDir::new();
        let target = dir.path().join("preferences.json");
        fs::write(&target, b"old").expect("write old");

        for kind in [
            io::ErrorKind::Other,
            io::ErrorKind::StorageFull,
            io::ErrorKind::ReadOnlyFilesystem,
        ] {
            let err = save_file_with(
                &target,
                b"new",
                "fail-sync",
                |_| Err(io::Error::new(kind, "sync failed")),
                |from, to| fs::rename(from, to),
            )
            .expect_err("fatal flush error must propagate");
            assert_eq!(err.kind(), kind);
            assert_eq!(fs::read_to_string(&target).expect("read old"), "old");
            assert_eq!(dir.entries(), vec!["preferences.json"]);
        }

        for (label, kind) in [
            ("EINVAL", io::ErrorKind::InvalidInput),
            ("ENOTSUP", io::ErrorKind::Unsupported),
            ("EPERM", io::ErrorKind::PermissionDenied),
        ] {
            save_file_with(
                &target,
                label.as_bytes(),
                &format!("ignore-{label}"),
                |_| Err(io::Error::new(kind, label)),
                |from, to| fs::rename(from, to),
            )
            .expect("unsupported flush error must be ignored");
            assert_eq!(fs::read_to_string(&target).expect("read new"), label);
        }

        assert_eq!(dir.entries(), vec!["preferences.json"]);
    }

    #[test]
    fn failed_rename_cleans_up_temp_and_keeps_old_file() {
        let dir = TempDir::new();
        let target = dir.path().join("config.json");
        fs::write(&target, b"original").expect("write original");

        let err = save_file_with(
            &target,
            b"replacement",
            "fail-rename",
            |handle| handle.sync_all(),
            |_, _| Err(io::Error::new(io::ErrorKind::PermissionDenied, "locked")),
        )
        .expect_err("rename failure must propagate");

        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(fs::read_to_string(&target).expect("read"), "original");
        assert_eq!(dir.entries(), vec!["config.json"]);
    }

    #[test]
    fn existing_temp_file_is_not_clobbered_or_deleted_on_create_new_failure() {
        let dir = TempDir::new();
        let target = dir.path().join("config.json");
        let existing_temp = temp_path(&target, "collision");
        fs::write(&target, b"original").expect("write original");
        fs::write(&existing_temp, b"keep-me").expect("write colliding temp");

        let err = save_file_with(
            &target,
            b"new",
            "collision",
            |handle| handle.sync_all(),
            |from, to| fs::rename(from, to),
        )
        .expect_err("create_new must fail on existing temp path");

        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            fs::read_to_string(&target).expect("read target"),
            "original"
        );
        assert_eq!(
            fs::read_to_string(&existing_temp).expect("read colliding temp"),
            "keep-me"
        );
    }

    #[test]
    fn unsupported_flush_error_classification() {
        assert!(is_unsupported_flush_error(&io::Error::new(
            io::ErrorKind::InvalidInput,
            "EINVAL",
        )));
        assert!(is_unsupported_flush_error(&io::Error::new(
            io::ErrorKind::Unsupported,
            "ENOTSUP/ENOSYS",
        )));
        assert!(is_unsupported_flush_error(&io::Error::new(
            io::ErrorKind::PermissionDenied,
            "EPERM",
        )));

        assert!(!is_unsupported_flush_error(&io::Error::new(
            io::ErrorKind::StorageFull,
            "ENOSPC",
        )));
        assert!(!is_unsupported_flush_error(&io::Error::other("EIO",)));
        assert!(!is_unsupported_flush_error(&io::Error::new(
            io::ErrorKind::NotFound,
            "ENOENT",
        )));

        #[cfg(unix)]
        {
            assert!(is_unsupported_flush_error(&io::Error::from_raw_os_error(1))); // EPERM
            assert!(!is_unsupported_flush_error(&io::Error::from_raw_os_error(
                13
            ))); // EACCES
            assert!(!is_unsupported_flush_error(&io::Error::from_raw_os_error(
                5
            ))); // EIO
            assert!(!is_unsupported_flush_error(&io::Error::from_raw_os_error(
                28
            ))); // ENOSPC
            assert!(is_unsupported_flush_error(&io::Error::from_raw_os_error(
                22
            ))); // EINVAL
        }
    }

    #[test]
    fn uuid_v4_format_and_uniqueness() {
        let a = generate_uuid_v4();
        let b = generate_uuid_v4();
        assert_ne!(a, b);
        assert_eq!(a.len(), 36);
        let bytes = a.as_bytes();
        assert_eq!(bytes[8], b'-');
        assert_eq!(bytes[13], b'-');
        assert_eq!(bytes[14], b'4');
        assert_eq!(bytes[18], b'-');
        assert!(matches!(bytes[19], b'8' | b'9' | b'a' | b'b'));
        assert_eq!(bytes[23], b'-');
    }

    #[test]
    fn temp_path_appends_dot_suffix() {
        let p = Path::new("dir/preferences.json");
        assert_eq!(
            temp_path(p, "abc-123"),
            PathBuf::from("dir/preferences.json.abc-123")
        );
    }
}
