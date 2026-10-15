//! Crash-safe file replacement, and setting corrupt files aside. The only
//! code that renames files in a world directory; nothing in `save/` ever
//! deletes one (a test greps for it). See
//! `docs/design/phase5b-persistence-water.md` §6.
//!
//! `write_atomic(path)`: write `path.tmp` and sync it, rename `path` →
//! `path.bak` (one rolling backup), rename `path.tmp` → `path`, then sync
//! the directory. A crash at any point leaves either the old or the new file
//! at `path`, or (between the two renames) only `path.bak`, which
//! [`recover_backup`] puts back.
//!
//! [`Durability::Full`] syncs with `F_FULLFSYNC` on Apple targets (plain
//! fsync only reaches the drive's cache there): durable on return.
//! [`Durability::Ordered`] uses `F_BARRIERFSYNC`, which only orders the
//! temp file's data before the renames (so the replace stays atomic across
//! a power loss) without flushing the drive cache; the I/O thread writes a
//! batch of regions that way and makes the whole batch durable with one
//! [`full_sync`] before acknowledging it (two full flushes per region were
//! ~8 ms of a 7 ms average region write). Elsewhere both are `fsync`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Where to inject a failure in [`write_atomic`] (crash-safety tests).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FailPoint {
    None,
    /// After writing the temp file, before syncing it.
    AfterTmpWrite,
    /// After syncing the temp file.
    AfterTmpSync,
    /// After moving the old file to `.bak`, before the final rename.
    AfterBackup,
    /// After the final rename, before the directory sync.
    AfterRename,
}

/// `path` with `suffix` appended to its file name (`r.0.0.vxr` → `r.0.0.vxr.tmp`).
pub fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn injected(at: FailPoint, here: FailPoint) -> io::Result<()> {
    if at == here {
        Err(io::Error::other(format!("injected failure {here:?}")))
    } else {
        Ok(())
    }
}

/// How [`write_atomic`] syncs; see the module docs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Durability {
    /// Durable when the call returns.
    Full,
    /// Atomic, but durable only after a later [`full_sync`].
    Ordered,
}

/// `F_FULLFSYNC` / `F_BARRIERFSYNC` from `<sys/fcntl.h>`.
#[cfg(target_vendor = "apple")]
mod fcntl {
    pub const F_FULLFSYNC: i32 = 51;
    pub const F_BARRIERFSYNC: i32 = 85;
    unsafe extern "C" {
        pub fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
}

/// Syncs `f` per `d` (falls back to a full sync if the barrier is refused).
fn sync_file(f: &File, d: Durability) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    if d == Durability::Ordered {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid open descriptor and a command taking no argument.
        if unsafe { fcntl::fcntl(f.as_raw_fd(), fcntl::F_BARRIERFSYNC) } == 0 {
            return Ok(());
        }
    }
    let _ = d;
    // On Apple targets std's sync_all is fcntl(F_FULLFSYNC).
    f.sync_all()
}

/// Makes every earlier [`Durability::Ordered`] write in `dir`'s filesystem
/// durable: one drive-cache flush (`F_FULLFSYNC` on the directory).
pub fn full_sync(dir: &Path) -> io::Result<()> {
    let d = File::open(dir)?;
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid open descriptor and a command taking no argument.
        if unsafe { fcntl::fcntl(d.as_raw_fd(), fcntl::F_FULLFSYNC) } == 0 {
            return Ok(());
        }
    }
    d.sync_all()
}

/// Replaces `path` with `bytes` crash-safely and durably; the previous
/// version is kept as `path.bak`. Production callers pass
/// [`FailPoint::None`].
pub fn write_atomic(path: &Path, bytes: &[u8], fail: FailPoint) -> io::Result<()> {
    write_atomic_with(path, bytes, fail, Durability::Full)
}

/// [`write_atomic`] with a choice of [`Durability`].
pub fn write_atomic_with(
    path: &Path,
    bytes: &[u8],
    fail: FailPoint,
    durability: Durability,
) -> io::Result<()> {
    let tmp = with_suffix(path, ".tmp");
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;
    f.write_all(bytes)?;
    injected(fail, FailPoint::AfterTmpWrite)?;
    sync_file(&f, durability)?;
    drop(f);
    injected(fail, FailPoint::AfterTmpSync)?;
    if path.exists() {
        // Atomically replaces the previous backup: one rolling generation.
        fs::rename(path, with_suffix(path, ".bak"))?;
    }
    injected(fail, FailPoint::AfterBackup)?;
    fs::rename(&tmp, path)?;
    injected(fail, FailPoint::AfterRename)?;
    if let Some(dir) = path.parent()
        && let Err(e) = File::open(dir).and_then(|d| sync_file(&d, durability))
    {
        // Some filesystems refuse a directory fsync; the renames are done.
        log::debug!("directory sync of {} failed: {e}", dir.display());
    }
    Ok(())
}

/// If `path` is missing but `path.bak` exists (a crash between the two
/// renames of [`write_atomic`]), renames the backup back. Returns whether
/// it did.
pub fn recover_backup(path: &Path) -> io::Result<bool> {
    let bak = with_suffix(path, ".bak");
    if !path.exists() && bak.exists() {
        fs::rename(&bak, path)?;
        log::warn!(
            "{} was missing after an interrupted save; restored its backup",
            path.display()
        );
        return Ok(true);
    }
    Ok(false)
}

/// A free `path.corrupt-<ts>` name (`-1`, `-2`, … appended when taken), so
/// set-aside data is never overwritten.
fn corrupt_name(path: &Path) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let base = with_suffix(path, &format!(".corrupt-{ts}"));
    let mut p = base.clone();
    let mut k = 1;
    while p.exists() {
        p = with_suffix(&base, &format!("-{k}"));
        k += 1;
    }
    p
}

/// Moves a corrupt file out of the way (its columns regenerate). Returns
/// where it went.
pub fn rename_aside(path: &Path) -> io::Result<PathBuf> {
    let to = corrupt_name(path);
    fs::rename(path, &to)?;
    Ok(to)
}

/// Copies a file with one corrupt entry aside (the rest of it stays in
/// use). Returns where the copy went.
pub fn copy_aside(path: &Path) -> io::Result<PathBuf> {
    let to = corrupt_name(path);
    fs::copy(path, &to)?;
    Ok(to)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A fresh directory under the system temp dir (never the repo). Test
    /// directories are left behind for the OS to clean: nothing in `save/`
    /// deletes files.
    pub fn temp_dir(name: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!(
            "voxen-test-{name}-{}-{ns}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn read(p: &Path) -> Option<Vec<u8>> {
        fs::read(p).ok()
    }

    /// Every crash point leaves the state in the design's table, and after
    /// `recover_backup` the file is the old or the new version, never a mix.
    #[test]
    fn crash_points() {
        use FailPoint::*;
        for (fail, after_recover_is_new) in [
            (AfterTmpWrite, false),
            (AfterTmpSync, false),
            (AfterBackup, false),
            (AfterRename, true),
            (None, true),
        ] {
            let d = temp_dir("atomic");
            let p = d.join("r.0.0.vxr");
            write_atomic(&p, b"old version", FailPoint::None).unwrap();
            let r = write_atomic(&p, b"new version!", fail);
            assert_eq!(r.is_err(), fail != None, "{fail:?}");
            match fail {
                AfterBackup => {
                    assert_eq!(read(&p), Option::None, "missing between renames");
                    assert_eq!(read(&with_suffix(&p, ".bak")).unwrap(), b"old version");
                }
                AfterTmpWrite | AfterTmpSync => {
                    assert_eq!(read(&p).unwrap(), b"old version");
                    assert_eq!(read(&with_suffix(&p, ".tmp")).unwrap(), b"new version!");
                }
                _ => assert_eq!(read(&p).unwrap(), b"new version!"),
            }
            assert_eq!(recover_backup(&p).unwrap(), fail == AfterBackup);
            let want: &[u8] = if after_recover_is_new {
                b"new version!"
            } else {
                b"old version"
            };
            assert_eq!(read(&p).unwrap(), want, "{fail:?}");
            // The next save works from any of these states (a stale .tmp
            // is overwritten).
            write_atomic(&p, b"third", FailPoint::None).unwrap();
            assert_eq!(read(&p).unwrap(), b"third");
            assert!(read(&with_suffix(&p, ".bak")).is_some());
        }
    }

    /// The ordered mode keeps the same file states (only the sync differs),
    /// and the batch flush works on a directory.
    #[test]
    fn ordered_writes() {
        let d = temp_dir("atomic-ordered");
        let p = d.join("r.0.0.vxr");
        write_atomic_with(&p, b"a", FailPoint::None, Durability::Ordered).unwrap();
        write_atomic_with(&p, b"b", FailPoint::None, Durability::Ordered).unwrap();
        full_sync(&d).unwrap();
        assert_eq!(read(&p).unwrap(), b"b");
        assert_eq!(read(&with_suffix(&p, ".bak")).unwrap(), b"a");
    }

    #[test]
    fn first_write_has_no_backup() {
        let d = temp_dir("atomic-first");
        let p = d.join("world.meta");
        write_atomic(&p, b"a", FailPoint::None).unwrap();
        assert!(!with_suffix(&p, ".bak").exists());
        assert!(!recover_backup(&p).unwrap());
        write_atomic(&p, b"b", FailPoint::None).unwrap();
        assert_eq!(read(&with_suffix(&p, ".bak")).unwrap(), b"a");
    }

    /// Set-aside files never overwrite each other.
    #[test]
    fn aside_names_are_unique() {
        let d = temp_dir("aside");
        let p = d.join("r.1.1.vxr");
        let mut seen = Vec::new();
        for k in 0..3u8 {
            fs::write(&p, [k]).unwrap();
            let to = if k == 1 {
                copy_aside(&p).unwrap()
            } else {
                rename_aside(&p).unwrap()
            };
            assert!(!seen.contains(&to), "{to:?}");
            assert_eq!(read(&to).unwrap(), [k]);
            seen.push(to);
        }
        for (k, s) in seen.iter().enumerate() {
            assert_eq!(read(s).unwrap(), [k as u8], "never overwritten");
        }
        assert!(!p.exists(), "renamed away");
    }

    /// The never-delete rule, enforced in code: nothing under `src/save/`
    /// calls the std file-removal functions.
    #[test]
    fn save_code_never_deletes() {
        let needles = [concat!("remove", "_file"), concat!("remove", "_dir")];
        for (name, src) in [
            ("mod.rs", include_str!("mod.rs")),
            ("atomic.rs", include_str!("atomic.rs")),
            ("codec.rs", include_str!("codec.rs")),
            ("region.rs", include_str!("region.rs")),
            ("meta.rs", include_str!("meta.rs")),
            ("io.rs", include_str!("io.rs")),
            ("store.rs", include_str!("store.rs")),
        ] {
            for n in needles {
                assert!(!src.contains(n), "src/save/{name} calls {n}");
            }
        }
    }
}
