//! The I/O thread (`voxen-io`): every file read and write of a world, region
//! parsing and serialization, lz4, CRCs and column encoding run here, so the
//! frame thread never touches the disk during a frame. Requests arrive over
//! an `mpsc` channel (`send` never blocks); results go into a
//! `Mutex<Vec<IoDone>>` the frame thread only `try_lock`s. See
//! `docs/design/phase5b-persistence-water.md` §8.
//!
//! Each wake-up drains every queued request and serves loads first. Saves
//! are held per region for [`SAVE_COALESCE`] after the region's first
//! queued save (a flush or shutdown writes at once), so a player streaming
//! through built-up land rewrites each region once per window instead of
//! once per column: a region write is the whole file, crash-safely. Due
//! regions are written one at a time ([`Durability::Ordered`]), serving
//! newly queued loads between them; one drive-cache flush then makes the
//! pass durable and only then are its saves acknowledged. Then the
//! metadata, then flushes are answered. Held saves are safe to read
//! back: the store keeps each in memory until acknowledged.
//!
//! A region file that exists but can't be read (permissions, I/O errors)
//! is never written this session: an empty table would replace every
//! column stored in it. Its saves fail (and stay in memory, `Unsaved`), its
//! loads answer [`LoadError::Unreadable`].

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rustc_hash::{FxHashMap, FxHashSet};

use super::atomic::{
    Durability, FailPoint, copy_aside, full_sync, write_atomic, write_atomic_with,
};
use super::codec::{compress, decode_column, decompress, encode_column};
use super::recover_region;
use super::region::{Entry, RegionFile, RegionPos, parse_region, serialize_region};
use crate::chunk::{Chunk, ColumnPos};
use crate::world::COLUMN_CHUNKS;

/// The chunks of one column.
pub type Chunks = [Arc<Chunk>; COLUMN_CHUNKS];

/// Regions kept parsed in memory (and at most this many payload bytes).
const CACHE_REGIONS: usize = 64;
const CACHE_BYTES: usize = 64 << 20;

/// How long a region's saves are held to be written together (at most one
/// region rewrite per region per window, see the module docs). Also the
/// extra data a crash can lose beyond the autosave interval.
pub const SAVE_COALESCE: Duration = Duration::from_secs(5);

pub enum IoRequest {
    Load {
        col: ColumnPos,
        ticket: u64,
    },
    Save {
        col: ColumnPos,
        seq: u64,
        tick: u64,
        chunks: Chunks,
    },
    /// The text of `world.meta`.
    Meta(String),
    Flush(u64),
    Shutdown,
}

/// Why a stored column couldn't be loaded; either way it is regenerated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// No such entry (a stale index; shouldn't happen).
    Missing,
    /// The region file couldn't be read this session; the stored copy is
    /// untouched and stays indexed.
    Unreadable(String),
    /// The stored copy is corrupt (and was set aside).
    Corrupt(String),
}

pub enum IoDone {
    Loaded {
        col: ColumnPos,
        ticket: u64,
        result: Result<Chunks, LoadError>,
        /// Read + decompress + decode time.
        micros: u32,
    },
    /// The column's write with this sequence number is durable.
    Saved {
        col: ColumnPos,
        seq: u64,
    },
    SaveFailed {
        col: ColumnPos,
        seq: u64,
        err: String,
    },
    MetaFailed(String),
    Flushed(u64),
    /// One region written (bench): encode µs total, serialize + atomic write
    /// µs, file bytes.
    RegionWritten {
        encode_us: u32,
        write_us: u32,
        bytes: u32,
    },
}

/// What the frame thread and the I/O thread share.
struct Shared {
    done: Mutex<Vec<IoDone>>,
    cond: Condvar,
    /// Tests: hold the thread before its next batch.
    paused: Mutex<bool>,
    pause_cond: Condvar,
    /// Tests: fail every region write (before the rename).
    fail_writes: AtomicBool,
    /// [`SAVE_COALESCE`]; tests shorten it.
    coalesce: Mutex<Duration>,
}

/// Handle to the I/O thread. Dropping it processes everything queued, then
/// joins the thread; then the world's lock is released.
pub struct SaveIo {
    tx: Sender<IoRequest>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    next_flush: u64,
    /// The world directory's `session.lock`, held while this lives.
    _lock: Option<File>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum FlushError {
    Timeout,
}

impl SaveIo {
    /// Starts the I/O thread for world directory `root` (regions in
    /// `root/region`), holding `lock` until dropped. `unreadable`: regions
    /// the open-time scan couldn't read (never written this session).
    pub fn start(
        root: PathBuf,
        lock: Option<File>,
        unreadable: FxHashMap<RegionPos, String>,
    ) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared {
            done: Mutex::new(Vec::new()),
            cond: Condvar::new(),
            paused: Mutex::new(false),
            pause_cond: Condvar::new(),
            fail_writes: AtomicBool::new(false),
            coalesce: Mutex::new(SAVE_COALESCE),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("voxen-io".into())
            .spawn(move || {
                crate::qos::set_io_thread_qos();
                let mut t = IoThread::new(root, s);
                t.unreadable = unreadable;
                t.run(rx);
            })?;
        Ok(Self {
            tx,
            shared,
            thread: Some(thread),
            next_flush: 1,
            _lock: lock,
        })
    }

    /// Queues a request; never blocks.
    pub fn send(&self, r: IoRequest) {
        if self.tx.send(r).is_err() {
            log::error!("the I/O thread is gone; a save or load was dropped");
        }
    }

    /// Moves finished results into `out` if the lock is free (never waits).
    pub fn poll(&self, out: &mut Vec<IoDone>) {
        if let Ok(mut d) = self.shared.done.try_lock() {
            out.append(&mut d);
        }
    }

    /// Waits up to `timeout` for any result (headless settle only).
    pub fn wait(&self, timeout: Duration) {
        let d = self.shared.done.lock().unwrap_or_else(|e| e.into_inner());
        if d.is_empty() {
            let _ = self.shared.cond.wait_timeout(d, timeout);
        }
    }

    /// Blocks until everything queued before this call is done (durable or
    /// failed), or `timeout` passes. Other results stay queued for `poll`.
    pub fn flush_blocking(&mut self, timeout: Duration) -> Result<(), FlushError> {
        let token = self.next_flush;
        self.next_flush += 1;
        self.send(IoRequest::Flush(token));
        let deadline = Instant::now() + timeout;
        let mut d = self.shared.done.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(i) = d
                .iter()
                .position(|x| matches!(x, IoDone::Flushed(t) if *t == token))
            {
                d.remove(i);
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(FlushError::Timeout);
            }
            d = self
                .shared
                .cond
                .wait_timeout(d, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// Tests: stops the thread before its next batch until resumed.
    #[cfg(test)]
    pub fn set_paused(&self, on: bool) {
        *self.shared.paused.lock().unwrap() = on;
        self.shared.pause_cond.notify_all();
    }

    /// Tests: makes every region write fail.
    #[cfg(test)]
    pub fn set_fail_writes(&self, on: bool) {
        self.shared.fail_writes.store(on, Ordering::Relaxed);
    }

    /// Tests: how long saves are held (applies from the next request).
    #[cfg(test)]
    pub fn set_coalesce(&self, d: Duration) {
        *self.shared.coalesce.lock().unwrap() = d;
    }
}

impl Drop for SaveIo {
    fn drop(&mut self) {
        *self.shared.paused.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.shared.pause_cond.notify_all();
        let _ = self.tx.send(IoRequest::Shutdown);
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            log::error!("the I/O thread panicked");
        }
    }
}

/// A pending region write: per column index (seq, superseded seqs, tick,
/// chunks). The newest save of a column wins; the ones it replaced are
/// acknowledged with it.
type RegionSaves = BTreeMap<u16, (u64, Vec<u64>, u64, Chunks)>;

#[derive(Default)]
struct Batch {
    loads: VecDeque<(ColumnPos, u64)>,
    /// Held saves per region, with when the region's first one arrived.
    saves: BTreeMap<RegionPos, (Instant, RegionSaves)>,
    meta: Option<String>,
    flushes: Vec<u64>,
    shutdown: bool,
}

impl Batch {
    fn add(&mut self, r: IoRequest) {
        match r {
            IoRequest::Load { col, ticket } => self.loads.push_back((col, ticket)),
            IoRequest::Save {
                col,
                seq,
                tick,
                chunks,
            } => {
                let (_, region) = self
                    .saves
                    .entry(RegionPos::of(col))
                    .or_insert_with(|| (Instant::now(), RegionSaves::new()));
                let idx = RegionPos::index(col);
                match region.get_mut(&idx) {
                    Some(e) => {
                        e.1.push(e.0);
                        e.0 = seq;
                        e.2 = tick;
                        e.3 = chunks;
                    }
                    None => {
                        region.insert(idx, (seq, Vec::new(), tick, chunks));
                    }
                }
            }
            IoRequest::Meta(m) => self.meta = Some(m),
            IoRequest::Flush(t) => self.flushes.push(t),
            IoRequest::Shutdown => self.shutdown = true,
        }
    }

    /// When the oldest held region is due.
    fn due_at(&self, hold: Duration) -> Option<Instant> {
        self.saves.values().map(|(t, _)| *t + hold).min()
    }

    /// The next region to write: any (`all`: a flush or shutdown), or the
    /// first one held at least `hold`.
    fn take_due(&mut self, all: bool, hold: Duration) -> Option<(RegionPos, RegionSaves)> {
        let now = Instant::now();
        let r = *self
            .saves
            .iter()
            .find(|(_, (t, _))| all || now >= *t + hold)?
            .0;
        self.saves.remove(&r).map(|(_, s)| (r, s))
    }
}

struct IoThread {
    root: PathBuf,
    regions: PathBuf,
    shared: Arc<Shared>,
    cache: FxHashMap<RegionPos, (RegionFile, u64)>,
    clock: u64,
    /// Regions renamed aside this session (their columns are corrupt).
    set_aside: FxHashSet<RegionPos>,
    /// Regions already copied aside for a bad entry this session.
    copied: FxHashSet<RegionPos>,
    /// Columns whose entry was dropped as corrupt.
    bad: FxHashSet<ColumnPos>,
    /// Regions whose file exists but couldn't be read, with the error:
    /// never written this session.
    unreadable: FxHashMap<RegionPos, String>,
    /// Saves written this pass, acknowledged after its drive-cache flush.
    acks: Vec<(ColumnPos, u64)>,
}

impl IoThread {
    fn new(root: PathBuf, shared: Arc<Shared>) -> Self {
        Self {
            regions: root.join("region"),
            root,
            shared,
            cache: FxHashMap::default(),
            clock: 0,
            set_aside: FxHashSet::default(),
            copied: FxHashSet::default(),
            bad: FxHashSet::default(),
            unreadable: FxHashMap::default(),
            acks: Vec::new(),
        }
    }

    fn push(&self, d: IoDone) {
        self.shared
            .done
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(d);
        self.shared.cond.notify_all();
    }

    fn run(mut self, rx: Receiver<IoRequest>) {
        let mut batch = Batch::default();
        loop {
            let hold = *self
                .shared
                .coalesce
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Wait for a request, or until the oldest held region is due.
            let got = match batch.due_at(hold) {
                None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(at) => rx.recv_timeout(at.saturating_duration_since(Instant::now())),
            };
            match got {
                Ok(r) => batch.add(r),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => batch.shutdown = true,
            }
            {
                let mut p = self.shared.paused.lock().unwrap_or_else(|e| e.into_inner());
                while *p {
                    p = self
                        .shared
                        .pause_cond
                        .wait(p)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            while let Ok(r) = rx.try_recv() {
                batch.add(r);
            }
            loop {
                while let Some((col, ticket)) = batch.loads.pop_front() {
                    self.load(col, ticket);
                }
                let all = batch.shutdown || !batch.flushes.is_empty();
                let Some((region, saves)) = batch.take_due(all, hold) else {
                    break;
                };
                self.save_region(region, saves);
                // New loads (a streaming player) go before the next region.
                while let Ok(r) = rx.try_recv() {
                    batch.add(r);
                }
            }
            self.ack_pass();
            if let Some(m) = batch.meta.take()
                && let Err(e) =
                    write_atomic(&self.root.join("world.meta"), m.as_bytes(), FailPoint::None)
            {
                log::error!("writing world.meta failed: {e}");
                self.push(IoDone::MetaFailed(e.to_string()));
            }
            for t in batch.flushes.drain(..) {
                self.push(IoDone::Flushed(t));
            }
            if batch.shutdown {
                break;
            }
        }
    }

    /// Makes this pass's region writes durable (one drive-cache flush) and
    /// acknowledges their saves; if the flush fails they are reported
    /// failed, so the store keeps and retries them.
    fn ack_pass(&mut self) {
        if self.acks.is_empty() {
            return;
        }
        let acks = std::mem::take(&mut self.acks);
        match full_sync(&self.regions) {
            Ok(()) => {
                for (col, seq) in acks {
                    self.push(IoDone::Saved { col, seq });
                }
            }
            Err(e) => {
                log::error!("flushing region writes to disk failed: {e}");
                for (col, seq) in acks {
                    self.push(IoDone::SaveFailed {
                        col,
                        seq,
                        err: format!("flushing to disk failed: {e}"),
                    });
                }
            }
        }
    }

    fn path(&self, r: RegionPos) -> PathBuf {
        self.regions.join(r.file_name())
    }

    /// The parsed region, read from disk on a cache miss. A file whose
    /// header or table is bad is set aside (its backup restored if valid,
    /// else its columns regenerate); one with bad entries is copied aside
    /// once and those entries dropped. `Err`: the region is unreadable this
    /// session and must not be written.
    fn region(&mut self, r: RegionPos) -> Result<&mut RegionFile, String> {
        if let Some(e) = self.unreadable.get(&r) {
            return Err(e.clone());
        }
        self.clock += 1;
        if !self.cache.contains_key(&r) {
            let file = match self.read_region(r) {
                Ok(f) => f,
                Err(e) => {
                    log::error!(
                        "{e}; its stored columns can't load, and it won't be written this session"
                    );
                    self.unreadable.insert(r, e.clone());
                    return Err(e);
                }
            };
            self.evict();
            self.cache.insert(r, (file, 0));
        }
        let e = self.cache.get_mut(&r).expect("inserted above");
        e.1 = self.clock;
        Ok(&mut e.0)
    }

    fn read_region(&mut self, r: RegionPos) -> Result<RegionFile, String> {
        let path = self.path(r);
        let mut bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(RegionFile::default());
            }
            // Never "empty": the next write would replace every column in it.
            Err(e) => return Err(format!("reading {}: {e}", path.display())),
        };
        let mut parsed = parse_region(r, &bytes);
        if let Err(err) = parsed {
            match recover_region(r, &path, err)? {
                Some(b) => {
                    bytes = b;
                    parsed = parse_region(r, &bytes);
                }
                None => {
                    self.set_aside.insert(r);
                    return Ok(RegionFile::default());
                }
            }
        }
        match parsed {
            Ok((file, bad)) => {
                if !bad.is_empty() {
                    self.keep_copy(r, &path);
                    for idx in bad {
                        let col = r.column(idx);
                        log::warn!(
                            "region {}: column {:?} failed its checksum; it will regenerate",
                            r.file_name(),
                            col.0
                        );
                        self.bad.insert(col);
                    }
                }
                Ok(file)
            }
            // The restored backup passed the same header checks.
            Err(err) => Err(format!(
                "region {}: {err} after restoring its backup",
                r.file_name()
            )),
        }
    }

    /// Copies a region with a bad entry aside, once per session, before the
    /// entry is dropped from the next rewrite.
    fn keep_copy(&mut self, r: RegionPos, path: &Path) {
        if self.copied.insert(r) {
            match copy_aside(path) {
                Ok(to) => log::warn!(
                    "region {}: corrupt entry kept in {}",
                    r.file_name(),
                    to.display()
                ),
                Err(e) => log::error!("region {}: copying aside failed: {e}", r.file_name()),
            }
        }
    }

    fn evict(&mut self) {
        while self.cache.len() >= CACHE_REGIONS
            || self
                .cache
                .values()
                .map(|(f, _)| f.payload_bytes())
                .sum::<usize>()
                > CACHE_BYTES
        {
            let Some(&oldest) = self
                .cache
                .iter()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| k)
            else {
                break;
            };
            self.cache.remove(&oldest);
        }
    }

    fn load(&mut self, col: ColumnPos, ticket: u64) {
        let t = Instant::now();
        let r = RegionPos::of(col);
        let idx = RegionPos::index(col);
        let entry = self.region(r).map(|f| f.entries.get(&idx).cloned());
        let result = match entry {
            Err(e) => Err(LoadError::Unreadable(e)),
            Ok(None) if self.set_aside.contains(&r) || self.bad.contains(&col) => {
                Err(LoadError::Corrupt("its region entry was corrupt".into()))
            }
            Ok(None) => Err(LoadError::Missing),
            Ok(Some(e)) => decompress(e.codec, &e.data, e.raw_len as usize)
                .and_then(|raw| decode_column(&raw))
                .map_err(|err| {
                    log::warn!(
                        "region {}: column {:?} doesn't decode ({err}); it will regenerate",
                        r.file_name(),
                        col.0
                    );
                    let path = self.path(r);
                    self.keep_copy(r, &path);
                    if let Ok(f) = self.region(r) {
                        f.entries.remove(&idx);
                    }
                    self.bad.insert(col);
                    LoadError::Corrupt(err.to_string())
                }),
        };
        self.push(IoDone::Loaded {
            col,
            ticket,
            result,
            micros: t.elapsed().as_micros().min(u32::MAX as u128) as u32,
        });
    }

    fn save_region(&mut self, r: RegionPos, saves: RegionSaves) {
        if let Err(e) = self.region(r) {
            let err = format!("not writing region {}: {e}", r.file_name());
            log::error!("{err}");
            self.fail_saves(r, &saves, &err);
            return;
        }
        let t = Instant::now();
        let mut raw = Vec::new();
        let mut entries = Vec::with_capacity(saves.len());
        for (&idx, (_, _, tick, chunks)) in &saves {
            raw.clear();
            encode_column(chunks, &mut raw);
            let (codec, data) = compress(&raw);
            entries.push((idx, Entry::new(codec, raw.len() as u32, *tick, data)));
        }
        let encode_us = t.elapsed().as_micros() as u32;
        let t = Instant::now();
        let file = self.region(r).expect("checked above (cached)");
        for (idx, e) in entries {
            file.entries.insert(idx, e);
        }
        let bytes = serialize_region(r, file);
        let fail = if self.shared.fail_writes.load(Ordering::Relaxed) {
            FailPoint::AfterTmpSync
        } else {
            FailPoint::None
        };
        let result = std::fs::create_dir_all(&self.regions)
            .and_then(|_| write_atomic_with(&self.path(r), &bytes, fail, Durability::Ordered));
        let write_us = t.elapsed().as_micros() as u32;
        match result {
            Ok(()) => {
                for (&idx, (seq, older, _, _)) in &saves {
                    let col = r.column(idx);
                    self.bad.remove(&col);
                    for &s in older.iter().chain([seq]) {
                        self.acks.push((col, s));
                    }
                }
                self.push(IoDone::RegionWritten {
                    encode_us,
                    write_us,
                    bytes: bytes.len() as u32,
                });
            }
            Err(e) => {
                log::error!("writing region {} failed: {e}", r.file_name());
                // The cached copy holds unwritten entries: reread the
                // durable file next time.
                self.cache.remove(&r);
                self.fail_saves(r, &saves, &e.to_string());
            }
        }
    }

    fn fail_saves(&self, r: RegionPos, saves: &RegionSaves, err: &str) {
        for (&idx, (seq, older, _, _)) in saves {
            let col = r.column(idx);
            for &s in older.iter().chain([seq]) {
                self.push(IoDone::SaveFailed {
                    col,
                    seq: s,
                    err: err.to_string(),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::save::atomic::tests::temp_dir;

    fn chunks(b: Block) -> Chunks {
        std::array::from_fn(|_| Arc::new(Chunk::uniform(b)))
    }

    fn take(io: &SaveIo) -> Vec<IoDone> {
        let mut out = Vec::new();
        io.wait(Duration::from_millis(1));
        io.poll(&mut out);
        out
    }

    /// Saves to one region within the hold window become one region write,
    /// acknowledged together; nothing is written or acknowledged before the
    /// window ends (unless flushed).
    #[test]
    fn saves_coalesce_per_region() {
        let d = temp_dir("coalesce");
        let io = SaveIo::start(d.clone(), None, FxHashMap::default()).unwrap();
        io.set_coalesce(Duration::from_millis(400));
        let path = d.join("region").join(RegionPos(0, 0).file_name());
        for (k, x) in [1, 2, 3].into_iter().enumerate() {
            io.send(IoRequest::Save {
                col: ColumnPos::new(x, 0),
                seq: k as u64 + 1,
                tick: 0,
                chunks: chunks(Block::Stone),
            });
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(take(&io).is_empty(), "held");
        assert!(!path.exists());
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut done = Vec::new();
        while done.len() < 4 && Instant::now() < deadline {
            done.extend(take(&io));
        }
        let saved = done
            .iter()
            .filter(|d| matches!(d, IoDone::Saved { .. }))
            .count();
        let writes = done
            .iter()
            .filter(|d| matches!(d, IoDone::RegionWritten { .. }))
            .count();
        assert_eq!((saved, writes), (3, 1));
        assert!(path.exists());
        assert!(
            !crate::save::atomic::with_suffix(&path, ".bak").exists(),
            "one write"
        );
    }

    /// A flush writes held saves at once.
    #[test]
    fn flush_writes_held_saves() {
        let d = temp_dir("coalesce-flush");
        let mut io = SaveIo::start(d.clone(), None, FxHashMap::default()).unwrap();
        io.set_coalesce(Duration::from_secs(3600));
        io.send(IoRequest::Save {
            col: ColumnPos::new(-1, 5),
            seq: 1,
            tick: 0,
            chunks: chunks(Block::Log),
        });
        io.flush_blocking(Duration::from_secs(10)).unwrap();
        let done = take(&io);
        assert!(
            done.iter()
                .any(|d| matches!(d, IoDone::Saved { seq: 1, .. })),
            "acknowledged by the flush"
        );
    }

    /// A region listed unreadable at open is never written: its saves fail.
    #[test]
    fn unreadable_region_saves_fail() {
        let d = temp_dir("unreadable-io");
        let r = RegionPos(0, 0);
        let mut bad = FxHashMap::default();
        bad.insert(r, "reading r.0.0.vxr: denied".to_string());
        let mut io = SaveIo::start(d.clone(), None, bad).unwrap();
        io.send(IoRequest::Save {
            col: ColumnPos::new(1, 1),
            seq: 1,
            tick: 0,
            chunks: chunks(Block::Log),
        });
        io.send(IoRequest::Load {
            col: ColumnPos::new(2, 2),
            ticket: 9,
        });
        io.flush_blocking(Duration::from_secs(10)).unwrap();
        let done = take(&io);
        assert!(
            done.iter()
                .any(|d| matches!(d, IoDone::SaveFailed { seq: 1, .. }))
        );
        assert!(done.iter().any(|d| matches!(
            d,
            IoDone::Loaded {
                ticket: 9,
                result: Err(LoadError::Unreadable(_)),
                ..
            }
        )));
        assert!(!d.join("region").join(r.file_name()).exists());
    }
}
