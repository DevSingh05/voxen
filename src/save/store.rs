//! The modified-column store: where an edited column's chunks go when it
//! unloads, and where the streamer looks before generating a column. In
//! memory only without `--world` (Phase 4 behaviour); with a world, an
//! on-disk index and the I/O thread sit behind it. GPU-free; used by
//! `stream.rs`. See `docs/design/phase5b-persistence-water.md` §7.
//!
//! Lookup order: memory, then disk, then generation. Every save keeps its
//! snapshot in memory until the write is acknowledged, so a column unloaded
//! (or autosaved) and wanted again before its write lands comes back from
//! memory: read-your-writes with no races. The rule in one line: **an entry
//! leaves memory when its column is inserted (`Unsaved`) or when its write
//! is acknowledged (`InFlight`), never earlier.**

use std::time::Duration;

use rustc_hash::{FxHashMap, FxHashSet};

use super::io::{Chunks, FlushError, IoDone, IoRequest, LoadError, SaveIo};
use crate::chunk::ColumnPos;

/// Disk loads outstanding at once; more wait for the next frame's scan.
pub const IO_LOAD_CAP: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemState {
    /// No durable copy exists (no `--world`, or its write failed): restoring
    /// makes the column `unsaved`.
    Unsaved,
    /// A write with this sequence number is queued or running.
    InFlight(u64),
}

struct MemEntry {
    chunks: Chunks,
    state: MemState,
}

/// Where a wanted column comes from.
pub enum Lookup {
    /// Restore now. `clean`: a write of exactly these chunks is in flight.
    Memory {
        chunks: Chunks,
        clean: bool,
    },
    /// Ask the I/O thread.
    Disk,
    Generate,
}

pub struct ColumnStore {
    mem: FxHashMap<ColumnPos, MemEntry>,
    on_disk: FxHashSet<ColumnPos>,
    io: Option<SaveIo>,
    next_seq: u64,
    loads_in_flight: usize,
}

impl ColumnStore {
    /// No `--world`: memory only (today's behaviour).
    pub fn memory() -> Self {
        Self {
            mem: FxHashMap::default(),
            on_disk: FxHashSet::default(),
            io: None,
            next_seq: 1,
            loads_in_flight: 0,
        }
    }

    /// A world on disk: `on_disk` is the open-time index of stored columns.
    pub fn disk(io: SaveIo, on_disk: FxHashSet<ColumnPos>) -> Self {
        Self {
            io: Some(io),
            on_disk,
            ..Self::memory()
        }
    }

    pub fn has_io(&self) -> bool {
        self.io.is_some()
    }

    #[cfg(test)]
    pub fn io(&self) -> Option<&SaveIo> {
        self.io.as_ref()
    }

    /// A disk load may be started now (under [`IO_LOAD_CAP`]).
    pub fn can_load(&self) -> bool {
        self.loads_in_flight < IO_LOAD_CAP
    }

    pub fn loads_in_flight(&self) -> usize {
        self.loads_in_flight
    }

    /// Columns in the on-disk index.
    pub fn stored_on_disk(&self) -> usize {
        self.on_disk.len()
    }

    /// Whether `col` has a stored copy (memory or disk index).
    #[cfg(test)]
    pub fn contains(&self, col: ColumnPos) -> bool {
        self.mem.contains_key(&col) || self.on_disk.contains(&col)
    }

    pub fn lookup(&self, col: ColumnPos) -> Lookup {
        if let Some(e) = self.mem.get(&col) {
            return Lookup::Memory {
                chunks: e.chunks.clone(),
                clean: matches!(e.state, MemState::InFlight(_)),
            };
        }
        if self.on_disk.contains(&col) {
            Lookup::Disk
        } else {
            Lookup::Generate
        }
    }

    /// Asks the I/O thread for a stored column; the answer comes back
    /// through [`Self::poll`] with `ticket`.
    pub fn load(&mut self, col: ColumnPos, ticket: u64) {
        if let Some(io) = &self.io {
            self.loads_in_flight += 1;
            io.send(IoRequest::Load { col, ticket });
        }
    }

    /// The column was inserted from memory: an `Unsaved` entry is now owned
    /// by the loaded column, which must be flagged `unsaved` (returns true);
    /// an `InFlight` one stays until its write is acknowledged. Decided
    /// here, at insert time, not at lookup: a write that failed in between
    /// turned a clean entry `Unsaved`.
    #[must_use]
    pub fn restored(&mut self, col: ColumnPos) -> bool {
        if self
            .mem
            .get(&col)
            .is_some_and(|e| e.state == MemState::Unsaved)
        {
            self.mem.remove(&col);
            return true;
        }
        false
    }

    /// Keeps `chunks` until they are durable; with a world, sends them to
    /// the I/O thread.
    pub fn store(&mut self, col: ColumnPos, chunks: Chunks, tick: u64) {
        let state = match &self.io {
            Some(io) => {
                let seq = self.next_seq;
                self.next_seq += 1;
                io.send(IoRequest::Save {
                    col,
                    seq,
                    tick,
                    chunks: chunks.clone(),
                });
                MemState::InFlight(seq)
            }
            None => MemState::Unsaved,
        };
        self.mem.insert(col, MemEntry { chunks, state });
    }

    /// Re-sends entries whose write failed (with a world).
    pub fn retry_unsaved(&mut self, tick: u64) {
        let Some(io) = &self.io else {
            return;
        };
        let mut cols: Vec<ColumnPos> = self
            .mem
            .iter()
            .filter(|(_, e)| e.state == MemState::Unsaved)
            .map(|(c, _)| *c)
            .collect();
        cols.sort_unstable();
        for col in cols {
            let e = self.mem.get_mut(&col).expect("listed above");
            let seq = self.next_seq;
            self.next_seq += 1;
            io.send(IoRequest::Save {
                col,
                seq,
                tick,
                chunks: e.chunks.clone(),
            });
            e.state = MemState::InFlight(seq);
        }
    }

    /// Takes finished I/O results (never blocks). The caller handles each
    /// with the methods below.
    pub fn poll(&mut self, out: &mut Vec<IoDone>) {
        if let Some(io) = &self.io {
            io.poll(out);
        }
    }

    /// A load result arrived (whatever it was).
    pub fn load_done(&mut self, col: ColumnPos, result: Result<(), &LoadError>) {
        self.loads_in_flight = self.loads_in_flight.saturating_sub(1);
        if let Err(LoadError::Corrupt(_)) = result {
            // Regenerated from now on (the corrupt copy was set aside). A
            // missing or unreadable one stays indexed: its stored copy may
            // still be there.
            self.on_disk.remove(&col);
        }
    }

    /// Write `seq` of `col` is durable.
    pub fn saved(&mut self, col: ColumnPos, seq: u64) {
        if self
            .mem
            .get(&col)
            .is_some_and(|e| e.state == MemState::InFlight(seq))
        {
            self.mem.remove(&col);
        }
        self.on_disk.insert(col);
    }

    /// Write `seq` of `col` failed. If that is the current entry: with the
    /// column loaded, the entry goes (returns true: mark the column
    /// `unsaved`, it holds the same or newer blocks); unloaded, it stays
    /// `Unsaved` for [`Self::retry_unsaved`].
    pub fn save_failed(&mut self, col: ColumnPos, seq: u64, loaded: bool) -> bool {
        let Some(e) = self.mem.get_mut(&col) else {
            return false;
        };
        if e.state != MemState::InFlight(seq) {
            return false;
        }
        if loaded {
            self.mem.remove(&col);
            true
        } else {
            e.state = MemState::Unsaved;
            false
        }
    }

    /// Queues the text of `world.meta`.
    pub fn write_meta(&mut self, text: String) {
        if let Some(io) = &self.io {
            io.send(IoRequest::Meta(text));
        }
    }

    /// Blocks until every queued write is done or `timeout` passes (exit,
    /// script `save`/`reload`, bench). Never called during a frame.
    pub fn flush_blocking(&mut self, timeout: Duration) -> Result<(), FlushError> {
        match &mut self.io {
            Some(io) => io.flush_blocking(timeout),
            None => Ok(()),
        }
    }

    /// Waits up to `timeout` for an I/O result (headless settle).
    pub fn wait(&self, timeout: Duration) {
        if let Some(io) = &self.io {
            io.wait(timeout);
        }
    }

    /// Entries in memory (stats: `saved_columns`).
    pub fn len(&self) -> usize {
        self.mem.len()
    }

    /// Writes not yet acknowledged.
    pub fn saves_pending(&self) -> usize {
        self.mem
            .values()
            .filter(|e| matches!(e.state, MemState::InFlight(_)))
            .count()
    }

    /// Entries with no durable copy.
    pub fn unsaved(&self) -> usize {
        self.mem
            .values()
            .filter(|e| e.state == MemState::Unsaved)
            .count()
    }

    #[cfg(test)]
    pub fn state(&self, col: ColumnPos) -> Option<MemState> {
        self.mem.get(&col).map(|e| e.state)
    }
}
