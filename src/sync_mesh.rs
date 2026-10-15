//! Parallel meshing of an edit's dirty chunks on the frame's critical path
//! (Phase 6a, `docs/design/phase6a-performance.md` §5).
//!
//! An edit must show in the next present with no crack, so its up-to-8
//! block-dirty chunks (plus the nearest light-dirty ones) are meshed before
//! `apply_edit` returns. Serially, a glowstone placed at a chunk corner in a
//! cavern costs 3-6 ms of meshing; on a few persistent helper threads at
//! user-interactive QoS (the calling thread works too) it costs about one
//! chunk's time. The helpers are parked on a condvar between edits (no
//! spinning) and are never used by the streaming workers, so an edit never
//! waits behind bulk work.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::mesh::{ChunkMesh, MeshScratch, mesh_chunk};
use crate::world::Neighbourhood;

/// Most helper threads (the calling thread makes 8).
pub const MAX_HELPERS: usize = 7;

/// One `mesh_all` call's work, shared with the helpers.
struct Batch {
    jobs: Vec<Neighbourhood>,
    /// Next job index to claim.
    next: AtomicUsize,
    /// Jobs not finished yet.
    left: AtomicUsize,
    results: Mutex<Vec<Option<ChunkMesh>>>,
}

impl Batch {
    /// Claims and meshes jobs until none are left. Returns true if this call
    /// finished the last one.
    fn work(&self, scratch: &mut MeshScratch) -> bool {
        let mut last = false;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(nb) = self.jobs.get(i) else {
                return last;
            };
            let mesh = mesh_chunk(&nb.to_mesh_input(), scratch);
            self.results.lock().unwrap()[i] = Some(mesh);
            last = self.left.fetch_sub(1, Ordering::AcqRel) == 1;
        }
    }
}

struct State {
    batch: Option<Arc<Batch>>,
    /// Bumped per batch, so a helper takes each batch once.
    generation: u64,
    shutdown: bool,
}

struct Shared {
    state: Mutex<State>,
    /// Helpers wait here for a batch.
    wake: Condvar,
    /// The caller waits here for the last helper to finish.
    done: Condvar,
}

/// Meshes batches of captured neighbourhoods in parallel on persistent
/// helper threads, the calling thread included. Results come back in input
/// order, identical to serial meshing.
pub struct SyncMesher {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    scratch: MeshScratch,
}

impl SyncMesher {
    /// `helpers` threads besides the caller (0 = serial).
    pub fn new(helpers: usize) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                batch: None,
                generation: 0,
                shutdown: false,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
        });
        let handles = (0..helpers.min(MAX_HELPERS))
            .map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("voxen-sync-mesh-{i}"))
                    .spawn(move || helper_loop(&shared))
                    .expect("spawn sync mesh thread")
            })
            .collect();
        Self {
            shared,
            handles,
            scratch: MeshScratch::default(),
        }
    }

    /// `VOXEN_SYNC_MESH` helpers if set (0 = serial, for A/B runs), else
    /// `min(7, cores − 1)`.
    pub fn default_helpers() -> usize {
        if let Some(n) = std::env::var("VOXEN_SYNC_MESH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            return n.min(MAX_HELPERS);
        }
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .saturating_sub(1)
            .min(MAX_HELPERS)
    }

    #[cfg(test)]
    pub fn helpers(&self) -> usize {
        self.handles.len()
    }

    /// Meshes every neighbourhood; results in input order. Blocks until all
    /// are done (the caller meshes too).
    pub fn mesh_all(&mut self, jobs: Vec<Neighbourhood>) -> Vec<ChunkMesh> {
        let n = jobs.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || self.handles.is_empty() {
            return jobs
                .iter()
                .map(|nb| mesh_chunk(&nb.to_mesh_input(), &mut self.scratch))
                .collect();
        }
        let batch = Arc::new(Batch {
            jobs,
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            results: Mutex::new((0..n).map(|_| None).collect()),
        });
        {
            let mut st = self.shared.state.lock().unwrap();
            st.batch = Some(batch.clone());
            st.generation += 1;
        }
        self.shared.wake.notify_all();
        batch.work(&mut self.scratch);
        {
            let mut st = self.shared.state.lock().unwrap();
            while batch.left.load(Ordering::Acquire) > 0 {
                st = self.shared.done.wait(st).unwrap();
            }
            st.batch = None;
        }
        let results = std::mem::take(&mut *batch.results.lock().unwrap());
        results
            .into_iter()
            .map(|m| m.expect("every job meshed"))
            .collect()
    }
}

impl Drop for SyncMesher {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().shutdown = true;
        self.shared.wake.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn helper_loop(shared: &Shared) {
    crate::qos::set_frame_thread_qos();
    let mut scratch = MeshScratch::default();
    let mut seen = 0;
    loop {
        let batch = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.shutdown {
                    return;
                }
                if st.generation != seen
                    && let Some(b) = &st.batch
                {
                    seen = st.generation;
                    break b.clone();
                }
                st = shared.wake.wait(st).unwrap();
            }
        };
        if batch.work(&mut scratch) {
            // Under the lock, so the caller can't miss the wake-up between
            // its check and its wait.
            let _g = shared.state.lock().unwrap();
            shared.done.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::chunk::ChunkPos;
    use crate::world::{MeshPlan, World};
    use glam::IVec3;

    fn jobs(w: &World) -> Vec<Neighbourhood> {
        w.sorted_positions()
            .into_iter()
            .filter_map(|p| match w.mesh_plan(p) {
                MeshPlan::Job(nb) => Some(nb),
                _ => None,
            })
            .collect()
    }

    fn world() -> World {
        let mut w = World::new();
        for i in 0..400 {
            let h = crate::noise::hash32(i, 3, 5);
            let p = IVec3::new(
                (h & 63) as i32 - 16,
                (h >> 6 & 63) as i32,
                (h >> 12 & 63) as i32 - 16,
            );
            w.set_block_or_load(
                p,
                if i % 3 == 0 {
                    Block::Glowstone
                } else {
                    Block::Stone
                },
            );
        }
        w
    }

    #[test]
    fn serial_and_parallel_identical_in_input_order() {
        let w = world();
        let js = jobs(&w);
        assert!(js.len() >= 8);
        let positions: Vec<ChunkPos> = js.iter().map(|j| j.pos).collect();
        let serial = SyncMesher::new(0).mesh_all(jobs(&w));
        let mut par = SyncMesher::new(5);
        assert_eq!(par.helpers(), 5);
        for _ in 0..20 {
            let out = par.mesh_all(jobs(&w));
            assert_eq!(out.len(), serial.len());
            for ((a, b), p) in out.iter().zip(&serial).zip(&positions) {
                assert_eq!(a.pos, *p, "input order");
                assert_eq!(a.quads, b.quads);
                assert_eq!(a.face_ranges, b.face_ranges);
            }
        }
        assert!(par.mesh_all(Vec::new()).is_empty());
    }

    #[test]
    fn zero_helpers_is_serial() {
        let mut m = SyncMesher::new(0);
        assert_eq!(m.helpers(), 0);
        let w = world();
        assert_eq!(m.mesh_all(jobs(&w)).len(), jobs(&w).len());
    }
}
