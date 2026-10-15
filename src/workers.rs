//! A persistent pool of worker threads for world generation, column light
//! and meshing.
//!
//! A `Mutex<VecDeque<Job>>` + `Condvar` job board feeds the workers, and
//! results come back through a mutex-guarded `Vec` that the main thread only
//! ever `try_lock`s. The board is FIFO: priority is decided by the order the
//! main thread submits in, and the streamer keeps at most
//! `max(8 × workers, 64)` jobs outstanding, so a queued job is never much
//! more than a frame's worth of work old. Queued (not started) jobs can be
//! pulled back off the board when they become irrelevant. The main thread
//! never waits for a worker: `submit` only takes the board lock briefly, and
//! `try_recv` skips a frame's results rather than wait for the lock.
//!
//! Each job runs in a [`Lane`]: the worker switches its own scheduling class
//! to match (`qos::set_worker_qos`), so latency-critical work (edits, the
//! terrain in view) runs at the default class and bulk streaming at utility.
//! See `docs/design/phase3-streaming.md` §4 (and why not rayon) and
//! `docs/design/phase5a-lighting.md` §20.2.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::chunk::{Chunk, ChunkPos, ColumnPos};
use crate::light::column::{ColumnLight, LightJob, LightScratch, light_column};
use crate::lod::LodKey;
use crate::lod::mesh::{LodMesh, LodScratch, mesh_tile};
use crate::lod::sample::{ColumnSummary, Overrides};
use crate::mesh::{ChunkMesh, MeshScratch, mesh_chunk};
use crate::settings::MeshOpts;
use crate::world::COLUMN_CHUNKS;
use crate::world::Neighbourhood;
use crate::worldgen::{ColumnSource, GenScratch, GeneratedColumn};

/// One unit of work.
#[allow(
    clippy::large_enum_variant,
    reason = "a few dozen live at a time; boxing would add an allocation per mesh job"
)]
pub enum Job {
    /// Generate all chunks of a column. `ticket` identifies this request so
    /// a late result for a column that was unloaded (and maybe requested
    /// again) is recognised and dropped.
    Generate {
        ticket: u64,
        col: ColumnPos,
        source: Arc<dyn ColumnSource>,
    },
    /// Light one column from its captured 3×3 columns.
    Light(LightJob),
    /// Mesh one chunk from its captured neighbourhood.
    Mesh(Neighbourhood),
    /// Sample and mesh one far-terrain LOD tile (Phase 6a).
    Lod(LodJob),
    /// Summarise a modified column's surface for LOD tiles.
    Summary {
        col: ColumnPos,
        epoch: u64,
        chunks: [Arc<Chunk>; COLUMN_CHUNKS],
    },
}

/// A LOD tile request: `ticket` identifies it (a newer request for the same
/// tile replaces it).
pub struct LodJob {
    pub ticket: u64,
    pub key: LodKey,
    pub source: Arc<dyn ColumnSource>,
    pub overrides: Overrides,
    pub opts: MeshOpts,
}

impl Job {
    /// What the job is about, for panic reports.
    fn describe(&self) -> JobTarget {
        match self {
            Job::Generate { ticket, col, .. } => JobTarget::Column {
                ticket: *ticket,
                col: *col,
            },
            Job::Light(j) => JobTarget::Light {
                col: j.col,
                epoch: j.epoch,
            },
            Job::Mesh(nb) => JobTarget::Chunk {
                pos: nb.pos,
                epoch: nb.epoch,
            },
            Job::Lod(j) => JobTarget::Lod {
                key: j.key,
                ticket: j.ticket,
            },
            Job::Summary { col, epoch, .. } => JobTarget::Summary {
                col: *col,
                epoch: *epoch,
            },
        }
    }
}

pub enum Output {
    Column {
        ticket: u64,
        col: ColumnPos,
        column: GeneratedColumn,
    },
    Light(ColumnLight),
    Mesh(ChunkMesh),
    /// `None`: the source has no LOD sampler.
    Lod {
        key: LodKey,
        ticket: u64,
        mesh: Option<LodMesh>,
        /// Sampling and meshing time.
        sample: Duration,
        meshing: Duration,
    },
    Summary {
        col: ColumnPos,
        epoch: u64,
        summary: ColumnSummary,
    },
}

/// The subject of a job, kept so a panicking job can be traced back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobTarget {
    Column { ticket: u64, col: ColumnPos },
    Light { col: ColumnPos, epoch: u64 },
    Chunk { pos: ChunkPos, epoch: u64 },
    Lod { key: LodKey, ticket: u64 },
    Summary { col: ColumnPos, epoch: u64 },
}

/// A job panicked (a bug). The worker survives and keeps serving jobs.
#[derive(Debug)]
pub struct JobPanic {
    pub target: JobTarget,
    pub what: String,
}

/// How urgent a job is, which sets the scheduling class it runs at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Someone is waiting to see it: edit fallbacks, the terrain within two
    /// columns and in view. Default QoS on macOS.
    Interactive,
    /// Everything else (off-screen generation, light and meshes). Utility
    /// QoS on macOS: it yields cores to the frame thread and other apps.
    Bulk,
}

/// A finished job.
pub struct Done {
    pub output: Result<Output, JobPanic>,
    /// Time spent inside the job body.
    pub busy: Duration,
}

struct Board {
    queue: VecDeque<(Job, Lane)>,
    shutdown: bool,
}

struct Shared {
    board: Mutex<Board>,
    wake: Condvar,
    /// Finished jobs. Workers push under the lock (a few ns); the frame
    /// thread only `try_lock`s it. An `mpsc` channel stalled the frame thread
    /// for 5-80 ms under CPU load: its receiver spins until a sender that
    /// reserved a slot finishes writing it, and a starved utility-QoS worker
    /// could be descheduled in between (priority inversion).
    results: Mutex<Vec<Done>>,
    /// Signalled per result, for [`WorkerPool::recv_timeout`] (settling).
    results_ready: Condvar,
    /// Total nanoseconds workers spent inside job bodies.
    busy_ns: AtomicU64,
}

pub struct WorkerPool {
    shared: Arc<Shared>,
    /// Results taken from `shared.results`, not yet handed out.
    inbox: VecDeque<Done>,
    handles: Vec<JoinHandle<()>>,
    workers: usize,
    /// Submitted minus received or pulled back (main thread only).
    in_flight: usize,
}

impl WorkerPool {
    /// Starts `workers` threads named `voxen-worker-{i}`.
    pub fn new(workers: usize) -> Self {
        let workers = workers.max(1);
        let shared = Arc::new(Shared {
            board: Mutex::new(Board {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            wake: Condvar::new(),
            results: Mutex::new(Vec::new()),
            results_ready: Condvar::new(),
            busy_ns: AtomicU64::new(0),
        });
        let handles = (0..workers)
            .map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("voxen-worker-{i}"))
                    .spawn(move || worker_loop(&shared))
                    .expect("spawn worker thread")
            })
            .collect();
        Self {
            shared,
            inbox: VecDeque::new(),
            handles,
            workers,
            in_flight: 0,
        }
    }

    /// `VOXEN_WORKERS` if set, else all cores but two (the main thread and
    /// the driver/compositor keep one each), at least 1.
    pub fn default_workers() -> usize {
        if let Some(n) = std::env::var("VOXEN_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            return n;
        }
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .saturating_sub(2)
            .max(1)
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Jobs submitted whose results haven't been received yet.
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Queues a bulk job and wakes one worker. Never waits for work to
    /// finish.
    #[cfg_attr(not(test), allow(dead_code, reason = "the streamer submits batches"))]
    pub fn submit(&mut self, job: Job) {
        self.submit_batch([(job, Lane::Bulk)]);
    }

    /// Queues jobs in order under one lock, then wakes up to one worker per
    /// job. Waking inside a per-job loop made each woken worker contend for
    /// the board lock with the main thread's next push (spikes of several
    /// ms when a row of 32 jobs was submitted).
    pub fn submit_batch(&mut self, jobs: impl IntoIterator<Item = (Job, Lane)>) {
        let n = {
            let mut board = self.shared.board.lock().unwrap();
            let before = board.queue.len();
            board.queue.extend(jobs);
            board.queue.len() - before
        };
        if n >= self.workers {
            self.shared.wake.notify_all();
        } else {
            for _ in 0..n {
                self.shared.wake.notify_one();
            }
        }
        self.in_flight += n;
    }

    /// Queues urgent jobs at the *front* of the board, in order (edit
    /// remeshes and fallback relights: they must not wait behind a frame's
    /// worth of streaming work). One lock and one round of wake-ups, like
    /// [`Self::submit_batch`]; they count as in flight, and run in the
    /// [`Lane::Interactive`] lane.
    pub fn submit_front(&mut self, jobs: Vec<Job>) {
        let n = jobs.len();
        if n == 0 {
            return;
        }
        {
            let mut board = self.shared.board.lock().unwrap();
            for job in jobs.into_iter().rev() {
                board.queue.push_front((job, Lane::Interactive));
            }
        }
        if n >= self.workers {
            self.shared.wake.notify_all();
        } else {
            for _ in 0..n {
                self.shared.wake.notify_one();
            }
        }
        self.in_flight += n;
    }

    /// A finished job, if one is ready. Never waits: when a worker holds the
    /// result lock this frame, the results come next frame.
    pub fn try_recv(&mut self) -> Option<Done> {
        if self.inbox.is_empty() {
            let mut results = match self.shared.results.try_lock() {
                Ok(g) => g,
                Err(TryLockError::WouldBlock) => return None,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
            };
            self.inbox.extend(results.drain(..));
        }
        let d = self.inbox.pop_front()?;
        self.in_flight -= 1;
        Some(d)
    }

    /// Waits up to `timeout` for a finished job (screenshot settling only;
    /// the frame loop never blocks).
    pub fn recv_timeout(&mut self, timeout: Duration) -> Option<Done> {
        if self.inbox.is_empty() {
            let results = self
                .shared
                .results
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let (mut results, _) = self
                .shared
                .results_ready
                .wait_timeout_while(results, timeout, |r| r.is_empty())
                .unwrap_or_else(|p| p.into_inner());
            self.inbox.extend(results.drain(..));
        }
        let d = self.inbox.pop_front()?;
        self.in_flight -= 1;
        Some(d)
    }

    /// Removes queued (not yet started) jobs for which `keep` is false and
    /// returns them. Started jobs still deliver results.
    pub fn retain_queued(&mut self, mut keep: impl FnMut(&Job) -> bool) -> Vec<Job> {
        let mut board = self.shared.board.lock().unwrap();
        let mut removed = Vec::new();
        let mut kept = VecDeque::with_capacity(board.queue.len());
        for (job, lane) in board.queue.drain(..) {
            if keep(&job) {
                kept.push_back((job, lane));
            } else {
                removed.push(job);
            }
        }
        board.queue = kept;
        drop(board);
        self.in_flight -= removed.len();
        removed
    }

    /// Total time workers have spent inside jobs (for utilisation).
    pub fn busy_ns_total(&self) -> u64 {
        self.shared.busy_ns.load(Ordering::Relaxed)
    }
}

impl Drop for WorkerPool {
    /// Stops the workers without running queued jobs, and joins them.
    fn drop(&mut self) {
        self.shared.board.lock().unwrap().shutdown = true;
        self.shared.wake.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: &Shared) {
    let mut lane = None;
    let mut mesh_scratch = MeshScratch::default();
    let mut gen_scratch = GenScratch::default();
    let mut light_scratch = LightScratch::default();
    let mut lod_scratch = LodScratch::default();
    loop {
        let (job, job_lane) = {
            let mut board = shared.board.lock().unwrap();
            loop {
                if board.shutdown {
                    return;
                }
                if let Some(entry) = board.queue.pop_front() {
                    break entry;
                }
                board = shared.wake.wait(board).unwrap();
            }
        };
        // Only on a change: one syscall, and bulk runs are long.
        if lane != Some(job_lane) {
            crate::qos::set_worker_qos(job_lane);
            lane = Some(job_lane);
        }
        let target = job.describe();
        let start = Instant::now();
        let result = catch_unwind(AssertUnwindSafe(|| match job {
            Job::Generate {
                ticket,
                col,
                source,
            } => Output::Column {
                ticket,
                col,
                column: source.generate_column(col, &mut gen_scratch),
            },
            Job::Light(j) => Output::Light(light_column(&j, &mut light_scratch)),
            Job::Mesh(nb) => Output::Mesh(mesh_chunk(&nb.to_mesh_input(), &mut mesh_scratch)),
            Job::Lod(j) => {
                let t = Instant::now();
                let grid = j.source.lod_grid(j.key, &j.overrides);
                let sample = t.elapsed();
                let mesh = grid.map(|g| mesh_tile(&g, j.opts, j.ticket, &mut lod_scratch));
                Output::Lod {
                    key: j.key,
                    ticket: j.ticket,
                    mesh,
                    sample,
                    meshing: t.elapsed() - sample,
                }
            }
            Job::Summary { col, epoch, chunks } => Output::Summary {
                col,
                epoch,
                summary: ColumnSummary::from_chunks(&chunks),
            },
        }));
        let busy = start.elapsed();
        shared
            .busy_ns
            .fetch_add(busy.as_nanos() as u64, Ordering::Relaxed);
        let output = result.map_err(|payload| {
            // Scratch may be half-written; start fresh.
            mesh_scratch = MeshScratch::default();
            gen_scratch = GenScratch::default();
            light_scratch = LightScratch::default();
            lod_scratch = LodScratch::default();
            let what = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            JobPanic { target, what }
        });
        shared
            .results
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(Done { output, busy });
        shared.results_ready.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;

    /// Columns of air; panics on column x == 13; sleeps on x == 99.
    struct Fake;
    impl ColumnSource for Fake {
        fn generate_column(&self, col: ColumnPos, _: &mut GenScratch) -> GeneratedColumn {
            assert!(col.0.x != 13, "boom at {col:?}");
            if col.0.x == 99 {
                std::thread::sleep(Duration::from_millis(30));
            }
            GeneratedColumn {
                chunks: std::array::from_fn(|_| Arc::new(Chunk::uniform(Block::Air))),
            }
        }
    }

    fn gen_job(x: i32) -> Job {
        Job::Generate {
            ticket: x as u64,
            col: ColumnPos::new(x, 0),
            source: Arc::new(Fake),
        }
    }

    fn drain(pool: &mut WorkerPool, n: usize) -> Vec<Done> {
        (0..n)
            .map(|_| pool.recv_timeout(Duration::from_secs(5)).expect("result"))
            .collect()
    }

    #[test]
    fn every_job_yields_exactly_one_result() {
        let mut pool = WorkerPool::new(3);
        for x in 20..70 {
            pool.submit(gen_job(x));
        }
        let mut tickets: Vec<u64> = drain(&mut pool, 50)
            .into_iter()
            .map(|d| match d.output {
                Ok(Output::Column { ticket, column, .. }) => {
                    assert_eq!(column.chunks.len(), COLUMN_CHUNKS);
                    ticket
                }
                _ => panic!("unexpected output"),
            })
            .collect();
        tickets.sort_unstable();
        assert_eq!(tickets, (20..70).collect::<Vec<_>>());
        assert_eq!(pool.in_flight(), 0);
        assert!(pool.try_recv().is_none());
    }

    /// A batch keeps its order on the FIFO board, and its wake-ups reach
    /// enough workers to run it in parallel.
    #[test]
    fn batches_keep_order_and_wake_every_worker() {
        let mut pool = WorkerPool::new(1);
        pool.submit_batch((0..10).map(|x| (gen_job(x), Lane::Bulk)));
        assert_eq!(pool.in_flight(), 10);
        let got: Vec<i32> = drain(&mut pool, 10)
            .into_iter()
            .map(|d| match d.output {
                Ok(Output::Column { col, .. }) => col.0.x,
                _ => panic!(),
            })
            .collect();
        assert_eq!(got, (0..10).collect::<Vec<_>>());

        // 8 sleeping jobs of 30 ms: 240 ms if only one worker woke.
        let mut pool = WorkerPool::new(8);
        let t = Instant::now();
        pool.submit_batch((0..8).map(|_| (gen_job(99), Lane::Interactive)));
        drain(&mut pool, 8);
        assert!(
            t.elapsed() < Duration::from_millis(200),
            "{:?}",
            t.elapsed()
        );
    }

    /// Urgent jobs jump the queue, keeping their own order.
    #[test]
    fn front_jobs_run_first_in_order() {
        let mut pool = WorkerPool::new(1);
        pool.submit(gen_job(99)); // occupies the worker
        std::thread::sleep(Duration::from_millis(5));
        pool.submit_batch((0..3).map(|x| (gen_job(x), Lane::Bulk)));
        pool.submit_front(vec![gen_job(10), gen_job(11)]);
        assert_eq!(pool.in_flight(), 6);
        let got: Vec<i32> = drain(&mut pool, 6)
            .into_iter()
            .map(|d| match d.output {
                Ok(Output::Column { col, .. }) => col.0.x,
                _ => panic!(),
            })
            .collect();
        assert_eq!(got, [99, 10, 11, 0, 1, 2]);
    }

    #[test]
    fn pulled_back_jobs_never_run() {
        let mut pool = WorkerPool::new(1);
        // Occupy the only worker, then queue jobs behind it.
        pool.submit(gen_job(99));
        std::thread::sleep(Duration::from_millis(5));
        for x in 0..10 {
            pool.submit(gen_job(x));
        }
        let removed =
            pool.retain_queued(|j| matches!(j, Job::Generate { col, .. } if col.0.x % 2 == 0));
        assert_eq!(removed.len(), 5);
        assert_eq!(pool.in_flight(), 6);
        let got: Vec<i32> = drain(&mut pool, 6)
            .into_iter()
            .map(|d| match d.output {
                Ok(Output::Column { col, .. }) => col.0.x,
                _ => panic!(),
            })
            .collect();
        assert!(got.iter().all(|x| x % 2 == 0 || *x == 99), "{got:?}");
        assert!(pool.recv_timeout(Duration::from_millis(50)).is_none());
    }

    #[test]
    fn panics_are_reported_and_workers_survive() {
        let mut pool = WorkerPool::new(1);
        pool.submit(gen_job(13));
        pool.submit(gen_job(14));
        let done = drain(&mut pool, 2);
        let err = done[0].output.as_ref().err().expect("first job panicked");
        assert_eq!(
            err.target,
            JobTarget::Column {
                ticket: 13,
                col: ColumnPos::new(13, 0)
            }
        );
        assert!(err.what.contains("boom"), "{}", err.what);
        assert!(done[1].output.is_ok(), "worker kept running");
    }

    #[test]
    fn drop_joins_promptly_with_queued_work() {
        let mut pool = WorkerPool::new(2);
        for _ in 0..200 {
            pool.submit(gen_job(99)); // 30 ms each: 3 s if all ran
        }
        let t = Instant::now();
        drop(pool);
        assert!(
            t.elapsed() < Duration::from_millis(500),
            "{:?}",
            t.elapsed()
        );
    }

    /// The frame thread never waits for the result lock: while a worker
    /// holds it, `try_recv` returns at once, and the results come later.
    #[test]
    fn try_recv_never_waits_for_the_result_lock() {
        let mut pool = WorkerPool::new(1);
        pool.submit(gen_job(1));
        let t = Instant::now();
        while pool.shared.results.lock().unwrap().is_empty() {
            assert!(t.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        let shared = pool.shared.clone();
        let held = shared.results.lock().unwrap();
        let t = Instant::now();
        assert!(pool.try_recv().is_none(), "locked: nothing this frame");
        assert!(t.elapsed() < Duration::from_millis(50));
        drop(held);
        assert!(pool.try_recv().is_some());
        assert_eq!(pool.in_flight(), 0);
    }

    #[test]
    fn busy_time_is_counted() {
        let mut pool = WorkerPool::new(2);
        pool.submit(gen_job(99));
        let d = drain(&mut pool, 1);
        assert!(d[0].busy >= Duration::from_millis(25));
        assert!(pool.busy_ns_total() >= 25_000_000);
    }
}
