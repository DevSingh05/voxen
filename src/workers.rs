//! A persistent pool of worker threads for world generation and meshing.
//!
//! A `Mutex<VecDeque<Job>>` + `Condvar` job board feeds the workers, and
//! results come back on an `mpsc` channel. The board is FIFO: priority is
//! decided by the order the main thread submits in, and the streamer keeps at
//! most `max(8 × workers, 64)` jobs outstanding, so a queued job is never
//! much more than a frame's worth of work old. Queued (not started) jobs can be
//! pulled back off the board when they become irrelevant. The main thread
//! never blocks on a worker: `submit` and `try_recv` only take the board
//! lock briefly. See `docs/design/phase3-streaming.md` §4 (and why not rayon).

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::chunk::{ChunkPos, ColumnPos};
use crate::mesh::{ChunkMesh, MeshScratch, mesh_chunk};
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
    /// Mesh one chunk from its captured neighbourhood.
    Mesh(Neighbourhood),
}

impl Job {
    /// What the job is about, for panic reports.
    fn describe(&self) -> JobTarget {
        match self {
            Job::Generate { ticket, col, .. } => JobTarget::Column {
                ticket: *ticket,
                col: *col,
            },
            Job::Mesh(nb) => JobTarget::Chunk {
                pos: nb.pos,
                epoch: nb.epoch,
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
    Mesh(ChunkMesh),
}

/// The subject of a job, kept so a panicking job can be traced back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobTarget {
    Column { ticket: u64, col: ColumnPos },
    Chunk { pos: ChunkPos, epoch: u64 },
}

/// A job panicked (a bug). The worker survives and keeps serving jobs.
#[derive(Debug)]
pub struct JobPanic {
    pub target: JobTarget,
    pub what: String,
}

/// A finished job.
pub struct Done {
    pub output: Result<Output, JobPanic>,
    /// Time spent inside the job body.
    pub busy: Duration,
}

struct Board {
    queue: VecDeque<Job>,
    shutdown: bool,
}

struct Shared {
    board: Mutex<Board>,
    wake: Condvar,
    /// Total nanoseconds workers spent inside job bodies.
    busy_ns: AtomicU64,
}

pub struct WorkerPool {
    shared: Arc<Shared>,
    results: mpsc::Receiver<Done>,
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
            busy_ns: AtomicU64::new(0),
        });
        let (tx, results) = mpsc::channel();
        let handles = (0..workers)
            .map(|i| {
                let shared = shared.clone();
                let tx = tx.clone();
                std::thread::Builder::new()
                    .name(format!("voxen-worker-{i}"))
                    .spawn(move || worker_loop(&shared, &tx))
                    .expect("spawn worker thread")
            })
            .collect();
        Self {
            shared,
            results,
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

    /// Queues a job and wakes one worker. Never waits for work to finish.
    #[cfg_attr(not(test), allow(dead_code, reason = "the streamer submits batches"))]
    pub fn submit(&mut self, job: Job) {
        self.submit_batch([job]);
    }

    /// Queues jobs in order under one lock, then wakes up to one worker per
    /// job. Waking inside a per-job loop made each woken worker contend for
    /// the board lock with the main thread's next push (spikes of several
    /// ms when a row of 32 jobs was submitted).
    pub fn submit_batch(&mut self, jobs: impl IntoIterator<Item = Job>) {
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

    /// A finished job, if one is ready. Non-blocking.
    pub fn try_recv(&mut self) -> Option<Done> {
        let d = self.results.try_recv().ok()?;
        self.in_flight -= 1;
        Some(d)
    }

    /// Waits up to `timeout` for a finished job (screenshot settling only;
    /// the frame loop never blocks).
    pub fn recv_timeout(&mut self, timeout: Duration) -> Option<Done> {
        let d = self.results.recv_timeout(timeout).ok()?;
        self.in_flight -= 1;
        Some(d)
    }

    /// Removes queued (not yet started) jobs for which `keep` is false and
    /// returns them. Started jobs still deliver results.
    pub fn retain_queued(&mut self, mut keep: impl FnMut(&Job) -> bool) -> Vec<Job> {
        let mut board = self.shared.board.lock().unwrap();
        let mut removed = Vec::new();
        let mut kept = VecDeque::with_capacity(board.queue.len());
        for job in board.queue.drain(..) {
            if keep(&job) {
                kept.push_back(job);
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

fn worker_loop(shared: &Shared, tx: &mpsc::Sender<Done>) {
    let mut mesh_scratch = MeshScratch::default();
    let mut gen_scratch = GenScratch::default();
    loop {
        let job = {
            let mut board = shared.board.lock().unwrap();
            loop {
                if board.shutdown {
                    return;
                }
                if let Some(job) = board.queue.pop_front() {
                    break job;
                }
                board = shared.wake.wait(board).unwrap();
            }
        };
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
            Job::Mesh(nb) => Output::Mesh(mesh_chunk(&nb.to_mesh_input(), &mut mesh_scratch)),
        }));
        let busy = start.elapsed();
        shared
            .busy_ns
            .fetch_add(busy.as_nanos() as u64, Ordering::Relaxed);
        let output = result.map_err(|payload| {
            // Scratch may be half-written; start fresh.
            mesh_scratch = MeshScratch::default();
            gen_scratch = GenScratch::default();
            let what = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            JobPanic { target, what }
        });
        if tx.send(Done { output, busy }).is_err() {
            return; // the pool is gone
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::chunk::Chunk;
    use crate::world::COLUMN_CHUNKS;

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
        pool.submit_batch((0..10).map(gen_job));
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
        pool.submit_batch((0..8).map(|_| gen_job(99)));
        drain(&mut pool, 8);
        assert!(
            t.elapsed() < Duration::from_millis(200),
            "{:?}",
            t.elapsed()
        );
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

    #[test]
    fn busy_time_is_counted() {
        let mut pool = WorkerPool::new(2);
        pool.submit(gen_job(99));
        let d = drain(&mut pool, 1);
        assert!(d[0].busy >= Duration::from_millis(25));
        assert!(pool.busy_ns_total() >= 25_000_000);
    }
}
