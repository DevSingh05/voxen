//! Streaming the infinite world around the camera.
//!
//! The [`Streamer`] owns a per-column state machine. Each frame it
//! ([`Streamer::tick`]):
//! 1. unloads columns beyond R+3 when the camera changes column (sweep);
//! 2. drains finished jobs from the [`WorkerPool`];
//! 3. inserts generated columns (a few per frame);
//! 4. applies finished meshes, nearest first, under a time/byte budget;
//! 5. scans for the most urgent missing work and submits it, keeping at
//!    most `max_in_flight` jobs outstanding.
//!
//! Readiness is per column: a column's chunks are meshed only once all 8
//! horizontal neighbour columns are loaded (vertical neighbours always exist
//! because a column stores all [`COLUMN_CHUNKS`]). Staleness uses the world
//! epoch plus a per-column `load_epoch`, so results from an earlier load of
//! a column are never applied. The GPU is reached only through [`MeshSink`].
//! See `docs/design/phase3-streaming.md` §5.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{IVec2, IVec3, Vec3};
use rustc_hash::FxHashMap;

use crate::camera::Camera;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk, ChunkPos, ColumnPos};
use crate::frustum::Frustum;
use crate::mesh::{ChunkMesh, MeshScratch, mesh_chunk};
use crate::workers::{Done, Job, JobTarget, Output, WorkerPool};
use crate::world::{COLUMN_CHUNKS, MeshPlan, World};
use crate::worldgen::{ColumnSource, GeneratedColumn};

/// Default horizontal mesh radius (chunks): 384 blocks.
pub const DEFAULT_RADIUS: u32 = 12;
/// Below 4 the fog (which must end inside the meshed disc, see
/// `atmosphere::fog_range`) is so close that the view from spawn is all sky.
pub const MIN_RADIUS: u32 = 4;
pub const MAX_RADIUS: u32 = 64;
/// Columns are unloaded only this far beyond the mesh radius. Generation
/// covers the mesh disc dilated by one column (so every meshed column has
/// all 8 neighbours), which reaches at most R + √2, leaving more than 1.5
/// columns of hysteresis.
const UNLOAD_MARGIN: u32 = 3;
/// Quads per loaded column used to pre-size the GPU pool: the measured
/// mean (2,600-3,200 in the fly bench and R = 24 probe, default seed) × 1.5.
pub const QUADS_PER_COLUMN_EST: u64 = 4_500;

/// Number of columns with `dx² + dz² ≤ r²`.
pub fn columns_within(r: u32) -> usize {
    let r = r as i32;
    (-r..=r)
        .map(|dz| (-r..=r).filter(|dx| dx * dx + dz * dz <= r * r).count())
        .sum()
}

/// Quads to reserve in the GPU pool for mesh radius `r`.
pub fn reserve_quads_for(r: u32) -> u64 {
    columns_within(r + UNLOAD_MARGIN) as u64 * QUADS_PER_COLUMN_EST
}

/// How much finished work one frame may apply.
#[derive(Clone, Copy, Debug)]
pub struct ApplyBudget {
    /// Stop applying meshes once this much time has been spent.
    pub time: Duration,
    /// Stop once this many bytes of quads have been uploaded.
    pub bytes: usize,
    /// Generated columns inserted per frame.
    pub columns: usize,
}

impl ApplyBudget {
    /// The in-game budget: keeps result application around 2 ms a frame.
    /// Inserting a column only moves 8 `Arc`s into the map, so the column
    /// cap is generous: at 16 it, not the CPU, bounded how fast a raised
    /// render distance filled (2 → 24 took 125 frames).
    pub const FRAME: Self = Self {
        time: Duration::from_millis(2),
        bytes: 4 << 20,
        columns: 64,
    };
    /// For settling before a screenshot: apply everything.
    pub const UNLIMITED: Self = Self {
        time: Duration::MAX,
        bytes: usize::MAX,
        columns: usize::MAX,
    };
}

/// Outstanding jobs per worker, and at least [`MIN_IN_FLIGHT`] in all.
/// Results are collected and new work is submitted once per frame, so the
/// cap bounds throughput at `cap × fps` jobs/s whatever the cores could do.
/// At `2 × workers` the workers sat 90% idle and holes opened at 600 b/s (or
/// at 200 b/s with 2 workers). At 8 per worker a queue holds about 8 jobs of
/// 0.15-2 ms per worker, under a frame, so the FIFO board's priority order
/// is never more than about a frame stale.
const IN_FLIGHT_PER_WORKER: usize = 8;
/// Flying at 600 b/s at R = 24 needs about 40 jobs a frame (900 columns/s
/// plus their meshes), so a small machine's cap must not drop below this
/// (with 4 workers, a 32 cap left 776 of 1200 frames with holes in view).
const MIN_IN_FLIGHT: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct StreamConfig {
    /// R: horizontal mesh radius in chunks.
    pub radius: u32,
    /// V: only chunks with `|cy − cam_cy| ≤ V` are meshed, where `cam_cy`
    /// is the camera's chunk y clamped into the world (so a camera above
    /// the world top or below the floor still wants the terrain).
    pub vertical: u32,
    /// Jobs outstanding at once (queued + running).
    pub max_in_flight: usize,
    pub budget: ApplyBudget,
}

impl StreamConfig {
    pub fn new(radius: u32, workers: usize) -> Self {
        Self {
            radius: radius.clamp(MIN_RADIUS, MAX_RADIUS),
            vertical: COLUMN_CHUNKS as u32,
            max_in_flight: (IN_FLIGHT_PER_WORKER * workers.max(1)).max(MIN_IN_FLIGHT),
            budget: ApplyBudget::FRAME,
        }
    }
}

/// What the streamer needs from the camera: the integer eye block, the
/// fraction inside it, and a frustum relative to that block (the same space
/// as `ChunkStore::collect_draws`).
#[derive(Clone, Copy, Debug)]
pub struct StreamView {
    pub cam_block: IVec3,
    pub cam_frac: Vec3,
    pub frustum: Frustum,
}

impl StreamView {
    pub fn new(camera: &Camera, aspect: f32) -> Self {
        let (vp, cam_block, cam_frac) = camera.relative_view_proj(aspect);
        Self {
            cam_block,
            cam_frac,
            frustum: Frustum::from_view_proj(vp),
        }
    }

    fn column(&self) -> ColumnPos {
        ColumnPos::of_block(self.cam_block.x, self.cam_block.z)
    }

    /// The camera's chunk y, clamped into the world's chunk range: the
    /// vertical window is about which terrain to mesh first, and a camera
    /// flying above the world top must still see the ground.
    fn chunk_y(&self) -> i32 {
        (self.cam_block.y >> CHUNK_SIZE.trailing_zeros()).clamp(0, COLUMN_CHUNKS as i32 - 1)
    }
}

/// What a [`MeshSink`] did with a mesh.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Upsert {
    Applied,
    /// Older than the mesh already applied at that position (a late
    /// background result after a synchronous edit remesh): dropped, fine.
    Stale,
    /// No room on the GPU, or oversized: the chunk is missing on screen.
    Refused,
}

/// The GPU side of applying results: implemented by `RendererSink`, faked
/// in tests.
pub trait MeshSink {
    /// Uploads or replaces (an empty mesh removes) a chunk's mesh.
    fn upsert(&mut self, mesh: &ChunkMesh) -> Upsert;
    /// Unloads a chunk's mesh and forgets its epoch.
    fn remove(&mut self, pos: ChunkPos);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ColumnState {
    Generating {
        ticket: u64,
    },
    Loaded,
    /// Generation panicked (a bug). Never retried while in range; its
    /// neighbours never become ready, so the hole is visible.
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MeshState {
    /// Wants a (re)mesh.
    Needed,
    InFlight,
    /// In flight, but its inputs changed since the snapshot: apply the
    /// result (it's still newer than what's shown), then mesh again.
    InFlightDirty,
    Done,
}

struct Column {
    state: ColumnState,
    /// Edited by the player since it was generated: on unload its chunks go
    /// to the modified-column store instead of being dropped.
    modified: bool,
    /// Loaded horizontal neighbour columns, 0..=8.
    loaded_neighbours: u8,
    /// `world.epoch()` right after this column's chunks were inserted. Mesh
    /// results with an older epoch belong to an earlier load of the column.
    load_epoch: u64,
    /// Dense (non-uniform) chunks, for memory stats.
    dense: u8,
    mesh: [MeshState; COLUMN_CHUNKS],
}

impl Column {
    fn generating(ticket: u64) -> Self {
        Self {
            state: ColumnState::Generating { ticket },
            modified: false,
            loaded_neighbours: 0,
            load_epoch: 0,
            dense: 0,
            mesh: [MeshState::Needed; COLUMN_CHUNKS],
        }
    }

    fn is_loaded(&self) -> bool {
        self.state == ColumnState::Loaded
    }
}

/// Whether a mesh result with snapshot `epoch` may be applied for a chunk of
/// `col` (`None` = not tracked). Pure: the core staleness rule.
fn mesh_result_applies(col: Option<&Column>, epoch: u64) -> bool {
    col.is_some_and(|c| c.is_loaded() && epoch >= c.load_epoch)
}

/// The 8 horizontal neighbour offsets.
const NEIGHBOURS: [IVec2; 8] = [
    IVec2::new(-1, -1),
    IVec2::new(0, -1),
    IVec2::new(1, -1),
    IVec2::new(-1, 0),
    IVec2::new(1, 0),
    IVec2::new(-1, 1),
    IVec2::new(0, 1),
    IVec2::new(1, 1),
];

/// A unit of wanted work found by the scan, ordered by urgency.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Candidate {
    /// 0 = next to the camera, 1 = in view, 2 = the rest.
    tier: u8,
    dist2: i32,
    /// 0 = mesh, 1 = generate: on ties, finish meshing what's loaded first.
    kind: u8,
    dz: i32,
    dx: i32,
    cy: i32,
}

/// Counters for the title bar, logs and the bench.
#[derive(Default, Clone, Copy, Debug)]
pub struct StreamStats {
    pub loaded_columns: usize,
    pub loaded_chunks: usize,
    pub dense_chunks: usize,
    /// Work the last scan found that wasn't submitted yet.
    pub pending: usize,
    pub in_flight: usize,
    /// Results received, not yet applied.
    pub ready: usize,
    pub columns_generated: u64,
    pub chunks_meshed: u64,
    pub empty_meshes: u64,
    pub stale_dropped: u64,
    /// Meshes the sink refused (GPU pool at the device limit, or a mesh
    /// over `MAX_QUADS_PER_CHUNK`). Each is a missing chunk on screen that
    /// `is_settled`/`nearest_hole` can't see, so it is reported here.
    pub rejected: u64,
    /// Total worker time inside jobs.
    pub busy_ns: u64,
    /// Block storage: dense chunks × 32 KiB + chunk headers + map entries.
    pub block_bytes: u64,
    /// Time spent applying results in the last tick.
    pub apply_time: Duration,
    /// Time spent unloading in the last tick (zero unless the camera
    /// changed column).
    pub sweep_time: Duration,
    /// Time spent scanning for and submitting work in the last tick.
    pub schedule_time: Duration,
    /// Time spent generating, summed over applied columns (worker time).
    pub gen_ns: u64,
    /// Edited columns kept in memory while unloaded.
    pub saved_columns: usize,
    /// Chunks meshed synchronously by edits, and the last edit's cost.
    pub edit_remeshed: u64,
    pub last_edit_chunks: u32,
    pub last_edit_time: Duration,
}

pub struct Streamer {
    cfg: StreamConfig,
    source: Arc<dyn ColumnSource>,
    pool: WorkerPool,
    columns: FxHashMap<ColumnPos, Column>,
    /// Column offsets within R+1, sorted by (dx² + dz², dz, dx).
    offsets: Vec<IVec2>,
    /// Camera column and chunk y at the last sweep.
    center: Option<(ColumnPos, i32)>,
    /// Generated (or restored from `saved`, flagged `true`; the store keeps
    /// those until they are inserted) columns waiting to be inserted.
    ready_columns: Vec<ReadyColumn>,
    ready_meshes: Vec<ChunkMesh>,
    next_ticket: u64,
    /// The last scan found nothing to do; cleared by any state change.
    idle: bool,
    candidates: Vec<Candidate>,
    stats: StreamStats,
    /// Outstanding mesh jobs per position as (the column's load_epoch when
    /// submitted, snapshot epoch). Checks invariant 1 in debug builds: at
    /// most one job per chunk per load of its column.
    outstanding: FxHashMap<ChunkPos, Vec<(u64, u64)>>,
    /// The modified-column store: chunks of edited columns that were
    /// unloaded, restored instead of regenerated (edits survive unloading).
    /// In memory until Phase 5 saves put disk I/O behind it.
    saved: FxHashMap<ColumnPos, [Arc<Chunk>; COLUMN_CHUNKS]>,
    /// Mesher buffers for synchronous edit remeshes.
    edit_scratch: MeshScratch,
}

/// A column ready to insert: (ticket, column, chunks, generation time,
/// restored from the modified-column store).
type ReadyColumn = (u64, ColumnPos, GeneratedColumn, Duration, bool);

impl Streamer {
    pub fn new(cfg: StreamConfig, source: Arc<dyn ColumnSource>, workers: usize) -> Self {
        let mut s = Self {
            cfg,
            source,
            pool: WorkerPool::new(workers),
            columns: FxHashMap::default(),
            offsets: Vec::new(),
            center: None,
            ready_columns: Vec::new(),
            ready_meshes: Vec::new(),
            next_ticket: 1,
            idle: false,
            candidates: Vec::new(),
            stats: StreamStats::default(),
            outstanding: FxHashMap::default(),
            saved: FxHashMap::default(),
            edit_scratch: MeshScratch::default(),
        };
        s.set_radius(cfg.radius);
        s
    }

    pub fn config(&self) -> &StreamConfig {
        &self.cfg
    }

    pub fn workers(&self) -> usize {
        self.pool.workers()
    }

    /// Changes the mesh radius. Columns beyond the new R+3 are unloaded and
    /// new work is scheduled on the next tick.
    pub fn set_radius(&mut self, r: u32) {
        self.cfg.radius = r.clamp(MIN_RADIUS, MAX_RADIUS);
        self.offsets = column_offsets(self.cfg.radius);
        self.center = None; // force a sweep
        self.idle = false;
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    /// One frame of streaming; see the module docs for the steps.
    pub fn tick(&mut self, world: &mut World, view: &StreamView, sink: &mut impl MeshSink) {
        let cam = (view.column(), view.chunk_y());
        self.stats.sweep_time = Duration::ZERO;
        if self.center != Some(cam) {
            if self.center.map(|c| c.0) != Some(cam.0) {
                let t = Instant::now();
                self.sweep(cam.0, world, sink);
                self.stats.sweep_time = t.elapsed();
            }
            self.center = Some(cam);
            self.idle = false;
        }
        while let Some(done) = self.pool.try_recv() {
            self.accept(done);
        }
        let start = Instant::now();
        self.apply_columns(world);
        self.apply_meshes(view, sink, start);
        self.stats.apply_time = start.elapsed();
        let t = Instant::now();
        self.schedule(world, view, sink);
        self.stats.schedule_time = t.elapsed();
        self.update_stats(world);
    }

    /// Ticks (with an unlimited budget) until everything around `view` is
    /// generated, meshed and applied. Blocks; for screenshots and the bench.
    pub fn settle(&mut self, world: &mut World, view: &StreamView, sink: &mut impl MeshSink) {
        let budget = self.cfg.budget;
        self.cfg.budget = ApplyBudget::UNLIMITED;
        loop {
            self.tick(world, view, sink);
            if self.is_settled() {
                break;
            }
            if let Some(done) = self.pool.recv_timeout(Duration::from_millis(50)) {
                self.accept(done);
            }
        }
        self.cfg.budget = budget;
    }

    /// Every column to generate is loaded (or failed), and every chunk of a
    /// column within R (and V) has its mesh applied, unless a neighbour
    /// column failed (then the hole is the visible bug report).
    pub fn is_settled(&self) -> bool {
        let Some((center, cy)) = self.center else {
            return false;
        };
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        self.offsets.iter().all(|&d| {
            let col = ColumnPos(center.0 + d);
            let Some(c) = self.columns.get(&col) else {
                return false;
            };
            match c.state {
                ColumnState::Generating { .. } => false,
                ColumnState::Failed => true,
                ColumnState::Loaded => d.length_squared() > r2 || self.column_complete(col, c, cy),
            }
        })
    }

    /// All wanted chunks of a loaded column are meshed, or they never can be
    /// because a neighbour failed.
    fn column_complete(&self, col: ColumnPos, c: &Column, cam_cy: i32) -> bool {
        if c.loaded_neighbours < 8 {
            return NEIGHBOURS.iter().any(|d| {
                self.columns
                    .get(&ColumnPos(col.0 + *d))
                    .is_some_and(|n| n.state == ColumnState::Failed)
            });
        }
        self.wanted_chunks(cam_cy)
            .all(|y| c.mesh[y] == MeshState::Done)
    }

    /// These chunks' snapshots changed (from `World::set_block`); remesh
    /// them in the background.
    pub fn mark_dirty(&mut self, chunks: &[ChunkPos]) {
        for &pos in chunks {
            let Some(c) = self.columns.get_mut(&ColumnPos::of_chunk(pos)) else {
                continue;
            };
            let Some(m) = c.mesh.get_mut(pos.0.y as usize) else {
                continue;
            };
            *m = match *m {
                MeshState::Done | MeshState::Needed => MeshState::Needed,
                MeshState::InFlight | MeshState::InFlightDirty => MeshState::InFlightDirty,
            };
            self.idle = false;
        }
    }

    /// Applies the remesh of one edit synchronously: marks the edited column
    /// modified and meshes every dirty chunk now, on this thread, so the
    /// whole edit (owner and border neighbours) lands in one frame with no
    /// crack. A chunk whose column isn't ready falls back to [`Self::mark_dirty`].
    /// In-flight background results for these chunks carry an older epoch
    /// and are dropped as [`Upsert::Stale`]. Returns the chunks meshed.
    pub fn apply_edit(
        &mut self,
        world: &mut World,
        edited: IVec3,
        dirty: &[ChunkPos],
        sink: &mut impl MeshSink,
    ) -> u32 {
        let start = Instant::now();
        self.mark_modified(ColumnPos::of_block(edited.x, edited.z));
        let mut meshed = 0;
        for &pos in dirty {
            let col = ColumnPos::of_chunk(pos);
            let ready = self
                .columns
                .get(&col)
                .is_some_and(|c| c.is_loaded() && c.loaded_neighbours == 8);
            if !ready {
                self.mark_dirty(&[pos]);
                continue;
            }
            let result = match world.mesh_plan(pos) {
                MeshPlan::Job(nb) => {
                    let m = mesh_chunk(&nb.to_mesh_input(), &mut self.edit_scratch);
                    sink.upsert(&m)
                }
                MeshPlan::Empty { epoch } => sink.upsert(&ChunkMesh::empty(pos, epoch)),
                MeshPlan::Absent => continue,
            };
            self.count_upsert(result);
            meshed += 1;
            let c = self.columns.get_mut(&col).expect("checked above");
            let m = &mut c.mesh[pos.0.y as usize];
            *m = match *m {
                MeshState::Done | MeshState::Needed => MeshState::Done,
                MeshState::InFlight | MeshState::InFlightDirty => MeshState::InFlight,
            };
        }
        self.idle = false;
        self.stats.edit_remeshed += meshed as u64;
        self.stats.last_edit_chunks = meshed;
        self.stats.last_edit_time = start.elapsed();
        meshed
    }

    /// Marks a column edited: on unload its chunks go to the modified-column
    /// store. `World::set_block` already records this for every write path
    /// (drained at unload); this flag also marks restored columns.
    pub fn mark_modified(&mut self, col: ColumnPos) {
        if let Some(c) = self.columns.get_mut(&col) {
            c.modified = true;
        }
    }

    fn count_upsert(&mut self, r: Upsert) {
        match r {
            Upsert::Applied => {}
            Upsert::Stale => self.stats.stale_dropped += 1,
            Upsert::Refused => self.stats.rejected += 1,
        }
    }

    /// Horizontal block distance from the camera to the nearest in-view
    /// column within R whose chunks (within V) aren't all meshed: how close
    /// missing terrain is. `None` when there is no hole.
    pub fn nearest_hole(&self, view: &StreamView) -> Option<f32> {
        self.nearest_hole_where(view, true)
    }

    /// Like [`Self::nearest_hole`], but in every direction, not just in
    /// view: how far the fog may reach without revealing a hole when the
    /// camera turns (used while the fog follows a raised render distance).
    pub fn nearest_hole_all_around(&self, view: &StreamView) -> Option<f32> {
        self.nearest_hole_where(view, false)
    }

    fn nearest_hole_where(&self, view: &StreamView, in_view_only: bool) -> Option<f32> {
        let center = view.column();
        let cy = view.chunk_y();
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        let eye = Vec3::new(view.cam_frac.x, 0.0, view.cam_frac.z);
        let mut best: Option<f32> = None;
        for &d in &self.offsets {
            let d2 = d.length_squared();
            if d2 > r2 {
                break; // sorted by distance
            }
            // Any point of column d is at least (|d| − √2)·32 blocks from an
            // eye in the centre column; past `best` nothing can be nearer.
            if best.is_some_and(|b| ((d2 as f32).sqrt() - 1.5) * CHUNK_SIZE as f32 > b) {
                break;
            }
            let col = ColumnPos(center.0 + d);
            let complete = self.columns.get(&col).is_some_and(|c| {
                c.state == ColumnState::Failed
                    || (c.is_loaded() && self.column_complete(col, c, cy))
            });
            if complete || (in_view_only && !column_in_view(view, col)) {
                continue;
            }
            // Nearest point of the column's square to the eye.
            let o = col.origin() - IVec2::new(view.cam_block.x, view.cam_block.z);
            let min = Vec3::new(o.x as f32, 0.0, o.y as f32);
            let max = min + Vec3::new(CHUNK_SIZE as f32, 0.0, CHUNK_SIZE as f32);
            let dist = (eye.clamp(min, max) - eye).length();
            best = Some(best.map_or(dist, |b| b.min(dist)));
        }
        best
    }

    /// Chunk heights to mesh for a camera at chunk height `cam_cy`.
    fn wanted_chunks(&self, cam_cy: i32) -> impl Iterator<Item = usize> + use<> {
        let v = self.cfg.vertical as i32;
        (0..COLUMN_CHUNKS).filter(move |&y| (y as i32 - cam_cy).abs() <= v)
    }

    /// Unloads every column beyond R+3 of `center` and pulls their queued
    /// jobs off the board.
    fn sweep(&mut self, center: ColumnPos, world: &mut World, sink: &mut impl MeshSink) {
        let keep = (self.cfg.radius + UNLOAD_MARGIN) as i32;
        let far: Vec<ColumnPos> = self
            .columns
            .keys()
            .filter(|c| (c.0 - center.0).length_squared() > keep * keep)
            .copied()
            .collect();
        for col in far {
            self.unload(col, world, sink);
        }
        let columns = &self.columns;
        let removed = self.pool.retain_queued(|job| match job {
            Job::Generate { ticket, col, .. } => columns
                .get(col)
                .is_some_and(|c| c.state == ColumnState::Generating { ticket: *ticket }),
            Job::Mesh(nb) => columns
                .get(&ColumnPos::of_chunk(nb.pos))
                .is_some_and(|c| c.is_loaded() && nb.epoch >= c.load_epoch),
        });
        for job in &removed {
            if let Job::Mesh(nb) = job {
                self.forget_outstanding(nb.pos, nb.epoch);
            }
        }
        world.reserve(columns_within(keep as u32) * COLUMN_CHUNKS);
        self.idle = false;
    }

    fn unload(&mut self, col: ColumnPos, world: &mut World, sink: &mut impl MeshSink) {
        // Taken whatever the state, so the record never outlives a load.
        let edited = world.take_column_edited(col);
        let Some(c) = self.columns.remove(&col) else {
            return;
        };
        if c.is_loaded() {
            let mut chunks = Vec::with_capacity(COLUMN_CHUNKS);
            for cy in 0..COLUMN_CHUNKS as i32 {
                let pos = col.chunk(cy);
                chunks.extend(world.remove_chunk(pos));
                sink.remove(pos);
            }
            if c.modified || edited {
                match <[Arc<Chunk>; COLUMN_CHUNKS]>::try_from(chunks) {
                    Ok(chunks) => {
                        self.saved.insert(col, chunks);
                    }
                    Err(chunks) => {
                        // A loaded column always holds every chunk.
                        debug_assert!(false, "{col:?} unloaded with {} chunks", chunks.len());
                        log::error!("edits of {col:?} lost: only {} chunks", chunks.len());
                    }
                }
            }
            for d in NEIGHBOURS {
                if let Some(n) = self.columns.get_mut(&ColumnPos(col.0 + d))
                    && n.is_loaded()
                {
                    n.loaded_neighbours -= 1;
                }
            }
        }
    }

    /// Files a finished job's result for application.
    fn accept(&mut self, done: Done) {
        self.stats.busy_ns += done.busy.as_nanos() as u64;
        match done.output {
            Ok(Output::Column {
                ticket,
                col,
                column,
            }) => self
                .ready_columns
                .push((ticket, col, column, done.busy, false)),
            Ok(Output::Mesh(m)) => {
                self.forget_outstanding(m.pos, m.epoch);
                self.ready_meshes.push(m);
            }
            Err(p) => match p.target {
                JobTarget::Column { ticket, col } => {
                    log::error!("generating column {col:?} panicked: {}", p.what);
                    if let Some(c) = self.columns.get_mut(&col)
                        && c.state == (ColumnState::Generating { ticket })
                    {
                        c.state = ColumnState::Failed;
                    }
                }
                JobTarget::Chunk { pos, epoch } => {
                    log::error!("meshing chunk {pos:?} panicked: {}", p.what);
                    self.forget_outstanding(pos, epoch);
                    // Leave a visible hole rather than retrying a bug forever.
                    if let Some(c) = self.columns.get_mut(&ColumnPos::of_chunk(pos)) {
                        c.mesh[pos.0.y as usize] = MeshState::Done;
                    }
                }
            },
        }
    }

    /// Inserts generated columns (oldest first, up to the budget).
    fn apply_columns(&mut self, world: &mut World) {
        let n = self.ready_columns.len().min(self.cfg.budget.columns);
        let batch: Vec<_> = self.ready_columns.drain(..n).collect();
        for (ticket, col, gc, busy, restored) in batch {
            let current = self.columns.get(&col).map(|c| c.state);
            if current != Some(ColumnState::Generating { ticket }) {
                self.stats.stale_dropped += 1;
                // A stale restored entry needs nothing: `saved` still holds
                // the edits (a newer request queued its own copy).
                continue;
            }
            if restored {
                self.saved.remove(&col);
            }
            let mut dense = 0;
            for (cy, chunk) in gc.chunks.into_iter().enumerate() {
                dense += chunk.as_dense().is_some() as u8;
                world.insert_chunk_arc(col.chunk(cy as i32), chunk);
            }
            let mut own = 0;
            for d in NEIGHBOURS {
                let Some(n) = self.columns.get_mut(&ColumnPos(col.0 + d)) else {
                    continue;
                };
                if !n.is_loaded() {
                    continue;
                }
                n.loaded_neighbours += 1;
                own += 1;
                // Its padding now includes our chunks. Under the readiness
                // rule it can only have meshes if we were loaded before
                // (unload, reload); remesh them so they match our data.
                for m in &mut n.mesh {
                    *m = match *m {
                        MeshState::Done => MeshState::Needed,
                        MeshState::InFlight => MeshState::InFlightDirty,
                        other => other,
                    };
                }
            }
            let c = self.columns.get_mut(&col).expect("checked above");
            c.state = ColumnState::Loaded;
            c.load_epoch = world.epoch();
            c.loaded_neighbours = own;
            c.dense = dense;
            c.mesh = [MeshState::Needed; COLUMN_CHUNKS];
            if !restored {
                self.stats.columns_generated += 1;
                self.stats.gen_ns += busy.as_nanos() as u64;
            }
            self.idle = false;
        }
    }

    /// Applies finished meshes nearest-first until the time or byte budget is
    /// spent (always at least one). The rest wait for the next frame.
    fn apply_meshes(&mut self, view: &StreamView, sink: &mut impl MeshSink, start: Instant) {
        if self.ready_meshes.is_empty() {
            return;
        }
        let cam = ChunkPos::of_block(view.cam_block).0;
        // Farthest first, so popping from the back yields the nearest.
        self.ready_meshes
            .sort_unstable_by_key(|m| std::cmp::Reverse(((m.pos.0 - cam).length_squared(), m.pos)));
        let mut bytes = 0usize;
        let budget = self.cfg.budget;
        while let Some(m) = self.ready_meshes.pop() {
            let col = ColumnPos::of_chunk(m.pos);
            if !mesh_result_applies(self.columns.get(&col), m.epoch) {
                self.stats.stale_dropped += 1;
                continue;
            }
            // Retrying a refused mesh would fail the same way every frame
            // (the sink logs why), so it counts as done but is reported. A
            // stale one lost to a newer synchronous edit remesh.
            let result = sink.upsert(&m);
            self.count_upsert(result);
            let c = self.columns.get_mut(&col).expect("checked above");
            let state = &mut c.mesh[m.pos.0.y as usize];
            *state = match *state {
                MeshState::InFlightDirty => MeshState::Needed,
                _ => MeshState::Done,
            };
            if m.quads.is_empty() {
                self.stats.empty_meshes += 1;
            } else {
                self.stats.chunks_meshed += 1;
            }
            self.idle = false;
            bytes += m.quads.len() * size_of::<crate::mesh::Quad>();
            if bytes >= budget.bytes || start.elapsed() >= budget.time {
                break;
            }
        }
    }

    /// Scans for wanted work and submits the most urgent jobs. The scan runs
    /// even when no job slot is free, so `pending` stays current while
    /// streaming is busiest (and buried chunks still resolve).
    fn schedule(&mut self, world: &World, view: &StreamView, sink: &mut impl MeshSink) {
        if self.idle {
            return;
        }
        let free = self.cfg.max_in_flight.saturating_sub(self.pool.in_flight());
        self.scan(world, view, sink);
        if self.candidates.is_empty() {
            self.idle = true;
            self.stats.pending = 0;
            return;
        }
        let n = free.min(self.candidates.len());
        self.stats.pending = self.candidates.len() - n;
        if n == 0 {
            return;
        }
        if n < self.candidates.len() {
            self.candidates.select_nth_unstable(n - 1);
        }
        self.candidates[..n].sort_unstable();
        let center = view.column();
        let mut jobs = Vec::with_capacity(n);
        for i in 0..n {
            let cand = self.candidates[i];
            let col = ColumnPos(center.0 + IVec2::new(cand.dx, cand.dz));
            if cand.kind == 1 {
                let ticket = self.next_ticket;
                self.next_ticket += 1;
                let mut column = Column::generating(ticket);
                if let Some(chunks) = self.saved.get(&col).cloned() {
                    // An edited column comes back from the store, no job.
                    // The store keeps it until `apply_columns` inserts it:
                    // swept away and wanted again before that, it must
                    // restore again, not regenerate (that lost the edits).
                    column.modified = true;
                    self.columns.insert(col, column);
                    self.ready_columns.push((
                        ticket,
                        col,
                        GeneratedColumn { chunks },
                        Duration::ZERO,
                        true,
                    ));
                    continue;
                }
                self.columns.insert(col, column);
                jobs.push(Job::Generate {
                    ticket,
                    col,
                    source: self.source.clone(),
                });
            } else {
                let pos = col.chunk(cand.cy);
                match world.mesh_plan(pos) {
                    MeshPlan::Job(nb) => {
                        self.debug_check_ready(col);
                        let load_epoch = self.columns[&col].load_epoch;
                        let out = self.outstanding.entry(pos).or_default();
                        debug_assert!(
                            !out.iter().any(|&(l, _)| l == load_epoch),
                            "two mesh jobs in flight for {pos:?}"
                        );
                        out.push((load_epoch, nb.epoch));
                        jobs.push(Job::Mesh(nb));
                        self.columns.get_mut(&col).unwrap().mesh[cand.cy as usize] =
                            MeshState::InFlight;
                    }
                    MeshPlan::Empty { epoch } => {
                        // The scan already handles these; only reachable if
                        // the world changed in between, which it can't here.
                        sink.upsert(&ChunkMesh::empty(pos, epoch));
                        self.columns.get_mut(&col).unwrap().mesh[cand.cy as usize] =
                            MeshState::Done;
                    }
                    MeshPlan::Absent => debug_assert!(false, "meshing absent chunk {pos:?}"),
                }
            }
        }
        // One lock and one round of wake-ups: per-job submits made the
        // waking workers fight the main thread for the board lock.
        self.pool.submit_batch(jobs);
    }

    /// Collects candidates: absent columns within R+1 to generate, and
    /// `Needed` chunks of ready columns within R to mesh. Chunks that can't
    /// have faces are resolved on the spot (an empty mesh costs no job).
    fn scan(&mut self, world: &World, view: &StreamView, sink: &mut impl MeshSink) {
        self.candidates.clear();
        let center = view.column();
        let cam_cy = view.chunk_y();
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        let v = self.cfg.vertical as i32;
        for &d in &self.offsets {
            let col = ColumnPos(center.0 + d);
            let d2 = d.length_squared();
            let near = d2 <= 4;
            let Some(c) = self.columns.get_mut(&col) else {
                let tier = if near {
                    0
                } else if column_in_view(view, col) {
                    1
                } else {
                    2
                };
                self.candidates.push(Candidate {
                    tier,
                    dist2: d2,
                    kind: 1,
                    dz: d.y,
                    dx: d.x,
                    cy: 0,
                });
                continue;
            };
            if !c.is_loaded() || c.loaded_neighbours < 8 || d2 > r2 {
                continue;
            }
            for cy in 0..COLUMN_CHUNKS as i32 {
                if c.mesh[cy as usize] != MeshState::Needed || (cy - cam_cy).abs() > v {
                    continue;
                }
                let pos = col.chunk(cy);
                if world.faces_possible(pos) == Some(false) {
                    sink.upsert(&ChunkMesh::empty(pos, world.epoch()));
                    c.mesh[cy as usize] = MeshState::Done;
                    self.stats.empty_meshes += 1;
                    continue;
                }
                let dy = cy - cam_cy;
                let tier = if near {
                    0
                } else if chunk_in_view(view, pos) {
                    1
                } else {
                    2
                };
                self.candidates.push(Candidate {
                    tier,
                    dist2: d2 + dy * dy,
                    kind: 0,
                    dz: d.y,
                    dx: d.x,
                    cy,
                });
            }
        }
    }

    /// Invariant 2: a chunk is only meshed once all 8 neighbour columns are
    /// loaded. Recomputed from the map in debug builds.
    fn debug_check_ready(&self, col: ColumnPos) {
        debug_assert!(
            NEIGHBOURS.iter().all(|d| self
                .columns
                .get(&ColumnPos(col.0 + *d))
                .is_some_and(Column::is_loaded)),
            "meshing {col:?} before its neighbours loaded"
        );
    }

    fn forget_outstanding(&mut self, pos: ChunkPos, epoch: u64) {
        if let Some(v) = self.outstanding.get_mut(&pos) {
            v.retain(|&(_, e)| e != epoch);
            if v.is_empty() {
                self.outstanding.remove(&pos);
            }
        }
    }

    fn update_stats(&mut self, world: &World) {
        let s = &mut self.stats;
        s.loaded_columns = self.columns.values().filter(|c| c.is_loaded()).count();
        s.loaded_chunks = s.loaded_columns * COLUMN_CHUNKS;
        s.dense_chunks = self.columns.values().map(|c| c.dense as usize).sum();
        s.in_flight = self.pool.in_flight();
        s.ready = self.ready_columns.len() + self.ready_meshes.len();
        s.busy_ns = self.pool.busy_ns_total();
        s.saved_columns = self.saved.len();
        s.block_bytes = (s.dense_chunks * CHUNK_VOLUME) as u64
            + (s.loaded_chunks * size_of::<Chunk>()) as u64
            + world.capacity() as u64 * 24;
    }
}

/// Whether column offset `d` must be generated for mesh radius `r`: it is
/// within the mesh disc `dx² + dz² ≤ r²` or next to (8-neighbourhood) a
/// column that is.
fn generate_wanted(d: IVec2, r: i32) -> bool {
    NEIGHBOURS
        .iter()
        .chain(&[IVec2::ZERO])
        .any(|n| (d + *n).length_squared() <= r * r)
}

/// Column offsets to generate for mesh radius `r` (the mesh disc dilated by
/// one column), nearest first; ties by (dz, dx), so the order is
/// deterministic. The mesh disc is a prefix of it.
fn column_offsets(r: u32) -> Vec<IVec2> {
    let r = r as i32;
    let mut v: Vec<IVec2> = (-r - 1..=r + 1)
        .flat_map(|dz| (-r - 1..=r + 1).map(move |dx| IVec2::new(dx, dz)))
        .filter(|&d| generate_wanted(d, r))
        .collect();
    v.sort_by_key(|d| (d.length_squared(), d.y, d.x));
    v
}

/// The column's full-height box (y 0..256) against the camera frustum.
fn column_in_view(view: &StreamView, col: ColumnPos) -> bool {
    let o = col.origin();
    let min = (IVec3::new(o.x, 0, o.y) - view.cam_block).as_vec3();
    let max = min
        + Vec3::new(
            CHUNK_SIZE as f32,
            (COLUMN_CHUNKS as i32 * CHUNK_SIZE) as f32,
            CHUNK_SIZE as f32,
        );
    view.frustum.intersects_aabb(min, max)
}

fn chunk_in_view(view: &StreamView, pos: ChunkPos) -> bool {
    let min = (pos.origin() - view.cam_block).as_vec3();
    view.frustum
        .intersects_aabb(min, min + Vec3::splat(CHUNK_SIZE as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Block;
    use crate::chunk::{dense_filled, local_index};
    use crate::mesh::{MeshScratch, mesh_chunk};
    use crate::worldgen::GenScratch;
    use glam::{DVec3, UVec3};
    use rustc_hash::FxHashSet;

    /// Cheap fake terrain: stone up to a height that varies by column, with
    /// a few blocks poking up so meshes differ between neighbours.
    struct TestGen;
    impl ColumnSource for TestGen {
        fn generate_column(&self, col: ColumnPos, _: &mut GenScratch) -> GeneratedColumn {
            let h = 36 + (col.0.x * 3 + col.0.y * 5).rem_euclid(7);
            let chunks = std::array::from_fn(|cy| {
                let y0 = cy as i32 * 32;
                Arc::new(if y0 + 31 < h - 1 {
                    Chunk::uniform(Block::Stone)
                } else if y0 > h + 1 {
                    Chunk::uniform(Block::Air)
                } else {
                    let mut b = dense_filled(Block::Air);
                    for z in 0..32 {
                        for x in 0..32 {
                            let top = h + ((x * 7 + z * 3) % 3) as i32;
                            for y in 0..32 {
                                if y0 + y as i32 <= top {
                                    b[local_index(UVec3::new(x, y, z))] = Block::Stone;
                                }
                            }
                        }
                    }
                    Chunk::from_dense(b)
                })
            });
            GeneratedColumn { chunks }
        }
    }

    /// Records meshes with the same epoch rule as `ChunkStore`.
    #[derive(Default)]
    struct Sink {
        meshes: FxHashMap<ChunkPos, ChunkMesh>,
        epochs: FxHashMap<ChunkPos, u64>,
        upserts: u64,
    }
    impl MeshSink for Sink {
        fn upsert(&mut self, m: &ChunkMesh) -> Upsert {
            if self.epochs.get(&m.pos).is_some_and(|&e| m.epoch < e) {
                return Upsert::Stale;
            }
            self.upserts += 1;
            let e = self.epochs.entry(m.pos).or_insert(m.epoch);
            *e = (*e).max(m.epoch);
            if m.quads.is_empty() {
                self.meshes.remove(&m.pos);
            } else {
                self.meshes.insert(m.pos, m.clone());
            }
            Upsert::Applied
        }
        fn remove(&mut self, pos: ChunkPos) {
            self.meshes.remove(&pos);
            self.epochs.remove(&pos);
        }
    }

    fn view_at(x: f64, z: f64, yaw: f32) -> StreamView {
        view_at_y(x, 60.5, z, yaw)
    }

    fn view_at_y(x: f64, y: f64, z: f64, yaw: f32) -> StreamView {
        let cam = Camera::new(DVec3::new(x, y, z), yaw.to_radians(), -0.2);
        StreamView::new(&cam, 16.0 / 9.0)
    }

    fn streamer(r: u32, workers: usize) -> Streamer {
        Streamer::new(StreamConfig::new(r, workers), Arc::new(TestGen), workers)
    }

    /// Every meshed chunk shown by the sink equals a fresh mesh of the
    /// current world, and every chunk the streamer calls done is shown.
    fn assert_consistent(s: &Streamer, w: &World, sink: &Sink, view: &StreamView) {
        assert!(s.is_settled());
        let center = view.column();
        let r2 = (s.cfg.radius * s.cfg.radius) as i32;
        let mut scratch = MeshScratch::default();
        for d in &s.offsets {
            if d.length_squared() > r2 {
                continue;
            }
            for cy in 0..COLUMN_CHUNKS as i32 {
                let pos = ColumnPos(center.0 + *d).chunk(cy);
                let fresh = w
                    .mesh_input(pos)
                    .map(|i| mesh_chunk(&i, &mut scratch).quads);
                let fresh = fresh.filter(|q| !q.is_empty());
                let shown = sink.meshes.get(&pos).map(|m| m.quads.clone());
                assert_eq!(shown, fresh, "{pos:?}");
            }
        }
    }

    #[test]
    fn offsets_are_sorted_and_cover_every_neighbour() {
        for r in [2, 5, 12] {
            let v = column_offsets(r);
            let r = r as i32;
            assert_eq!(v[0], IVec2::ZERO);
            assert!(v.windows(2).all(|w| (w[0].length_squared(), w[0].y, w[0].x)
                < (w[1].length_squared(), w[1].y, w[1].x)));
            let set: FxHashSet<_> = v.iter().map(|d| (d.x, d.y)).collect();
            for dz in -r - 3..=r + 3 {
                for dx in -r - 3..=r + 3 {
                    let d = IVec2::new(dx, dz);
                    // Every neighbour of a meshed column is generated...
                    if d.length_squared() <= r * r {
                        for n in NEIGHBOURS {
                            assert!(set.contains(&(dx + n.x, dz + n.y)), "r {r} {d}");
                        }
                    }
                    // ...nothing else is, and all of it is kept until R+3.
                    assert_eq!(set.contains(&(dx, dz)), generate_wanted(d, r));
                    if set.contains(&(dx, dz)) {
                        assert!(d.length_squared() <= (r + 3) * (r + 3) - 2 * r);
                    }
                }
            }
            assert_eq!(column_offsets(r as u32), v, "deterministic");
            // The mesh disc is a prefix.
            let disc = v.iter().take_while(|d| d.length_squared() <= r * r).count();
            assert_eq!(disc, columns_within(r as u32));
        }
    }

    #[test]
    fn tiers_prefer_near_then_visible() {
        let view = view_at(16.0, 16.0, 0.0); // looking +X
        let near_behind = Candidate {
            tier: 0,
            dist2: 4,
            kind: 1,
            dz: 0,
            dx: -2,
            cy: 0,
        };
        assert!(!column_in_view(&view, ColumnPos::new(-3, 0)));
        assert!(column_in_view(&view, ColumnPos::new(6, 0)));
        let far_ahead = Candidate {
            tier: 1,
            dist2: 36,
            kind: 1,
            dz: 0,
            dx: 6,
            cy: 0,
        };
        let mid_behind = Candidate {
            tier: 2,
            dist2: 9,
            kind: 1,
            dz: 0,
            dx: -3,
            cy: 0,
        };
        let mut v = vec![mid_behind, far_ahead, near_behind];
        v.sort();
        assert_eq!(v, [near_behind, far_ahead, mid_behind]);
    }

    #[test]
    fn staleness_rule() {
        let mut c = Column::generating(1);
        assert!(!mesh_result_applies(Some(&c), 100), "not loaded");
        c.state = ColumnState::Loaded;
        c.load_epoch = 50;
        assert!(mesh_result_applies(Some(&c), 50));
        assert!(!mesh_result_applies(Some(&c), 49), "from an earlier load");
        assert!(!mesh_result_applies(None, 100), "unloaded");
    }

    /// Settles, then compares every shown mesh against a fresh one; with 1
    /// and 4 workers the shown set is identical (invariants 2, 5).
    #[test]
    fn settle_is_complete_and_worker_count_independent() {
        let view = view_at(40.0, -70.0, 30.0);
        let mut shown = Vec::new();
        for workers in [1, 4] {
            let mut s = streamer(3, workers);
            let mut w = World::new();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            assert_consistent(&s, &w, &sink, &view);
            let mut v: Vec<(ChunkPos, Vec<crate::mesh::Quad>)> = sink
                .meshes
                .iter()
                .map(|(p, m)| (*p, m.quads.clone()))
                .collect();
            v.sort_by_key(|e| e.0);
            assert!(!v.is_empty());
            shown.push(v);
        }
        assert_eq!(shown[0], shown[1]);
    }

    /// Walk away and back, ticking a few frames at each step so results
    /// arrive late and out of order: memory stays bounded, stale results are
    /// dropped (invariants 3, 4, 7) and the final state is exact.
    #[test]
    fn moving_away_and_back_is_bounded_and_exact() {
        let mut s = streamer(MIN_RADIUS, 4);
        let mut w = World::new();
        let mut sink = Sink::default();
        let bound = columns_within(MIN_RADIUS + UNLOAD_MARGIN);
        let path: Vec<f64> = (0..=14)
            .chain((0..=14).rev())
            .map(|i| i as f64 * 32.0)
            .collect();
        for &x in &path {
            for _ in 0..3 {
                s.tick(&mut w, &view_at(x + 5.0, 5.0, 0.0), &mut sink);
                assert!(s.stats().loaded_columns <= bound);
                assert!(s.columns.len() <= bound);
                assert_eq!(w.len(), s.stats().loaded_columns * COLUMN_CHUNKS);
            }
        }
        let view = view_at(5.0, 5.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        assert_consistent(&s, &w, &sink, &view);
        // Nothing outside R+3 is resident in the sink either.
        for p in sink.meshes.keys() {
            assert!(w.chunk(*p).is_some(), "{p:?} shown but unloaded");
        }
    }

    /// Stepping back and forth across a column border unloads nothing.
    #[test]
    fn hysteresis() {
        let mut s = streamer(3, 2);
        let mut w = World::new();
        let mut sink = Sink::default();
        s.settle(&mut w, &view_at(31.0, 5.0, 0.0), &mut sink);
        let loaded = s.stats().loaded_columns;
        for i in 0..10 {
            let x = if i % 2 == 0 { 33.0 } else { 31.0 };
            s.tick(&mut w, &view_at(x, 5.0, 0.0), &mut sink);
            assert!(s.stats().loaded_columns >= loaded, "unloaded at step {i}");
        }
    }

    /// Edits made while meshes are in flight end in meshes that show them
    /// (invariant 6).
    #[test]
    fn edits_during_flight_are_reflected() {
        let mut s = streamer(3, 4);
        let mut w = World::new();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        // Load the 3×3 around the camera, then edit while meshing.
        for _ in 0..200 {
            s.tick(&mut w, &view, &mut sink);
            if s.pool.in_flight() > 0 && w.len() >= 9 * COLUMN_CHUNKS {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        for i in 0..20 {
            let p = IVec3::new(i * 3 - 30, 44, 16 + i);
            if let Some(dirty) = w.set_block(p, Block::Air) {
                s.mark_dirty(dirty.as_slice());
            }
            if let Some(dirty) = w.set_block(p + IVec3::Y * 4, Block::Sand) {
                s.mark_dirty(dirty.as_slice());
            }
            s.tick(&mut w, &view, &mut sink);
        }
        s.settle(&mut w, &view, &mut sink);
        assert_consistent(&s, &w, &sink, &view);
    }

    #[test]
    fn set_radius_shrinks_and_grows() {
        let mut s = streamer(6, 4);
        let mut w = World::new();
        let mut sink = Sink::default();
        let view = view_at(5.0, 5.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let big = s.stats().loaded_columns;
        s.set_radius(4);
        s.tick(&mut w, &view, &mut sink);
        let small = s.stats().loaded_columns;
        assert!(small <= columns_within(4 + UNLOAD_MARGIN) && small < big);
        s.set_radius(7);
        s.settle(&mut w, &view, &mut sink);
        assert!(s.stats().loaded_columns >= columns_within(8));
        assert_consistent(&s, &w, &sink, &view);
        assert!(s.nearest_hole(&view).is_none());
    }

    /// A camera above the world top or below the floor still wants every
    /// chunk of the terrain: the vertical window uses the camera's chunk y
    /// clamped into the world (it once dropped the ground above y ≈ 288).
    #[test]
    fn camera_outside_the_world_height_still_meshes_the_terrain() {
        for y in [300.5, 600.5, 5000.5, -300.5] {
            let mut s = streamer(4, 4);
            let mut w = World::new();
            let mut sink = Sink::default();
            let view = view_at_y(5.0, y, 5.0, 0.0);
            s.settle(&mut w, &view, &mut sink);
            assert_consistent(&s, &w, &sink, &view);
            assert!(s.nearest_hole_all_around(&view).is_none());
            // The surface chunk (TestGen's ground is at y 36..45) is shown.
            assert!(
                sink.meshes.contains_key(&ColumnPos::new(0, 0).chunk(1)),
                "y {y}"
            );
        }
    }

    /// A refused upsert is counted, not silently treated as shown.
    #[test]
    fn refused_meshes_are_counted() {
        struct Refusing(Sink);
        impl MeshSink for Refusing {
            fn upsert(&mut self, m: &ChunkMesh) -> Upsert {
                if m.quads.is_empty() {
                    self.0.upsert(m)
                } else {
                    Upsert::Refused
                }
            }
            fn remove(&mut self, pos: ChunkPos) {
                self.0.remove(pos);
            }
        }
        let mut s = streamer(4, 2);
        let mut w = World::new();
        let mut sink = Refusing(Sink::default());
        let view = view_at(5.0, 5.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let st = s.stats();
        assert!(st.rejected > 0 && st.rejected == st.chunks_meshed, "{st:?}");
    }

    /// The all-around query sees holes behind the camera that the in-view
    /// one skips, and its early exit finds the true minimum.
    #[test]
    fn nearest_hole_all_around_matches_brute_force() {
        let mut s = streamer(6, 2);
        let mut w = World::new();
        let mut sink = Sink::default();
        let view = view_at(5.0, 5.0, 0.0); // looking +X
        s.settle(&mut w, &view, &mut sink);
        // Unload a column behind the camera: a hole only all-around sees.
        let behind = ColumnPos::new(-3, 1);
        s.unload(behind, &mut w, &mut sink);
        assert!(!column_in_view(&view, behind));
        assert_eq!(s.nearest_hole(&view), None);
        let got = s.nearest_hole_all_around(&view).expect("a hole");
        // Brute force over the unloaded column and its now-unready
        // neighbours: the nearest point of each square to the eye at (5, 5).
        let brute = (-1..=1)
            .flat_map(|dz| (-1..=1).map(move |dx| (dx, dz)))
            .map(|(dx, dz)| {
                let o = ColumnPos(behind.0 + IVec2::new(dx, dz)).origin().as_vec2();
                let e = glam::Vec2::new(5.0, 5.0);
                (e.clamp(o, o + 32.0) - e).length()
            })
            .fold(f32::MAX, f32::min);
        assert!((got - brute).abs() < 1e-3, "{got} vs {brute}");
    }

    #[test]
    fn holes_are_reported_before_settling() {
        let mut s = streamer(3, 1);
        let mut w = World::new();
        let mut sink = Sink::default();
        let view = view_at(5.0, 5.0, 0.0);
        s.tick(&mut w, &view, &mut sink);
        assert_eq!(s.nearest_hole(&view), Some(0.0), "camera column is a hole");
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.nearest_hole(&view), None);
    }

    /// Settles a 3-radius world around (16, 16) and returns its parts.
    fn settled(workers: usize) -> (Streamer, World, Sink, StreamView) {
        let mut s = streamer(3, workers);
        let mut w = World::new();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        (s, w, sink, view)
    }

    /// An edit at a chunk corner (local x 31, z 0) upserts every dirty chunk
    /// within the `apply_edit` call, and the shown meshes match the world.
    #[test]
    fn edit_remeshes_every_dirty_chunk_at_once() {
        let (mut s, mut w, mut sink, view) = settled(2);
        // Top of the TestGen terrain at a column corner: (31, 40, 32).
        let p = IVec3::new(31, 40, 32);
        assert_eq!(w.get_block(p), Block::Stone);
        let dirty = w.set_block(p, Block::Air).unwrap();
        assert!(dirty.as_slice().len() >= 4, "{:?}", dirty.as_slice());
        let before = sink.upserts;
        let n = s.apply_edit(&mut w, p, dirty.as_slice(), &mut sink);
        assert_eq!(n as usize, dirty.as_slice().len());
        assert_eq!(sink.upserts - before, n as u64);
        // Consistent right away, without another tick.
        assert_consistent(&s, &w, &sink, &view);
        assert_eq!(s.stats().last_edit_chunks, n);
    }

    /// A background result in flight for an edited chunk loses to the
    /// synchronous remesh: reported `Stale` (not `rejected`), and the chunk
    /// ends `Done` with the edit shown.
    #[test]
    fn late_background_results_are_stale() {
        let (mut s, mut w, mut sink, view) = settled(1);
        let p = IVec3::new(5, 40, 5);
        let pos = ChunkPos::of_block(p);
        // A background remesh of that chunk, captured before the edit.
        let first = w.set_block(p + IVec3::Y * 3, Block::Sand).unwrap();
        s.mark_dirty(first.as_slice());
        s.schedule(&w, &view, &mut sink);
        let col = ColumnPos::of_chunk(pos);
        assert_eq!(s.columns[&col].mesh[pos.0.y as usize], MeshState::InFlight);
        // Now an edit, remeshed synchronously.
        let dirty = w.set_block(p, Block::Air).unwrap();
        s.apply_edit(&mut w, p, dirty.as_slice(), &mut sink);
        let rejected = s.stats().rejected;
        s.settle(&mut w, &view, &mut sink);
        assert!(s.stats().stale_dropped >= 1);
        assert_eq!(s.stats().rejected, rejected);
        assert_eq!(s.columns[&col].mesh[pos.0.y as usize], MeshState::Done);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// An edit next to a column that isn't ready falls back to `Needed`.
    #[test]
    fn edit_beside_unready_column_falls_back() {
        let mut s = streamer(3, 1);
        let mut w = World::new();
        let mut sink = Sink::default();
        // Load one column by hand (no neighbours).
        let col = ColumnPos::new(0, 0);
        s.columns.insert(col, Column::generating(1));
        s.ready_columns.push((
            1,
            col,
            TestGen.generate_column(col, &mut GenScratch::default()),
            Duration::ZERO,
            false,
        ));
        s.apply_columns(&mut w);
        let p = IVec3::new(5, 40, 5);
        let dirty = w.set_block(p, Block::Air).unwrap();
        assert_eq!(s.apply_edit(&mut w, p, dirty.as_slice(), &mut sink), 0);
        let pos = ChunkPos::of_block(p);
        assert_eq!(s.columns[&col].mesh[pos.0.y as usize], MeshState::Needed);
        assert!(s.columns[&col].modified);
    }

    /// Edit, move far enough to unload the column, come back: the edit is
    /// still there and the column came back without a generation job.
    #[test]
    fn edits_survive_unload_and_reload() {
        let (mut s, mut w, mut sink, view) = settled(2);
        let p = IVec3::new(5, 41, 5);
        let dirty = w.set_block(p, Block::Log).unwrap();
        s.apply_edit(&mut w, p, dirty.as_slice(), &mut sink);
        // Far enough that no column stays loaded by the hysteresis (R+3).
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        assert_eq!(w.block_if_loaded(p), None, "unloaded");
        assert_eq!(s.stats().saved_columns, 1);
        let generated = s.stats().columns_generated;
        let restored = ColumnPos::of_block(p.x, p.z);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(p), Block::Log, "the edit survived");
        assert_eq!(s.stats().saved_columns, 0);
        assert!(s.columns[&restored].modified);
        // Every other column was regenerated; this one was restored.
        let regenerated = s.stats().columns_generated - generated;
        assert_eq!(regenerated as usize, s.stats().loaded_columns - 1);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// A raw `World::set_block` (no `apply_edit`, no `mark_modified`) still
    /// survives unloading: the world records the edited column itself.
    #[test]
    fn raw_world_edits_survive_unload() {
        let (mut s, mut w, mut sink, view) = settled(2);
        let p = IVec3::new(5, 41, 5);
        let dirty = w.set_block(p, Block::Log).unwrap();
        s.mark_dirty(dirty.as_slice());
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        assert_eq!(s.stats().saved_columns, 1);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(p), Block::Log);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// A restored column swept away while still queued for insertion (here
    /// a zero column budget stands in for a backlog) and wanted again must
    /// come back restored, not regenerated: the edit used to be lost.
    #[test]
    fn restore_queued_then_unloaded_keeps_the_edit() {
        let (mut s, mut w, mut sink, view) = settled(2);
        let p = IVec3::new(5, 41, 5);
        let dirty = w.set_block(p, Block::Log).unwrap();
        s.apply_edit(&mut w, p, dirty.as_slice(), &mut sink);
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        assert_eq!(s.stats().saved_columns, 1);
        let budget = s.cfg.budget;
        s.cfg.budget.columns = 0;
        s.tick(&mut w, &view, &mut sink); // queues the restore
        s.tick(&mut w, &far, &mut sink); // sweeps it away, still queued
        s.tick(&mut w, &view, &mut sink); // wanted again
        s.cfg.budget = budget;
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(p), Block::Log, "the edit survived the race");
        assert!(s.columns[&ColumnPos::of_block(p.x, p.z)].modified);
        assert_eq!(s.stats().saved_columns, 0);
        assert_consistent(&s, &w, &sink, &view);
    }
}
