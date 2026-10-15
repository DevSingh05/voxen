//! Streaming the infinite world around the camera.
//!
//! The [`Streamer`] owns a per-column state machine. Each frame it
//! ([`Streamer::tick`]):
//! 1. unloads columns beyond R+3 when the camera changes column (sweep);
//! 2. drains finished jobs from the [`WorkerPool`];
//! 3. inserts generated columns (a few per frame) and applies column light;
//! 4. applies finished meshes, urgent edit remeshes first (outside the
//!    budget), then nearest first under a time/byte budget;
//! 5. submits urgent work to the front of the board, then scans for the
//!    most urgent missing work and submits it, keeping at most
//!    `max_in_flight` jobs outstanding.
//!
//! Each column goes through stages: generated (`Loaded`), then lit (a light
//! job, once it and its 8 neighbours are loaded: the light of a column is a
//! pure function of those 9), then meshed. A column's chunks are meshed only
//! once it and all 8 horizontal neighbours have light (vertical neighbours
//! always exist because a column stores all [`COLUMN_CHUNKS`]), so
//! generation covers the mesh disc dilated by 2. Staleness uses the world
//! epoch plus a per-column `load_epoch`, so results from an earlier load of
//! a column are never applied. The GPU is reached only through [`MeshSink`].
//! See `docs/design/phase3-streaming.md` §5 and
//! `docs/design/phase5a-lighting.md` §6-7.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{IVec2, IVec3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::camera::Camera;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk, ChunkPos, ColumnPos};
use crate::frustum::Frustum;
use crate::light::column::{ColumnLight, LightJob};
use crate::light::edit::{EditRecord, EditScratch, relight_edits, view_columns};
use crate::lod::LodKey;
use crate::lod::mesh::LodMesh;
use crate::lod::rings::{LodRings, LodStats, RingsHost, camera_tiles};
use crate::lod::sample::{ColumnSummary, Overrides, sampled_columns};
use crate::mesh::ChunkMesh;
use crate::save::io::IoDone;
use crate::save::store::{ColumnStore, Lookup};
use crate::settings::MeshOpts;
use crate::sync_mesh::SyncMesher;
use crate::workers::{Done, Job, JobTarget, Lane, LodJob, Output, WorkerPool};
use crate::world::{COLUMN_CHUNKS, MeshPlan, World};
use crate::worldgen::{ColumnSource, GeneratedColumn};

/// Default horizontal mesh radius (chunks): 384 blocks.
pub const DEFAULT_RADIUS: u32 = 12;
/// Below 4 the fog (which must end inside the meshed disc, see
/// `atmosphere::fog_range`) is so close that the view from spawn is all sky.
pub const MIN_RADIUS: u32 = 4;
pub const MAX_RADIUS: u32 = 64;
/// Columns are unloaded only this far beyond the mesh radius. Generation
/// covers the mesh disc dilated by two columns (every meshed column needs
/// its 8 neighbours lit, and each of those its own 8 neighbours loaded),
/// which reaches at most R + 2√2 ≈ R + 2.83, leaving 1.17 columns of
/// hysteresis.
const UNLOAD_MARGIN: u32 = 4;
/// At most this many edits are relit incrementally in one call; more (big
/// scripted fills) fall back to urgent light jobs. The work is bounded by
/// [`RELIGHT_BUDGET`], not this count.
pub const INCREMENTAL_MAX: usize = 512;
/// Main-thread time an edit may spend meshing chunks whose light changed
/// (relight included); the rest go to the urgent lane, a frame later.
pub const EDIT_SYNC_BUDGET: Duration = Duration::from_millis(2);
/// Most chunks an edit meshes on the frame's critical path (Phase 6a): the
/// block-dirty ones (≤ 8 per edit) plus the nearest light-dirty ones, two
/// rounds of the [`SyncMesher`]'s 8 threads.
pub const SYNC_BATCH_MAX: usize = 16;
/// Main-thread time an edit's incremental relight may take before it gives
/// up and hands the light to urgent jobs (counted from the start of
/// `apply_edit`). The number of edits doesn't bound the flood fill: one
/// block opening a tall cavern costs ~2.7 ms, a 512-block batch over it
/// 15-17 ms. Interrupted light shows the half-settled state for a frame or
/// two until the jobs land.
pub const RELIGHT_BUDGET: Duration = Duration::from_millis(3);
/// Quads per meshed column used to pre-size the GPU pool. The disc mean is
/// 3,100-3,900 (fly50/600, the R = 24 settle), but fancy-leaf forests reach
/// 4,700-4,800 per column over a whole R = 12 or R = 24 disc (fly200), and
/// the first-fit pool fragments, so 6,500. Under-estimating costs a
/// full-pool GPU copy mid-stream (a frame spike), over-estimating idle GPU
/// memory. See `docs/design/phase5a-lighting.md` §20.4.
pub const QUADS_PER_COLUMN_EST: u64 = 6_500;

/// Number of columns with `dx² + dz² ≤ r²`.
pub fn columns_within(r: u32) -> usize {
    let r = r as i32;
    (-r..=r)
        .map(|dz| (-r..=r).filter(|dx| dx * dx + dz * dz <= r * r).count())
        .sum()
}

/// Quads to reserve in the GPU pool for mesh radius `r`. Meshes beyond R
/// are dropped at each sweep, so the disc plus two columns covers the
/// meshes in flight and those not yet swept.
pub fn reserve_quads_for(r: u32) -> u64 {
    columns_within(r + 2) as u64 * QUADS_PER_COLUMN_EST
}

/// Quads per LOD tile by level, the largest measured over the spawn, coast,
/// mountain and desert rings (seed default, R 12: 1,813 / 2,314 / 2,902 /
/// 3,149) plus ~20% for rougher terrain. Over-estimates cost GPU memory
/// for the whole session (the pool never shrinks); under-estimates a
/// mid-stream pool growth (logged).
pub const LOD_QUADS_PER_TILE_EST: [u64; 4] = [2_200, 2_800, 3_500, 3_800];

/// Quads to reserve for radius `r` plus `levels` LOD rings.
///
/// Per level: the wanted tiles plus half of the hysteresis band out to
/// [`crate::lod::keep`]. While flying, tiles leaving the wanted ring stay
/// resident on the trailing side (only that half of the band fills); the
/// wanted set alone left a 200 b/s fly-through 14% over (3.94 M LOD quads,
/// 1,565 tiles vs 1,233 wanted) and growing the pool mid-flight, and the
/// half-band also leaves headroom for first-fit fragmentation (that grow
/// found no 8,616-quad gap with 586 k free).
pub fn reserve_quads_with_lod(r: u32, levels: u8) -> u64 {
    let ring = crate::lod::ring_tiles(r);
    let tiles = |level: u8| {
        let offsets = crate::lod::ring_offsets(ring);
        let count = |f: fn(u8, i32, i32) -> bool| {
            offsets
                .iter()
                .filter(|d| f(level, d.length_squared(), ring))
                .count() as u64
        };
        let (wanted, kept) = (count(crate::lod::wanted), count(crate::lod::keep));
        wanted + (kept - wanted) / 2
    };
    reserve_quads_for(r)
        + (1..=levels.min(crate::lod::MAX_LEVELS))
            .map(|l| tiles(l) * LOD_QUADS_PER_TILE_EST[l as usize - 1])
            .sum::<u64>()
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
    /// Uploads or replaces a far-terrain LOD tile's mesh (drawn with no
    /// quadrant owned until [`Self::set_lod_draw`]).
    fn upsert_lod(&mut self, mesh: &LodMesh) -> Upsert {
        let _ = mesh;
        Upsert::Refused
    }
    /// Unloads a LOD tile.
    fn remove_lod(&mut self, key: LodKey) {
        let _ = key;
    }
    /// Which quadrants of a resident LOD tile are drawn (bit q), and their
    /// cross-fade codes.
    fn set_lod_draw(&mut self, key: LodKey, state: DrawState) {
        let _ = (key, state);
    }
    /// Whether a column's chunk meshes are drawn (hidden while a LOD tile
    /// covers a column that isn't complete yet), and its fade code.
    fn set_column_draw(&mut self, col: ColumnPos, state: ColumnDraw) {
        let _ = (col, state);
    }
}

/// How long an ownership change between representations (full detail, LOD
/// levels) cross-fades, `docs/design/phase6a-performance.md` §7.6.
pub const FADE_SECONDS: f32 = 0.5;

/// The dither code of a fade `age` seconds in. Fade-in codes 1..=127 keep
/// a pixel when its interleaved gradient noise is below code/128, fade-out
/// codes 129..=255 when it is at least (code − 128)/128: at the same age the
/// two keep complementary pixels, so each pixel shows exactly one
/// representation (no blend, no z-fight). 0 = no fade.
pub fn fade_code(fade_in: bool, age: f32) -> u8 {
    let k = 1 + ((age / FADE_SECONDS).clamp(0.0, 1.0) * 126.0) as u8;
    if fade_in { k } else { 128 + k }
}

/// A LOD tile's draw state: quadrants drawn (owned or fading out) and one
/// fade code per quadrant.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DrawState {
    pub owned: u8,
    pub fades: [u8; 4],
}

impl DrawState {
    /// The fade codes as the shader reads them (quadrant q in bits 8q..).
    pub fn packed_fades(&self) -> u32 {
        u32::from_le_bytes(self.fades)
    }
}

/// A column's chunk meshes: drawn or not, and a fade code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ColumnDraw {
    pub shown: bool,
    pub fade: u8,
}

impl ColumnDraw {
    pub const SHOWN: Self = Self {
        shown: true,
        fade: 0,
    };
}

/// A column's visibility as last sent to the sink.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Show {
    Shown,
    Hidden,
    /// Fading in or out, age in seconds.
    In(f32),
    Out(f32),
}

impl Show {
    fn visible(self) -> bool {
        matches!(self, Show::Shown | Show::In(_))
    }

    fn draw(self) -> ColumnDraw {
        match self {
            Show::Shown => ColumnDraw::SHOWN,
            Show::Hidden => ColumnDraw {
                shown: false,
                fade: 0,
            },
            Show::In(a) => ColumnDraw {
                shown: true,
                fade: fade_code(true, a),
            },
            Show::Out(a) => ColumnDraw {
                shown: true,
                fade: fade_code(false, a),
            },
        }
    }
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

/// A column's light stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LightState {
    /// No light yet.
    Needed,
    /// The first light job is running.
    InFlight,
    /// Light present and consistent with the blocks.
    Lit,
    /// Light present, but an edit that couldn't be relit incrementally
    /// invalidated it; meshes are still shown. Waits for an urgent job.
    Stale,
    /// Stale with a job running.
    StaleInFlight,
    /// The light job panicked (a bug): never ready, a visible hole.
    Failed,
}

/// Light present (possibly stale).
fn has_light(s: LightState) -> bool {
    matches!(
        s,
        LightState::Lit | LightState::Stale | LightState::StaleInFlight
    )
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

/// Where a column's current blocks came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Source {
    Generated,
    /// The modified-column store's memory (an unloaded edited column, or a
    /// write still in flight).
    Memory,
    /// A region file.
    Disk,
}

/// How a ready column arrived, for insertion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arrival {
    Generated,
    /// From the store's memory; `unsaved`: no durable copy exists.
    Memory {
        unsaved: bool,
    },
    Disk,
}

struct Column {
    state: ColumnState,
    /// Edited since it was generated (or restored from the store): stats
    /// and tests. Whether it must be stored on unload is [`Column::dirty`].
    modified: bool,
    source: Source,
    /// `World::epoch` when the column's blocks were last known to be
    /// reproducible: generated, loaded, or handed to a write. Edits after it
    /// make the column dirty (an edit's epoch is strictly greater than any
    /// epoch read before it).
    saved_epoch: u64,
    /// Its blocks can't be reproduced from disk or generation even without
    /// new edits (restored from an `Unsaved` memory entry, or a write
    /// failed).
    unsaved: bool,
    /// Regenerated because its stored copy was corrupt: at insert, its
    /// neighbours' light (computed against the old blocks) is redone.
    regenerated: bool,
    /// Loaded horizontal neighbour columns, 0..=8.
    loaded_neighbours: u8,
    light: LightState,
    /// Neighbour columns with light (`has_light`), 0..=8.
    lit_neighbours: u8,
    /// `World::epoch` when the current light job was captured: its result
    /// is recognised by it.
    light_ticket: u64,
    /// `world.epoch()` right after this column's chunks were inserted. Mesh
    /// results with an older epoch belong to an earlier load of the column.
    load_epoch: u64,
    /// Dense (non-uniform) chunks, for memory stats.
    dense: u8,
    mesh: [MeshState; COLUMN_CHUNKS],
    /// LOD ownership (Phase 6a): within R, every chunk has had a mesh
    /// applied since load. Sticky across remeshes (an edit never hands the
    /// column to LOD); cleared when it retires or unloads.
    drawn: bool,
    /// Its chunk meshes' visibility as the sink has it (LOD on only).
    show: Show,
}

impl Column {
    fn generating(ticket: u64) -> Self {
        Self {
            state: ColumnState::Generating { ticket },
            modified: false,
            source: Source::Generated,
            saved_epoch: 0,
            unsaved: false,
            regenerated: false,
            loaded_neighbours: 0,
            light: LightState::Needed,
            lit_neighbours: 0,
            light_ticket: 0,
            load_epoch: 0,
            dense: 0,
            mesh: [MeshState::Needed; COLUMN_CHUNKS],
            drawn: false,
            show: Show::Shown,
        }
    }

    fn is_loaded(&self) -> bool {
        self.state == ColumnState::Loaded
    }

    /// Must be stored before its blocks are dropped: edited since its last
    /// save (or load), or never durable.
    fn dirty(&self, world: &World, col: ColumnPos) -> bool {
        self.unsaved || world.last_edit_epoch(col) > self.saved_epoch
    }

    /// Its chunks may be meshed: it and all 8 neighbours have light (so
    /// every snapshot's padding has blocks and light).
    fn mesh_ready(&self) -> bool {
        self.is_loaded() && has_light(self.light) && self.lit_neighbours == 8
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
    /// 0 = mesh, 1 = light, 2 = generate: on ties, finish later stages
    /// of what's loaded first.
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
    /// Time spent taking finished jobs off the pool in the last tick
    /// (never waits; a spike here is a regression of the result queue).
    pub recv_time: Duration,
    /// Time spent generating, summed over applied columns (worker time).
    pub gen_ns: u64,
    /// Modified-column store entries in memory (unloaded edited columns,
    /// and snapshots whose write isn't acknowledged yet).
    pub saved_columns: usize,
    /// Columns restored from a region file / from the store's memory.
    pub columns_from_disk: u64,
    pub columns_from_memory: u64,
    pub disk_loads_in_flight: usize,
    /// Stored columns that failed to load (corrupt) and were regenerated.
    pub disk_fallbacks: u64,
    /// Writes not acknowledged yet, and entries with no durable copy.
    pub saves_pending: usize,
    pub unsaved_columns: usize,
    /// Column writes sent to the I/O thread (unload and autosave).
    pub saves_sent: u64,
    /// Chunks meshed synchronously by edits, and the last edit's cost.
    pub edit_remeshed: u64,
    pub last_edit_chunks: u32,
    pub last_edit_time: Duration,
    /// Columns with light, and light jobs submitted but not applied.
    pub lit_columns: usize,
    pub light_jobs: usize,
    /// Light results applied, and dropped as stale (resubmitted).
    pub light_applied: u64,
    pub light_discarded: u64,
    /// Fallback relight jobs (edits that couldn't relight incrementally).
    pub relight_jobs: u64,
    /// Worker time of applied light jobs, and their flood-fill visits.
    pub light_ns: u64,
    pub light_visits: u64,
    /// The last edit's incremental relight and its fan-out.
    pub last_relight: Duration,
    pub last_light_chunks: u32,
    pub last_urgent_chunks: u32,
}

/// What [`Streamer::apply_edit`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct EditReport {
    /// Chunks meshed on this thread.
    pub sync_chunks: u32,
    /// Chunks sent to the urgent lane (on screen a frame later).
    pub urgent_chunks: u32,
    /// Incremental relight time (zero on the fallback).
    pub relight: Duration,
    /// Chunks whose light (or mesh padding light) changed.
    pub light_chunks: u32,
    /// Flood-fill cells visited.
    pub visits: u32,
    /// The edit couldn't be relit here (or not completely); light jobs were
    /// queued instead.
    pub fallback: bool,
    /// The incremental relight ran out of [`RELIGHT_BUDGET`].
    pub over_budget: bool,
    /// Total main-thread time.
    pub total: Duration,
}

pub struct Streamer {
    cfg: StreamConfig,
    source: Arc<dyn ColumnSource>,
    pool: WorkerPool,
    columns: FxHashMap<ColumnPos, Column>,
    /// Column offsets to generate (the mesh disc dilated by 2), sorted by
    /// (dx² + dz², dz, dx).
    offsets: Vec<IVec2>,
    /// Per offset: Chebyshev distance to the mesh disc (0 = in it, ≤ 2).
    rings: Vec<u8>,
    /// Camera column and chunk y at the last sweep.
    center: Option<(ColumnPos, i32)>,
    /// Generated (or restored from `saved`, flagged `true`; the store keeps
    /// those until they are inserted) columns waiting to be inserted.
    ready_columns: Vec<ReadyColumn>,
    ready_meshes: Vec<ChunkMesh>,
    /// Light results (with their worker time) waiting to be applied.
    ready_lights: Vec<(ColumnLight, Duration)>,
    /// Chunks to remesh urgently (edit light fan-out): submitted at the
    /// front of the board outside the cap, applied outside the budget.
    urgent: FxHashSet<ChunkPos>,
    /// Urgent mesh jobs in flight.
    urgent_inflight: FxHashSet<ChunkPos>,
    /// Stale columns to relight urgently (edit fallback).
    urgent_light: Vec<ColumnPos>,
    /// Applied light jobs' (worker time, visits), for the bench.
    light_samples: Vec<(Duration, u32)>,
    /// Finished LOD jobs' (sampling, meshing) worker time, for the bench.
    lod_samples: Vec<(Duration, Duration)>,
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
    /// unloaded, restored instead of regenerated (edits survive unloading),
    /// with a world directory's region files behind it (`--world`).
    store: ColumnStore,
    /// Loaded columns flagged `unsaved` (autosave candidates besides the
    /// world's edited columns).
    unsaved_cols: FxHashSet<ColumnPos>,
    /// The sim tick, stamped on stored columns (informational).
    sim_tick: u64,
    /// I/O results being handled (reused).
    io_done: Vec<IoDone>,
    /// Bench samples: per-column load µs (I/O thread) and per-region
    /// writes (encode µs, write µs, bytes).
    load_samples: Vec<u32>,
    region_samples: Vec<(u32, u32, u32)>,
    /// Meshes an edit's batch in parallel on interactive helper threads
    /// (Phase 6a): the worst edit lands in about one chunk's mesh time.
    sync_mesher: SyncMesher,
    /// Queues for incremental relights.
    relight_scratch: EditScratch,
    /// [`RELIGHT_BUDGET`] (tests shrink it).
    relight_budget: Duration,
    /// Far-terrain LOD tiles (Phase 6a); 0 levels = off.
    lod: LodRings,
    /// LOD levels to switch to at the next tick (it has the sink).
    want_lod: u8,
    /// Surface summaries of modified columns (LOD overrides) with the world
    /// epoch they were captured at.
    summaries: FxHashMap<ColumnPos, (u64, Arc<ColumnSummary>)>,
    /// Summary requests outstanding (a job, or a disk read first).
    summary_pending: FxHashSet<ColumnPos>,
    /// Stored columns whose summary couldn't be read: LOD shows generation.
    summary_failed: FxHashSet<ColumnPos>,
    /// Summary jobs on the pool (outside the full-detail cap).
    summary_jobs: usize,
    /// Drawn columns beyond R keeping their meshes until LOD covers them.
    retiring: FxHashSet<ColumnPos>,
    /// Jobs to submit with the next batch (summaries of unloaded columns).
    extra_jobs: Vec<(Job, Lane)>,
    /// Columns with a fade in progress, and when fades were last advanced.
    col_fading: FxHashSet<ColumnPos>,
    fade_clock: Option<Instant>,
    /// Cross-fades on (`VOXEN_LOD_FADES=0` switches every handover to an
    /// instant one, for A/B runs).
    fades: bool,
}

/// Ticket bit of a disk read made for a summary (not a load).
const SUMMARY_TICKET: u64 = 1 << 63;

/// The streamer's columns as the LOD rings see them.
struct DrawnHost<'a> {
    columns: &'a FxHashMap<ColumnPos, Column>,
}

impl RingsHost for DrawnHost<'_> {
    fn drawn(&self, col: ColumnPos) -> bool {
        self.columns.get(&col).is_some_and(|c| c.drawn)
    }
}

/// A column ready to insert: (ticket, column, chunks, generation time,
/// where it came from).
type ReadyColumn = (u64, ColumnPos, GeneratedColumn, Duration, Arrival);

impl Streamer {
    pub fn new(cfg: StreamConfig, source: Arc<dyn ColumnSource>, workers: usize) -> Self {
        let mut s = Self {
            cfg,
            source,
            pool: WorkerPool::new(workers),
            columns: FxHashMap::default(),
            offsets: Vec::new(),
            rings: Vec::new(),
            center: None,
            ready_columns: Vec::new(),
            ready_meshes: Vec::new(),
            ready_lights: Vec::new(),
            urgent: FxHashSet::default(),
            urgent_inflight: FxHashSet::default(),
            urgent_light: Vec::new(),
            light_samples: Vec::new(),
            lod_samples: Vec::new(),
            next_ticket: 1,
            idle: false,
            candidates: Vec::new(),
            stats: StreamStats::default(),
            outstanding: FxHashMap::default(),
            store: ColumnStore::memory(),
            unsaved_cols: FxHashSet::default(),
            sim_tick: 0,
            io_done: Vec::new(),
            load_samples: Vec::new(),
            region_samples: Vec::new(),
            sync_mesher: SyncMesher::new(SyncMesher::default_helpers()),
            relight_scratch: EditScratch::default(),
            relight_budget: RELIGHT_BUDGET,
            lod: LodRings::new(0, cfg.radius, workers),
            want_lod: 0,
            summaries: FxHashMap::default(),
            summary_pending: FxHashSet::default(),
            summary_failed: FxHashSet::default(),
            summary_jobs: 0,
            retiring: FxHashSet::default(),
            extra_jobs: Vec::new(),
            col_fading: FxHashSet::default(),
            fade_clock: None,
            fades: std::env::var("VOXEN_LOD_FADES").map_or(true, |v| v != "0"),
        };
        s.set_radius(cfg.radius);
        s
    }

    /// Puts a world directory's store behind the modified-column store
    /// (`--world`); without it the store is memory-only.
    pub fn with_store(mut self, store: ColumnStore) -> Self {
        self.store = store;
        self
    }

    pub fn config(&self) -> &StreamConfig {
        &self.cfg
    }

    #[cfg(test)]
    pub fn store(&self) -> &ColumnStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut ColumnStore {
        &mut self.store
    }

    /// Edited columns with no durable copy and no write in flight: failed
    /// writes kept in the store's memory, and loaded columns flagged
    /// `unsaved` (a write of them failed while they were loaded).
    pub fn unsaved_count(&self) -> usize {
        self.store.unsaved() + self.unsaved_cols.len()
    }

    /// Where a loaded column's blocks came from: `"generated"`, `"memory"`
    /// (the store) or `"disk"`; `None` if it isn't loaded.
    pub fn column_source(&self, col: ColumnPos) -> Option<&'static str> {
        let c = self.columns.get(&col).filter(|c| c.is_loaded())?;
        Some(match c.source {
            Source::Generated => "generated",
            Source::Memory => "memory",
            Source::Disk => "disk",
        })
    }

    /// The current sim tick (stamped on stored columns).
    pub fn set_sim_tick(&mut self, tick: u64) {
        self.sim_tick = tick;
    }

    /// Takes the I/O samples since the last call (bench): per-column load
    /// µs, and per-region (encode µs, write µs, bytes).
    pub fn take_io_samples(&mut self) -> (Vec<u32>, Vec<(u32, u32, u32)>) {
        (
            std::mem::take(&mut self.load_samples),
            std::mem::take(&mut self.region_samples),
        )
    }

    pub fn workers(&self) -> usize {
        self.pool.workers()
    }

    /// Changes the mesh radius. Columns beyond the new R+4 are unloaded and
    /// new work is scheduled on the next tick.
    pub fn set_radius(&mut self, r: u32) {
        self.cfg.radius = r.clamp(MIN_RADIUS, MAX_RADIUS);
        let (offsets, rings) = column_offsets(self.cfg.radius).into_iter().unzip();
        self.offsets = offsets;
        self.rings = rings;
        self.center = None; // force a sweep
        self.idle = false;
        self.lod.set_radius(self.cfg.radius);
    }

    /// Far-terrain LOD levels (0 = off; the source must sample LOD).
    /// Lowering drops the coarser tiles at once; with LOD off, retiring
    /// columns drop their meshes as before Phase 6a.
    pub fn set_lod_levels(&mut self, levels: u8, sink: &mut impl MeshSink) {
        let levels = if self.source.has_lod() { levels } else { 0 };
        self.want_lod = levels;
        self.lod.set_levels(levels, sink);
        if levels == 0 {
            for col in std::mem::take(&mut self.retiring) {
                self.drop_meshes(col, sink);
            }
            // Without LOD every column's meshes show, as before Phase 6a.
            self.col_fading.clear();
            for (col, c) in &mut self.columns {
                if c.show != Show::Shown {
                    c.show = Show::Shown;
                    sink.set_column_draw(*col, ColumnDraw::SHOWN);
                }
            }
        }
        self.center = None;
        self.idle = false;
    }

    pub fn lod_levels(&self) -> u8 {
        self.lod.levels()
    }

    /// Switches LOD levels at the next tick (callers without a sink).
    pub fn request_lod_levels(&mut self, levels: u8) {
        self.want_lod = if self.source.has_lod() { levels } else { 0 };
    }

    /// The levels in effect after the next tick.
    pub fn wanted_lod_levels(&self) -> u8 {
        self.want_lod
    }

    pub fn lod_stats(&self) -> LodStats {
        let mut s = self.lod.stats();
        s.retiring = self.retiring.len();
        s
    }

    /// Modified-column summaries held (bench `lod.summaries`).
    pub fn summary_count(&self) -> usize {
        self.summaries.len()
    }

    /// Removes a column's chunk meshes (it is beyond R, out of the fog or
    /// handed to LOD) and clears `drawn`.
    fn drop_meshes(&mut self, col: ColumnPos, sink: &mut impl MeshSink) {
        let Some(c) = self.columns.get_mut(&col) else {
            return;
        };
        for (cy, m) in c.mesh.iter_mut().enumerate() {
            if *m == MeshState::Done {
                sink.remove(col.chunk(cy as i32));
                *m = MeshState::Needed;
            }
        }
        if std::mem::take(&mut c.drawn) {
            self.lod.column_changed(col);
        }
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    /// Takes the (worker time, visits) of light jobs applied since the last
    /// call (bench).
    pub fn take_light_samples(&mut self) -> Vec<(Duration, u32)> {
        std::mem::take(&mut self.light_samples)
    }

    /// Takes the (sampling, meshing) times of LOD jobs finished since the
    /// last call (bench).
    pub fn take_lod_samples(&mut self) -> Vec<(Duration, Duration)> {
        std::mem::take(&mut self.lod_samples)
    }

    /// Changes the settings baked into meshes (fancy/fast leaves): every
    /// shown chunk is remeshed in the background, nearest first, while the
    /// old meshes stay on screen.
    pub fn set_mesh_opts(&mut self, world: &mut World, opts: MeshOpts) {
        if world.mesh_opts() == opts {
            return;
        }
        world.set_mesh_opts(opts);
        self.lod.refresh_all();
        for c in self.columns.values_mut() {
            for m in &mut c.mesh {
                *m = match *m {
                    MeshState::Done => MeshState::Needed,
                    MeshState::InFlight => MeshState::InFlightDirty,
                    other => other,
                };
            }
        }
        self.idle = false;
    }

    /// One frame of streaming; see the module docs for the steps.
    pub fn tick(&mut self, world: &mut World, view: &StreamView, sink: &mut impl MeshSink) {
        debug_assert!(world.light_required(), "stream into a World::streamed()");
        if self.want_lod != self.lod.levels() {
            self.set_lod_levels(self.want_lod, sink);
        }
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
        let t = Instant::now();
        while let Some(done) = self.pool.try_recv() {
            self.accept(done);
        }
        self.poll_io();
        self.stats.recv_time = t.elapsed();
        let start = Instant::now();
        self.apply_columns(world);
        self.apply_lights(world);
        self.apply_meshes(view, sink, start);
        self.lod_apply(world, view, sink);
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
            if self.store.loads_in_flight() > 0 {
                // Disk loads outstanding: don't sleep on the pool alone.
                if self.pool.in_flight() == 0 {
                    self.store.wait(Duration::from_millis(5));
                } else if let Some(done) = self.pool.recv_timeout(Duration::from_millis(2)) {
                    self.accept(done);
                }
            } else if let Some(done) = self.pool.recv_timeout(Duration::from_millis(50)) {
                self.accept(done);
            }
        }
        self.cfg.budget = budget;
    }

    /// Every column to generate is loaded (or failed), every column whose
    /// light meshing needs is lit, every chunk of a column within R (and V)
    /// has its mesh applied, unless a failure nearby makes that impossible
    /// (then the hole is the visible bug report), and no urgent work waits.
    /// Whether an edit's fallout is still on its way: urgent remeshes or
    /// relights queued or in flight, or columns whose light is stale (bench:
    /// frames until an edit has fully landed).
    pub fn urgent_pending(&self) -> bool {
        !self.urgent.is_empty()
            || !self.urgent_light.is_empty()
            || !self.urgent_inflight.is_empty()
            || self
                .columns
                .values()
                .any(|c| matches!(c.light, LightState::Stale | LightState::StaleInFlight))
    }

    pub fn is_settled(&self) -> bool {
        let Some((center, cy)) = self.center else {
            return false;
        };
        if self.lod.levels() > 0 {
            let o = center.origin();
            if !self.retiring.is_empty()
                || !self.col_fading.is_empty()
                || !self.summary_pending.is_empty()
                || !self.extra_jobs.is_empty()
                || !self.lod.is_settled(&camera_tiles(o.x, o.y))
            {
                return false;
            }
        }
        if !self.urgent.is_empty()
            || !self.urgent_inflight.is_empty()
            || !self.urgent_light.is_empty()
        {
            return false;
        }
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        self.offsets.iter().zip(&self.rings).all(|(&d, &ring)| {
            let col = ColumnPos(center.0 + d);
            let Some(c) = self.columns.get(&col) else {
                return false;
            };
            match c.state {
                ColumnState::Generating { .. } => false,
                ColumnState::Failed => true,
                ColumnState::Loaded => {
                    let unlit = ring <= 1
                        && c.loaded_neighbours == 8
                        && !matches!(c.light, LightState::Lit | LightState::Failed);
                    !unlit && (d.length_squared() > r2 || self.column_complete(col, c, cy))
                }
            }
        })
    }

    /// All wanted chunks of a loaded column are meshed, or they never can be
    /// because generation failed within 2 columns or light within 1.
    fn column_complete(&self, col: ColumnPos, c: &Column, cam_cy: i32) -> bool {
        if !c.mesh_ready() {
            return self.blocked_by_failure(col);
        }
        self.wanted_chunks(cam_cy)
            .all(|y| c.mesh[y] == MeshState::Done)
    }

    /// A failure that keeps `col` from ever becoming mesh-ready.
    fn blocked_by_failure(&self, col: ColumnPos) -> bool {
        (-2..=2).any(|dz: i32| {
            (-2..=2).any(|dx: i32| {
                self.columns
                    .get(&ColumnPos(col.0 + IVec2::new(dx, dz)))
                    .is_some_and(|n| {
                        n.state == ColumnState::Failed
                            || (dx.abs() <= 1 && dz.abs() <= 1 && n.light == LightState::Failed)
                    })
            })
        })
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

    /// Like [`Self::mark_dirty`], but through the urgent lane: submitted at
    /// the front of the board next frame, outside the in-flight cap, and
    /// applied outside the budget (an edit's light fan-out).
    pub fn mark_dirty_urgent(&mut self, chunks: &[ChunkPos]) {
        for &pos in chunks {
            let known = self
                .columns
                .get(&ColumnPos::of_chunk(pos))
                .is_some_and(|c| c.is_loaded() && (0..COLUMN_CHUNKS as i32).contains(&pos.0.y));
            if known {
                self.mark_dirty(&[pos]);
                self.urgent.insert(pos);
            }
        }
    }

    /// Replaces the edit mesher (bench A/B: `SyncMesher::new(0)` is serial).
    pub fn set_sync_mesher(&mut self, m: SyncMesher) {
        self.sync_mesher = m;
    }

    /// Whether chunk `pos`'s column is mesh-ready (an edit may mesh it now).
    fn sync_ready(&self, pos: ChunkPos) -> bool {
        self.columns
            .get(&ColumnPos::of_chunk(pos))
            .is_some_and(Column::mesh_ready)
            && (0..COLUMN_CHUNKS as i32).contains(&pos.0.y)
    }

    /// Meshes `batch` (mesh-ready chunks) now: neighbourhoods are captured
    /// here, meshed in parallel by the [`SyncMesher`], and upserted in batch
    /// order. Chunks that turn out absent fall back to [`Self::mark_dirty`].
    /// Returns the chunks meshed.
    fn remesh_batch(&mut self, world: &World, batch: &[ChunkPos], sink: &mut impl MeshSink) -> u32 {
        enum Plan {
            Mesh(usize),
            Empty(u64),
            Skip,
        }
        let mut jobs = Vec::new();
        let plans: Vec<Plan> = batch
            .iter()
            .map(|&pos| match world.mesh_plan(pos) {
                MeshPlan::Job(nb) => {
                    jobs.push(nb);
                    Plan::Mesh(jobs.len() - 1)
                }
                MeshPlan::Empty { epoch } => Plan::Empty(epoch),
                MeshPlan::Absent => Plan::Skip,
                MeshPlan::Unlit => {
                    debug_assert!(false, "{pos:?} mesh-ready but unlit");
                    Plan::Skip
                }
            })
            .collect();
        let mut meshes: Vec<Option<ChunkMesh>> = self
            .sync_mesher
            .mesh_all(jobs)
            .into_iter()
            .map(Some)
            .collect();
        let mut n = 0;
        for (&pos, plan) in batch.iter().zip(plans) {
            let result = match plan {
                Plan::Mesh(i) => sink.upsert(meshes[i].as_ref().expect("meshed once")),
                Plan::Empty(epoch) => sink.upsert(&ChunkMesh::empty(pos, epoch)),
                Plan::Skip => {
                    self.mark_dirty(&[pos]);
                    continue;
                }
            };
            if let Plan::Mesh(i) = plan {
                meshes[i] = None;
            }
            self.count_upsert(result);
            n += 1;
            let c = self
                .columns
                .get_mut(&ColumnPos::of_chunk(pos))
                .expect("mesh-ready");
            let m = &mut c.mesh[pos.0.y as usize];
            *m = match *m {
                MeshState::Done | MeshState::Needed => MeshState::Done,
                MeshState::InFlight | MeshState::InFlightDirty => MeshState::InFlight,
            };
            self.urgent.remove(&pos);
        }
        n
    }

    /// Applies edits (already made with `World::set_block`) to light and
    /// meshes; see `docs/design/phase5a-lighting.md` §7.
    ///
    /// 1. **Light:** relit incrementally on this thread when the edits fit
    ///    in 2 × 2 columns and those plus the ring around them are all
    ///    `Lit`, within [`RELIGHT_BUDGET`]; otherwise (or past the budget)
    ///    those columns go `Stale` and get urgent light jobs (light catches
    ///    up a few frames later).
    /// 2. **Block-dirty chunks** (`block_dirty`, ≤ 8 per edit) are meshed
    ///    now, together, so the edit lands in one frame with no crack.
    /// 3. **Light-only dirty chunks** are meshed now, nearest first, until
    ///    [`EDIT_SYNC_BUDGET`] is spent; the rest go to the urgent lane.
    ///
    /// A chunk whose column isn't mesh-ready falls back to
    /// [`Self::mark_dirty`]. In-flight background results for these chunks
    /// carry an older epoch and are dropped as [`Upsert::Stale`].
    pub fn apply_edit(
        &mut self,
        world: &mut World,
        edits: &[EditRecord],
        block_dirty: &[ChunkPos],
        sink: &mut impl MeshSink,
    ) -> EditReport {
        let start = Instant::now();
        let mut report = EditReport::default();
        let mut cols: Vec<ColumnPos> = edits
            .iter()
            .map(|e| ColumnPos::of_block(e.pos.x, e.pos.z))
            .collect();
        cols.sort_unstable();
        cols.dedup();
        for &c in &cols {
            self.mark_modified(c);
        }
        let around = |c: ColumnPos| {
            NEIGHBOURS
                .iter()
                .chain(&[IVec2::ZERO])
                .map(move |d| ColumnPos(c.0 + *d))
        };
        // The relight view: the edited columns' box (at most 2 × 2) plus a
        // ring, all of it lit.
        let view = view_columns(edits).filter(|&(west, sides)| {
            edits.len() <= INCREMENTAL_MAX
                && (0..sides.y).all(|dz| {
                    (0..sides.x).all(|dx| {
                        self.columns
                            .get(&ColumnPos(west.0 + IVec2::new(dx, dz)))
                            .is_some_and(|c| c.is_loaded() && c.light == LightState::Lit)
                    })
                })
        });
        let mut light_dirty = Vec::new();
        // Columns whose light must be recomputed by urgent light jobs.
        let mut stale: Vec<ColumnPos> = Vec::new();
        if let Some((west, sides)) = view {
            let t = Instant::now();
            let deadline = start + self.relight_budget;
            match relight_edits(world, edits, &mut self.relight_scratch, Some(deadline)) {
                Ok(r) => {
                    report.relight = t.elapsed();
                    report.light_chunks = r.dirty.len() as u32;
                    report.visits = r.visits;
                    light_dirty = r.dirty;
                    if !r.complete {
                        // Half-settled: what was written is remeshed below,
                        // and light jobs redo the whole view.
                        report.fallback = true;
                        report.over_budget = true;
                        for dz in 0..sides.y {
                            for dx in 0..sides.x {
                                stale.push(ColumnPos(west.0 + IVec2::new(dx, dz)));
                            }
                        }
                    }
                }
                Err(e) => {
                    log::error!("edit relight refused ({e:?}); relighting by jobs");
                    report.fallback = true;
                    stale.extend(cols.iter().flat_map(|&c| around(c)));
                }
            }
        } else if !edits.is_empty() {
            report.fallback = true;
            stale.extend(cols.iter().flat_map(|&c| around(c)));
        }
        stale.sort_unstable();
        stale.dedup();
        for n in stale {
            let Some(nc) = self.columns.get_mut(&n) else {
                continue;
            };
            match nc.light {
                LightState::Lit | LightState::Stale if nc.is_loaded() => {
                    nc.light = LightState::Stale;
                    self.urgent_light.push(n);
                }
                // In flight: the edit epoch discards the result, which is
                // then resubmitted. Unlit: the normal stage lights it.
                _ => {}
            }
        }

        // One batch, meshed in parallel: every ready block-dirty chunk (an
        // edit lands whole, no crack), then light-dirty chunks nearest first
        // while the batch has room and the relight left time; the rest go
        // to the urgent lane.
        let mut batch = Vec::with_capacity(SYNC_BATCH_MAX);
        for &pos in block_dirty {
            if self.sync_ready(pos) {
                batch.push(pos);
            } else {
                self.mark_dirty(&[pos]);
            }
        }
        let centre = edits
            .first()
            .map_or(IVec3::ZERO, |e| ChunkPos::of_block(e.pos).0);
        light_dirty.retain(|p| !block_dirty.contains(p));
        light_dirty.sort_unstable_by_key(|p| ((p.0 - centre).length_squared(), *p));
        let mut urgent = 0;
        for pos in light_dirty {
            if batch.len() < SYNC_BATCH_MAX
                && start.elapsed() < EDIT_SYNC_BUDGET
                && self.sync_ready(pos)
            {
                batch.push(pos);
            } else {
                self.mark_dirty_urgent(&[pos]);
                urgent += 1;
            }
        }
        let sync = self.remesh_batch(world, &batch, sink);
        self.idle = false;
        report.sync_chunks = sync;
        report.urgent_chunks = urgent;
        report.total = start.elapsed();
        self.stats.edit_remeshed += sync as u64;
        self.stats.last_edit_chunks = sync;
        self.stats.last_edit_time = report.total;
        self.stats.last_relight = report.relight;
        self.stats.last_light_chunks = report.light_chunks;
        self.stats.last_urgent_chunks = urgent;
        report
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

    /// [`Self::nearest_hole`] for full detail alone, ignoring LOD coverage:
    /// how far full-detail streaming lags (bench `full_lag_blocks`, the
    /// Phase 5b metric, against `fog_range(R)`).
    pub fn nearest_full_detail_hole(&self, view: &StreamView) -> Option<f32> {
        self.nearest_full_hole(view, true)
    }

    fn nearest_hole_where(&self, view: &StreamView, in_view_only: bool) -> Option<f32> {
        if self.lod.levels() > 0 {
            // Uncovered ground: no drawn column and no ready tile of any
            // level over it.
            let host = DrawnHost {
                columns: &self.columns,
            };
            let eye = glam::Vec2::new(
                view.cam_block.x as f32 + view.cam_frac.x,
                view.cam_block.z as f32 + view.cam_frac.z,
            );
            let skip = |min: IVec2, size: i32| {
                in_view_only && {
                    let lo = (IVec3::new(min.x, 0, min.y) - view.cam_block).as_vec3();
                    let hi = lo
                        + Vec3::new(
                            size as f32,
                            (COLUMN_CHUNKS as i32 * CHUNK_SIZE) as f32,
                            size as f32,
                        );
                    !view.frustum.intersects_aabb(lo, hi)
                }
            };
            return self
                .lod
                .nearest_uncovered(&host, &Self::lod_cams(view), eye, &skip);
        }
        self.nearest_full_hole(view, in_view_only)
    }

    /// The nearest column within R whose chunks (within V) aren't all
    /// meshed, in view only or all around.
    fn nearest_full_hole(&self, view: &StreamView, in_view_only: bool) -> Option<f32> {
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

    /// Unloads every column beyond R+4 of `center` and pulls their queued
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
        // Meshes beyond the mesh disc are never visible (the fog ends inside
        // it, `atmosphere::fog_range`): drop them, so GPU memory follows the
        // disc rather than the unload ring (about 2× the quads in flight).
        // They are remeshed if the camera comes back. In-flight ones are
        // left alone (dropped at a later sweep).
        // With LOD, a drawn column keeps its meshes (retiring) until its
        // level-1 tile can take over: no hole opens in the far view.
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        let lod = self.lod.levels() > 0;
        let beyond: Vec<ColumnPos> = self
            .columns
            .iter()
            .filter(|(col, c)| c.is_loaded() && (col.0 - center.0).length_squared() > r2)
            .map(|(col, _)| *col)
            .collect();
        for col in beyond {
            if lod && self.columns[&col].drawn {
                self.retiring.insert(col);
            } else {
                self.drop_meshes(col, sink);
            }
        }
        let columns = &self.columns;
        let lod_tiles = &self.lod;
        let removed = self.pool.retain_queued(|job| match job {
            Job::Generate { ticket, col, .. } => columns
                .get(col)
                .is_some_and(|c| c.state == ColumnState::Generating { ticket: *ticket }),
            Job::Light(j) => columns.get(&j.col).is_some_and(|c| {
                c.is_loaded()
                    && c.load_epoch == j.load_epoch
                    && c.light_ticket == j.epoch
                    && matches!(c.light, LightState::InFlight | LightState::StaleInFlight)
            }),
            Job::Mesh(nb) => columns
                .get(&ColumnPos::of_chunk(nb.pos))
                .is_some_and(|c| c.is_loaded() && nb.epoch >= c.load_epoch),
            // Dropped tiles' requests: forgotten below.
            Job::Lod(j) => lod_tiles.has_ticket(j.key, j.ticket),
            Job::Summary { .. } => true,
        });
        for job in &removed {
            match job {
                Job::Mesh(nb) => self.forget_outstanding(nb.pos, nb.epoch),
                Job::Lod(j) => self.lod.forget(j.key, j.ticket),
                _ => {}
            }
        }
        world.reserve(columns_within(keep as u32) * COLUMN_CHUNKS);
        self.idle = false;
    }

    fn unload(&mut self, col: ColumnPos, world: &mut World, sink: &mut impl MeshSink) {
        // Decided before the edit record is taken (whatever the state, so
        // the record never outlives a load).
        let dirty = self
            .columns
            .get(&col)
            .is_some_and(|c| c.is_loaded() && c.dirty(world, col));
        world.take_column_edited(col);
        self.unsaved_cols.remove(&col);
        self.retiring.remove(&col);
        let Some(c) = self.columns.remove(&col) else {
            return;
        };
        if c.drawn {
            self.lod.column_changed(col);
        }
        if c.show != Show::Shown {
            sink.set_column_draw(col, ColumnDraw::SHOWN);
        }
        self.col_fading.remove(&col);
        if c.is_loaded() {
            let mut chunks = Vec::with_capacity(COLUMN_CHUNKS);
            for cy in 0..COLUMN_CHUNKS as i32 {
                let pos = col.chunk(cy);
                chunks.extend(world.remove_chunk(pos));
                sink.remove(pos);
            }
            // Clean columns are reproducible (generation, the disk, or a
            // write still in flight in the store) and are just dropped.
            if dirty {
                match <[Arc<Chunk>; COLUMN_CHUNKS]>::try_from(chunks) {
                    Ok(chunks) => {
                        if self.lod.levels() > 0 && !self.summary_pending.contains(&col) {
                            // LOD shows the stored column from here on.
                            self.summary_pending.insert(col);
                            self.extra_jobs.push((
                                Job::Summary {
                                    col,
                                    epoch: world.epoch(),
                                    chunks: chunks.clone(),
                                },
                                Lane::Bulk,
                            ));
                        }
                        self.store.store(col, chunks, self.sim_tick);
                        self.stats.saves_sent += self.store.has_io() as u64;
                    }
                    Err(chunks) => {
                        // A loaded column always holds every chunk.
                        debug_assert!(false, "{col:?} unloaded with {} chunks", chunks.len());
                        log::error!("edits of {col:?} lost: only {} chunks", chunks.len());
                    }
                }
            }
            let lit = has_light(c.light);
            for d in NEIGHBOURS {
                if let Some(n) = self.columns.get_mut(&ColumnPos(col.0 + d))
                    && n.is_loaded()
                {
                    n.loaded_neighbours -= 1;
                    n.lit_neighbours -= lit as u8;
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
                .push((ticket, col, column, done.busy, Arrival::Generated)),
            Ok(Output::Light(l)) => self.ready_lights.push((l, done.busy)),
            Ok(Output::Mesh(m)) => {
                self.forget_outstanding(m.pos, m.epoch);
                self.ready_meshes.push(m);
            }
            Ok(Output::Lod {
                key,
                ticket,
                mesh,
                sample,
                meshing,
            }) => {
                if mesh.is_some() {
                    self.lod_samples.push((sample, meshing));
                }
                self.lod.accept(key, ticket, mesh)
            }
            Ok(Output::Summary {
                col,
                epoch,
                summary,
            }) => {
                self.summary_jobs -= 1;
                self.summary_pending.remove(&col);
                if self.summaries.get(&col).is_none_or(|(e, _)| *e <= epoch) {
                    self.summaries.insert(col, (epoch, Arc::new(summary)));
                    self.lod.refresh_column(col);
                }
                self.idle = false;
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
                JobTarget::Light { col, epoch } => {
                    log::error!("lighting column {col:?} panicked: {}", p.what);
                    if let Some(c) = self.columns.get_mut(&col)
                        && c.light_ticket == epoch
                        && matches!(c.light, LightState::InFlight | LightState::StaleInFlight)
                    {
                        // Never ready: its neighbours' meshes stay a visible hole.
                        c.light = LightState::Failed;
                    }
                }
                JobTarget::Lod { key, ticket } => {
                    log::error!("LOD tile {key:?} panicked: {}", p.what);
                    // Never retried: a visible hole in the far terrain.
                    self.lod.accept(key, ticket, None);
                }
                JobTarget::Summary { col, .. } => {
                    log::error!("summarising column {col:?} panicked: {}", p.what);
                    self.summary_jobs -= 1;
                    self.summary_pending.remove(&col);
                    self.summary_failed.insert(col);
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
        for (ticket, col, gc, busy, arrival) in batch {
            let current = self.columns.get(&col).map(|c| c.state);
            if current != Some(ColumnState::Generating { ticket }) {
                self.stats.stale_dropped += 1;
                // A stale restored entry needs nothing: the store still
                // holds the edits (a newer request queued its own copy).
                continue;
            }
            // The store decides `unsaved` now: a write failing since the
            // lookup turned a clean entry `Unsaved` (its only copy).
            let restored_unsaved =
                matches!(arrival, Arrival::Memory { .. }) && self.store.restored(col);
            let mut dense = 0;
            for (cy, chunk) in gc.chunks.into_iter().enumerate() {
                dense += chunk.as_dense().is_some() as u8;
                world.insert_chunk_arc(col.chunk(cy as i32), chunk);
            }
            let (mut own, mut lit) = (0, 0);
            for d in NEIGHBOURS {
                let Some(n) = self.columns.get_mut(&ColumnPos(col.0 + d)) else {
                    continue;
                };
                if !n.is_loaded() {
                    continue;
                }
                n.loaded_neighbours += 1;
                own += 1;
                // A neighbour keeps its light across our unload and reload:
                // light is a function of blocks, and ours come back the same
                // (deterministic generation, or the modified-column store).
                lit += has_light(n.light) as u8;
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
            c.saved_epoch = world.epoch();
            c.unsaved = arrival == Arrival::Memory { unsaved: true } || restored_unsaved;
            if c.unsaved {
                self.unsaved_cols.insert(col);
            }
            let regenerated = std::mem::take(&mut c.regenerated);
            c.loaded_neighbours = own;
            c.lit_neighbours = lit;
            c.light = LightState::Needed;
            c.dense = dense;
            c.mesh = [MeshState::Needed; COLUMN_CHUNKS];
            match arrival {
                Arrival::Generated => {
                    self.stats.columns_generated += 1;
                    self.stats.gen_ns += busy.as_nanos() as u64;
                }
                Arrival::Memory { .. } => self.stats.columns_from_memory += 1,
                Arrival::Disk => self.stats.columns_from_disk += 1,
            }
            if regenerated {
                // Neighbours were lit (and meshed) against this column's
                // stored blocks, which are gone: relight them urgently.
                for d in NEIGHBOURS {
                    let n = ColumnPos(col.0 + d);
                    if let Some(nc) = self.columns.get_mut(&n)
                        && nc.is_loaded()
                        && matches!(nc.light, LightState::Lit | LightState::Stale)
                    {
                        nc.light = LightState::Stale;
                        self.urgent_light.push(n);
                    }
                }
            }
            self.idle = false;
        }
    }

    /// Applies finished light jobs (8 `Arc` swaps each), or discards the
    /// stale ones for resubmission. See `docs/design/phase5a-lighting.md`
    /// §6.4.
    fn apply_lights(&mut self, world: &mut World) {
        for (cl, busy) in std::mem::take(&mut self.ready_lights) {
            self.apply_light(world, cl, busy);
        }
    }

    fn apply_light(&mut self, world: &mut World, cl: ColumnLight, busy: Duration) {
        let col = cl.col;
        let owned = self.columns.get(&col).is_some_and(|c| {
            c.is_loaded()
                && c.load_epoch == cl.load_epoch
                && c.light_ticket == cl.epoch
                && matches!(c.light, LightState::InFlight | LightState::StaleInFlight)
        });
        if !owned {
            // An earlier load's or job's result: the current one owns the state.
            self.stats.light_discarded += 1;
            return;
        }
        // Every block it read is still what the world holds.
        let fresh = NEIGHBOURS.iter().chain(&[IVec2::ZERO]).all(|d| {
            let n = ColumnPos(col.0 + *d);
            world.last_edit_epoch(n) <= cl.epoch
                && self
                    .columns
                    .get(&n)
                    .is_some_and(|nc| nc.is_loaded() && nc.load_epoch <= cl.epoch)
        });
        self.idle = false;
        let c = self.columns.get_mut(&col).expect("checked above");
        if !fresh {
            self.stats.light_discarded += 1;
            if c.light == LightState::InFlight {
                c.light = LightState::Needed;
            } else {
                c.light = LightState::Stale;
                self.urgent_light.push(col);
            }
            return;
        }
        let first = c.light == LightState::InFlight;
        c.light = LightState::Lit;
        self.stats.light_applied += 1;
        self.stats.light_ns += busy.as_nanos() as u64;
        self.stats.light_visits += cl.visits as u64;
        self.light_samples.push((busy, cl.visits));
        let mut changed = Vec::new();
        for (cy, light) in cl.chunks.into_iter().enumerate() {
            let pos = col.chunk(cy as i32);
            if !first && world.light(pos).is_some_and(|old| **old == *light) {
                continue;
            }
            changed.push(pos);
            world.set_light(pos, light);
        }
        if first {
            // No neighbour could be mesh-ready without this column's light,
            // so no shown mesh needs redoing.
            for d in NEIGHBOURS {
                if let Some(n) = self.columns.get_mut(&ColumnPos(col.0 + d))
                    && n.is_loaded()
                {
                    n.lit_neighbours += 1;
                }
            }
        } else {
            // A relight after an edit fallback: remesh what changed and every
            // chunk whose padding sees it.
            let mut dirty = Vec::new();
            for pos in changed {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            dirty.push(pos.offset(IVec3::new(dx, dy, dz)));
                        }
                    }
                }
            }
            dirty.sort_unstable();
            dirty.dedup();
            self.mark_dirty_urgent(&dirty);
        }
    }

    /// Applies finished meshes: urgent ones (edit fan-out) first and outside
    /// the budget, then nearest-first until the time or byte budget is spent
    /// (always at least one). The rest wait for the next frame.
    fn apply_meshes(&mut self, view: &StreamView, sink: &mut impl MeshSink, start: Instant) {
        if self.ready_meshes.is_empty() {
            return;
        }
        if !self.urgent_inflight.is_empty() {
            let mut i = 0;
            while i < self.ready_meshes.len() {
                if self.urgent_inflight.remove(&self.ready_meshes[i].pos) {
                    let m = self.ready_meshes.swap_remove(i);
                    self.apply_mesh(&m, sink);
                } else {
                    i += 1;
                }
            }
        }
        let cam = ChunkPos::of_block(view.cam_block).0;
        // Farthest first, so popping from the back yields the nearest.
        self.ready_meshes
            .sort_unstable_by_key(|m| std::cmp::Reverse(((m.pos.0 - cam).length_squared(), m.pos)));
        let mut bytes = 0usize;
        let budget = self.cfg.budget;
        while let Some(m) = self.ready_meshes.pop() {
            if self.apply_mesh(&m, sink) {
                bytes += m.quads.len() * size_of::<crate::mesh::Quad>();
                if bytes >= budget.bytes || start.elapsed() >= budget.time {
                    break;
                }
            }
        }
    }

    /// Applies one mesh result; false if it was stale.
    fn apply_mesh(&mut self, m: &ChunkMesh, sink: &mut impl MeshSink) -> bool {
        let col = ColumnPos::of_chunk(m.pos);
        if !mesh_result_applies(self.columns.get(&col), m.epoch) {
            self.stats.stale_dropped += 1;
            return false;
        }
        // Retrying a refused mesh would fail the same way every frame (the
        // sink logs why), so it counts as done but is reported. A stale one
        // lost to a newer synchronous edit remesh.
        let result = sink.upsert(m);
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
        true
    }

    /// Submits urgent work at the front of the board, outside the cap:
    /// relights of stale columns (edit fallback), then the edit fan-out's
    /// remeshes. Chunks whose column isn't mesh-ready are left to the scan.
    fn schedule_urgent(&mut self, world: &World, sink: &mut impl MeshSink) {
        if self.urgent.is_empty() && self.urgent_light.is_empty() {
            return;
        }
        let mut jobs = Vec::new();
        let mut lights = std::mem::take(&mut self.urgent_light);
        lights.sort_unstable();
        lights.dedup();
        for col in lights {
            let Some(c) = self.columns.get(&col) else {
                continue;
            };
            if !(c.is_loaded() && c.light == LightState::Stale && c.loaded_neighbours == 8) {
                continue; // in flight (resubmitted on discard), or not ready
            }
            let job = LightJob::capture(world, col, c.load_epoch);
            let c = self.columns.get_mut(&col).expect("checked above");
            c.light = LightState::StaleInFlight;
            c.light_ticket = job.epoch;
            self.stats.relight_jobs += 1;
            jobs.push(Job::Light(job));
        }
        let mut urgent: Vec<ChunkPos> = self.urgent.iter().copied().collect();
        urgent.sort_unstable();
        for pos in urgent {
            let col = ColumnPos::of_chunk(pos);
            let state = match self.columns.get(&col) {
                Some(c) if c.mesh_ready() => c.mesh[pos.0.y as usize],
                // Unloaded, or not ready: the normal scan takes it later.
                _ => {
                    self.urgent.remove(&pos);
                    continue;
                }
            };
            match state {
                MeshState::Needed => {}
                // A result is on its way; it comes back `Needed`.
                MeshState::InFlight | MeshState::InFlightDirty => continue,
                MeshState::Done => {
                    self.urgent.remove(&pos);
                    continue;
                }
            }
            self.urgent.remove(&pos);
            match world.mesh_plan(pos) {
                MeshPlan::Job(nb) => {
                    self.debug_check_ready(col);
                    let load_epoch = self.columns[&col].load_epoch;
                    self.outstanding
                        .entry(pos)
                        .or_default()
                        .push((load_epoch, nb.epoch));
                    jobs.push(Job::Mesh(nb));
                    self.urgent_inflight.insert(pos);
                    self.columns.get_mut(&col).unwrap().mesh[pos.0.y as usize] =
                        MeshState::InFlight;
                }
                MeshPlan::Empty { epoch } => {
                    let r = sink.upsert(&ChunkMesh::empty(pos, epoch));
                    self.count_upsert(r);
                    self.columns.get_mut(&col).unwrap().mesh[pos.0.y as usize] = MeshState::Done;
                }
                MeshPlan::Absent => {}
                MeshPlan::Unlit => {
                    // Readiness says lit: a bug. Leave it to the scan, which
                    // retries every frame (never meshed as open sky).
                    debug_assert!(false, "{pos:?} mesh-ready but unlit");
                    log::error!("chunk {pos:?} is mesh-ready but unlit");
                }
            }
        }
        self.pool.submit_front(jobs);
        self.idle = false;
    }

    /// Scans for wanted work and submits the most urgent jobs. The scan runs
    /// even when no job slot is free, so `pending` stays current while
    /// streaming is busiest (and buried chunks still resolve).
    fn schedule(&mut self, world: &World, view: &StreamView, sink: &mut impl MeshSink) {
        self.schedule_urgent(world, sink);
        let mut jobs = std::mem::take(&mut self.extra_jobs);
        self.schedule_full(world, view, sink, &mut jobs);
        // LOD work goes after full detail in the same batch, so full detail
        // always gets the board first.
        self.schedule_lod(world, view, sink, &mut jobs);
        self.summary_jobs += jobs
            .iter()
            .filter(|(j, _)| matches!(j, Job::Summary { .. }))
            .count();
        // One lock and one round of wake-ups: per-job submits made the
        // waking workers fight the main thread for the board lock.
        if !jobs.is_empty() {
            self.pool.submit_batch(jobs);
        }
    }

    /// Full-detail generation, light and mesh jobs for this frame.
    fn schedule_full(
        &mut self,
        world: &World,
        view: &StreamView,
        sink: &mut impl MeshSink,
        jobs: &mut Vec<(Job, Lane)>,
    ) {
        if self.idle {
            return;
        }
        // LOD and summary jobs have their own cap.
        let full_in_flight = self
            .pool
            .in_flight()
            .saturating_sub(self.lod.in_flight() + self.summary_jobs);
        let free = self.cfg.max_in_flight.saturating_sub(full_in_flight);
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
        for i in 0..n {
            self.schedule_one(i, center, world, sink, jobs);
        }
    }

    /// The camera tile of every LOD level.
    fn lod_cams(view: &StreamView) -> [LodKey; 4] {
        camera_tiles(view.cam_block.x, view.cam_block.z)
    }

    /// LOD per frame, after the full-detail results: `drawn` flags of the
    /// disc, retiring columns, finished tiles and owner masks.
    fn lod_apply(&mut self, world: &World, view: &StreamView, sink: &mut impl MeshSink) {
        if self.lod.levels() == 0 {
            return;
        }
        let center = view.column();
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        let v = self.cfg.vertical as i32;
        let cam_cy = view.chunk_y();
        // Newly complete columns within R take over from LOD.
        for &d in &self.offsets {
            if d.length_squared() > r2 {
                break;
            }
            let col = ColumnPos(center.0 + d);
            if let Some(c) = self.columns.get_mut(&col)
                && !c.drawn
                && c.is_loaded()
                && c.mesh
                    .iter()
                    .enumerate()
                    .all(|(y, m)| *m == MeshState::Done || (y as i32 - cam_cy).abs() > v)
            {
                c.drawn = true;
                self.retiring.remove(&col);
                self.lod.column_changed(col);
            }
        }
        // Retiring columns hand over once their level-1 tile is current
        // (with the column's summary, if it was modified).
        if !self.retiring.is_empty() {
            let mut done = Vec::new();
            // In set order: each column is decided on its own (no per-frame
            // sort; hundreds retire at speed), and handovers only mark
            // tiles dirty.
            let cols: Vec<ColumnPos> = self.retiring.iter().copied().collect();
            for col in cols {
                let Some(c) = self.columns.get(&col) else {
                    done.push((col, false));
                    continue;
                };
                if (col.0 - center.0).length_squared() <= r2 {
                    done.push((col, false)); // back in the disc
                    continue;
                }
                let o = col.origin();
                let l1 = LodKey::containing(1, o.x, o.y);
                let modified = c.modified || world.last_edit_epoch(col) > 0;
                let summary_ok = !modified
                    || self.summary_failed.contains(&col)
                    || self
                        .summaries
                        .get(&col)
                        .is_some_and(|(e, _)| *e >= world.last_edit_epoch(col));
                if !summary_ok && !self.summary_pending.contains(&col) {
                    self.request_summary(col, world);
                }
                if summary_ok && self.lod.current(l1) {
                    done.push((col, true));
                }
            }
            for (col, hand_over) in done {
                if !hand_over {
                    self.retiring.remove(&col);
                    continue;
                }
                // LOD takes over: the column fades out (and its meshes go
                // when the fade ends) while its level-1 quadrant fades in.
                if let Some(c) = self.columns.get_mut(&col)
                    && std::mem::take(&mut c.drawn)
                {
                    self.lod.column_changed(col);
                }
            }
        }
        let unlimited = self.cfg.budget.columns == usize::MAX;
        let host = DrawnHost {
            columns: &self.columns,
        };
        self.lod
            .apply(&host, &Self::lod_cams(view), unlimited, sink);
        self.update_column_show(sink);
        let now = Instant::now();
        let dt = if unlimited || !self.fades {
            f32::INFINITY
        } else {
            self.fade_clock.map_or(0.0, |t| (now - t).as_secs_f32())
        };
        self.fade_clock = Some(now);
        self.advance_fades(dt, sink);
    }

    /// Hides the chunk meshes of columns a ready level-1 tile covers until
    /// they are complete (`drawn`), and cross-fades each change against the
    /// tile's quadrant (which changes hands in the same frame).
    fn update_column_show(&mut self, sink: &mut impl MeshSink) {
        let mut changed = Vec::new();
        for (&col, c) in &self.columns {
            // Runs every frame over every column: the common case (drawn
            // and shown) needs no tile lookup.
            if !c.is_loaded() || (c.drawn && c.show.visible()) {
                continue;
            }
            let o = col.origin();
            let covered = self.lod.ready(LodKey::containing(1, o.x, o.y));
            let want = c.drawn || !covered;
            if want != c.show.visible() {
                changed.push((col, want, covered));
            }
        }
        changed.sort_unstable_by_key(|e| e.0);
        for (col, want, covered) in changed {
            let c = self.columns.get_mut(&col).expect("listed");
            // Mirror a reversed fade so coverage stays continuous.
            let age = |s: Show| match s {
                Show::In(a) | Show::Out(a) => FADE_SECONDS - a,
                _ => 0.0,
            };
            c.show = match (want, covered) {
                (true, true) => Show::In(age(c.show)),
                (false, _) => Show::Out(age(c.show)),
                // Nothing else covers it: show at once.
                (true, false) => Show::Shown,
            };
            if matches!(c.show, Show::In(_) | Show::Out(_)) {
                self.col_fading.insert(col);
            }
            sink.set_column_draw(col, c.show.draw());
        }
    }

    /// Ages column and tile cross-fades by `dt` seconds. A column that has
    /// faded out beyond R drops its meshes.
    fn advance_fades(&mut self, dt: f32, sink: &mut impl MeshSink) {
        if !self.col_fading.is_empty() {
            // In set order (no per-frame sort: columns are independent);
            // the mesh drops, which free slots, sorted.
            let mut drop = Vec::new();
            let (columns, retiring) = (&mut self.columns, &mut self.retiring);
            self.col_fading.retain(|&col| {
                let Some(c) = columns.get_mut(&col) else {
                    return false;
                };
                c.show = match c.show {
                    Show::In(a) if a + dt >= FADE_SECONDS => Show::Shown,
                    Show::Out(a) if a + dt >= FADE_SECONDS => Show::Hidden,
                    Show::In(a) => Show::In(a + dt),
                    Show::Out(a) => Show::Out(a + dt),
                    s => s,
                };
                sink.set_column_draw(col, c.show.draw());
                if c.show == Show::Hidden && retiring.remove(&col) {
                    drop.push(col);
                }
                matches!(c.show, Show::In(_) | Show::Out(_))
            });
            drop.sort_unstable();
            for col in drop {
                self.drop_meshes(col, sink);
            }
        }
        let host = DrawnHost {
            columns: &self.columns,
        };
        self.lod.advance_fades(dt, &host, sink);
    }

    /// Asks for column `col`'s surface summary: from its loaded chunks, the
    /// store's memory, or (disk only) a read on the I/O thread first.
    fn request_summary(&mut self, col: ColumnPos, world: &World) {
        if self.summary_pending.contains(&col) {
            return;
        }
        let loaded: Option<Vec<Arc<Chunk>>> = self
            .columns
            .get(&col)
            .filter(|c| c.is_loaded())
            .and_then(|_| {
                (0..COLUMN_CHUNKS as i32)
                    .map(|cy| world.chunk_arc(col.chunk(cy)).cloned())
                    .collect()
            });
        let chunks = match loaded {
            Some(v) => v.try_into().ok(),
            None => match self.store.lookup(col) {
                Lookup::Memory { chunks, .. } => Some(chunks),
                Lookup::Disk => {
                    if !self.store.can_load() {
                        return;
                    }
                    self.summary_pending.insert(col);
                    self.next_ticket += 1;
                    self.store.load(col, SUMMARY_TICKET | self.next_ticket);
                    return;
                }
                Lookup::Generate => None,
            },
        };
        match chunks {
            Some(chunks) => {
                self.summary_pending.insert(col);
                self.extra_jobs.push((
                    Job::Summary {
                        col,
                        epoch: world.epoch(),
                        chunks,
                    },
                    Lane::Bulk,
                ));
            }
            None => {
                self.summary_failed.insert(col);
            }
        }
    }

    /// Whether every modified column tile `key` samples has a current
    /// summary (requesting the missing ones), and if so its overrides.
    fn tile_overrides(&mut self, key: LodKey, world: &World) -> Option<Overrides> {
        let mut out = Vec::new();
        let mut wait = false;
        for col in sampled_columns(key) {
            if self.summary_failed.contains(&col) {
                continue;
            }
            let loaded = self.columns.get(&col).filter(|c| c.is_loaded());
            let modified_loaded =
                loaded.is_some_and(|c| c.modified || world.last_edit_epoch(col) > 0);
            let stored = self.store.contains(col);
            if !modified_loaded && !stored {
                continue;
            }
            // A drawn column hides LOD there anyway: no need to wait for it.
            let drawn = loaded.is_some_and(|c| c.drawn);
            match self.summaries.get(&col) {
                Some((e, sum)) if *e >= world.last_edit_epoch(col) || loaded.is_none() => {
                    out.push((col, sum.clone()))
                }
                Some((_, sum)) if drawn => out.push((col, sum.clone())),
                _ if drawn => {}
                _ => {
                    wait = true;
                    self.request_summary(col, world);
                }
            }
        }
        (!wait).then(|| out.into())
    }

    /// Requests missing wanted LOD tiles (after full detail).
    fn schedule_lod(
        &mut self,
        world: &World,
        view: &StreamView,
        sink: &mut impl MeshSink,
        jobs: &mut Vec<(Job, Lane)>,
    ) {
        if self.lod.levels() == 0 {
            return;
        }
        let cams = Self::lod_cams(view);
        let near = (self.cfg.radius as i32 + 2) * CHUNK_SIZE;
        // Overrides are computed while scanning (it may request summaries).
        let mut overrides: FxHashMap<LodKey, Overrides> = FxHashMap::default();
        let mut lod = std::mem::replace(&mut self.lod, LodRings::empty(self.cfg.radius, 1));
        let requests = lod.schedule(
            &cams,
            near,
            &mut |key| match self.tile_overrides(key, world) {
                Some(o) => {
                    overrides.insert(key, o);
                    true
                }
                None => false,
            },
            sink,
        );
        self.lod = lod;
        let opts = MeshOpts {
            fancy_leaves: false,
            ..world.mesh_opts()
        };
        for r in requests {
            let lane = if r.urgent {
                Lane::Interactive
            } else {
                Lane::Bulk
            };
            jobs.push((
                Job::Lod(LodJob {
                    ticket: r.ticket,
                    key: r.key,
                    source: self.source.clone(),
                    overrides: overrides
                        .remove(&r.key)
                        .unwrap_or_else(|| Vec::new().into()),
                    opts,
                }),
                lane,
            ));
        }
    }

    /// Submits candidate `i` of this frame's scan: captures its job into
    /// `jobs` (or restores an edited column from the store) and moves its
    /// state to in flight.
    fn schedule_one(
        &mut self,
        i: usize,
        center: ColumnPos,
        world: &World,
        sink: &mut impl MeshSink,
        jobs: &mut Vec<(Job, Lane)>,
    ) {
        let cand = self.candidates[i];
        let col = ColumnPos(center.0 + IVec2::new(cand.dx, cand.dz));
        // Near and in view: someone is looking at the hole.
        let lane = if cand.tier <= 1 {
            Lane::Interactive
        } else {
            Lane::Bulk
        };
        if cand.kind == 1 {
            let c = &self.columns[&col];
            let job = LightJob::capture(world, col, c.load_epoch);
            let c = self.columns.get_mut(&col).expect("a scanned column");
            c.light = match c.light {
                LightState::Stale => LightState::StaleInFlight,
                _ => LightState::InFlight,
            };
            c.light_ticket = job.epoch;
            jobs.push((Job::Light(job), lane));
        } else if cand.kind == 2 {
            let lookup = self.store.lookup(col);
            if matches!(lookup, Lookup::Disk) && !self.store.can_load() {
                // Too many disk loads queued: stays absent, the next scan
                // asks again.
                return;
            }
            let ticket = self.next_ticket;
            self.next_ticket += 1;
            let mut column = Column::generating(ticket);
            match lookup {
                Lookup::Memory { chunks, clean } => {
                    // An edited column comes back from the store, no job.
                    // The store keeps it until `apply_columns` inserts it
                    // (or its write is acknowledged): swept away and wanted
                    // again before that, it must restore again, not
                    // regenerate (that lost the edits).
                    column.modified = true;
                    column.source = Source::Memory;
                    self.columns.insert(col, column);
                    self.ready_columns.push((
                        ticket,
                        col,
                        GeneratedColumn { chunks },
                        Duration::ZERO,
                        Arrival::Memory { unsaved: !clean },
                    ));
                    return;
                }
                Lookup::Disk => {
                    // Not generated: the I/O thread answers with `ticket`.
                    column.modified = true;
                    column.source = Source::Disk;
                    self.columns.insert(col, column);
                    self.store.load(col, ticket);
                    return;
                }
                Lookup::Generate => {}
            }
            self.columns.insert(col, column);
            jobs.push((
                Job::Generate {
                    ticket,
                    col,
                    source: self.source.clone(),
                },
                lane,
            ));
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
                    jobs.push((Job::Mesh(nb), lane));
                    self.columns.get_mut(&col).unwrap().mesh[cand.cy as usize] =
                        MeshState::InFlight;
                }
                MeshPlan::Empty { epoch } => {
                    // The scan already handles these; only reachable if the
                    // world changed in between, which it can't here.
                    sink.upsert(&ChunkMesh::empty(pos, epoch));
                    self.columns.get_mut(&col).unwrap().mesh[cand.cy as usize] = MeshState::Done;
                }
                MeshPlan::Absent => debug_assert!(false, "meshing absent chunk {pos:?}"),
                MeshPlan::Unlit => {
                    // Stays `Needed`: retried next scan, never shown as open
                    // sky. Readiness says lit, so this is a bug.
                    debug_assert!(false, "{pos:?} mesh-ready but unlit");
                    log::error!("chunk {pos:?} is mesh-ready but unlit");
                }
            }
        }
    }

    /// Collects candidates: absent columns within the generation ring to
    /// generate, loaded columns within ring 1 whose 8 neighbours are loaded
    /// to light, and `Needed` chunks of mesh-ready columns within R to mesh.
    /// Chunks that can't have faces are resolved on the spot (an empty mesh
    /// costs no job).
    fn scan(&mut self, world: &World, view: &StreamView, sink: &mut impl MeshSink) {
        self.candidates.clear();
        let center = view.column();
        let cam_cy = view.chunk_y();
        let r2 = (self.cfg.radius * self.cfg.radius) as i32;
        let v = self.cfg.vertical as i32;
        for (&d, &ring) in self.offsets.iter().zip(&self.rings) {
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
                    kind: 2,
                    dz: d.y,
                    dx: d.x,
                    cy: 0,
                });
                continue;
            };
            if !c.is_loaded() {
                continue;
            }
            if ring <= 1
                && c.loaded_neighbours == 8
                && matches!(c.light, LightState::Needed | LightState::Stale)
            {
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
            }
            if !c.mesh_ready() || d2 > r2 {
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

    /// Invariant 2: a chunk is only meshed once it and all 8 neighbour
    /// columns have light. Recomputed from the map in debug builds, along
    /// with the `lit_neighbours` counter.
    fn debug_check_ready(&self, col: ColumnPos) {
        if cfg!(debug_assertions) {
            let lit = NEIGHBOURS
                .iter()
                .filter(|d| {
                    self.columns
                        .get(&ColumnPos(col.0 + **d))
                        .is_some_and(|n| n.is_loaded() && has_light(n.light))
                })
                .count();
            let c = &self.columns[&col];
            assert_eq!(
                lit as u8, c.lit_neighbours,
                "{col:?}: lit_neighbours drifted"
            );
            assert!(
                has_light(c.light) && lit == 8,
                "meshing {col:?} before it and its neighbours have light"
            );
        }
    }

    /// Handles finished I/O: loaded columns join `ready_columns` under their
    /// ticket (stale ones are dropped), corrupt ones are generated with the
    /// same ticket, and acknowledged writes leave the store's memory.
    pub fn poll_io(&mut self) {
        if !self.store.has_io() {
            return;
        }
        let mut done = std::mem::take(&mut self.io_done);
        self.store.poll(&mut done);
        for d in done.drain(..) {
            match d {
                IoDone::Loaded {
                    col,
                    ticket,
                    result,
                    micros,
                } => {
                    self.load_samples.push(micros);
                    self.store.load_done(col, result.as_ref().map(|_| ()));
                    if ticket & SUMMARY_TICKET != 0 {
                        // A read for a LOD summary, not a load.
                        match result {
                            Ok(chunks) => self.extra_jobs.push((
                                Job::Summary {
                                    col,
                                    epoch: 0,
                                    chunks,
                                },
                                Lane::Bulk,
                            )),
                            Err(_) => {
                                self.summary_pending.remove(&col);
                                self.summary_failed.insert(col);
                            }
                        }
                        self.idle = false;
                        continue;
                    }
                    let current = self
                        .columns
                        .get(&col)
                        .is_some_and(|c| c.state == ColumnState::Generating { ticket });
                    match result {
                        Ok(chunks) if current => self.ready_columns.push((
                            ticket,
                            col,
                            GeneratedColumn { chunks },
                            Duration::ZERO,
                            Arrival::Disk,
                        )),
                        Ok(_) => self.stats.stale_dropped += 1,
                        Err(e) => {
                            if !current {
                                continue;
                            }
                            log::warn!(
                                "column {:?} couldn't be loaded ({e:?}); regenerating it",
                                col.0
                            );
                            self.stats.disk_fallbacks += 1;
                            let c = self.columns.get_mut(&col).expect("current");
                            c.source = Source::Generated;
                            c.modified = false;
                            c.regenerated = true;
                            self.pool.submit_batch([(
                                Job::Generate {
                                    ticket,
                                    col,
                                    source: self.source.clone(),
                                },
                                Lane::Interactive,
                            )]);
                        }
                    }
                    self.idle = false;
                }
                IoDone::Saved { col, seq } => self.store.saved(col, seq),
                IoDone::SaveFailed { col, seq, err } => {
                    let loaded = self.columns.get(&col).is_some_and(Column::is_loaded);
                    log::error!("saving column {:?} failed: {err}", col.0);
                    if self.store.save_failed(col, seq, loaded)
                        && let Some(c) = self.columns.get_mut(&col)
                    {
                        // The loaded column holds the same or newer blocks:
                        // it is the copy to save next time.
                        c.unsaved = true;
                        self.unsaved_cols.insert(col);
                    }
                }
                IoDone::MetaFailed(e) => log::error!("saving world.meta failed: {e}"),
                IoDone::Flushed(_) => {}
                IoDone::RegionWritten {
                    encode_us,
                    write_us,
                    bytes,
                } => self.region_samples.push((encode_us, write_us, bytes)),
            }
        }
        self.io_done = done;
    }

    /// Autosave: hands every loaded dirty column's chunks (8 `Arc` clones
    /// each) to the store, which writes them on the I/O thread, and retries
    /// failed writes. Returns the columns sent. Later edits copy the
    /// snapshotted chunks (`Arc::make_mut`), so the write is consistent.
    /// No-op without a world directory.
    pub fn snapshot_dirty(&mut self, world: &World) -> usize {
        if !self.store.has_io() {
            return 0;
        }
        let mut cands: Vec<ColumnPos> = world
            .edited_columns()
            .chain(self.unsaved_cols.iter().copied())
            .collect();
        cands.sort_unstable();
        cands.dedup();
        let mut n = 0;
        for col in cands {
            let Some(c) = self.columns.get_mut(&col) else {
                continue;
            };
            if !c.is_loaded() || !c.dirty(world, col) {
                continue;
            }
            let chunks: Option<Vec<Arc<Chunk>>> = (0..COLUMN_CHUNKS as i32)
                .map(|cy| world.chunk_arc(col.chunk(cy)).cloned())
                .collect();
            let Some(Ok(chunks)) = chunks.map(<[Arc<Chunk>; COLUMN_CHUNKS]>::try_from) else {
                debug_assert!(false, "{col:?} loaded without its chunks");
                continue;
            };
            c.saved_epoch = world.epoch();
            c.unsaved = false;
            self.unsaved_cols.remove(&col);
            self.store.store(col, chunks, self.sim_tick);
            self.stats.saves_sent += 1;
            n += 1;
        }
        self.store.retry_unsaved(self.sim_tick);
        n
    }

    /// Unloads everything (reload, close): dirty columns go to the store
    /// like any unload; queued work is dropped and in-flight results are
    /// stale. The store keeps its entries.
    pub fn unload_all(&mut self, world: &mut World, sink: &mut impl MeshSink) {
        let mut cols: Vec<ColumnPos> = self.columns.keys().copied().collect();
        cols.sort_unstable();
        for col in cols {
            self.unload(col, world, sink);
        }
        self.pool.retain_queued(|_| false);
        self.lod.clear(sink);
        self.retiring.clear();
        self.summary_pending.clear();
        self.summary_jobs = 0;
        self.extra_jobs.clear();
        self.ready_columns.clear();
        self.ready_meshes.clear();
        self.ready_lights.clear();
        self.urgent.clear();
        self.urgent_inflight.clear();
        self.urgent_light.clear();
        self.outstanding.clear();
        self.center = None;
        self.idle = false;
        self.update_stats(world);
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
        // One pass over the columns (this runs every frame).
        let (mut loaded, mut lit, mut light_jobs, mut dense) = (0, 0, 0, 0);
        for c in self.columns.values() {
            loaded += c.is_loaded() as usize;
            lit += has_light(c.light) as usize;
            light_jobs +=
                matches!(c.light, LightState::InFlight | LightState::StaleInFlight) as usize;
            dense += c.dense as usize;
        }
        s.loaded_columns = loaded;
        s.lit_columns = lit;
        s.light_jobs = light_jobs;
        s.loaded_chunks = s.loaded_columns * COLUMN_CHUNKS;
        s.dense_chunks = dense;
        s.in_flight = self.pool.in_flight();
        s.ready = self.ready_columns.len() + self.ready_meshes.len() + self.ready_lights.len();
        s.busy_ns = self.pool.busy_ns_total();
        s.saved_columns = self.store.len();
        s.disk_loads_in_flight = self.store.loads_in_flight();
        s.saves_pending = self.store.saves_pending();
        s.unsaved_columns = self.store.unsaved() + self.unsaved_cols.len();
        s.block_bytes = (s.dense_chunks * CHUNK_VOLUME) as u64
            + (s.loaded_chunks * size_of::<Chunk>()) as u64
            + world.capacity() as u64 * 24;
    }
}

/// Chebyshev distance from column offset `d` to the mesh disc
/// `dx² + dz² ≤ r²`, if at most 2: 0 = meshed, 1 = lit (a meshed column's
/// neighbour), 2 = generated only (a lit column's neighbour).
fn ring_of(d: IVec2, r: i32) -> Option<u8> {
    (0..=2)
        .find(|&k: &i32| {
            (-k..=k).any(|dz| (-k..=k).any(|dx| (d + IVec2::new(dx, dz)).length_squared() <= r * r))
        })
        .map(|k| k as u8)
}

/// Whether column offset `d` must be generated for mesh radius `r`.
#[cfg(test)]
fn generate_wanted(d: IVec2, r: i32) -> bool {
    ring_of(d, r).is_some()
}

/// Column offsets to generate for mesh radius `r` (the mesh disc dilated by
/// two columns) with their ring, nearest first; ties by (dz, dx), so the
/// order is deterministic. The mesh disc is a prefix of it.
fn column_offsets(r: u32) -> Vec<(IVec2, u8)> {
    let r = r as i32;
    let mut v: Vec<(IVec2, u8)> = (-r - 2..=r + 2)
        .flat_map(|dz| (-r - 2..=r + 2).map(move |dx| IVec2::new(dx, dz)))
        .filter_map(|d| ring_of(d, r).map(|k| (d, k)))
        .collect();
    v.sort_by_key(|(d, _)| (d.length_squared(), d.y, d.x));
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
    use crate::light::column::LightJob;
    use crate::mesh::{MeshScratch, mesh_chunk};
    use crate::worldgen::GenScratch;
    use glam::{DVec3, UVec3};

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

    /// [`TestGen`] with a LOD sampler: flat cells at the column's base
    /// height (enough for the ring and ownership logic).
    struct LodTestGen;
    impl ColumnSource for LodTestGen {
        fn generate_column(&self, col: ColumnPos, s: &mut GenScratch) -> GeneratedColumn {
            TestGen.generate_column(col, s)
        }
        fn has_lod(&self) -> bool {
            true
        }
        fn lod_grid(
            &self,
            key: LodKey,
            overrides: &Overrides,
        ) -> Option<crate::lod::sample::LodGrid> {
            let _ = overrides;
            let side = crate::lod::sample::SIDE;
            let samples = (0..side * side)
                .map(|k| {
                    let (i, j) = ((k % side) as i32 - 1, (k / side) as i32 - 1);
                    let p = key.origin() + IVec2::new(i, j) * key.cell();
                    let col = ColumnPos::of_block(p.x, p.y);
                    let h = 36 + (col.0.x * 3 + col.0.y * 5).rem_euclid(7);
                    crate::lod::sample::LodSample {
                        h: h as u8,
                        soil: [Block::Stone; 4],
                        body: Block::Stone,
                        canopy: None,
                        trunk: None,
                        water_top: 0,
                    }
                })
                .collect();
            Some(crate::lod::sample::LodGrid { key, samples })
        }
    }

    /// Records meshes with the same epoch rule as `ChunkStore`, and LOD
    /// tiles with their tickets and owner masks.
    #[derive(Default)]
    struct Sink {
        meshes: FxHashMap<ChunkPos, ChunkMesh>,
        epochs: FxHashMap<ChunkPos, u64>,
        upserts: u64,
        /// (ticket, owner mask) per resident tile, and fade codes.
        tiles: FxHashMap<LodKey, (u64, u8)>,
        fades: FxHashMap<LodKey, [u8; 4]>,
        /// Columns not plainly shown.
        columns: FxHashMap<ColumnPos, ColumnDraw>,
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
        fn upsert_lod(&mut self, m: &LodMesh) -> Upsert {
            if self.tiles.get(&m.key).is_some_and(|t| m.ticket < t.0) {
                return Upsert::Stale;
            }
            self.tiles.insert(m.key, (m.ticket, 0));
            Upsert::Applied
        }
        fn remove_lod(&mut self, key: LodKey) {
            assert!(self.tiles.remove(&key).is_some(), "removing absent {key:?}");
            self.fades.remove(&key);
        }
        fn set_lod_draw(&mut self, key: LodKey, state: DrawState) {
            assert_eq!(state.packed_fades() == 0, state.fades == [0; 4]);
            self.tiles.get_mut(&key).expect("resident").1 = state.owned;
            self.fades.insert(key, state.fades);
        }
        fn set_column_draw(&mut self, col: ColumnPos, state: ColumnDraw) {
            if state == ColumnDraw::SHOWN {
                self.columns.remove(&col);
            } else {
                self.columns.insert(col, state);
            }
        }
    }

    fn lod_streamer(r: u32, workers: usize, levels: u8, sink: &mut Sink) -> Streamer {
        let mut s = Streamer::new(StreamConfig::new(r, workers), Arc::new(LodTestGen), workers);
        s.set_lod_levels(levels, sink);
        s
    }

    /// The column's chunks are all shown (or empty) in the sink.
    fn shown_column(s: &Streamer, col: ColumnPos) -> bool {
        s.columns.get(&col).is_some_and(|c| c.drawn)
    }

    /// After a settle with LOD: every wanted tile of every level is resident,
    /// owner masks follow the coverage rule, no ground within the LOD fog
    /// end is uncovered, and full-detail columns beyond R handed over.
    fn assert_lod_settled(s: &Streamer, sink: &Sink, view: &StreamView) {
        assert!(s.is_settled());
        let levels = s.lod_levels();
        let r = crate::lod::ring_tiles(s.cfg.radius);
        let cams = camera_tiles(view.cam_block.x, view.cam_block.z);
        for level in 1..=levels {
            let c = cams[level as usize - 1];
            for d in crate::lod::ring_offsets(r) {
                if crate::lod::wanted(level, d.length_squared(), r) {
                    let k = LodKey::new(level, c.x + d.x, c.z + d.y);
                    assert!(sink.tiles.contains_key(&k), "missing {k:?}");
                }
            }
        }
        struct In<'a>(&'a Streamer, &'a Sink);
        impl crate::lod::coverage::CoverageInput for In<'_> {
            fn drawn(&self, col: ColumnPos) -> bool {
                shown_column(self.0, col)
            }
            fn ready(&self, key: LodKey) -> bool {
                self.1.tiles.contains_key(&key)
            }
        }
        for (&k, &(_, mask)) in &sink.tiles {
            assert_eq!(
                mask,
                crate::lod::coverage::owner_mask(&In(s, sink), k),
                "{k:?}"
            );
        }
        let end = crate::lod::lod_fog_end(s.cfg.radius, levels);
        if let Some(d) = s.nearest_hole_all_around(view) {
            assert!(d >= end, "hole at {d} inside the fog end {end}");
        }
        // Settled: no fade anywhere; hidden columns are exactly the loaded,
        // not drawn ones under a ready level-1 tile.
        assert!(sink.fades.values().all(|f| *f == [0; 4]));
        for (col, st) in &sink.columns {
            assert_eq!(st.fade, 0, "{col:?} still fading");
            assert!(!st.shown);
            assert!(!shown_column(s, *col), "{col:?} drawn but hidden");
        }
        // Columns beyond R show no chunk meshes (LOD has them).
        let r2 = (s.cfg.radius * s.cfg.radius) as i32;
        for pos in sink.meshes.keys() {
            let col = ColumnPos::of_chunk(*pos);
            assert!(
                (col.0 - view.column().0).length_squared() <= r2,
                "{pos:?} beyond R"
            );
        }
    }

    #[test]
    fn lod_rings_settle_and_cover() {
        let mut sink = Sink::default();
        let mut s = lod_streamer(4, 3, 2, &mut sink);
        let mut w = World::streamed();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        assert_lod_settled(&s, &sink, &view);
        assert_consistent(&s, &w, &sink, &view);
        // Full-detail columns own their ground: their level-1 quadrants
        // are not drawn.
        let k = LodKey::containing(1, 16, 16);
        assert_eq!(
            sink.tiles[&k].1, 0,
            "the camera's L1 tile is under full detail"
        );
        // Lowering drops the coarser level at once; raising brings it back.
        s.set_lod_levels(1, &mut sink);
        assert!(sink.tiles.keys().all(|k| k.level == 1));
        s.set_lod_levels(2, &mut sink);
        s.settle(&mut w, &view, &mut sink);
        assert_lod_settled(&s, &sink, &view);
        // Off: no tiles, the Phase 5b disc.
        s.set_lod_levels(0, &mut sink);
        s.settle(&mut w, &view, &mut sink);
        assert!(sink.tiles.is_empty());
        assert_eq!(s.nearest_hole_all_around(&view), None);
    }

    /// Moving hands columns beyond R to LOD (their meshes go only once the
    /// level-1 tile is there) and retires tiles past `keep`; a teleport
    /// never leaves the streamer waiting for tiles nothing wants.
    #[test]
    fn lod_follows_the_camera_and_teleports() {
        let mut sink = Sink::default();
        let mut s = lod_streamer(4, 3, 2, &mut sink);
        let mut w = World::streamed();
        let mut x = 16.0;
        s.settle(&mut w, &view_at(x, 16.0, 0.0), &mut sink);
        for _ in 0..12 {
            x += 48.0;
            let view = view_at(x, 16.0, 0.0);
            for _ in 0..3 {
                s.tick(&mut w, &view, &mut sink);
            }
            // Never a hole near the camera while moving: anything uncovered
            // is beyond the full-detail disc.
            if let Some(d) = s.nearest_hole_all_around(&view) {
                assert!(d > 32.0, "hole {d} blocks away at x {x}");
            }
        }
        let view = view_at(x, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        assert_lod_settled(&s, &sink, &view);
        let far = view_at(x + 50_000.0, -30_000.0, 1.0);
        s.settle(&mut w, &far, &mut sink);
        assert_lod_settled(&s, &sink, &far);
    }

    /// A fade-in and a fade-out of the same age keep complementary pixel
    /// sets over an 8×8 tile of the shader's noise (mirrored here), and
    /// fades start nearly invisible and end nearly complete.
    #[test]
    fn fades_complementary() {
        let ign = |x: f32, y: f32| {
            let v = 52.982_918_f32 * (0.067_110_56_f32 * x + 0.005_837_15_f32 * y).fract();
            v.fract()
        };
        let kept = |code: u8, n: f32| {
            if code == 0 {
                true
            } else if code < 128 {
                n < code as f32 / 128.0
            } else {
                n >= (code - 128) as f32 / 128.0
            }
        };
        for step in 0..=20 {
            let age = FADE_SECONDS * step as f32 / 20.0;
            let (i, o) = (fade_code(true, age), fade_code(false, age));
            let mut n_in = 0;
            for y in 0..8 {
                for x in 0..8 {
                    let n = ign(x as f32 + 0.5, y as f32 + 0.5);
                    assert_ne!(kept(i, n), kept(o, n), "age {age} pixel {x},{y}");
                    n_in += kept(i, n) as u32;
                }
            }
            if step == 0 {
                assert!(n_in <= 2);
            }
            if step == 20 {
                assert!(n_in >= 62);
            }
        }
        // The shader's noise and test are the ones mirrored above.
        let src = include_str!("shader.wgsl");
        assert!(
            src.contains(
                "return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));"
            )
        );
        assert!(src.contains("return n >= f32(code) / 128.0;"));
        assert!(src.contains("return n < f32(code - 128u) / 128.0;"));
    }

    /// Fades run on wall time between ticks and complete in a settle; a
    /// column completing under a ready level-1 tile fades in while the
    /// quadrant fades out.
    #[test]
    fn handovers_cross_fade_and_settle_completes_them() {
        let mut sink = Sink::default();
        let mut s = lod_streamer(4, 2, 1, &mut sink);
        let mut w = World::streamed();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        // Fly a few columns: new disc columns complete under ready tiles.
        let next = view_at(16.0 + 32.0 * 3.0, 16.0, 0.0);
        let mut seen_fade = false;
        for _ in 0..200 {
            s.tick(&mut w, &next, &mut sink);
            seen_fade |= sink.columns.values().any(|c| c.fade != 0)
                || sink.fades.values().any(|f| *f != [0; 4]);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(seen_fade, "no cross-fade while moving");
        s.settle(&mut w, &next, &mut sink);
        assert_lod_settled(&s, &sink, &next);
    }

    /// An edit keeps its column drawn (LOD never takes over a remeshing
    /// column), and an edited column handed to LOD gets a summary.
    #[test]
    fn edits_keep_drawn_and_summarise() {
        let mut sink = Sink::default();
        let mut s = lod_streamer(4, 2, 1, &mut sink);
        let mut w = World::streamed();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let p = IVec3::new(20, 45, 20);
        let d = w.set_block(p, Block::Stone).unwrap();
        s.apply_edit(&mut w, &[rec(p, &d)], d.as_slice(), &mut sink);
        let col = ColumnPos::of_block(20, 20);
        assert!(shown_column(&s, col));
        // Walk away: the edited column leaves R and is summarised before
        // its level-1 tile takes over.
        let away = view_at(16.0 + 32.0 * 7.0, 16.0, 0.0);
        s.settle(&mut w, &away, &mut sink);
        assert_lod_settled(&s, &sink, &away);
        assert!(
            s.summaries.contains_key(&col),
            "summary of the edited column"
        );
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

    /// The pool covers the disc plus two columns (meshes beyond R are
    /// dropped at each sweep), not the unload ring.
    #[test]
    fn quad_reservation() {
        assert_eq!(
            reserve_quads_for(24),
            columns_within(26) as u64 * QUADS_PER_COLUMN_EST
        );
        assert!(columns_within(26) < columns_within(24 + UNLOAD_MARGIN));
    }

    /// The LOD share covers the wanted tiles plus half the keep band
    /// (R 12, 3 levels: 441 / 396 / 396 wanted, 613 / 604 / 604 kept).
    #[test]
    fn lod_quad_reservation() {
        assert_eq!(reserve_quads_with_lod(12, 0), reserve_quads_for(12));
        let lod = reserve_quads_with_lod(12, 3) - reserve_quads_for(12);
        let e = LOD_QUADS_PER_TILE_EST;
        assert_eq!(lod, 527 * e[0] + 500 * e[1] + 500 * e[2]);
        // Above the 3.94 M LOD quads a 200 b/s fly-through held.
        assert!(lod > 4_200_000, "{lod}");
    }

    #[test]
    fn offsets_are_sorted_and_cover_two_rings() {
        for r in [2, 5, 12] {
            let v = column_offsets(r);
            let r = r as i32;
            assert_eq!(v[0], (IVec2::ZERO, 0));
            let key = |d: IVec2| (d.length_squared(), d.y, d.x);
            assert!(v.windows(2).all(|w| key(w[0].0) < key(w[1].0)));
            let set: FxHashMap<_, u8> = v.iter().map(|(d, k)| ((d.x, d.y), *k)).collect();
            for dz in -r - 4..=r + 4 {
                for dx in -r - 4..=r + 4 {
                    let d = IVec2::new(dx, dz);
                    // Every column within 2 of a meshed one is generated, and
                    // within 1 it is in ring ≤ 1 (lit).
                    if d.length_squared() <= r * r {
                        assert_eq!(set.get(&(dx, dz)), Some(&0));
                        for ez in -2..=2i32 {
                            for ex in -2..=2i32 {
                                let ring = set.get(&(dx + ex, dz + ez)).copied();
                                assert!(
                                    ring.is_some_and(|k| k as i32 <= ex.abs().max(ez.abs())),
                                    "r {r} {d}"
                                );
                            }
                        }
                    }
                    // ...nothing else is, and all of it is kept until R+4.
                    assert_eq!(set.contains_key(&(dx, dz)), generate_wanted(d, r));
                    if set.contains_key(&(dx, dz)) {
                        let keep = r + UNLOAD_MARGIN as i32;
                        assert!(d.length_squared() <= keep * keep, "r {r} {d}");
                    }
                }
            }
            assert_eq!(column_offsets(r as u32), v, "deterministic");
            // The mesh disc is a prefix.
            let disc = v
                .iter()
                .take_while(|(d, _)| d.length_squared() <= r * r)
                .count();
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
            let mut w = World::streamed();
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
        let mut w = World::streamed();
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
        // Nothing unloaded is resident in the sink, nor anything beyond
        // the mesh disc (dropped at the sweep: GPU memory follows R).
        let r2 = (MIN_RADIUS * MIN_RADIUS) as i32;
        for p in sink.meshes.keys() {
            assert!(w.chunk(*p).is_some(), "{p:?} shown but unloaded");
            let d = ColumnPos::of_chunk(*p).0 - view.column().0;
            assert!(d.length_squared() <= r2, "{p:?} shown beyond R");
        }
    }

    /// Stepping back and forth across a column border unloads nothing.
    #[test]
    fn hysteresis() {
        let mut s = streamer(3, 2);
        let mut w = World::streamed();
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
        let mut w = World::streamed();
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
        let mut w = World::streamed();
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
            let mut w = World::streamed();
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
        let mut w = World::streamed();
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
        let mut w = World::streamed();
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
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(5.0, 5.0, 0.0);
        s.tick(&mut w, &view, &mut sink);
        assert_eq!(s.nearest_hole(&view), Some(0.0), "camera column is a hole");
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.nearest_hole(&view), None);
    }

    fn rec(p: IVec3, d: &crate::world::DirtyChunks) -> EditRecord {
        EditRecord { pos: p, old: d.old }
    }

    /// Terrain with light worth checking: TestGen's ground plus a leaf
    /// canopy, an overhang, a cave pocket and glowstone at column corners.
    struct LitGen;
    impl ColumnSource for LitGen {
        fn generate_column(&self, col: ColumnPos, g: &mut GenScratch) -> GeneratedColumn {
            let base = TestGen.generate_column(col, g);
            let mut chunks: Vec<Chunk> = base.chunks.iter().map(|c| (**c).clone()).collect();
            let h = |x: i32, z: i32| crate::noise::hash32(x as u32, z as u32, 0x1E7);
            let mut set = |x: u32, y: u32, z: u32, b: Block| {
                chunks[(y / 32) as usize].set(UVec3::new(x, y % 32, z), b);
            };
            let k = h(col.0.x, col.0.y);
            // Glowstone at the column's (0, 0) corner, in a small pocket.
            for y in 30..34 {
                set(0, y, 0, Block::Air);
                set(1, y, 0, Block::Air);
            }
            set(0, 31, 0, Block::Glowstone);
            // A canopy and an overhang.
            let (cx, cz) = (4 + k % 20, 4 + (k >> 8) % 20);
            for dz in 0..5 {
                for dx in 0..5 {
                    set(cx + dx, 52, cz + dz, Block::Leaves);
                    set(cx + dx, 50, cz + dz + 2, Block::Stone);
                }
            }
            if k % 3 == 0 {
                set(16, 45, 16, Block::Lamp);
            }
            GeneratedColumn {
                chunks: std::array::from_fn(|i| Arc::new(chunks[i].clone())),
            }
        }
    }

    /// Every column within R has exactly the light a fresh job computes.
    fn assert_light_exact(s: &Streamer, w: &World, view: &StreamView) {
        let r2 = (s.cfg.radius * s.cfg.radius) as i32;
        let mut scratch = crate::light::column::LightScratch::default();
        for d in &s.offsets {
            if d.length_squared() > r2 {
                continue;
            }
            let col = ColumnPos(view.column().0 + *d);
            let fresh =
                crate::light::column::light_column(&LightJob::capture(w, col, 0), &mut scratch);
            for (cy, l) in fresh.chunks.iter().enumerate() {
                let pos = col.chunk(cy as i32);
                let have = w.light(pos).unwrap_or_else(|| panic!("{pos:?} unlit"));
                let chunk = w.chunk(pos).unwrap();
                for i in 0..CHUNK_VOLUME {
                    let b = chunk.get_index(i);
                    assert_eq!(have.effective(b, i), l.effective(b, i), "{pos:?} voxel {i}");
                }
            }
        }
    }

    fn lit_streamer(r: u32, workers: usize) -> Streamer {
        Streamer::new(StreamConfig::new(r, workers), Arc::new(LitGen), workers)
    }

    /// Light is the same whatever the worker count and the order columns
    /// arrived in (two approach paths), and exact.
    #[test]
    fn light_is_load_order_independent() {
        let view = view_at(40.0, -70.0, 30.0);
        let mut seen: Vec<Vec<(ChunkPos, crate::light::ChunkLight)>> = Vec::new();
        for (workers, path) in [(1, 0), (2, 1), (7, 0), (7, 1)] {
            let mut s = lit_streamer(3, workers);
            let mut w = World::streamed();
            let mut sink = Sink::default();
            // Approach from far east or far north, ticking so results arrive
            // in different orders.
            for i in (1..6).rev() {
                let off = i as f64 * 32.0;
                let v = if path == 0 {
                    view_at(40.0 + off, -70.0, 30.0)
                } else {
                    view_at(40.0, -70.0 - off, 30.0)
                };
                for _ in 0..3 {
                    s.tick(&mut w, &v, &mut sink);
                }
            }
            s.settle(&mut w, &view, &mut sink);
            assert_consistent(&s, &w, &sink, &view);
            assert_light_exact(&s, &w, &view);
            let mut v: Vec<_> = s
                .offsets
                .iter()
                .filter(|d| d.length_squared() <= 9)
                .flat_map(|d| {
                    let col = ColumnPos(view.column().0 + *d);
                    (0..COLUMN_CHUNKS as i32).map(move |cy| col.chunk(cy))
                })
                .map(|p| (p, (**w.light(p).unwrap()).clone()))
                .collect();
            v.sort_by_key(|e| e.0);
            seen.push(v);
        }
        for v in &seen[1..] {
            assert!(*v == seen[0], "light differs between runs");
        }
    }

    /// Player-style edits relight incrementally; the light and every shown
    /// mesh match a fresh computation after the urgent lane lands.
    #[test]
    fn incremental_edits_keep_light_and_meshes_exact() {
        let mut s = lit_streamer(3, 2);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let edits = [
            (IVec3::new(5, 41, 5), Block::Glowstone),
            (IVec3::new(31, 40, 31), Block::Air),
            (IVec3::new(31, 39, 31), Block::Air),
            (IVec3::new(5, 41, 5), Block::Air),
            (IVec3::new(0, 42, 33), Block::Lamp),
        ];
        for (p, b) in edits {
            let Some(d) = w.set_block(p, b) else { continue };
            let rep = s.apply_edit(&mut w, &[rec(p, &d)], d.as_slice(), &mut sink);
            assert!(!rep.fallback, "{p}: {rep:?}");
            assert!(rep.light_chunks >= 1 || b == Block::Air);
        }
        s.settle(&mut w, &view, &mut sink);
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// An edit while light jobs are in flight discards their results; they
    /// are resubmitted and the final light is exact.
    #[test]
    fn edit_during_light_flight_is_discarded() {
        let mut s = lit_streamer(3, 1);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        // Tick until some light job is in flight, then edit around it.
        let mut edited = false;
        for _ in 0..2000 {
            s.tick(&mut w, &view, &mut sink);
            std::thread::sleep(Duration::from_micros(200));
            let inflight: Vec<ColumnPos> = s
                .columns
                .iter()
                .filter(|(_, c)| c.light == LightState::InFlight)
                .map(|(p, _)| *p)
                .collect();
            if let Some(col) = inflight.first() {
                let o = col.origin();
                let p = IVec3::new(o.x + 3, 47, o.y + 3);
                if let Some(d) = w.set_block(p, Block::Glowstone) {
                    s.apply_edit(&mut w, &[rec(p, &d)], d.as_slice(), &mut sink);
                    edited = true;
                    break;
                }
            }
        }
        assert!(edited, "never caught a light job in flight");
        s.settle(&mut w, &view, &mut sink);
        assert!(s.stats().light_discarded >= 1);
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// An edit next to an unlit column falls back: the lit columns around it
    /// go stale, urgent jobs relight them, and the light ends exact.
    #[test]
    fn fallback_relights_through_urgent_jobs() {
        let mut s = lit_streamer(4, 2);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        // A fill over 3 columns can't relight incrementally.
        let rep = dig(&mut s, &mut w, &mut sink, 28..68, 44..48);
        assert!(rep.fallback);
        assert!(s.columns.values().any(|c| c.light == LightState::Stale));
        s.settle(&mut w, &view, &mut sink);
        assert!(s.stats().relight_jobs >= 1);
        assert!(s.columns.values().all(|c| c.light != LightState::Stale));
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// Sets `points` to `b` through `apply_edit`, as one batch.
    fn fill(
        s: &mut Streamer,
        w: &mut World,
        sink: &mut Sink,
        points: impl IntoIterator<Item = IVec3>,
        b: Block,
    ) -> EditReport {
        let (mut recs, mut dirty) = (Vec::new(), Vec::new());
        for p in points {
            if let Some(d) = w.set_block(p, b) {
                recs.push(rec(p, &d));
                dirty.extend_from_slice(d.as_slice());
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        s.apply_edit(w, &recs, &dirty, sink)
    }

    /// Fills `x` × `y` at z 10 with air.
    fn dig(
        s: &mut Streamer,
        w: &mut World,
        sink: &mut Sink,
        xs: std::ops::Range<i32>,
        ys: std::ops::Range<i32>,
    ) -> EditReport {
        let points = xs.flat_map(move |x| ys.clone().map(move |y| IVec3::new(x, y, 10)));
        fill(s, w, sink, points, Block::Air)
    }

    /// A fill across a column border (2 columns) relights incrementally:
    /// no column goes stale, no light job runs, and the light is exact at
    /// once, before any further tick.
    #[test]
    fn cross_border_fill_relights_incrementally() {
        let mut s = lit_streamer(4, 2);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let jobs = s.stats().relight_jobs;
        let rep = dig(&mut s, &mut w, &mut sink, 24..40, 30..48);
        assert!(!rep.fallback && rep.light_chunks > 0, "{rep:?}");
        assert!(s.columns.values().all(|c| c.light != LightState::Stale));
        assert_light_exact(&s, &w, &view);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.stats().relight_jobs, jobs);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// A relight past its budget stops, hands the whole view to urgent
    /// light jobs, and the light still ends exact.
    #[test]
    fn relight_over_budget_falls_back() {
        let mut s = lit_streamer(4, 2);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        s.relight_budget = Duration::ZERO;
        // Emitters in open air flood thousands of cells.
        let lamps = (0..4).map(|i| IVec3::new(4 + 7 * i, 70, 4 + 7 * i));
        let rep = fill(&mut s, &mut w, &mut sink, lamps, Block::Glowstone);
        assert!(rep.over_budget && rep.fallback, "{rep:?}");
        assert!(s.columns.values().any(|c| c.light == LightState::Stale));
        s.settle(&mut w, &view, &mut sink);
        assert!(s.columns.values().all(|c| c.light != LightState::Stale));
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
    }

    /// Urgent remeshes jump the in-flight cap.
    #[test]
    fn urgent_meshes_ignore_the_cap() {
        let (mut s, mut w, mut sink, view) = settled(1);
        s.cfg.max_in_flight = 0;
        let pos = ChunkPos::new(0, 1, 0);
        s.mark_dirty_urgent(&[pos]);
        s.tick(&mut w, &view, &mut sink);
        assert_eq!(s.pool.in_flight(), 1, "submitted despite a zero cap");
        assert!(s.urgent_inflight.contains(&pos));
        s.cfg.max_in_flight = 64;
        s.settle(&mut w, &view, &mut sink);
        assert!(s.urgent_inflight.is_empty() && s.urgent.is_empty());
        assert_consistent(&s, &w, &sink, &view);
    }

    /// Switching fancy/fast leaves remeshes every shown chunk.
    #[test]
    fn mesh_opts_change_remeshes_everything() {
        let mut s = lit_streamer(3, 2);
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let fancy_cutout: u32 = sink.meshes.values().map(|m| m.cutout_quads()).sum();
        assert!(fancy_cutout > 0);
        s.set_mesh_opts(
            &mut w,
            MeshOpts {
                fancy_leaves: false,
                ..MeshOpts::default()
            },
        );
        s.settle(&mut w, &view, &mut sink);
        assert_consistent(&s, &w, &sink, &view);
        assert_eq!(
            sink.meshes.values().map(|m| m.cutout_quads()).sum::<u32>(),
            0
        );
    }

    /// Settles a 3-radius world around (16, 16) and returns its parts.
    fn settled(workers: usize) -> (Streamer, World, Sink, StreamView) {
        let mut s = streamer(3, workers);
        let mut w = World::streamed();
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
        let rep = s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
        let n = rep.sync_chunks;
        assert!(n as usize >= dirty.as_slice().len());
        assert!(!rep.fallback && rep.urgent_chunks == 0, "{rep:?}");
        assert_eq!(sink.upserts - before, n as u64);
        // Consistent right away, without another tick.
        assert_consistent(&s, &w, &sink, &view);
        assert_eq!(s.stats().last_edit_chunks, n);
    }

    /// The parallel edit mesher upserts the same meshes, in the same order,
    /// as serial meshing (`VOXEN_SYNC_MESH=0`).
    #[test]
    fn apply_edit_parallel_matches_serial() {
        let run = |helpers: usize| {
            let (mut s, mut w, mut sink, _) = settled(2);
            s.set_sync_mesher(SyncMesher::new(helpers));
            let mut log = Vec::new();
            for (i, p) in [
                IVec3::new(31, 40, 32),
                IVec3::new(0, 41, 31),
                IVec3::new(64, 39, 0),
            ]
            .into_iter()
            .enumerate()
            {
                let b = if i % 2 == 0 {
                    Block::Glowstone
                } else {
                    Block::Air
                };
                let dirty = w.set_block(p, b).unwrap();
                s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
                let mut shown: Vec<_> = sink
                    .meshes
                    .iter()
                    .map(|(p, m)| (*p, m.quads.clone()))
                    .collect();
                shown.sort_unstable_by_key(|(p, _)| *p);
                log.push((sink.upserts, shown));
            }
            log
        };
        assert!(run(0) == run(4));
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
        s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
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
        let mut w = World::streamed();
        let mut sink = Sink::default();
        // Load one column by hand (no neighbours).
        let col = ColumnPos::new(0, 0);
        s.columns.insert(col, Column::generating(1));
        s.ready_columns.push((
            1,
            col,
            TestGen.generate_column(col, &mut GenScratch::default()),
            Duration::ZERO,
            Arrival::Generated,
        ));
        s.apply_columns(&mut w);
        let p = IVec3::new(5, 40, 5);
        let dirty = w.set_block(p, Block::Air).unwrap();
        let rep = s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
        assert_eq!(rep.sync_chunks, 0);
        assert!(rep.fallback, "neighbours aren't lit");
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
        s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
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
        s.apply_edit(&mut w, &[rec(p, &dirty)], dirty.as_slice(), &mut sink);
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

    // ---- Persistence with a world directory (Phase 5b) ----

    use crate::save::WorldDir;
    use crate::save::atomic::tests::temp_dir;
    use crate::save::store::MemState;
    use std::sync::Mutex;

    /// `LitGen`, counting generations per column.
    #[derive(Default)]
    struct Counting {
        calls: Mutex<FxHashMap<ColumnPos, u32>>,
    }
    impl ColumnSource for Counting {
        fn generate_column(&self, col: ColumnPos, g: &mut GenScratch) -> GeneratedColumn {
            *self.calls.lock().unwrap().entry(col).or_default() += 1;
            LitGen.generate_column(col, g)
        }
    }

    fn disk_streamer(dir: &std::path::Path, counter: Arc<dyn ColumnSource>) -> Streamer {
        let (wd, _) = WorldDir::open(dir, 1, false).unwrap();
        Streamer::new(StreamConfig::new(3, 2), counter, 2).with_store(wd.into_store().unwrap())
    }

    /// Autosave-style save: snapshot, wait for the I/O thread, take acks.
    fn save_now(s: &mut Streamer, w: &World) -> usize {
        let n = s.snapshot_dirty(w);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        s.poll_io();
        n
    }

    /// Blocks and effective light of every chunk of the 5×5 columns
    /// around `centre`.
    type ColumnDump = Vec<(ChunkPos, Vec<Block>, Vec<(u8, u8)>)>;
    fn dump(w: &World, centre: ColumnPos) -> ColumnDump {
        let mut out = Vec::new();
        for dz in -2..=2 {
            for dx in -2..=2 {
                let col = ColumnPos(centre.0 + IVec2::new(dx, dz));
                for cy in 0..COLUMN_CHUNKS as i32 {
                    let pos = col.chunk(cy);
                    let c = w.chunk(pos).unwrap();
                    let l = w.light(pos).unwrap();
                    let blocks: Vec<Block> = (0..CHUNK_VOLUME).map(|i| c.get_index(i)).collect();
                    let light = blocks
                        .iter()
                        .enumerate()
                        .map(|(i, &b)| l.effective(b, i))
                        .collect();
                    out.push((pos, blocks, light));
                }
            }
        }
        out
    }

    fn region_file(dir: &std::path::Path, col: ColumnPos) -> std::path::PathBuf {
        let r = crate::save::region::RegionPos::of(col);
        dir.join("region").join(r.file_name())
    }

    /// Edits of every kind, saved, everything dropped, reopened: blocks and
    /// light come back identical (and exact), the edited columns come from
    /// disk without generation, and clean reloaded columns aren't
    /// rewritten.
    #[test]
    fn reload_is_equivalent() {
        let dir = temp_dir("reload");
        let view = view_at(16.0, 16.0, 0.0);
        let before;
        {
            let counter = Arc::new(Counting::default());
            let mut s = disk_streamer(&dir, counter);
            let mut w = World::streamed();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            // Surface, a chunk-corner fill, glowstone in a cave pocket, a
            // sealed shaft.
            fill(
                &mut s,
                &mut w,
                &mut sink,
                [IVec3::new(5, 41, 5)],
                Block::Log,
            );
            fill(
                &mut s,
                &mut w,
                &mut sink,
                (30..34).flat_map(|x| (30..34).map(move |z| IVec3::new(x, 40, z))),
                Block::Sand,
            );
            fill(
                &mut s,
                &mut w,
                &mut sink,
                [IVec3::new(1, 31, 0)],
                Block::Glowstone,
            );
            dig(&mut s, &mut w, &mut sink, 8..9, 20..44);
            fill(
                &mut s,
                &mut w,
                &mut sink,
                [IVec3::new(8, 43, 10)],
                Block::Stone,
            );
            s.settle(&mut w, &view, &mut sink);
            assert_light_exact(&s, &w, &view);
            before = dump(&w, ColumnPos::new(0, 0));
            let n = save_now(&mut s, &w);
            assert!(n >= 3, "{n} columns saved");
            assert_eq!(s.stats().saves_pending, 0);
            s.unload_all(&mut w, &mut sink);
            assert!(sink.meshes.is_empty());
            assert_eq!(
                s.stats().saves_sent as usize,
                n,
                "clean columns aren't stored"
            );
        }
        let file = region_file(&dir, ColumnPos::new(0, 0));
        let bytes = std::fs::read(&file).unwrap();
        let mtime = std::fs::metadata(&file).unwrap().modified().unwrap();

        let counter = Arc::new(Counting::default());
        let mut s = disk_streamer(&dir, counter.clone());
        let mut w = World::streamed();
        let mut sink = Sink::default();
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(
            dump(&w, ColumnPos::new(0, 0)),
            before,
            "blocks and light identical"
        );
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
        let edited = ColumnPos::of_block(5, 5);
        assert_eq!(s.columns[&edited].source, Source::Disk);
        assert!(s.stats().columns_from_disk >= 3);
        let calls = counter.calls.lock().unwrap();
        assert_eq!(
            calls.get(&edited),
            None,
            "a column loaded from disk is never generated"
        );
        drop(calls);
        // Clean reloaded columns aren't rewritten.
        assert_eq!(save_now(&mut s, &w), 0);
        s.unload_all(&mut w, &mut sink);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        assert_eq!(s.stats().saves_sent, 0);
        assert_eq!(std::fs::read(&file).unwrap(), bytes);
        assert_eq!(std::fs::metadata(&file).unwrap().modified().unwrap(), mtime);
    }

    /// A write held up on the I/O thread: the column unloads and is wanted
    /// again before the write lands; it comes back from memory, not from
    /// generation or a half-written disk.
    #[test]
    fn write_in_flight_then_reload_reads_memory() {
        let dir = temp_dir("inflight");
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        s.store().io().unwrap().set_paused(true);
        let p = IVec3::new(5, 41, 5);
        fill(&mut s, &mut w, &mut sink, [p], Block::Log);
        let col = ColumnPos::of_block(p.x, p.z);
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        assert!(matches!(s.store().state(col), Some(MemState::InFlight(_))));
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.columns[&col].source, Source::Memory);
        assert!(
            !s.columns[&col].unsaved,
            "a write of these blocks is in flight"
        );
        assert_eq!(w.get_block(p), Block::Log);
        s.store().io().unwrap().set_paused(false);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        s.poll_io();
        assert_eq!(s.store().state(col), None, "acknowledged");
        assert_light_exact(&s, &w, &view);
    }

    /// A newer save of a column keeps its entry when the older one is
    /// acknowledged.
    #[test]
    fn ack_of_older_seq_keeps_newer_entry() {
        let dir = temp_dir("seq");
        let (wd, _) = WorldDir::open(&dir, 1, false).unwrap();
        let mut st = wd.into_store().unwrap();
        st.io().unwrap().set_paused(true);
        let col = ColumnPos::new(2, -3);
        let chunks = || std::array::from_fn(|_| Arc::new(Chunk::uniform(Block::Stone)));
        st.store(col, chunks(), 1);
        st.store(col, chunks(), 2);
        assert_eq!(st.state(col), Some(MemState::InFlight(2)));
        st.saved(col, 1);
        assert_eq!(st.state(col), Some(MemState::InFlight(2)), "kept");
        assert!(st.contains(col));
        st.saved(col, 2);
        assert_eq!(st.state(col), None);
        assert!(matches!(st.lookup(col), Lookup::Disk));
        st.io().unwrap().set_paused(false);
    }

    /// A failed write leaves the loaded column `unsaved`; the next autosave
    /// writes it.
    #[test]
    fn save_failure_marks_unsaved_and_retries() {
        let dir = temp_dir("fail");
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let p = IVec3::new(5, 41, 5);
        fill(&mut s, &mut w, &mut sink, [p], Block::Log);
        let col = ColumnPos::of_block(p.x, p.z);
        s.store().io().unwrap().set_fail_writes(true);
        assert_eq!(save_now(&mut s, &w), 1);
        assert!(s.columns[&col].unsaved);
        assert!(!region_file(&dir, col).exists());
        assert!(s.columns[&col].dirty(&w, col));
        s.store().io().unwrap().set_fail_writes(false);
        assert_eq!(save_now(&mut s, &w), 1, "retried");
        assert!(!s.columns[&col].unsaved);
        assert!(region_file(&dir, col).exists());
        // Unloaded while a write fails: the entry stays `Unsaved` and is
        // retried by the next autosave.
        fill(&mut s, &mut w, &mut sink, [p], Block::Lamp);
        s.store().io().unwrap().set_fail_writes(true);
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        s.poll_io();
        assert_eq!(s.store().state(col), Some(MemState::Unsaved));
        s.store().io().unwrap().set_fail_writes(false);
        save_now(&mut s, &w);
        assert_eq!(s.store().state(col), None);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(p), Block::Lamp);
        assert_eq!(s.columns[&col].source, Source::Disk);
    }

    /// A write failing after the column was looked up in memory (clean,
    /// write in flight) but before it is inserted: the column must come
    /// back `unsaved` (the store's entry was its only copy), so the edit is
    /// saved later instead of vanishing on the next unload.
    #[test]
    fn save_failing_between_lookup_and_insert_keeps_the_edit() {
        let dir = temp_dir("failbetween");
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let p = IVec3::new(5, 41, 5);
        fill(&mut s, &mut w, &mut sink, [p], Block::Log);
        let col = ColumnPos::of_block(p.x, p.z);
        fn io(s: &Streamer) -> &crate::save::io::SaveIo {
            s.store().io().unwrap()
        }
        io(&s).set_fail_writes(true);
        io(&s).set_paused(true);
        let far = view_at(16.0 + 32.0 * 20.0, 16.0, 0.0);
        s.settle(&mut w, &far, &mut sink);
        assert!(matches!(s.store().state(col), Some(MemState::InFlight(_))));
        // Back, one tick at a time, until the column is queued from memory.
        for _ in 0..100 {
            s.tick(&mut w, &view, &mut sink);
            if s.columns.get(&col).is_some_and(|c| !c.is_loaded()) {
                break;
            }
        }
        assert_eq!(s.columns[&col].source, Source::Memory);
        assert!(!s.columns[&col].is_loaded(), "queued, not inserted yet");
        // The write fails now; its result is taken by the next tick's
        // `poll_io`, right before the insert.
        io(&s).set_paused(false);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        s.tick(&mut w, &view, &mut sink);
        assert!(s.columns[&col].is_loaded());
        assert!(s.columns[&col].unsaved, "its only copy is the loaded one");
        assert_eq!(s.store().state(col), None);
        assert_eq!(s.unsaved_count(), 1);
        io(&s).set_fail_writes(false);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(save_now(&mut s, &w), 1, "the next save writes it");
        s.settle(&mut w, &far, &mut sink);
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(p), Block::Log);
        assert_eq!(s.columns[&col].source, Source::Disk);
    }

    /// A region file that exists but can't be read is never treated as
    /// empty: saves to it fail (kept in memory), its stored columns stay
    /// indexed, and its bytes survive untouched.
    #[cfg(unix)]
    #[test]
    fn unreadable_region_is_never_overwritten() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("unreadable");
        let view = view_at(16.0, 16.0, 0.0);
        let (a, b) = (IVec3::new(5, 41, 5), IVec3::new(9, 41, 40));
        {
            let mut s = disk_streamer(&dir, Arc::new(LitGen));
            let mut w = World::streamed();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            fill(&mut s, &mut w, &mut sink, [a, b], Block::Log);
            assert_eq!(save_now(&mut s, &w), 2);
            s.unload_all(&mut w, &mut sink);
        }
        let file = region_file(&dir, ColumnPos::of_block(a.x, a.z));
        let original = std::fs::read(&file).unwrap();
        let set_mode =
            |m: u32| std::fs::set_permissions(&file, std::fs::Permissions::from_mode(m)).unwrap();
        set_mode(0o000);
        if std::fs::read(&file).is_ok() {
            // Running as root: permissions don't stop reads.
            set_mode(0o644);
            return;
        }
        {
            let (wd, _) = WorldDir::open(&dir, 1, false).unwrap();
            assert_eq!(wd.unreadable.len(), 1);
            let mut s = Streamer::new(StreamConfig::new(3, 2), Arc::new(LitGen), 2)
                .with_store(wd.into_store().unwrap());
            let mut w = World::streamed();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            let c = IVec3::new(12, 41, 12);
            fill(&mut s, &mut w, &mut sink, [c], Block::Glowstone);
            save_now(&mut s, &w);
            save_now(&mut s, &w);
            assert!(s.unsaved_count() >= 1, "kept, not written");
            s.unload_all(&mut w, &mut sink);
            s.store_mut()
                .flush_blocking(Duration::from_secs(10))
                .unwrap();
            s.poll_io();
            assert!(s.unsaved_count() >= 1);
        }
        set_mode(0o644);
        assert_eq!(std::fs::read(&file).unwrap(), original, "untouched");
        assert!(!crate::save::atomic::with_suffix(&file, ".bak").exists());
        // Readable again: the stored edits load.
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(w.get_block(a), Block::Log);
        assert_eq!(w.get_block(b), Block::Log);
    }

    /// A flipped byte in a stored payload: the column regenerates (the edit
    /// is lost, never a crash), its neighbours are relit exactly, the
    /// region is copied aside with the original bytes, and the other stored
    /// column of the region still loads.
    #[test]
    fn corrupt_payload_regenerates_and_relights_neighbours() {
        use crate::save::region::{RegionPos, parse_region};
        let dir = temp_dir("corrupt");
        let view = view_at(16.0, 16.0, 0.0);
        let (a, b) = (IVec3::new(5, 41, 5), IVec3::new(37, 41, 5));
        {
            let mut s = disk_streamer(&dir, Arc::new(LitGen));
            let mut w = World::streamed();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            // A glowstone at the surface lights the neighbouring column.
            fill(
                &mut s,
                &mut w,
                &mut sink,
                [IVec3::new(31, 41, 5)],
                Block::Glowstone,
            );
            fill(&mut s, &mut w, &mut sink, [a], Block::Log);
            fill(&mut s, &mut w, &mut sink, [b], Block::Log);
            save_now(&mut s, &w);
        }
        let col = ColumnPos::of_block(a.x, a.z);
        let file = region_file(&dir, col);
        let mut bytes = std::fs::read(&file).unwrap();
        let original = bytes.clone();
        let r = RegionPos::of(col);
        let (f, _) = parse_region(r, &bytes).unwrap();
        assert!(f.entries.len() >= 2);
        // The last byte of column (0, 0)'s payload: entries are contiguous
        // in index order, and index 0 comes first.
        let first_len = f.entries[&RegionPos::index(col)].data.len();
        let data_start = 24 + 32 * f.entries.len() + 4;
        bytes[data_start + first_len - 1] ^= 0x55;
        std::fs::write(&file, &bytes).unwrap();

        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.columns[&col].source, Source::Generated);
        assert_eq!(s.stats().disk_fallbacks, 1);
        assert_ne!(w.get_block(a), Block::Log, "regenerated");
        assert_eq!(w.get_block(b), Block::Log, "the other column still loads");
        assert_light_exact(&s, &w, &view);
        assert_consistent(&s, &w, &sink, &view);
        let aside: Vec<_> = std::fs::read_dir(dir.join("region"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt-"))
            .collect();
        assert_eq!(aside.len(), 1);
        assert_eq!(
            std::fs::read(aside[0].path()).unwrap(),
            bytes,
            "kept as found"
        );
        assert_ne!(bytes, original);
    }

    /// A region with a garbage header is set aside at open; its columns
    /// generate.
    #[test]
    fn corrupt_header_set_aside() {
        let dir = temp_dir("corrupt-header");
        let view = view_at(16.0, 16.0, 0.0);
        let p = IVec3::new(5, 41, 5);
        {
            let mut s = disk_streamer(&dir, Arc::new(LitGen));
            let mut w = World::streamed();
            let mut sink = Sink::default();
            s.settle(&mut w, &view, &mut sink);
            fill(&mut s, &mut w, &mut sink, [p], Block::Log);
            save_now(&mut s, &w);
        }
        let file = region_file(&dir, ColumnPos::new(0, 0));
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[0] = b'Z';
        std::fs::write(&file, &bytes).unwrap();
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        s.settle(&mut w, &view, &mut sink);
        assert_eq!(s.columns[&ColumnPos::new(0, 0)].source, Source::Generated);
        assert_ne!(w.get_block(p), Block::Log);
        assert!(!file.exists());
        assert_light_exact(&s, &w, &view);
    }

    /// An edit after a snapshot makes the column dirty again (edit epochs
    /// are strictly newer than any epoch read before).
    #[test]
    fn edit_after_snapshot_is_dirty() {
        let dir = temp_dir("dirty");
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let col = ColumnPos::new(0, 0);
        assert!(!s.columns[&col].dirty(&w, col));
        let before = w.epoch();
        fill(
            &mut s,
            &mut w,
            &mut sink,
            [IVec3::new(5, 41, 5)],
            Block::Log,
        );
        assert!(w.last_edit_epoch(col) > before);
        assert!(s.columns[&col].dirty(&w, col));
        assert_eq!(save_now(&mut s, &w), 1);
        assert!(!s.columns[&col].dirty(&w, col));
        assert_eq!(save_now(&mut s, &w), 0);
        fill(
            &mut s,
            &mut w,
            &mut sink,
            [IVec3::new(6, 41, 5)],
            Block::Log,
        );
        assert!(s.columns[&col].dirty(&w, col));
    }

    /// The snapshot is what gets written, even if the column is edited
    /// again before the I/O thread runs (copy-on-write).
    #[test]
    fn autosave_snapshot_is_consistent_under_copy_on_write() {
        use crate::save::codec::{decode_column, decompress};
        use crate::save::region::{RegionPos, parse_region};
        let dir = temp_dir("cow");
        let mut s = disk_streamer(&dir, Arc::new(LitGen));
        let mut w = World::streamed();
        let mut sink = Sink::default();
        let view = view_at(16.0, 16.0, 0.0);
        s.settle(&mut w, &view, &mut sink);
        let p = IVec3::new(5, 41, 5);
        fill(&mut s, &mut w, &mut sink, [p], Block::Log);
        s.store().io().unwrap().set_paused(true);
        assert_eq!(s.snapshot_dirty(&w), 1);
        fill(&mut s, &mut w, &mut sink, [p], Block::Glowstone);
        s.store().io().unwrap().set_paused(false);
        s.store_mut()
            .flush_blocking(Duration::from_secs(10))
            .unwrap();
        let col = ColumnPos::of_block(p.x, p.z);
        let r = RegionPos::of(col);
        let (f, bad) = parse_region(r, &std::fs::read(region_file(&dir, col)).unwrap()).unwrap();
        assert!(bad.is_empty());
        let e = &f.entries[&RegionPos::index(col)];
        let chunks =
            decode_column(&decompress(e.codec, &e.data, e.raw_len as usize).unwrap()).unwrap();
        let (cp, l) = crate::chunk::split(p);
        assert_eq!(chunks[cp.0.y as usize].get(l), Block::Log, "the snapshot");
        assert_eq!(w.get_block(p), Block::Glowstone, "the world moved on");
        assert!(s.columns[&col].dirty(&w, col));
    }
}
