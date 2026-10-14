# Phase 3 design: infinite streamed terrain

Status: design (2026-10-14). Owner: lead engineer.
Scope:
- make the world infinite and stream it around the camera, with generation and meshing on a persistent worker pool;
- new terrain (continents, mountains, biomes, caves, trees, sea), new blocks and textures;
- a translucent water pass, a sky gradient and fog;
- precision far from the origin;
- streaming-aware tooling.

This builds on Phase 2 (`docs/design/phase2-chunks.md`). Owned mesh inputs, the world-wide epoch, `ChunkStore` add/replace/remove, the 16-byte quad, the slot table and camera-relative rendering all stay. Nothing is rewritten.

Everything below is decided. "Rejected" notes give the reason, so later phases don't reopen a choice without new data. Numeric tuning constants (noise wavelengths, spline points, densities) may be retuned for looks during implementation. Tests pin invariants, not those values.

---

## 1. Decisions at a glance

| Area | Decision |
|---|---|
| Threads | **Own pool in `src/workers.rs`**: std threads, a `Mutex<VecDeque<Job>>` + `Condvar` job board, and `std::sync::mpsc` results. Worker count is `available_parallelism() - 2` (min 1), or the `VOXEN_WORKERS` env var. No rayon, no new dependencies. |
| Backpressure | The main thread keeps all wanted work implicit in its state and submits at most `max(8 × workers, 64)` jobs at a time (2 × workers until review round 1, see §16). Cancelling is "don't submit"; queued jobs for unloaded columns are pulled back off the board. |
| Job granularity | **Generation: one job per column** (all 8 chunks of a column). **Meshing: one job per chunk.** |
| Mesh job input | The main thread captures `Neighbourhood { pos, epoch, [Option<Arc<Chunk>>; 27] }`: 27 refcount bumps, no copy. The worker builds the padded 34³ `MeshInput`. |
| World storage | `FxHashMap<ChunkPos, Arc<Chunk>>`. Edits use `Arc::make_mut`, which copies only if a worker still holds the old chunk. |
| World height | Fixed: **y ∈ [0, 256)**, i.e. chunk y 0..8. Below is stone by coordinate (Phase 2 rule); at or above `WORLD_TOP_CHUNK_Y = 8` is **air by coordinate**. Every loaded column stores all 8 chunks (uniform air costs about nothing). |
| Readiness | **Per column.** A column's chunks may be meshed once all 8 horizontal neighbour columns are loaded. Vertical neighbours are always present or defined by rule. This enforces "mesh only once all 26 neighbours exist". |
| Radii (chunks, horizontal, Euclidean on column offsets) | Mesh within **R**, generate within **R + 1**, unload beyond **R + 3**. Default R = 12, range 4..=64 (2 until review round 1). Vertical range **V** (default 8 = whole world) limits meshing to `|cy − cam_cy| ≤ V`, with `cam_cy` clamped into the world's chunk range 0..8. |
| Priority | Sorted **column offset table** (by distance²) per render distance. Each frame with free slots, scan it, then pick the best `free` jobs by key `(tier, dist²)`. Tier 0 = within 2 columns of the camera, tier 1 = in the frustum, tier 2 = the rest. |
| Staleness | The Phase 2 epoch, plus a per-column **`load_epoch`**. A mesh result is applied only if its column is loaded and `epoch ≥ load_epoch`. A generation result is applied only if its **ticket** matches the column's in-flight ticket. |
| Apply budget | Per frame: up to 64 columns inserted (16 until review round 1), then meshes nearest-first until **2 ms or 4 MiB** of quads (at least one). Slot-table writes are batched into one `write_buffer` per frame. The quad pool is **pre-sized** from the render distance. |
| Precision | `Camera::pos: DVec3` (f64), split at render time into `IVec3` block + `Vec3` fraction. `CamPose` and `--cam` are f64. Worldgen noise takes integer lattice coordinates plus an f32 fraction, so it is exact at any i32 coordinate. |
| Noise | In-code (no crate): 2D/3D gradient (Perlin-style) noise on power-of-two wavelengths, fBm, ridged, and domain warp. Layer seeds come from `splitmix64(seed ^ LAYER)`. |
| Terrain | Heightmap from continentalness (warped), erosion and peaks/valleys, through piecewise-linear splines. **Height never depends on biome**, so biome borders never make cliffs. Low-frequency fields are sampled on a world-aligned 4-block grid and interpolated bilinearly. |
| Biomes | Ocean, Beach, Plains, Forest, Desert, Mountains, SnowyPeaks, picked from temperature, humidity, height and slope. Border lookups are jittered ±3 blocks by a hash, so borders dither instead of forming straight lines. |
| Caves | Cheese plus spaghetti 3D noise, evaluated on a world-aligned **4×4×4 lattice** and trilinearly interpolated. They are kept out of oceans and beaches by a rock roof and ramp to nothing near the surface. |
| Trees | Oak trees from a jittered 5×5 candidate grid. Each column generator places every tree that overlaps it, using pure column data, so trees cross chunk borders with no shared state. |
| Water | Fills `h < y ≤ SEA_LEVEL` (SEA_LEVEL = 63, the top water block). Water is **non-opaque and translucent**. Faces against water or opaque blocks are culled, and the top edge is lowered by 2/16. |
| Mesh format | `face_ranges: [u32; 8]`: opaque faces 0..6 by direction, then **translucent quads in `[6]..[7]`**. One allocation, one slot and one epoch per chunk. `MAX_QUADS_PER_CHUNK = 101,376`. Quad flag w1 bit 16 = "lowered top". |
| Passes | One render pass, in this order: **opaque → sky (fullscreen triangle, `GreaterEqual`, no depth write) → water** (alpha blend, depth test on, depth write off, `cull_mode: None`, chunks back-to-front). |
| Atmosphere | Sky gradient (horizon to zenith). **Fog colour = sky colour along the view ray.** Cylindrical smoothstep fog with `fog_end = (R − 1.5)·32` and `fog_start = fog_end − max(32, fog_end/4)`. Fixed noon. |
| Tooling | `--seed N`, `--render-distance N`, `--poses`, and `--fly-seconds S` for `--bench`. `--screenshot` settles the streamer before rendering. `--bench` runs the static bench on the new `big` region, then two paced fly-throughs (50 and 200 b/s). |
| In-game | Spawn on land from a pure spiral search. `-`/`=` change the render distance by 2. The title shows render distance, loaded chunks and pending jobs. `Tab` held = ×10 fly speed (200 b/s). |

---

## 2. Module layout

`wgpu` stays in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `app.rs`, `headless.rs` and `bench.rs`. Everything else is GPU-agnostic and unit-testable.

| File | Status | Purpose |
|---|---|---|
| `src/workers.rs` | **new** | `WorkerPool`: threads, job board, result channel, per-worker busy time, `catch_unwind`. Knows nothing about the world beyond running the job closures in §4. |
| `src/stream.rs` | **new** | `Streamer`: column state machine, priority scan, submission, result application under a budget, unload hysteresis, stats. Talks to the GPU only through the `MeshSink` trait. |
| `src/atmosphere.rs` | **new** | Pure: `fog_range(R)`, the sky colour constants, `sky_color(dir)` (CPU mirror of the WGSL function, for tests). |
| `src/worldgen/mod.rs` | moved from `src/worldgen.rs` and changed | `Generator` (seed and layer seeds), `generate_column`, the `big` static region, `phase1_scene`, poses (spawn, bench, `--poses`). |
| `src/worldgen/terrain.rs` | **new** | Climate fields, splines, `ColumnData` (heights, biomes, slopes), surface materials, point sampler. |
| `src/worldgen/caves.rs` | **new** | Cave lattice, trilinear interpolation, carve rule, `cave_at` point query. |
| `src/worldgen/trees.rs` | **new** | Tree candidates, tree shape, placement into a chunk. |
| `src/noise.rs` | extended | Adds `LatticePos2/3`, `grad2`, `grad3`, `fbm2g`, `fbm3g`, `ridged2`, `splitmix64`. `hash32`, `value2` and `fbm2` stay (textures, Phase 1 scene). |
| `src/world.rs` | changed | `Arc<Chunk>` map, world top rule, `Neighbourhood`, `MeshPlan`, `insert_chunk_arc`. `mesh_input` is kept as a wrapper. |
| `src/mesh.rs` | changed | Water face rule, translucent range, lowered-top flag, `MAX_QUADS_PER_CHUNK = 101,376`, `MeshInput::from_neighbourhood`. |
| `src/block.rs` | changed | New blocks, `RenderLayer`, `is_opaque` excludes water. |
| `src/texture.rs` | changed | New tiles: water (alpha), log side/top, leaves, snow, snowy grass side, gravel, clay. |
| `src/chunk_store.rs` | changed | `face_ranges[8]`, translucent draw list, CPU slot mirror with a batched flush, `reserve_quads`, `MeshSink` impl via the renderer. |
| `src/renderer.rs` | changed | Three pipelines (opaque, sky, water), the larger camera uniform, `set_atmosphere`, translucent sorting. |
| `src/shader.wgsl` | changed | Fog varyings, `sky()`, `vs_sky`/`fs_sky`, `fs_water`, the lowered-top decode. |
| `src/camera.rs` | changed | `pos: DVec3`, `eye_split()`, f64 `CamPose`, f64 controller steps, turbo key. |
| `src/frustum.rs` | unchanged | Used by the streamer for tiers. |
| `src/cli.rs` | changed | `--seed`, `--render-distance`, `--fly-seconds`, `--poses`, `Scene::Stream`. |
| `src/headless.rs` | changed | Streamed screenshot with settle, a `StreamSession` helper shared with the bench. |
| `src/bench.rs` | changed | Static bench on the new `big` region, plus the fly-through. |
| `src/app.rs` | changed | Streamer in the frame loop, render-distance hotkeys, title, spawn. |
| `src/parallel.rs` | kept | Still used to build the static `big` region and by `build_meshes` (startup and bench only). Update its doc comment. |
| `Cargo.toml` | unchanged | No new dependencies. |

**Archive.** The Phase 2 terrain functions (`surface_height`, `column_block`, `generate_chunk`, `big_world`, `SEED`, the old `bench_cameras`) are superseded.
- Before editing, copy the Phase 2 `src/worldgen.rs` to `archive/src/worldgen_phase2.rs`.
- Log it in `archive/README.md` as `2026-10-14 | src/worldgen.rs (Phase 2 terrain) | superseded by the Phase 3 generator in src/worldgen/`.
- Then `mv src/worldgen.rs src/worldgen/mod.rs` and edit it there.

---

## 3. World, coordinates and precision

### 3.1 World height and the column

```rust
// chunk.rs
/// Horizontal chunk coordinate (a column of chunks).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct ColumnPos(pub IVec2);           // (cx, cz)
impl ColumnPos { pub fn of_chunk(p: ChunkPos) -> Self; pub fn chunk(self, cy: i32) -> ChunkPos; }

// world.rs
pub const WORLD_FLOOR_CHUNK_Y: i32 = 0;   // unchanged: below is stone by coordinate
/// At or above this chunk y everything is air by coordinate: nothing is stored,
/// `get_block` reads Air, edits are refused. Terrain is bounded well below it.
pub const WORLD_TOP_CHUNK_Y: i32 = 8;      // world is y ∈ [0, 256)
pub const COLUMN_CHUNKS: usize = 8;
pub fn above_top(pos: ChunkPos) -> bool;
```

- `insert_chunk` refuses chunks below the floor or above the top, and so does `set_block`.
- Missing neighbours in a snapshot read as stone below the floor and air everywhere else (already true).
- Phase 4 build height is 255. A taller world is a constant change plus the terrain bound.

### 3.2 `Arc<Chunk>` and neighbourhood capture

```rust
pub struct World { chunks: FxHashMap<ChunkPos, Arc<Chunk>>, epoch: u64 }

impl World {
    pub fn insert_chunk(&mut self, pos: ChunkPos, chunk: Chunk) -> Option<Arc<Chunk>>;   // wraps
    pub fn insert_chunk_arc(&mut self, pos: ChunkPos, chunk: Arc<Chunk>) -> Option<Arc<Chunk>>;
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Arc<Chunk>>;
    pub fn reserve(&mut self, chunks: usize);        // avoid rehash spikes when R grows
    /// Decides on the main thread, in O(1), whether `pos` can have faces, and
    /// if so captures its 27-chunk neighbourhood stamped with the current epoch.
    pub fn mesh_plan(&self, pos: ChunkPos) -> MeshPlan;
    /// Phase 2 API, kept for tests and the static path: `mesh_plan` + `to_mesh_input`.
    pub fn mesh_input(&self, pos: ChunkPos) -> Option<MeshInput>;
}

pub enum MeshPlan {
    /// Absent chunk: nothing to do.
    Absent,
    /// All air, or buried: the mesh is empty. Upsert `ChunkMesh::empty(pos, epoch)`.
    Empty { epoch: u64 },
    Job(Neighbourhood),
}

/// Owned, `Send`, cheap to build: 27 `Arc` clones. Index `nb_index(dx,dy,dz)`.
pub struct Neighbourhood { pub pos: ChunkPos, pub epoch: u64, chunks: [Option<Arc<Chunk>>; 27] }
impl Neighbourhood { pub fn to_mesh_input(&self) -> MeshInput; }  // the Phase 2 shell-copy code, moved
```

- `set_block` uses `Arc::make_mut`. That copies 32 KB only while a worker still holds the old `Arc` for a snapshot, which is correct copy-on-write.
- Epoch semantics are unchanged: the epoch is stamped at capture time, in order, on the main thread.
- The buried and empty checks stay on the main thread in `mesh_plan`, because they are O(1) from the chunk counters.

**Rejected:** building `MeshInput` on the main thread, as the Phase 2 path does. At 200 b/s that is about 1,000 to 3,000 snapshots/s × 30–40 µs, roughly 2 ms per frame, on the thread we must keep free.

### 3.3 Camera precision

```rust
pub struct CamPose { pub pos: DVec3, pub yaw_deg: f32, pub pitch_deg: f32 }
pub struct Camera { pub pos: DVec3, pub yaw: f32, pub pitch: f32, pub fov_y: f32 }
impl Camera {
    /// Integer eye block and the eye's offset inside it, in [0, 1) per axis.
    pub fn eye_split(&self) -> (IVec3, Vec3) {
        let b = self.pos.floor();
        (b.as_ivec3(), (self.pos - b).as_vec3())
    }
    /// View-projection with the eye at the fraction, plus the integer block.
    pub fn relative_view_proj(&self, aspect: f32) -> (Mat4, IVec3, Vec3);
}
// FlyController::update: cam.pos += (dir.normalize_or_zero() * speed * mult * dt).as_dvec3();
```

- **Why f64 rather than block + f32 fraction:** both are exact far beyond the ±1e6 requirement. f64 is less code: one split point instead of carry logic in every movement path, and Phase 4 physics can integrate in `DVec3`. The GPU still sees only `IVec3 + Vec3`.
- The `i32` range bounds the world at about ±2.1e9 blocks. Chunk-relative math in i32 (`origin − cam_block`) is safe up to about ±2^30.
- `cli::parse_cam` parses f64, so `--cam 1000000.3,…` keeps its digits.

### 3.4 Worldgen precision

All noise takes **integer block coordinates**. A sample point is `LatticePos2 { i: IVec2, f: Vec2 }`: an integer block plus a small f32 offset. Domain warp produces offsets up to about 128 blocks; `normalized()` carries `floor(f)` into `i`.

For a wavelength of `2^k` blocks:
- `cell = i >> k`;
- `t = ((i & (2^k − 1)) as f32 + f) / 2^k`.

`i & mask < 2^k ≤ 4096`, so `t` is exact to f32 precision at any i32 coordinate. There is no `x * freq` on large floats anywhere in generation.

---

## 4. Worker pool (`src/workers.rs`)

```rust
pub enum Job {
    Generate { ticket: u64, col: ColumnPos, gen: Arc<Generator> },
    Mesh(Neighbourhood),
}
pub enum Output {
    Column { ticket: u64, col: ColumnPos, column: GeneratedColumn },
    Mesh(ChunkMesh),
}
pub struct Done {
    pub output: Result<Output, JobPanic>,  // JobPanic { what: String } names the column/chunk
    pub busy: Duration,                    // time inside the job body
}

pub struct WorkerPool {
    shared: Arc<Shared>,
    results: mpsc::Receiver<Done>,
    handles: Vec<JoinHandle<()>>,
    workers: usize,
    in_flight: usize,                      // submitted − received (main thread only)
}
struct Shared { board: Mutex<Board>, wake: Condvar, busy_ns: AtomicU64 }
struct Board { queue: VecDeque<Job>, shutdown: bool }

impl WorkerPool {
    pub fn new(workers: usize) -> Self;           // threads named "voxen-worker-{i}"
    pub fn default_workers() -> usize;            // VOXEN_WORKERS, else available_parallelism() - 2, min 1
    pub fn workers(&self) -> usize;
    pub fn in_flight(&self) -> usize;
    pub fn submit(&mut self, job: Job);           // push_back + notify_one; never blocks on work
    pub fn try_recv(&mut self) -> Option<Done>;   // non-blocking; decrements in_flight
    pub fn recv_timeout(&mut self, d: Duration) -> Option<Done>;   // screenshot settle only
    /// Removes queued (not yet started) jobs matching `f` and returns them, so
    /// the caller can reset their state. Started jobs still deliver results.
    pub fn retain_queued(&mut self, f: impl FnMut(&Job) -> bool) -> Vec<Job>;
    pub fn busy_ns_total(&self) -> u64;
}
impl Drop for WorkerPool { /* shutdown = true, notify_all, join */ }
```

**Worker loop.**
1. Wait on the condvar until the queue is non-empty or `shutdown` is set, then `pop_front`.
2. Run the job inside `catch_unwind(AssertUnwindSafe(..))`, using the worker's persistent `MeshScratch` and `GenScratch`.
3. Add the elapsed time to `busy_ns` and send `Done`.

A send error means the receiver is gone, so the worker exits.

- **The board is FIFO.** Priority is decided by the order in which the main thread submits, and at most `max(8 × workers, 64)` jobs exist at a time. A queued job is therefore never much more than one frame's worth of work old. Jobs are submitted as one batch per frame (`submit_batch`: one lock, one round of wake-ups).
- **Rejected: rayon.** It has no priorities or cancellation of queued work, and its `scope` blocks the caller. We would layer this same queue on top of it anyway.
- **Rejected: a shared priority heap that workers pop.** Reprioritising it every frame means rewriting the heap under the lock. Bounded submission gives the same result with no shared heap.
- **Panics.** A panic in a job is a bug. The streamer logs it at `error` with the position and marks the column `Failed`. Its neighbours then never become ready, so the hole is visible and the bug is obvious. The column is never retried.
- **macOS QoS.** Default-QoS threads may land on efficiency cores. We accept this and measure it through worker utilisation.

---

## 5. Streamer (`src/stream.rs`)

### 5.1 Types

```rust
pub struct StreamConfig {
    pub radius: u32,          // R: horizontal mesh radius in chunks (4..=64), default 12
    pub vertical: u32,        // V: mesh |cy − cam_cy| ≤ V, default 8
    pub max_in_flight: usize, // default max(8 × workers, 64)
    pub budget: ApplyBudget,
}
pub struct ApplyBudget { pub time: Duration, pub bytes: usize, pub columns: usize }
impl ApplyBudget {
    pub const FRAME: Self = Self { time: 2 ms, bytes: 4 << 20, columns: 16 };
    pub const UNLIMITED: Self = …;
}

/// What the streamer needs from the camera: integer block, fraction and a
/// camera-relative frustum (same space as `ChunkStore::collect_draws`).
pub struct StreamView { pub cam_block: IVec3, pub cam_frac: Vec3, pub frustum: Frustum }

/// GPU side of applying results; implemented by `Renderer`, faked in tests.
pub trait MeshSink {
    fn upsert(&mut self, mesh: &ChunkMesh) -> bool;
    fn remove(&mut self, pos: ChunkPos);
}

pub struct Streamer {
    cfg: StreamConfig,
    gen: Arc<Generator>,
    pool: WorkerPool,
    columns: FxHashMap<ColumnPos, Column>,
    offsets: Vec<IVec2>,         // within R+1, sorted (dx²+dz², dz, dx): deterministic
    center: Option<ColumnPos>,   // camera column at the last sweep
    ready: Vec<Done>,            // received, not yet applied
    next_ticket: u64,
    idle: bool,                  // last scan found no work; cleared by any state change
    candidates: Vec<Candidate>,  // reused
    stats: StreamStats,
}

struct Column {
    state: ColumnState,
    loaded_neighbours: u8,       // 0..=8 Loaded horizontal neighbours
    load_epoch: u64,             // world.epoch() right after this column's chunks were inserted
    mesh: [MeshState; COLUMN_CHUNKS],
}
enum ColumnState { Generating { ticket: u64 }, Loaded, Failed }
enum MeshState { Needed, InFlight, InFlightDirty, Done }

#[derive(Default, Clone, Copy)]
pub struct StreamStats {
    pub loaded_columns: usize, pub loaded_chunks: usize, pub dense_chunks: usize,
    pub pending: usize,          // candidates found by the last scan (wanted, not submitted)
    pub in_flight: usize, pub ready: usize,
    pub columns_generated: u64, pub chunks_meshed: u64, pub empty_meshes: u64,
    pub stale_dropped: u64, pub busy_ns: u64,
    pub block_bytes: u64,        // dense × 32 KiB + chunk headers
    pub apply_time: Duration,    // last frame
}

impl Streamer {
    pub fn new(cfg: StreamConfig, gen: Arc<Generator>, workers: usize) -> Self;
    pub fn set_radius(&mut self, r: u32, world: &mut World, sink: &mut impl MeshSink);
    pub fn tick(&mut self, world: &mut World, view: &StreamView, sink: &mut impl MeshSink);
    /// Blocks until every column within R+1 is loaded and every chunk within
    /// R/V is meshed and applied. Uses `UNLIMITED` budget and `recv_timeout`.
    pub fn settle(&mut self, world: &mut World, view: &StreamView, sink: &mut impl MeshSink);
    /// Phase 4 edits: chunks whose snapshot changed.
    pub fn mark_dirty(&mut self, chunks: &[ChunkPos]);
    pub fn is_settled(&self) -> bool;
    pub fn stats(&self) -> StreamStats;
    /// Holes: horizontal block distance from the camera to the nearest
    /// in-frustum column within R whose chunks (within V) aren't all Done.
    pub fn nearest_hole(&self, view: &StreamView) -> Option<f32>;
}
```

### 5.2 `tick`, in order

**1. Sweep.** This runs only when the camera column changed or R changed.
- Unload every column with `dx² + dz² > (R+3)²` (§5.4).
- Then pull queued jobs for unloaded positions off the board with `retain_queued`.
- Set `idle = false`.

**2. Drain.** Move everything from `pool.try_recv()` into `ready`, adding up `busy`.

**3. Apply generation results**, up to `budget.columns`. For each `Output::Column { ticket, col, column }`:
- Drop it (count `stale_dropped`) unless `columns[col]` is `Generating { ticket }`.
- Otherwise:
  1. `world.insert_chunk_arc` the 8 chunks.
  2. Set `load_epoch = world.epoch()`, `state = Loaded`, and `mesh = [Needed; 8]`.
  3. For each of the 8 neighbour columns that is `Loaded`, increment its `loaded_neighbours` and count it into the new column's own counter.
  4. **Neighbour remesh rule:** any neighbour chunk in `Done` (or `InFlight`) becomes `Needed` (or `InFlightDirty`). Only chunks with `|dy| ≤ 1` of a non-uniform-air chunk in the new column are affected; in practice all 8.
     - Under the readiness rule, a neighbour can be `Done` only if this column was loaded before and then unloaded. In steady flight this therefore never fires, and it keeps reloads correct once Phase 4/5 make reloaded data differ from what neighbours saw.
- `idle = false`.

**4. Apply mesh results.** Sort `ready` meshes by 3D chunk distance² to the camera chunk, nearest first. Apply until the elapsed time is ≥ `budget.time` or the quad bytes are ≥ `budget.bytes`, but always apply at least one. For each `Output::Mesh(m)`:
- Look up the column.
- Drop it if the column is absent or not `Loaded`, or if `m.epoch < load_epoch` (stale from an earlier incarnation of the column). In that case **do not touch state**.
- Otherwise call `sink.upsert(&m)`:
  - `InFlight` → `Done`;
  - `InFlightDirty` → `Needed` (resubmitted later; the applied mesh is still newer than what was shown).
- `idle = false`.

Leftover results stay in `ready` for the next frame. Generation results that were not applied also stay.

**5. Schedule.** Let `free = max_in_flight − pool.in_flight()`. If `free > 0 && !idle`:
- Run the scan (§5.3). Submit the best `free` candidates, in key order.
  - **Generation:** set `columns[col] = Generating { ticket }` and submit `Job::Generate`.
  - **Mesh:** call `world.mesh_plan(pos)`:
    - `Empty { epoch }` → `sink.upsert(&ChunkMesh::empty(pos, epoch))`, then `Done`. This is applied immediately, costs no job and keeps epoch ordering.
    - `Absent` → only reachable through a bug; `debug_assert`.
    - `Job(nb)` → submit, and set `InFlight`.
- If the scan found zero candidates, set `idle = true`. A full scan then runs again only after a state change.

**6. Stats.** Update the counters and `block_bytes`.

### 5.3 The scan and priority key

A single pass over `offsets` (all columns within R+1 of the camera column), roughly 1,960 entries at R = 24:

- **Column absent:** it is a **generation candidate**, with key `(tier, d²)` where `d² = dx² + dz²`.
- **Column `Loaded`, `loaded_neighbours == 8` and `d² ≤ R²`:** each chunk `cy` with `MeshState::Needed` and `|cy − cam_cy| ≤ V` is a **mesh candidate**, with key `(tier, dx² + dz² + dy²)`.
- **Tier:**
  - 0 if `dx² + dz² ≤ 4`;
  - 1 if the AABB intersects the frustum (camera-relative, built from integer chunk origins − `cam_block`; for a column, the full height 0..256);
  - 2 otherwise.
- Pick the `free` smallest with `select_nth_unstable_by_key`, then sort that prefix.
- **Ties:** mesh before generation, then `(dz, dx, cy)`. This is deterministic.

**Cost.** At most about 2k column lookups plus about 16k state reads, roughly 50–100 µs at R = 24, and only on frames with free slots and outstanding work.
- Report 1's resettable cursor would save this. It isn't needed at this size; measure `stream.tick` in the bench before adding it.

Requests that leave the radius are never submitted. Their queued jobs are pulled off the board, and their late results are dropped by ticket or epoch. Requests that leave the frustum fall to tier 2 on the next scan. Together these satisfy "cancelled or deprioritised".

### 5.4 Unload

For each column beyond R+3:
1. For each of its 8 chunks, call `world.remove_chunk` and `sink.remove(pos)`. `ChunkStore::remove` forgets the epoch, which is safe because `load_epoch` now guards reloads.
2. Decrement `loaded_neighbours` on loaded neighbours. Their meshes stay: the data they saw is unchanged and they lie in the R+1..R+3 ring, behind the fog.
3. Remove the column entry.

A `Generating` column that is removed has its result dropped by the ticket check.

The **hysteresis** is 2 columns between generate (R+1) and unload (R+3). Crossing a column border back and forth never thrashes.

### 5.5 Invariants (unit-tested with a fake generator and a recording `MeshSink`)

1. At most one mesh job is in flight per chunk position per column incarnation.
2. A chunk is never meshed while one of its 8 neighbour columns is not `Loaded`.
3. A result older than `load_epoch` is never applied, even after unload → reload → late result.
4. A generation result with an old ticket is never applied.
5. After `settle`, the set of upserted non-empty meshes is the same regardless of worker count (1 vs 4 workers, compared by position and quad bytes).
6. Edits made while a mesh is in flight end in a final mesh that reflects the edit (`InFlightDirty`).
7. Moving the camera 10 columns and back keeps memory bounded: the loaded column count ≤ the number of columns within R+3.

The tests use a tiny R (2–3) and a `TestGen` that returns cheap columns. `Generator` is behind a small trait `ColumnSource: Send + Sync` so tests can inject it. The pool runs real threads in tests, because it is cheap.

### 5.6 Memory

Reported in the bench and in `StreamStats`.

**Block data:** dense × 32 KiB plus `size_of::<Chunk>()` × chunks, plus the map overhead (estimated as capacity × 24 B).

**Meshes:**
- `ChunkStore::quad_count() × 16` (used);
- `gpu_bytes()` (allocated: pool, slots and the 2.43 MB index buffer).

**In-flight snapshots:** at most `max_in_flight × 39 KB`, about 1.3 MB.

**Estimates:**

| R | columns (R+3) | dense chunks | block data | quads | quad data |
|---|---|---|---|---|---|
| 12 | about 710 | about 4 per column | about 90 MB | about 4k per column | about 45 MB |
| 24 | about 2,290 | about 4 per column | about 290 MB | about 4k per column | about 150 MB |

The quad count per column is surface plus seabed plus caves. These numbers are acceptable on the target machine. Palette compression (u4/u8) is the lever beyond R = 32 and lands with Phase 5 saves. It is noted in notes.md.

---

## 6. GPU residency changes (`src/chunk_store.rs`)

- **`face_ranges: [u32; 8]`.** Opaque face `f` is `[f]..[f+1]` for f in 0..6. Translucent quads are `[6]..[7]`. `ChunkMesh::empty` → `[0; 8]`. `upsert` and `Resident` store 8 values.
- **`MAX_QUADS_PER_CHUNK = 3 * 33 * 1024 = 101,376`**, up from 98,304.
  - **Proof:** under the face rules (§8.2), each of the 3 × 33 × 32² face-plane cells of a chunk emits at most one quad. Opaque|opaque emits none. Opaque|non-opaque emits only the opaque face. Water|water emits none. Water|air emits only the water face.
  - A test meshes a chunk that reaches the bound: a stone/water 3D checkerboard with water borders.
  - The index buffer grows to 2.43 MB.
- **Batched slot writes.**
  - Keep a CPU mirror `slots: Vec<[i32; 4]>` and a dirty `Option<Range<u32>>`.
  - `upsert` writes the mirror only. `flush(queue)` writes the dirty span once per frame and is called at the start of `Renderer::render`.
  - Slot table growth copies the mirror instead of doing a GPU copy.
- **Quad uploads** stay one `queue.write_buffer` per mesh. The apply budget bounds the count per frame to about 20–40.
  - `util::StagingBelt` is the documented upgrade if the fly bench shows `stream.apply` p99 > 1 ms. Do not add it otherwise.
- **`reserve_quads(n)`** grows the pool once, if needed, to hold `n` quads. It is called when R is set, with `n = columns(R+3) × QUADS_PER_COLUMN_EST`.
  - `QUADS_PER_COLUMN_EST = 6,000` initially, then set from the bench's measured mean × 1.5.
  - This keeps the doubling-plus-copy spike out of flight. Growth remains as a fallback and logs at `warn` while streaming.
- **`collect_draws(frustum, cam_block, cam_frac, opaque: &mut Vec<Draw>, translucent: &mut Vec<TranslucentDraw>)`.**
  - Opaque draws work as in Phase 2.
  - A chunk with a non-empty `[6]..[7]` range inside the frustum adds `TranslucentDraw { key: f32, pos: ChunkPos, draw }`. The key is `|origin + 16 − cam_block − cam_frac|²`, computed as an i32 subtraction then f32.
  - The renderer sorts by key descending, then by `pos` for determinism.
  - No face-direction mask is used for water: it is drawn with `cull_mode: None`.
- **`impl MeshSink for RendererSink<'_>`** (a struct holding `&mut Renderer, &Device, &Queue`) forwards to `upsert_chunk` and `remove_chunk`.

**Per-quad sorting within a chunk is not needed in Phase 3.** All water is one material with near-uniform colour and alpha, and "over" blending of identical layers is order-independent. Glass and ice (later) need real sorting on workers, e.g. Sodium-style GFNI.

---

## 7. World generation (`src/worldgen/`)

### 7.1 Seeds and noise (`noise.rs`)

```rust
pub const fn splitmix64(x: u64) -> u64;
/// Per-layer u32 seed for `hash32`: splitmix64(world_seed ^ layer as u64) truncated.
pub const fn layer_seed(world: u64, layer: Layer) -> u32;

#[derive(Clone, Copy)] pub struct LatticePos2 { pub i: IVec2, pub f: Vec2 }
#[derive(Clone, Copy)] pub struct LatticePos3 { pub i: IVec3, pub f: Vec3 }
impl LatticePos2 { pub fn at(x: i32, z: i32) -> Self; pub fn offset(self, d: Vec2) -> Self; /* carries floor(f) */ }

/// Gradient noise, value in about [-1, 1], wavelength 2^shift blocks.
/// Gradients come from a fixed 8-direction (2D) or 12-edge (3D) table chosen by
/// `hash32`; no trig. Quintic fade.
pub fn grad2(p: LatticePos2, shift: u32, seed: u32) -> f32;
pub fn grad3(p: LatticePos3, shift_xz: u32, shift_y: u32, seed: u32) -> f32;
/// fBm: octave k uses shift − k (lacunarity 2), gain 0.5, seed + k·0x632B_E5AB,
/// normalised to [-1, 1]. `octaves ≤ shift + 1`.
pub fn fbm2g(p: LatticePos2, shift: u32, octaves: u32, seed: u32) -> f32;
pub fn fbm3g(p: LatticePos3, shift_xz: u32, shift_y: u32, octaves: u32, seed: u32) -> f32;
```

- **Determinism.** No `sin`, `cos`, `exp`, `powf` or `sqrt` is used in generation; `sqrt` is IEEE-exact, but it isn't needed anyway. Rust never contracts to FMA implicitly, so results are bit-identical across threads and runs.
- **The world seed is `u64`**: `DEFAULT_SEED = 0x5EED_0003`. `Layer` is an enum: `Continent`, `Erosion`, `Weird`, `Warp`, `Hills`, `Detail`, `Temperature`, `Humidity`, `Cheese`, `SpagA`, `SpagB`, `SpagWidth`, `Trees`, `Surface`.

### 7.2 Constants

```rust
pub const SEA_LEVEL: i32 = 63;          // y of the top water block
pub const MIN_HEIGHT: i32 = 8;
pub const MAX_HEIGHT: i32 = 232;        // + tree height 8 < 256
pub const CAVE_MIN_Y: i32 = 6;          // solid bottom layers
pub const SNOW_LINE: i32 = 150;
```

### 7.3 Climate and height (`terrain.rs`)

**Grid fields.** These are sampled at world coordinates that are multiples of 4 (`gx = 4·i`) by `climate_at_grid(gen, gx, gz) -> Climate`. A column builder caches them on an 11×11 grid. Any point value is the bilinear interpolation of its 4 surrounding grid samples, computed by the single function `Climate::lerp(c00, c10, c01, c11, tx, tz)` with `tx = (x & 3) as f32 / 4`.

The point query and the column builder therefore compute bit-identical values.

```rust
struct Climate { c: f32, e: f32, w: f32, t: f32, hm: f32 }
```

| Field | Wavelength (shift) | Octaves | Domain warp |
|---|---|---|---|
| continentalness `c` | 2048 (11) | 5 | warped |
| erosion `e` | 1024 (10) | 4 | warped |
| weirdness `w` | 512 (9) | 4 | none |
| temperature `t` | 2048 (11) | 3 | none |
| humidity `hm` | 2048 (11) | 3 | none |

- **Warp:** `p' = p + 96·(fbm2g(p, 9, 3, Warp), fbm2g(p, 9, 3, Warp+1))`, with `p` as a `LatticePos2` and the offset added to the fraction (§3.4).
- **Full-resolution fields** (per column):
  - `hills = fbm2g(p, 7, 3, Hills)`, wavelength 128;
  - `detail = grad2(p, 4, Detail)`, wavelength 16.

**Height.**
```
pv      = 1 − |3·|w| − 2|                    // peaks-and-valleys fold, in [-1, 1]
base    = spline(C_SPLINE, c)                // ocean floor → coast → inland
relief  = spline(E_SPLINE, e)                // 1.0 rugged … 0.05 flat
inland  = smoothstep(-0.15, 0.25, c)         // no mountains in the sea
peaks   = spline(PV_SPLINE, pv)              // -0.15 valleys … 1.0 peaks
h = base + inland · (140·relief·peaks + 10·hills) + 2·detail
h = round(h).clamp(MIN_HEIGHT, MAX_HEIGHT)
```

| Spline | Points `(x, y)` (piecewise linear) |
|---|---|
| `C_SPLINE` | (−1.0, 30) (−0.45, 40) (−0.2, 56) (−0.12, 62) (−0.05, 66) (0.1, 71) (0.35, 84) (1.0, 110) |
| `E_SPLINE` | (−1.0, 1.0) (−0.4, 0.8) (0.0, 0.35) (0.4, 0.12) (1.0, 0.05) |
| `PV_SPLINE` | (−1.0, −0.15) (−0.3, 0.0) (0.3, 0.3) (0.7, 0.7) (1.0, 1.0) |

`fn spline(points: &[(f32, f32)], x: f32) -> f32` clamps at the ends and is unit-tested.

**Height never reads biome.** The surface is continuous across biome borders by construction.

### 7.4 Biomes and surface

```rust
#[repr(u8)] pub enum Biome { Ocean, Beach, Plains, Forest, Desert, Mountains, SnowyPeaks }
```

**Selection** (`biome_of(h, slope, t_eff, hm)`). The climate lookup position is jittered by `(hash32(x, z, Surface) % 7) − 3` on each axis, which dithers the borders.
- `t_eff = t − max(0, h − 90) / 120`. It gets colder with altitude.
- In order:
  1. `h < SEA_LEVEL` → **Ocean**.
  2. `h ≤ SEA_LEVEL + 2` → **Beach**.
  3. `h ≥ SNOW_LINE + jitter(±3)` or `t_eff < −0.45` → **SnowyPeaks**.
  4. `h ≥ 120` → **Mountains**.
  5. `t_eff > 0.35 && hm < −0.1` → **Desert**.
  6. `hm > 0.15` → **Forest**.
  7. Otherwise → **Plains**.

**Slope** = the maximum |Δh| to the 4 neighbouring columns. It is available because `ColumnData` covers a 2-block margin.

**Surface stack** (`column_block(y, &ColumnInfo) -> Block`). `h` is the surface y; below the listed layers is stone.

| Biome | Top (y = h) | Next 3 | Notes |
|---|---|---|---|
| Plains, Forest | Grass | Dirt | |
| Desert, Beach | Sand | Sand | Beach: 4 sand |
| Ocean | Sand if `h ≥ SEA_LEVEL − 6`, else Gravel | same | Clay replaces sand where `hash32(x,z) % 23 == 0` and `h ≥ SEA_LEVEL − 10` |
| Mountains | Stone if slope > 2, else Grass | Dirt | |
| SnowyPeaks | Stone if slope > 3; `Snow` if `h ≥ SNOW_LINE`; else `SnowyGrass` | Dirt (Stone under Snow) | |

### 7.5 `ColumnData` and `generate_column`

```rust
/// Pure per-column 2D data for a 32×32 column plus a 2-block margin (36×36),
/// so trees whose trunks stand just outside are placed identically by both columns.
pub struct ColumnData {
    pub origin: IVec2,                    // block x,z of local (0,0) = column origin − 2
    pub height: [i16; 36 * 36],
    pub biome: [Biome; 36 * 36],
    pub slope: [u8; 36 * 36],
    pub tree_prob: [u8; 36 * 36],         // 0..=255, smooth in humidity
    pub min_h: i32, pub max_h: i32,       // over the inner 32×32
    pub max_h_margin: i32,                // over 36×36 (tree crowns)
}

pub struct GeneratedColumn { pub chunks: [Arc<Chunk>; COLUMN_CHUNKS], pub data_summary: (i32, i32) }

pub trait ColumnSource: Send + Sync { fn generate_column(&self, col: ColumnPos, s: &mut GenScratch) -> GeneratedColumn; }
impl ColumnSource for Generator { … }
```

**Per chunk `cy` in 0..8** (`y0 = 32·cy`, `y1 = y0 + 31`):
1. If `y0 > max(max_h_margin + 8, SEA_LEVEL)`, the chunk is `Uniform(Air)`.
2. If `y1 < min_h − 4` and `y1 < CAVE_MIN_Y`, the chunk is `Uniform(Stone)`.
3. Otherwise build it dense, in this order:
   1. **Terrain fill**: `column_block` per voxel.
   2. **Caves** (§7.6), if the chunk intersects `[CAVE_MIN_Y, max ceiling]`.
   3. **Water**: `y ≤ SEA_LEVEL && y > h` → Water. Carved cave air is never turned into water (no flood fill, which would not be per-chunk pure).
   4. **Trees** (§7.7).

   Then `Chunk::from_dense`, which compacts to `Uniform` when possible.

**Targets** (release, per column, one thread): ≤ 3 ms p99 and ≤ 1.5 ms average. The bench reports `gen.per_column` avg/p99.

### 7.6 Caves (`caves.rs`)

**Lattice.** Corners lie at world multiples of 4 on all axes. For a chunk, that is a 9×9×9 grid. Each corner holds two values:
- `cheese = fbm3g(p, 6, 5, 2, Cheese)`, wavelength 64 horizontal and 32 vertical (squashed);
- `spag = a² + b²`, with `a = grad3(p, 6, 6, SpagA)` and `b = grad3(p, 6, 6, SpagB)`.

The spaghetti radius is `r = 0.07 + 0.04·grad2(p.xz, 8, SpagWidth)`.

**Per voxel.** `trilerp(corners, t)` with `t = ((x&3)/4, (y&3)/4, (z&3)/4)`. Every interpolation goes through `fn cave_fields(corners: &[[f32; 2]; 8], t: Vec3) -> [f32; 2]`, a direct trilinear with no incremental stepping, so the `cave_at` point query (used for tree bases) is bit-identical to chunk generation.

**Carve rule** for a voxel at `y` in a column with surface `h`:
```
ceiling_spag   = if h ≤ SEA_LEVEL + 2 { h − 8 } else { h }        // land: entrances allowed
ceiling_cheese = if h ≤ SEA_LEVEL + 2 { h − 8 } else { h − 10 }
ramp(ceil)     = clamp((y − (ceil − 8)) / 8, 0, 1)                  // 0 deep → 1 at ceiling
cheese_hit = y ≤ ceiling_cheese && cheese > 0.58 + 0.4·ramp(ceiling_cheese)
spag_hit   = y ≤ ceiling_spag   && spag   < r² · (1 − ramp(ceiling_spag))
carve      = y ≥ CAVE_MIN_Y && (cheese_hit || spag_hit) && block is not Water
```

- Ocean and beach columns keep at least 7 blocks of rock roof, so no water sits next to cave air.
- Lattice corners are global, so caves are seamless across chunks. A test checks that `cave_at` equals the in-chunk result at the shared borders of 2 adjacent chunks.
- The 4×4×4 lattice costs 729 corners × about 4 noise evaluations ≈ 3k gradient samples per chunk. A 4×8×4 lattice was rejected because thin spaghetti tunnels fragment at 8-block vertical spacing.

### 7.7 Trees (`trees.rs`)

**Candidates.** One candidate per 5×5 world-aligned cell `(cx5, cz5) = (x.div_euclid(5), z.div_euclid(5))`. `hash32(cx5, cz5, Trees)` supplies:
- the trunk offset `(hash % 4, (hash >> 2) % 4)`, so trunks are at least 2 blocks apart;
- a roll `(hash >> 8) & 255`;
- the trunk height `4 + (hash >> 16) % 3`;
- the leaf-corner bits `hash >> 20`.

**The tree exists iff:**
- `roll < tree_prob(trunk column)`. `tree_prob` = `lerp(plains 8, forest 130, smoothstep(0.05, 0.25, hm))` for Plains and Forest, 20 for Mountains and 0 for every other biome. Density is therefore smooth across the plains/forest border.
- `h > SEA_LEVEL`;
- `slope ≤ 2`;
- the trunk base `(x, h, z)` and `(x, h+1, z)` are not carved by caves (`cave_at`).

**Shape** (oak, base `b = h + 1`, trunk top `top = b + height − 1`):
- Logs from `b` to `top`.
- Leaves at `top−2` and `top−1` with radius 2 in a square. Each of the 4 corners is dropped if its corner bit is set.
- Leaves at `top` and `top+1` in a plus shape of radius 1.
- The block under the trunk (y = h) becomes Dirt.

The maximum extent is ±2 horizontally and up to `h + 8`.

**Placement into chunk P:**
1. Iterate the candidate cells whose ±2 footprint overlaps P's x/z range.
2. Their trunk columns are within the 36×36 `ColumnData` margin, so no other column is computed.
3. **Pass 1:** write leaves into P only where the voxel is Air.
4. **Pass 2:** write logs where the voxel is Air or Leaves, and the base dirt.

Because of this precedence the result is independent of tree order. Chunks above the surface run the same code, which covers crowns that rise into the next chunk up.

Leaves are opaque ("fast leaves"). Their texture is opaque with darker gaps. This is noted in notes.md for Phase 5/6 (cutout leaves need alpha test and a non-opaque face rule).

### 7.8 Spawn, the static region and poses (`worldgen/mod.rs`)

- **`find_column(gen, pred, max_r) -> Option<IVec2>`.** A pure spiral search with an 8-block step from (0,0). It uses `sample_column(gen, x, z)`, the point version of `ColumnData`.
- **`spawn_pose(gen)`.**
  1. Find the first column with Plains or Forest, `h > SEA_LEVEL + 2` and `slope ≤ 1`.
  2. Then step to the nearest column within 6 blocks that has no tree candidate within 3 blocks.
  3. The pose is `(x+0.5, h+24, z+0.5)`, yaw 45°, pitch −15°.
  4. Phase 4 will place the player at `h + 1`.
- **`big_region(gen)`.** A static 16×16-column region (2,048 chunks, 512×256×512 blocks) centred on the spawn column, generated with `par_map` over columns. It is used by `--scene big` and the static bench.
- **`bench_cameras(gen)`.** Recomputed from the new terrain:
  - `spawn`;
  - `horizon`: 6 blocks above ground, pitch −5;
  - `down`: y 250, pitch −89;
  - `cave`, which replaces Phase 2's `buried`: the first carved voxel found by a downward probe below `h − 12` near the region centre, looking along +X.
- **`named_poses(gen)`.** Returned by `--poses`. One pose per biome, found with `find_column`: coast (Beach next to Ocean), mountain, snowy, desert, forest, plus `cave`, `underwater` (2 blocks below the sea surface looking up 30°), `far_pos` (1,000,000, …) and `far_neg` (−1,000,000, …). It prints `name: x,y,z,yaw,pitch` lines ready for `--cam`.

---

## 8. Blocks, textures and meshing

### 8.1 Blocks and textures

```rust
#[repr(u8)]
pub enum Block { Air, Grass, Dirt, Stone, Sand,           // unchanged ids 0..=4
                 Water, Log, Leaves, Snow, SnowyGrass, Gravel, Clay }  // 5..=11, append-only
pub enum RenderLayer { Invisible, Opaque, Translucent }
impl Block {
    pub fn layer(self) -> RenderLayer;   // Air → Invisible, Water → Translucent, else Opaque
    pub fn is_opaque(self) -> bool;      // layer == Opaque (Leaves opaque: fast leaves)
}
```

**Texture mapping.**
- Log: `LogTop` on ±Y, `LogSide` elsewhere.
- SnowyGrass: `Snow` on +Y, `Dirt` on −Y, `SnowyGrassSide` on the sides.
- Water, Leaves, Snow, Gravel and Clay each use their own tile on all faces.

**`Tex` order** (it is the layer index, append-only): GrassTop, GrassSide, Dirt, Stone, Sand, **Water, LogSide, LogTop, Leaves, Snow, SnowyGrassSide, Gravel, Clay**.

**Tile recipes.** These are in the existing style: `hash32` per-pixel noise and `tint`, 16×16, with no assets.

| Tile | Recipe |
|---|---|
| Water | sRGB base (38, 92, 196) with ±8% noise. **Alpha 170** on every pixel, plus 3–4 lighter horizontal streak pixels. |
| LogSide | Brown (102, 76, 46) with vertical bark stripes: darker every 3–4 columns, jittered by hash. |
| LogTop | Light wood (160, 130, 84) with 2 darker concentric rings (square-ish, Chebyshev distance from the centre) and a bark border. |
| Leaves | Green (58, 120, 40). About 20% of pixels darker (0.6×) as gaps. Opaque. |
| Snow | Near-white (240, 246, 250) with ±3% noise. |
| SnowyGrassSide | The Dirt tile, with snow over the top 3–4 rows and a ragged edge decided by hash per column. |
| Gravel | Mottled grey-brown pebbles, with 3 tones chosen per 2×2 cluster. |
| Clay | Flat blue-grey (160, 166, 178) with ±4% noise. |

**Texture tests.**
- `tiles_are_full_size_and_opaque` becomes "every tile except Water is opaque, and Water alpha is in 150..=190".
- Snapshot one pixel per new tile.

### 8.2 Face rule and translucent range (`mesh.rs`)

```rust
/// The single place face visibility is decided.
pub fn face_visible(block: Block, neighbour: Block) -> bool {
    match block.layer() {
        RenderLayer::Invisible => false,
        RenderLayer::Opaque => !neighbour.is_opaque(),
        RenderLayer::Translucent => neighbour != block && !neighbour.is_opaque(),
    }
}
```

- `mesh_chunk` routes opaque faces into `per_face[f]` and translucent faces into `scratch.translucent`. Translucent quads are not split by face. Output is opaque faces 0..6 concatenated, then translucent, with `face_ranges[0..=7]`.
- **Lowered top: quad w1 bit 16 (`FLAG_LOWERED_TOP`).** It is set on every quad of a Water block whose +Y neighbour is not Water. w1 bits 17–31 stay reserved.
  - `QuadDesc` gains `lowered: bool`, and `pack`/`unpack` and the round-trip test cover it.
  - The shader computes `local.y -= f32(lowered) * (2.0/16.0) * CORNERS[face*4u+corner].y`.
  - Corner y is 0 or 1, so the +Y face drops whole and side faces lose only their top edge. The −Y face is unaffected. This is valid for merged quads (Phase 6), because only `y = 1` corners move.
  - Side uv is not compensated: the water texture is noise and the 2/16 squash is invisible.
- `MeshInput::from_neighbourhood(&Neighbourhood)` is a thin wrapper over `Neighbourhood::to_mesh_input`.

---

## 9. Rendering: sky, fog and water

### 9.1 Camera uniform (`shader.wgsl` and `renderer.rs` must match; a test checks `size_of == 208`)

```wgsl
struct Camera {
    view_proj: mat4x4<f32>,       // camera-relative (eye at eye_frac)
    inv_view_proj: mat4x4<f32>,   // its inverse (the infinite reversed projection is invertible)
    cam_block: vec4<i32>,
    eye_frac: vec4<f32>,          // xyz = eye position inside cam_block, w = 0
    sky_horizon: vec4<f32>,       // linear rgb
    sky_zenith: vec4<f32>,        // linear rgb
    fog: vec4<f32>,               // x = start, y = end, z = 1/(end − start), w = 0 (blocks)
};
```

### 9.2 Shader

```wgsl
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let t = sqrt(clamp(dir.y, 0.0, 1.0));           // below the horizon = horizon colour
    return mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t);
}
fn apply_fog(c: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    let d = length(view.xz);                          // cylindrical, matches the loader
    let f = smoothstep(camera.fog.x, camera.fog.y, d);
    return mix(c, sky(normalize(view)), f);
}
```

- **`vs_main`** additionally outputs `@location(3) view: vec3<f32> = rel − eye_frac.xyz`.
- **`fs_main`** returns `vec4(apply_fog(tex.rgb * shade, in.view), 1.0)`.
- **`fs_water`** returns `vec4(apply_fog(tex.rgb * shade, in.view), tex.a)`.
- **`vs_sky`** builds a fullscreen triangle from `vertex_index` (`uv = vec2(f32((vi << 1) & 2), f32(vi & 2))`, `clip = vec4(uv*2−1, 0, 1)`), with depth 0 = far under reversed-Z. It passes `ndc.xy`.
- **`fs_sky`** computes `p = inv_view_proj * vec4(ndc, 1, 1)`, then `dir = normalize(p.xyz/p.w − eye_frac.xyz)`, and returns `vec4(sky(dir), 1)`.

The fog colour is the sky colour along the same ray, so fully fogged terrain matches the sky behind it exactly, gradient included.

### 9.3 Pipelines and pass

All three pipelines share the existing pipeline layout and bind groups.

| Pipeline | Entry points | Depth | Blend | Cull |
|---|---|---|---|---|
| opaque | `vs_main`/`fs_main` | `Greater`, write on | none | Back |
| sky | `vs_sky`/`fs_sky` | `GreaterEqual`, write off | none | none |
| water | `vs_main`/`fs_water` | `Greater`, write off | `BlendState::ALPHA_BLENDING` | **none** |

- In wgpu 30, `depth_write_enabled` and `depth_compare` are `Option`s on `DepthStencilState`. Check `wgpu-types-30.0.1/src/render.rs` while implementing.
- **Draw order:** opaque draws, `draw(0..3, 0..1)` for the sky, then water draws sorted back-to-front.
- **Why the sky uses `GreaterEqual`:** the sky's depth 0.0 equals the clear value. `Greater` would reject the sky everywhere.
- **Why water comes after the sky:** water writes no depth, so a sky drawn after it would overwrite it.
- `cull_mode: None` on water makes the surface visible from underwater. Each boundary is blended once along a ray.
- `ALPHA_BLENDING`'s alpha channel is One/OneMinusSrcAlpha, so destination alpha stays 1 and screenshot readback is unaffected.
- The clear colour becomes the horizon colour, as a fallback.

### 9.4 Atmosphere constants and fog range (`atmosphere.rs`)

```rust
pub const SKY_HORIZON_SRGB: [f64; 3] = [0.72, 0.84, 0.96];
pub const SKY_ZENITH_SRGB: [f64; 3]  = [0.33, 0.56, 0.92];
/// Fog distances (blocks) for mesh radius `r` chunks. Every point within
/// `end` horizontally of any eye position in the camera's column lies in a
/// column within `r` (worst case is the √2-chunk cell diagonal; 1.5 ≥ √2), so
/// unloaded terrain is never visible unfogged.
pub fn fog_range(r: u32) -> (f32, f32) {
    let end = ((r as f32) - 1.5).max(0.5) * 32.0;
    ((end - (end / 4.0).max(32.0)).max(0.0), end)
}
```

- At R = 12: (252, 336). At R = 24: (540, 720).
- **Test:** brute force over eye positions on a 4×4 grid inside a column, and points on a ring of radius `end`, asserting that each point's column offset satisfies `dx² + dz² ≤ r²`.
- `Renderer::set_atmosphere(fog_range(R))` is called whenever R changes.

---

## 10. Tooling

### 10.1 CLI

```
voxen [--seed N] [--render-distance N]                                       play
voxen --screenshot <path> [--cam x,y,z,yaw,pitch] [--scene stream|big|phase1] [--seed N] [--render-distance N]
voxen --bench [--frames N] [--fly-seconds S] [--scene big|phase1] [--seed N] [--render-distance N]
voxen --poses [--seed N]                                                     print named --cam poses
```

- `Scene::Stream` is the screenshot default.
- `--seed` accepts decimal or `0x` hex `u64` (default `0x5EED_0003`).
- `--render-distance` accepts 4..=64 (default 12).
- `--fly-seconds` defaults to 20.
- `--seed` or `--render-distance` combined with `--scene phase1` is an error, in the spirit of the existing strict parser.
- Every new form is unit-tested in `cli.rs`.

### 10.2 `--screenshot` (streamed)

`headless::StreamSession { world, streamer, renderer }` is shared with the bench. For a screenshot:
1. Build the view from the pose.
2. Call `streamer.settle(..)`. The time budget and column cap are unlimited, and the loop runs on `recv_timeout(50 ms)` until `is_settled()`.
3. `flush`, render once and save.
4. Log the settle time, the columns and chunks loaded and the meshed count.

**Determinism.** Generation is pure. A mesh is only built when its full neighbourhood exists, and the final set of meshed positions is fixed by R, V and the camera. Translucent sort ties break by position. **Two runs give byte-identical PNGs**, which is a verification step. Opaque draw order can differ between runs, but there are no coplanar opaque faces, so the pixels can't differ.

`--scene big` and `--scene phase1` keep the static Phase 2 path (`par_map` generation and `build_meshes`).

### 10.3 `--bench`

**Static part (kept).**
- Unchanged structure on `--scene big`, now the new 16×16-column region, and on `phase1`.
- It reports what Phase 2 did, with `cave` in place of `buried`. It adds `gen.per_column` avg/p99, `mem.*` and water quads (`mesh.translucent_quads`).
- Phase 2 numbers are not comparable, so record a new baseline.

**Fly-through** (only for `big`; skipped for `phase1`). It runs twice, at **50 and 200 blocks/s**, each for `--fly-seconds` of simulated time:
1. **Path.** Start at the spawn column, y = 180, yaw 0 (+X), pitch −10°, moving along +X at constant speed. The run starts from a fresh `StreamSession` with the same seed.
2. **Warm-up.** Call `settle` at the start pose. This is reported as `fly.settle_ms` and is not counted in frame stats.
3. **Frames.**
   - Sim `dt = 1/60`. Frames are **paced to 60 Hz wall clock**: after a frame's work, sleep until the next 16.667 ms boundary, as vsync would. Sim time then equals wall time and workers see real throughput.
     - Without pacing, a 2 ms frame would make the camera move 8× faster relative to the workers than in the game.
     - An overrunning frame starts the next one immediately, with no catch-up.
   - Work per frame:
     1. `streamer.tick`, budget `FRAME`;
     2. `renderer.render`;
     3. `submit`;
     4. `device.poll(wait)`, so the GPU cost is inside the frame.
4. **Per-speed metrics** (keys prefixed `fly50.` / `fly200.`):
   - `frame` avg/p50/p99/max: the work time, excluding the pacing sleep;
   - `frames_over_16_6`;
   - `stream.tick` and `stream.apply` avg/p99/max;
   - `columns_generated_per_s`, `chunks_generated_per_s` (8 × columns), `chunks_meshed_per_s` (non-empty) and `empty_meshes_per_s`;
   - `worker_util` = Δbusy_ns / (workers × wall_ns);
   - `lag_blocks` p50/max = `max(0, fog_end − nearest_hole)` per frame (0 when there is no hole). This is "how far loading lags behind the camera" in blocks: 0 means every hole is beyond the fog end and invisible.
   - `hole_inside_fog_start_frames`: frames with a hole closer than `fog_start`, i.e. visibly missing terrain;
   - `pending` avg/max and `in_flight` avg;
   - memory at the end: `mem.block_bytes`, `mem.dense_chunks`, `mem.gpu_quad_bytes`, `mem.gpu_allocated_bytes`, `mem.loaded_chunks`.
5. A **render-distance probe** repeats `settle` at R = 24 (and at R = 32 if `--render-distance` asks for more). It reports settle time, memory and static frame time from the spawn and horizon cameras.

The output stays as `key: value` lines plus the final `BENCH_JSON`.

### 10.4 In-game (`app.rs`)

- **Startup:** create a `Generator` from `--seed`, a `Streamer` with R from `--render-distance`, and a spawn from `spawn_pose`. There is no blocking world build; the first frames show sky while the nearest columns stream in (tier 0 first).
- **Per frame:**
  1. `controller.update`;
  2. build the `StreamView` from `relative_view_proj`;
  3. `streamer.tick(&mut world, &view, &mut RendererSink{..})`;
  4. render.
- **Keys:**
  - `-`/`NumpadSubtract` set R −= 2 and `=`/`NumpadAdd` set R += 2, clamped to 4..=64. Each change calls `set_radius` and `reserve_quads`; the fog end then follows each frame (`atmosphere::follow_fog_end`): in at once when R shrinks, out only as far as the nearest unmeshed column in any direction when it grows.
  - `Tab` held gives ×10 speed (200 b/s). Ctrl gives ×3 as before.
- **Title:** `voxen | 144 fps (6.9 ms) | rd 12 | chunks 1,204 drawn / 5,760 loaded | jobs 32 running, 410 pending | 12.5 80.0 -3.2`.

---

## 11. Compatibility with later phases

- **Phase 4 (physics, edits).**
  - `World::get_block` works on any loaded column. All 8 chunks are stored, so `set_block` works anywhere in a loaded column.
  - The edit path is `set_block` → `streamer.mark_dirty(dirty)`. In-flight jobs become `InFlightDirty`.
  - `Arc::make_mut` keeps edits safe while workers hold snapshots.
  - Tier 0 guarantees the 5×5 columns around the player load first, which collision needs.
  - Edits into unloaded columns are still refused. The pending-edits queue arrives with saves.
  - **Required before edits ship (review round 1, not built in Phase 3):**
    - *Edits must survive unloading.* `unload` drops the chunks and a reload regenerates from the seed, so flying R+3 away and back would undo edits. Add `modified: bool` to `Column`, set by the edit (not by `mark_dirty`, which also covers clean neighbours). On unload, move a modified column's `[Arc<Chunk>; 8]` into an in-memory modified-column store; the generate step takes a column from that store (no job) before generating. Phase 5 saves put disk I/O behind the same store. Test: edit, leave past R+3, return, settle, assert the block.
    - *Unloaded is not air for gameplay.* `get_block` returns air for a missing chunk (right for meshing). Physics and raycasts need `World::block_if_loaded(p) -> Option<Block>` (`None` = not loaded; below the floor still stone) and must treat `None` as solid or stop on it, so a player at the loading edge, after a teleport, or next to a `Failed` column can't fall through or place into nothing.
    - *Edit remeshes need a priority lane and atomic apply.* The board is FIFO behind up to `max_in_flight` background jobs, and the ≤ 8 chunks one edit dirties are applied independently under the frame budget, so a broken block can show a crack for a frame. Either mesh the dirty set synchronously on the main thread (≈ 0.13 ms per chunk) or add `submit_urgent` (front of the board, outside the cap) and apply one edit's results together, outside the budget, once all have arrived.
- **Phase 5 (light, AO, day/night, saves).**
  - Column generation can compute each column's own vertical sky light, but light spreads up to 15 blocks across column borders (overhangs, caves, water), so a column lit alone is wrong at its edges. Plan (review round 1): a `Lit` column state reached once all 8 neighbours are `Loaded`, whose job propagates light across the 3×3 columns (copy-on-write on the `Arc`s); meshing waits until all 8 neighbours are `Lit` (`lit_neighbours: u8`). That widens generation to the mesh disc dilated by **two** columns and needs `UNLOAD_MARGIN ≥ 4`. An edit's light change can dirty chunks up to 15 blocks away, more than `set_block`'s 8, so it needs its own dirty set feeding `mark_dirty`. The 1-voxel `Neighbourhood` padding is enough to *sample* light and AO at mesh time, not to *compute* light.
  - Day/night only changes the `sky_*` uniform values and the light factor.
  - Saves are per column: `GeneratedColumn` becomes "load or generate". With loaded data now able to differ, the reload-remesh rule (§5.2 step 3) keeps neighbour meshes correct.
  - Palette compression slots into `ChunkData`.
  - Water reflection and refraction extend `fs_water`, and the translucent range already exists.
  - Cutout leaves need a third `RenderLayer` and an alpha-tested opaque pipeline.
- **Phase 6 (greedy, LOD, GPU culling).**
  - The quad format is unchanged except for one flag bit.
  - The lowered-top decode works for merged quads.
  - The translucent range is a contiguous per-chunk range, so MDI draws two lists.
  - LOD jobs are another `Job` variant in the same pool and priority scan.
  - Cave culling or occlusion is the fix for underground quads drawn from the surface (§13 risk).
  - `INDIRECT_FIRST_INSTANCE` caveat: unchanged from Phase 2.
- **Multiplayer.** Generation is a pure `(seed, column)` function, and the streamer is per viewer. A server would run the same generator, with clients streaming chunk data instead of generating it.

---

## 12. Test plan

### 12.1 Unit tests (`cargo test`; all pure, no GPU)

| Module | Tests |
|---|---|
| `noise` | `splitmix64` snapshot; `grad2`/`grad3` deterministic, bounded to [−1.05, 1.05] over 100k samples, continuous (|Δ| small for a 1/64-block step), zero at lattice points; **far-origin exactness**: `grad2` at `(1_000_000 + i, z)` equals the value at `(i, z)` with the lattice offset applied in integer space, i.e. no quantisation; no plateaus: 64 consecutive columns at x ≈ ±1e6 give ≥ 60 distinct detail values; `LatticePos2::offset` carries negative fractions correctly. |
| `terrain` | `spline` endpoints, clamp and monotone segments; heights in [MIN, MAX] over a 4k-sample grid, with the ocean fraction in 15–60% and at least one h > 150 within 8k blocks of the origin; adjacent-column |Δh| ≤ 12 everywhere sampled, including near ±1e6; **height ignores biome** (identical h for jittered biome lookups); point sampler == `ColumnData` (bit-equal) for all 36×36 entries of 3 columns, including negative ones. |
| `caves` | `cave_at` == the chunk carve on both sides of a chunk border; no carving above `h − 7` in ocean or beach columns; no carving below `CAVE_MIN_Y`; a 64-chunk sample has a cave air fraction of 2–12%. |
| `trees` | For a 3×3-column world, every tree whose footprint lies inside it is complete: every log and leaf voxel from `tree_voxels(candidate)` is present, including trees crossing column borders; generation is order-independent (generate columns in two orders, compare chunks); no trees in Desert, Ocean, Beach or SnowyPeaks; no trunk on carved ground. |
| `worldgen` | `generate_column` is deterministic across calls and threads (`par_map` vs sequential); different seeds differ; water only where `h < y ≤ SEA_LEVEL` and never in caves; early-out chunks (Uniform air/stone) equal what the dense path would produce; the spawn column is land (Plains/Forest, h > SEA_LEVEL + 2); `named_poses` finds every biome within the search radius for the default seed. |
| `world` | Top rule: insert, set and get above `WORLD_TOP_CHUNK_Y`; `mesh_plan` equivalence with the Phase 2 `mesh_input` on the existing test cases; `Arc::make_mut` copy-on-write (a held `Neighbourhood` still sees old data after an edit; the world sees the new). |
| `mesh` | Water face rules (water|water none, water|air top only, water|stone none, stone|water face present); translucent range layout; `FLAG_LOWERED_TOP` set iff the block above is not water; pack/unpack round trip with the flag; **max-quad bound** with a stone/water checkerboard; shader table test extended to the decode of the lowered flag (CPU mirror of the WGSL decode). |
| `chunk_store` | `MeshEpochs` tests are unchanged. Slot-mirror dirty-range merging (pure helper `DirtySpan`). |
| `stream` | §5.5 invariants 1–7; the offset table is sorted, covers exactly `dx²+dz² ≤ (R+1)²` and is deterministic; the tier-0/1/2 ordering picks a near out-of-frustum column over a far in-frustum one only within 2 columns; hysteresis (stepping back and forth across a column border unloads nothing); `set_radius` shrink unloads beyond the new R+3 and grow schedules new work. |
| `workers` | Every submitted job yields exactly one `Done`; `retain_queued` returns removed jobs and those never produce results; a panicking job yields `Err(JobPanic)` and the worker keeps running; `Drop` joins promptly with queued work outstanding. |
| `camera` | At x = 1,000,000.3, 10,000 steps of 0.001 move exactly 10 (±1e-6); `eye_split` frac stays in [0,1) across negative carries (−1,000,000 → −1,000,001); the relative view-proj at ±1e6 projects nearby points the same as an f64 reference (±1e-4 NDC); chunk AABBs relative to the camera are exact at 1e6; `FlyController` produces identical relative motion at the origin and at 1e6. |
| `atmosphere` | `fog_range` guarantee (brute force); `start < end` for R ≥ 2; values at R = 12 and 24 pinned; CPU `sky_color` matches the WGSL formula at 3 directions. |
| `cli` | All new flags, errors and defaults; `--poses`. |
| `renderer` | `size_of::<CameraUniform>() == 208`; WGSL `struct Camera` field order parsed and checked against the Rust field list (same pattern as the `CORNERS` test). |
| `texture` | Updated opacity test; new tile snapshots; layer order matches `Tex::ALL`. |

### 12.2 Visual checks (headless; read every PNG)

Save to `$SCRATCH/phase3/<role>_<name>.png`. Use the default seed, R = 12, and poses from `--poses`.

1. **spawn** (default). Land, trees, distant fog blending into the sky gradient, no visible chunk edge at the horizon.
2. **coast.** Beach sand, translucent water showing the seabed, the lowered water surface against the shore, sand and gravel floor.
3. **mountain** and **snowy.** Ridged peaks, stone on steep slopes, snow above the snow line, snowy-grass sides.
4. **desert** and **forest.** A dithered border between them and plains. A forest close-up placed on a chunk border (x ≡ 0 mod 32), where trees crossing the border are whole.
5. **cave.** Interior walls, no seams on the 4-block lattice, no water walls.
6. **underwater** looking up. The surface is visible from below (cull None) and the sky shows through the water.
7. **far_pos** and **far_neg** (±1,000,000). Terrain detail looks like the origin: no terracing or stair-stepping. Repeat with the camera moved by 0.01 blocks; the images must differ only by a sub-pixel shift (no jitter).
8. **Render distance.** spawn at R = 4, 12 and 24. The fog end tracks R, and no holes or ragged edges show at any R.
9. **Determinism.** spawn twice: `cmp` the PNGs, which must be byte-identical. Also seed 1 against seed 2, which must differ.
10. **Regression.** `--scene phase1` against the Phase 2 baseline. Differences are expected only from fog and sky, since the scene is tiny and close; record the pixel diff count.

### 12.3 Bench acceptance (release, M5 Pro, 1080p)

| Metric | Target |
|---|---|
| `gen.per_column` | avg ≤ 1.5 ms, p99 ≤ 3 ms |
| mesh per chunk (with water and caves) | avg ≤ 0.15 ms, p99 ≤ 0.5 ms |
| `fly50` (R = 12) | `frames_over_16_6 = 0`; frame p99 ≤ 4 ms; `hole_inside_fog_start_frames = 0`; `lag_blocks` max = 0 |
| `fly200` (R = 12) | `frames_over_16_6 = 0`; frame p99 ≤ 5 ms; `lag_blocks` p50 = 0, max ≤ 64 |
| `fly200` at `--render-distance 24` | `frames_over_16_6 ≤ 0.5%` of frames; `stream.apply` max ≤ 3 ms; report the lag |
| settle | R = 12 ≤ 1.5 s; R = 24 ≤ 5 s |
| memory at R = 24 | block data + GPU allocated ≤ 800 MB (report the exact numbers) |
| static `spawn` at R-equivalent region | GPU pass ≤ 2 ms; CPU record ≤ 0.5 ms |
| `stream.tick` (excluding apply) | p99 ≤ 0.3 ms |
| worker utilisation | report it; it should be low (< 30%) at 50 b/s, which proves headroom |

If a target is missed, report it with the numbers and the first suspect, and do not paper over it. Known levers, in order:
1. lower the `FRAME` budget;
2. StagingBelt;
3. a resettable scan cursor;
4. cave density;
5. palette compression.

---

## 13. Risks and decisions under watch

- **Underground quads.** Caves add faces that frustum culling can't remove from the surface. Estimate: about 2k quads per cave chunk, roughly 11M quads at R = 24. Measure GPU time at R = 24 in the static spawn view.
  - If the GPU pass exceeds 4 ms, lower the cave density first (thresholds in §7.6).
  - Real cave culling is Phase 6.
- **Spaghetti on the 4-block lattice** can look lumpy. The 2-channel interpolation (`a² + b²` interpolated rather than `a`, `b`) is a deliberate cost saving. If tunnels look broken, interpolate `a` and `b` separately: the same lattice, 3 channels.
- **Paced benchmark sleep accuracy on macOS** (about 1 ms jitter). The frame metric excludes the sleep, so this only affects simulated-to-wall drift, which is negligible.

---

## 14. Deviations from the research reports (resolved)

| Report suggestion | Decision | Why |
|---|---|---|
| Per-chunk `ready: u32` 26-neighbour counters | Per-**column** readiness (8 neighbours) | Generation is per column and every column stores full height, so vertical neighbours always exist. This has 8× less bookkeeping and the same guarantee. |
| `World::insert_chunk` returns newly meshable positions | Readiness is owned by the streamer | It is the only component that knows column state. This closes the notes.md open item. |
| Resettable spiral cursor | Full scan of about 2k columns when there is free capacity and work, plus an `idle` flag | It is simpler, deterministic and cheap (≤ 0.1 ms). The cursor is a documented lever. |
| Block + f32 fraction **or** f64 camera | `DVec3` | It needs the least code, is exact far beyond the requirement, and gives one split point. |
| Skip neighbour remesh on reload | Remesh `Done` neighbours on column load | It costs nothing in steady flight, satisfies the phase goal literally, and is correct once saves or edits exist. |
| Sample caves on 4×8×4 | 4×4×4 | Thin tunnels survive, and the cost is still about 3k samples per chunk. |
| StagingBelt now | Per-mesh `write_buffer` + batched slot table; StagingBelt only if measured | It avoids complexity until the bench shows a need. |
| `fog_end = (R−1)·32` | `(R−1.5)·32` | The worst-case eye-in-cell offset is √2 chunks, not 1. This is proved by a test. |

---

## 15. Implementation checklist (in order)

Each step leaves `cargo test` and `cargo clippy --all-targets -- -D warnings` green.

1. **Baselines.** Save Phase 2 screenshots (spawn, `phase1`) and a release bench log to `$SCRATCH/phase3/`.
2. **Archive and move.** Copy `src/worldgen.rs` to `archive/src/worldgen_phase2.rs`, log it in `archive/README.md`, then `mv src/worldgen.rs src/worldgen/mod.rs`.
3. **Precision.** `Camera::pos: DVec3`, `eye_split`, `relative_view_proj` returning the fraction, f64 `CamPose` and `--cam`, f64 controller steps, renderer call sites. Add the camera tests. The screenshots must stay identical.
4. **Noise.** `splitmix64`, `layer_seed`, `LatticePos2/3`, `grad2/3`, `fbm2g/3g`, with tests (including far-origin).
5. **Blocks and textures.** New `Block` variants, `RenderLayer`, `is_opaque`, the `Tex` additions and tile recipes, with tests.
6. **Mesh format.**
   - `face_ranges[8]`, `face_visible` water rule, translucent routing, `FLAG_LOWERED_TOP`, `MAX_QUADS_PER_CHUNK = 101,376`, with tests.
   - `ChunkStore` and `Resident` get 8 ranges.
   - The renderer draws opaque only for now (water quads exist but aren't drawn).
7. **World.**
   - `Arc<Chunk>`, `WORLD_TOP_CHUNK_Y`, `ColumnPos`, `Neighbourhood`, `MeshPlan`, `insert_chunk_arc`, `reserve`, with tests.
   - `mesh_input` becomes the wrapper, and `build_meshes` keeps working.
8. **Terrain.** Climate grid, splines, height, biomes, slope, `ColumnData`, point sampler, with tests.
9. **Caves**, with tests.
10. **Trees**, with tests.
11. **Generator.** `generate_column` (early-outs, water, ordering), `ColumnSource`, `big_region`, `spawn_pose`, `bench_cameras`, `named_poses`, with tests.
    - Switch `--scene big` to `big_region`.
    - Render big-scene screenshots and look at terrain shape and biomes before adding streaming. Tune the constants here.
12. **Atmosphere.** `atmosphere.rs`, the uniform, `vs_sky`/`fs_sky`, fog in `fs_main`, the sky pipeline, the clear colour. Then the water pipeline, `fs_water`, translucent draw collection and sorting, the lowered-top decode. Check this with the coast, underwater and spawn screenshots on the static region.
13. **`ChunkStore` streaming support.** Slot mirror + `flush`, `reserve_quads`, `RendererSink`/`MeshSink`.
14. **`workers.rs`**, with tests.
15. **`stream.rs`**: state machine, scan, apply, unload, `settle`, `mark_dirty`, `nearest_hole`, stats, with the §5.5 tests.
16. **CLI and screenshot.** `--seed`, `--render-distance`, `--poses`, `--fly-seconds`, `Scene::Stream`. Streamed `--screenshot` with settle. Run the full §12.2 visual pass, including the determinism `cmp`.
17. **App.** Streamer in the loop, spawn, hotkeys, turbo, title. Launch the window and kill it within 5 s; check the log for errors and the startup settle.
18. **Bench.** Update the static part and add the fly-through, memory and the R = 24 probe. Run `cargo run --release -- --bench` and `--bench --render-distance 24`, and save the logs to `$SCRATCH/phase3/<role>_bench*.txt`. Check §12.3, then set `QUADS_PER_COLUMN_EST` from the measurement.
19. **Docs.**
    - **AGENTS.md:**
      - layout: the new files, and `worldgen/` as a directory;
      - commands: the new flags, `--poses`, the fly bench keys, `VOXEN_WORKERS`;
      - conventions: world height and top rule, `Arc<Chunk>` and `make_mut`, readiness, `load_epoch`, mesh ranges and `MAX_QUADS_PER_CHUNK`, the water flag bit, pass order and depth states, fog guarantee, f64 camera, the noise integer-lattice rule ("never `x * freq` on world floats"), worker count;
      - wgpu file list unchanged.
    - **README:** the feature line, controls (`-`/`=`, Tab) and flags.
    - **notes.md:** Phase 3 progress and bench numbers, decisions (§1), fast leaves, palette compression and cave culling as follow-ups, the Phase 5 roadmap line adjusted (basic water and fog are done), and the session log.
    - This doc: add a §16 "Implementation notes and deviations" table.
20. **Final pass.** `cargo fmt`, clippy, tests, the final release bench and screenshots, then hand off to the orchestrator.
    - Suggested commits: precision; noise; blocks and textures; mesh format; world `Arc`; terrain, caves and trees; atmosphere and water; worker pool; streamer; tooling; app; docs.

---

## 16. Implementation notes and deviations

Implemented 2026-10-14. Everything not listed here follows the sections above.

| Area | Design said | Implemented | Why |
|---|---|---|---|
| Generation radius | Generate columns with `dx² + dz² ≤ (R+1)²` | Generate the mesh disc (`≤ R²`) **dilated by one column** (every 8-neighbour of a meshed column); unload beyond R+3 unchanged | A Euclidean R+1 disc misses diagonal neighbours of edge columns (e.g. (−2,−2) at R = 3 needs (−3,−3), d² = 18 > 16), so those columns never became ready. Found by the settle test. Dilation reaches at most R+√2, leaving ≥ 1.5 columns of hysteresis (tested). |
| Empty chunks | `mesh_plan` → `Empty` at submit time | Resolved **inside the scan** via the new O(1) `World::faces_possible`; `mesh_plan` uses it too | Empty chunks (most of each column) would otherwise take candidate slots from real jobs in `select_nth`. |
| `set_radius` | `set_radius(r, world, sink)` | `set_radius(r)`; the unload sweep runs on the next `tick` | Same effect, no GPU/world access outside `tick`. |
| Mesh job panic | Column `Failed` | That **chunk** is marked `Done` (visible hole), logged at `error`; generation panics still mark the column `Failed` | Failing a loaded column needs neighbour-counter rollback; a chunk-level hole is just as visible. |
| `ready` queue | One `Vec<Done>` | `ready_columns` + `ready_meshes` | Different budgets and ordering. |
| Job | `Generate { gen: Arc<Generator> }` | `Generate { source: Arc<dyn ColumnSource> }` | Tests inject a fake generator through the pool. |
| `GeneratedColumn` | `chunks` + `data_summary` | `chunks` only | Nothing read the summary. |
| `MeshInput::from_neighbourhood` | Thin wrapper | Not added; workers call `Neighbourhood::to_mesh_input` | It was an unused alias. |
| `ColumnData` | 36×36 (margin 2) | **38×38 (margin 3)** plus a per-column `shore` = min height of the column and its 4 neighbours | Slope and shore of the margin-2 tree trunks need one more ring. |
| Cave roof | Ocean/beach columns: ceiling `h − 8` | Ceiling `shore − 8` wherever `shore ≤ SEA_LEVEL + 2` | A land column next to water could otherwise carve air beside the neighbour's water (a water wall). Now no cave voxel touches water, even across columns (tested). |
| Tree cave check | `(x, h, z)` and `(x, h+1, z)` | `(x, h, z)` only | Cave ceilings are ≤ h, so h+1 is never carved; saves a lattice evaluation per tree. |
| Height | `140·relief·peaks` | `115·relief·peaks + 70·mountain·ridged2(64 blocks, 3 oct)` with `mountain = inland·relief·max(peaks, 0)` (new `noise::ridged2`, `Layer::Ridge` appended) | Without ridges, mountains were smooth grassy domes with no slopes steep enough for stone. |
| Climate gains | Raw fBm | c, e ×1.5; w, t, hm ×1.6 | fBm of gradient noise rarely leaves ±0.6; the splines and biome thresholds expect about ±1. Tests pin the ocean fraction (15–60%) and a peak > 150. |
| Biomes | Beach if `h ≤ SEA_LEVEL + 2` | Also requires `c < 0` (coastal) | Low inland basins turned into sand patches far from any sea. |
| Surface | Mountains stone if slope > 2; SnowyPeaks stone if slope > 3; Snow top only | Slope ≥ 2 and ≥ 3; **two** snow layers | More rock on mountains; 1-block terrace sides above the snow line show snow, not stone. |
| Water tile | Base (38, 92, 196), alpha 170 | (30, 82, 200), alpha 180 | Linear-space blending over bright sand read lavender; still within the tested 150–190 range. |
| Quad uploads | Per-mesh `write_buffer`; StagingBelt only if `stream.apply` p99 > 1 ms | **StagingBelt** (4 MiB chunks, one upload encoder per frame, flushed by `ChunkStore::flush` and before any pool resize) | The trigger fired: apply p99 was 1.39 ms at R = 24 (0.2 ms with the belt), and per-write staging allocations showed as submit spikes. The app polls the device each frame so belt chunks are recycled. |
| `QUADS_PER_COLUMN_EST` | 6,000 initially, then measured × 1.5 | **4,500** | Measured 2,600–3,300 quads per loaded column. |
| Frame thread | Not specified | `qos.rs`: main thread `QOS_CLASS_USER_INTERACTIVE` on macOS (FFI, no crate) | Standard for a frame thread. It didn't change the paced numbers (see below). |
| Bench keys | §10.3 list | Adds `fly*.frame_cpu`, `frames_cpu_over_16_6`, `render_submit`, `gpu_wait`, `gpu_pass` (+ `gpu_pass_over_16_6`), `stream.schedule`, `stream.sweep`, `stale_dropped`, `gen.per_column_avg_ms`, `mem.quads_per_column`, `mem.total_bytes`; the R probe settles at the spawn pose | Needed to attribute frame time: see the bench results below. |
| Static `big` fog | Not specified | `fog_range(BIG_REGION_COLUMNS / 2 − 1)` = R 7 | The region's edges stay inside the fog. |
| `--poses` | `find_column` with an 8-block step | 16-block step; mountain/snowy use an `overlook` camera 120 blocks away above the terrain in between | Keeps `--poses` around 0.2 s; earlier poses stood inside slopes. |
| Phase 2 value noise | `value2`/`fbm2` stay | Archived to `archive/src/noise_value_phase2.rs` (logged) | Nothing uses them any more. |
| App | — | Logs `initial area streamed in N ms` once | Lets an agent verify the startup settle from the log. |
| Opaque draw order | "Can differ between runs; no coplanar faces, so pixels can't differ" | Opaque draws **sorted front to back** (stable, ties by position); `TranslucentDraw` became `SortedDraw` for both lists | Measured: about 1 run in 6 differed by one pixel (delta 1). Faces of different chunks meeting at an edge tie in depth, and `Greater` keeps whichever drew first, which followed mesh arrival order. Sorting makes the PNG byte-identical (8/8 runs at R12, 3/3 at R24) and helps early-z, for about 0.03 ms of CPU record at R = 24. |

**Bench results against §12.3** (release, M5 Pro, 16 workers; details in notes.md):
- Met:
  - `gen.per_column`: 0.72 ms avg, 1.25 ms p99;
  - mesh per chunk: 0.13 / 0.23 ms;
  - settle: R12 29–52 ms, R24 109–138 ms;
  - memory at R = 24: 330–375 MB;
  - static spawn: GPU 0.19 ms, record 0.06 ms; at R = 24 GPU 0.94 ms;
  - `hole_inside_fog_start_frames` = 0 everywhere; `lag_blocks` max 0 at 50 b/s, ≤ 7.1 at 200 b/s;
  - `stream.apply` max ≤ 0.51 ms;
  - worker utilisation 1–6%.
- Missed:
  - `fly*.frames_over_16_6` (R12: 1 and 3 of 1,200; R24: 1.8% and 5.1%);
  - frame p99 (12.6–19.6 ms);
  - `stream.tick` p99 (0.42–0.76 ms vs 0.3 ms).
- **First suspect, measured:** macOS DVFS under 60 Hz pacing.
  - Unpaced, the same R12 frames average 0.7–0.9 ms (p99 2.6 ms).
  - Paced, `render_submit` CPU time rises 6× and `gpu_pass` 4–10× over the hot figures.
  - `gpu_wait` p99 exceeds `gpu_pass` max by about 8 ms: GPU wake-up latency.
  - `frame_cpu` (what blocks a pipelined, vsynced game) never exceeds 16.6 ms in any run.
- Levers: cave culling or occlusion to cut GPU work at R = 24 (Phase 6), and the resettable scan cursor plus deferred chunk deallocation for `stream.tick`.

### 16.1 Review round 1 fixes (2026-10-14)

| Area | Before | Now | Why |
|---|---|---|---|
| Vertical window | `cam_cy = cam_block.y >> 5`, unclamped | Clamped to 0..8 (`StreamView::chunk_y`) | Above y ≈ 288 the window `|cy − cam_cy| ≤ 8` dropped chunk 0, above 352 the surface, above 512 everything; `is_settled`/`nearest_hole` used the same filter, so an empty world reported "settled". Test: settle at y 300/600/5000/−300. |
| In-flight cap | `2 × workers` | `max(8 × workers, 64)` | Work is refilled once per frame, so the cap limited throughput to `cap × fps` (workers 90% idle). At 600 b/s (Ctrl+Tab) R24 had holes in 774/900 frames and 294 blocks of lag; now 0 holes, lag ≤ 16 blocks, also with 2 or 4 workers. |
| Submission | `submit` per job, `notify_one` each | `submit_batch`: one lock, then one wake-up per job (or `notify_all`) | Woken workers fought the main thread for the board lock (schedule spikes to ~10 ms). |
| Column budget | 16 per frame | 64 per frame | Inserting a column is 8 `Arc` moves; at 16 it bounded the fill of a raised R. Jump 12 → 24 now fills in about 0.65 s (was 2.5 s). |
| Fog on R change | `set_atmosphere(fog_range(R))` at once | `follow_fog_end`: in at once; out only to the nearest unmeshed column in any direction (`Streamer::nearest_hole_all_around`) | `fog_range` is only safe for a meshed disc; the new ring showed through thin fog for ~0.4 s. |
| Refused upserts | Ignored | Counted in `StreamStats::rejected` (title, bench `*.rejected`, screenshot warning) | A pool at the device limit lost chunks silently. Retrying would fail every frame, so the chunk stays `Done`. |
| `pending` | Stale while no slot was free | The scan runs whenever not idle; only submission depends on free slots | The title showed old numbers when streaming was busiest. |
| Minimum R | 2 | 4 | `fog_range(2)` ends 16 blocks out: the spawn view was all sky. |
| Sky curve | `t = sqrt(y)` | `t = 1 − (1 − y)²` | `sqrt` has infinite slope at the horizon, which showed as a bright crease line. |
| Snow border | Hard `t_eff < −0.45` with 3-block jitter | Threshold dithered per block by ±0.1, and snowy grass keeps up to 60% of the woodland tree density, fading with cold | A straight snow wall met dense forest at the same altitude. |
| Bench | Fly 50/200 b/s along +X | Adds `fly600` (diagonal, Ctrl+Tab speed), `jump12_24.*` (fill time of a render-distance jump, `fog_out`, tick/frame_cpu), `*.rejected`; documents that `frame`/`frames_over_16_6` include a blocking GPU wait the game never does | The old runs stayed just under the cap on a 16-worker machine. Run with `VOXEN_WORKERS=2` to check a small machine. |

Not changed (logged in notes.md): render CPU and `sweep` cost beyond R = 32 (MDI is Phase 6; the sweep scans every loaded column, 0.5 ms at R = 24); rare 10–15 ms main-thread spikes (instrumented: no `flush` took over 3 ms; the spikes also hit pure-CPU culling, so they look like the main thread being descheduled, not our upload path); no underwater fog or tint.
