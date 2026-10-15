# Phase 2 design: chunks

Status: implemented (2026-10-14); deviations are listed in §16. Owner: lead engineer.
Scope: replace the fixed `World` with a chunked world, per-chunk meshing, a packed
GPU format, per-chunk GPU residency with runtime add/replace/remove, CPU frustum
culling, a 512×128×512 test world and headless bench tooling. Rendering must look
the same as Phase 1: per-face shading, nearest-filtered textures, sRGB, reversed-Z.

Everything below is decided. "Rejected" notes give the reason so later phases
don't reopen a choice without new data.

---

## 1. Decisions at a glance

| Area | Decision |
|---|---|
| Chunk shape | **Cubic 32³**. `CHUNK_BITS = 5`. Coordinate type `ChunkPos(IVec3)`. |
| Block storage | `enum ChunkData { Uniform(Block), Dense(Box<[Block; 32768]>) }`, index `x + z·32 + y·1024` (Y outermost). |
| World map | `FxHashMap<ChunkPos, Chunk>` (`rustc-hash = "2.1"`). |
| Mesher input | Owned, `Send` **padded 34³ snapshot** (`MeshInput`) that copies all 26 neighbours. |
| Missing neighbours | Air, except chunks below `WORLD_FLOOR_CHUNK_Y = 0`, which count as solid stone. |
| GPU format | **Vertex pulling** from a storage buffer of **16-byte quads** (4 B per vertex effective). Per-corner AO and light reserved. |
| Index buffer | One shared static `u32` buffer, pattern `4q + {0,1,2,0,2,3}`, sized for the worst-case chunk (98,304 quads). |
| Per-chunk origin | **Chunk slot table**: storage `array<vec4<i32>>` (`xyz` = chunk origin in blocks, `w` = first quad in the pool), indexed by `@builtin(instance_index)` via `first_instance = slot`. |
| GPU memory | **One pooled quad storage buffer** plus a CPU first-fit range allocator (`src/alloc.rs`). It grows by doubling and copying. |
| Precision | **Camera-relative rendering**: the uniform carries `cam_block: vec4<i32>`; the view matrix uses only the fractional eye position. |
| Culling | CPU frustum (5 planes, no far plane, p-vertex AABB test) plus **per-face-direction culling** (6 quad sub-ranges per chunk). |
| Threading | Synchronous at runtime. Initial generation and meshing fan out with `std::thread::scope` (`src/parallel.rs`). The mesher is a pure function of a `MeshInput`, ready for Phase 3 workers. |
| Test world | Chunks x,z ∈ −8..8 and y ∈ 0..4, i.e. blocks x,z ∈ [−256, 256) and y ∈ [0, 128). In-code value-noise fBm heightmap. |
| Tooling | `--screenshot <path> [--cam x,y,z,yaw,pitch] [--scene big\|phase1]` and `--bench [--frames N]`. Latency and throughput modes, plus pass-level GPU timestamps. |

---

## 2. Chunk size: why 32³

- **Chunk counts.** 512 chunks cover the 512×128×512 world, against 8,192 at 16³. Per-chunk draws, frustum tests and bookkeeping stay cheap without Sodium-style render regions.
- **Phase 6 binary meshing.** A padded axis is 32 + 2 = 34 bits, which fits one `u64` column mask (TanTan's scheme). 16³ would waste about 70% of each mask.
  - 30 + 2 = 32 would fit a `u32`, but it breaks power-of-two coordinate math. 62³ (cgerikj) has the same problem.
- **Vertex packing.** Positions within a chunk fit in 5 bits per axis. The far corner (= 32) is never stored: it is derived as `min + size`.
- **Remesh cost.** About 32k voxels per remesh. That is fine now with face culling (≲1 ms release target per dense chunk) and becomes ~0.1 ms with binary meshing.
- **Cubic, not columns.** Cubic chunks keep vertical streaming, empty-sky skipping and solid-underground skipping available. Columns lose all three.
- `CHUNK_SIZE` is a single const. Changing it is an experiment, not a rewrite, as long as `CHUNK_SIZE - 1` fits 5 bits.

**Rejected:**
- 16³: too many chunks and draws, and it wastes the u64 masks.
- 16×H×16 columns: poor vertical culling and streaming.
- 62³: not a power of two, and remeshes are large.

---

## 3. Module layout

New and changed files. Game logic stays wgpu-free; wgpu is only used in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `app.rs`, `headless.rs` and `bench.rs`.

| File | Status | Purpose |
|---|---|---|
| `src/main.rs` | changed | Calls `cli::parse` and dispatches to `app::run`, `headless::screenshot` or `bench::run`. |
| `src/cli.rs` | **new** | Pure argument parsing into `Command` (unit tested). |
| `src/chunk.rs` | **new** | Size constants, `ChunkPos`, coordinate helpers, `Chunk`/`ChunkData`, local indexing. |
| `src/world.rs` | rewritten | `World` = map of chunks, block get/set across chunks, dirty-chunk computation, `mesh_input()` snapshotting. |
| `src/noise.rs` | **new** | `hash32` (the existing lowbias32), 2D value noise, fBm. Shared with `texture.rs` and produces identical texture output. |
| `src/worldgen.rs` | **new** | `surface_height(x, z)`, `generate_chunk(pos) -> Chunk`, `big_world()`, `phase1_scene()`, spawn camera pose. |
| `src/mesh.rs` | rewritten | `Quad` packing, `MeshInput`, `ChunkMesh`, `mesh_chunk()`, `QUAD_INDEX_PATTERN`. |
| `src/frustum.rs` | **new** | `Frustum` plane extraction, AABB test and face-direction mask (pure, unit tested). |
| `src/alloc.rs` | **new** | `RangeAllocator`, a first-fit free list with coalescing (pure, unit tested). |
| `src/parallel.rs` | **new** | `par_map`, an order-preserving scoped-thread map (unit tested). |
| `src/chunk_store.rs` | **new** | GPU residency: quad pool, slot table, shared index buffer, bind group, `upsert`/`remove`/draw list. |
| `src/renderer.rs` | changed | Pipeline and pass. Takes `&Camera` and returns `FrameInfo`. Optional timestamp writes. `device_descriptor()` helper. |
| `src/shader.wgsl` | rewritten | Vertex pulling and decoding. The fragment stage is unchanged apart from inputs. |
| `src/camera.rs` | changed | `Camera::relative_view_proj(aspect) -> (Mat4, IVec3)` and `CamPose`. |
| `src/headless.rs` | changed | `Gpu` setup helper, `OffscreenTarget` (render + readback), `screenshot(path, pose, scene)`. |
| `src/bench.rs` | **new** | The `--bench` implementation. |
| `src/block.rs` | changed | `Face` gets `#[repr(u8)]`, `index()` and `from_index()`. |
| `src/app.rs` | changed | Builds the big world in parallel and uploads per chunk. Title shows visible/total chunks. |
| `Cargo.toml` | changed | Adds `rustc-hash = "2.1"`. No other new dependencies. |

**Archive.** No file becomes obsolete: `world.rs` and `mesh.rs` are rewritten in place and git keeps the Phase 1 versions. If an implementer keeps a scratch or experimental file, it goes to `archive/` with a log line rather than being deleted.

---

## 4. Coordinates and storage (`src/chunk.rs`)

```rust
pub const CHUNK_BITS: u32 = 5;
pub const CHUNK_SIZE: i32 = 1 << CHUNK_BITS;            // 32
pub const CHUNK_MASK: i32 = CHUNK_SIZE - 1;             // 31
pub const CHUNK_VOLUME: usize = 1 << (3 * CHUNK_BITS);  // 32768

/// Chunk coordinate: world block = chunk * 32 + local.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct ChunkPos(pub IVec3);

impl ChunkPos {
    pub fn of_block(world: IVec3) -> Self;       // world >> 5 (arithmetic shift == div_euclid(32))
    pub fn origin(self) -> IVec3;                // self.0 << 5
    pub fn offset(self, d: IVec3) -> Self;
}
pub fn local_of(world: IVec3) -> UVec3;          // (world & 31).as_uvec3()  (== rem_euclid(32))
pub fn split(world: IVec3) -> (ChunkPos, UVec3);
pub fn join(chunk: ChunkPos, local: UVec3) -> IVec3;
pub const fn local_index(l: UVec3) -> usize;     // x | z<<5 | y<<10, debug_assert each < 32

pub enum ChunkData { Uniform(Block), Dense(Box<[Block; CHUNK_VOLUME]>) }
pub struct Chunk { data: ChunkData, version: u32 }
impl Chunk {
    pub fn uniform(b: Block) -> Self;
    pub fn get(&self, l: UVec3) -> Block;
    pub fn set(&mut self, l: UVec3, b: Block);   // promotes Uniform -> Dense if b differs; bumps version
    pub fn compact(&mut self);                   // Dense -> Uniform when every voxel is equal
    pub fn uniform_block(&self) -> Option<Block>;
    pub fn as_dense(&self) -> Option<&[Block; CHUNK_VOLUME]>;
    pub fn version(&self) -> u32;
}
```

- **Allocating dense storage.** Build it with `vec![b; CHUNK_VOLUME].into_boxed_slice().try_into().unwrap()`, never `Box::new([..])`, which can overflow the stack in debug builds.
- **Float to block.** Positions convert with `pos.floor().as_ivec3()`, never `as i32`. Document this next to `split`.
- **Version.** `version` is bumped on every `set`. Meshes carry the version they were built from, so Phase 3 workers can discard stale results. *Superseded in review: replaced by a world-wide epoch; see §16.*

**Index order:** Y outermost, then Z, then X. This matches Minecraft scaled to 32.
- Horizontal slices are contiguous, which helps generation and the Phase 5 top-down skylight pass.
- The mesher works on its own padded copy, so storage order doesn't constrain meshing.

**Palette compression:** deferred to Phase 3/5, for saved and streamed chunks only. `Uniform` already covers the dominant cases (sky air and deep stone).

---

## 5. World (`src/world.rs`)

```rust
/// Chunks below this Y are treated as solid stone when meshing, so the
/// world's underside (never visible) produces no faces.
pub const WORLD_FLOOR_CHUNK_Y: i32 = 0;

pub struct World { chunks: FxHashMap<ChunkPos, Chunk> }
impl World {
    pub fn new() -> Self;
    pub fn insert_chunk(&mut self, pos: ChunkPos, chunk: Chunk) -> Option<Chunk>;
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Chunk>;
    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk>;
    pub fn chunks(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)>;
    pub fn len(&self) -> usize;
    pub fn get_block(&self, p: IVec3) -> Block;              // missing chunk -> Air
    /// Sets a block (creating an Air chunk if absent) and returns every chunk
    /// whose mesh input contains this voxel: the owner plus 0..=7 neighbours
    /// (one per axis where local is 0 or 31, and their combinations).
    pub fn set_block(&mut self, p: IVec3, b: Block) -> DirtyChunks;  // DirtyChunks = SmallVec-free fixed [ChunkPos; 8] + len
    /// Owned padded snapshot for meshing; None when the chunk can't have faces
    /// (absent, all air, or uniform-opaque with 6 uniform-opaque face neighbours).
    pub fn mesh_input(&self, pos: ChunkPos) -> Option<MeshInput>;
}
```

**Dirtying follows the snapshot, not face adjacency.**
- The snapshot includes edge and corner neighbours because Phase 5 AO needs them, so a corner voxel dirties 8 chunks in total (the owner plus 7 neighbours).
- Phase 2 only needs the 3 face-adjacent ones, but the extra remeshes are cheap. Keeping the rule the same now avoids AO bugs later.

**`mesh_input` algorithm:**
1. Fetch the 27 chunk references once, into `[Option<&Chunk>; 27]` indexed by `(dx+1) + (dz+1)*3 + (dy+1)*9`.
2. Fill the 32³ centre. For a `Dense` chunk, copy row by row (`copy_from_slice` of 32 blocks into the padded row). For `Uniform`, fill.
3. Fill the 6,536 border cells. For each padded coordinate `p ∈ 0..34`, the axis offset is `d = -1 if p == 0, +1 if p == 33, else 0` and the local coordinate is `(p - 1).rem_euclid(32)`. Read from the selected neighbour.
4. A missing neighbour yields `Block::Stone` if `neighbour.y < WORLD_FLOOR_CHUNK_Y`, otherwise `Block::Air`.
5. The snapshot also records `pos` and the centre chunk's `version`.

**Missing-neighbour policy:**
- **Phase 2:** an absent neighbour is air, so the world's outer side walls render. That is correct and expected.
- **Phase 3:** a chunk is meshed only once all 26 neighbours are generated. Record this in `notes.md` as a decision.

---

## 6. Terrain (`src/noise.rs`, `src/worldgen.rs`)

### `noise.rs`
```rust
pub fn hash32(x: u32, y: u32, seed: u32) -> u32;     // exact lowbias32 from texture.rs (moved here)
pub fn value2(x: f32, z: f32, seed: u32) -> f32;     // lattice hash in [-1,1], quintic fade, bilinear
pub fn fbm2(x: f32, z: f32, octaves: u32, seed: u32) -> f32; // lacunarity 2, gain 0.5, normalised to ~[-1,1]
```
- `texture.rs`'s `noise()` becomes `(hash32(x,y,seed) >> 8) as f32 / 2^24`. The formula is identical, so textures don't change.
- Lattice coordinates are signed: cast `i32` to `u32` with `as` before hashing, so negative coordinates are valid and deterministic.

### `worldgen.rs`
```rust
pub const SEED: u32 = 0x5EED_0002;
pub const SEA_LEVEL: i32 = 52;   // no water yet; columns at/below SEA_LEVEL+2 become sand
pub fn surface_height(x: i32, z: i32) -> i32 {
    let (fx, fz) = (x as f32, z as f32);
    let continent = fbm2(fx / 320.0, fz / 320.0, 4, SEED);          // broad shape
    let hills     = fbm2(fx / 96.0,  fz / 96.0,  4, SEED ^ 1);      // rolling hills
    let detail    = value2(fx / 24.0, fz / 24.0, SEED ^ 2);         // small bumps
    let amp = 0.5 + 0.5 * continent.clamp(-1.0, 1.0);               // hills stronger inland
    ((58.0 + 26.0 * continent + 16.0 * hills * amp + 3.0 * detail).round() as i32).clamp(4, 120)
}
pub fn column_block(y: i32, h: i32) -> Block;  // y>h Air; beach (h<=SEA_LEVEL+2): sand top + 3 sand; else grass top, 3 dirt; stone below
pub fn generate_chunk(pos: ChunkPos) -> Chunk; // fills via column_block, then compact()
pub fn big_world() -> World;                   // chunks x,z in -8..8, y in 0..4, via par_map
pub fn phase1_scene() -> World;                // the exact Phase 1 48x24x48 formula, written into chunks
pub fn spawn_pose() -> CamPose;                // (-160, surface_height(-160,-160)+24, -160), yaw 45°, pitch -20°
```
- Precompute `surface_height` once per column for each `generate_chunk` call (a 32×32 array). Recomputing it for each of the 4 vertical chunks is acceptable, since generation is not the bottleneck.
- The parameters are tuned by screenshot. If the landscape looks flat or noisy, adjust the amplitudes, but keep the result inside [4, 120] and leave at least one beach and one hilly region visible from spawn.

---

## 7. Meshing (`src/mesh.rs`)

### Input
```rust
pub const PADDED: usize = 34;
pub const PADDED_VOLUME: usize = PADDED * PADDED * PADDED; // 39,304
/// Owned, immutable, Send: Phase 3 workers mesh this with no locks.
pub struct MeshInput { pub pos: ChunkPos, pub version: u32, pub blocks: Box<[Block; PADDED_VOLUME]> }
pub const fn padded_index(x: usize, y: usize, z: usize) -> usize; // x + z*34 + y*1156 (padded coords 0..34)
```

### Packed quad: 16 bytes, `#[repr(C)] struct Quad([u32; 4])`, Pod

| word | bits | field | Phase 2 value |
|---|---|---|---|
| w0 | 0–4 | x: minimum block x within the chunk (0..31) | |
| w0 | 5–9 | y | |
| w0 | 10–14 | z | |
| w0 | 15–19 | w − 1: extent along the face's **u axis** | 0 |
| w0 | 20–24 | h − 1: extent along the face's **v axis** | 0 |
| w0 | 25–27 | face 0..5 (`Face` enum order: +X −X +Y −Y +Z −Z) | |
| w0 | 28 | flip: rotates the triangulation diagonal (AO anisotropy fix; used since Phase 5a) | 0 |
| w0 | 29–31 | y bits 5–7 for LOD tiles (y 0..255); 0 in chunk quads. Phase 6a: the LOD level lives in the slot (`origin.y = −level`), see `phase6a-performance.md` §3.1 | 0 |
| w1 | 0–15 | texture array layer | `Tex as u32` |
| w1 | 16 | `FLAG_LOWERED_TOP` (Phase 3: water surface) | 0 |
| w1 | 17 | `FLAG_EMISSIVE` (Phase 5a: face of a light-emitting block; Phase 6b: the shader multiplies it by `hdr::EMISSIVE_GAIN` into HDR, so it blooms) | 0 |
| w1 | 18 + 3k .. 20 + 3k | Phase 5b: corner k water depth 0-7 (water quads only; `docs/design/phase5b-persistence-water.md` §11.3) | 0 |
| w1 | 30–31 | reserved | 0 |
| w2 | 0–7 | AO, 2 bits × 4 corners in `Face::corners()` order (BL, BR, TR, TL); 3 = unoccluded | `0xFF` |
| w2 | 8 + 4k .. 9 + 4k | Phase 5a: corner k sky-light fraction (`sky_sum & 3`, quarter levels) | 0 |
| w2 | 10 + 4k .. 11 + 4k | Phase 5a: corner k block-light fraction (`block_sum & 3`) | 0 |
| w2 | 24–31 | reserved | 0 |
| w3 | 0–31 | light, 8 bits × 4 corners (same order), each `sky << 4 \| block`: the integer part of the 4-sample smooth-light sum / 4 (Phase 5a) | `0xF0F0_F0F0` |

Phase 5a (`docs/design/phase5a-lighting.md` §8.5): `QuadDesc` carries `sky: [u8; 4]` and `block: [u8; 4]` in quarter levels (0..=60) instead of `light`; the shader rebuilds `level = (hi·4 + frac) / 4`.

**Face u/v axes.** These are chosen so that `Face::corners()` BL→BR runs along u and BL→TL runs along v.
- X faces: u = Z, v = Y.
- Y faces: u = X, v = Z.
- Z faces: u = X, v = Y.
- `size3` (the merged box extent) is `(1, h, w)` for X faces, `(w, 1, h)` for Y faces and `(w, h, 1)` for Z faces.
- A corner's position is `min + unit_corner * size3`. Unit corners are 0 or 1 on each axis, so scaling gives the merged box's face directly.
- Greedy quads (Phase 6) therefore need **no format change**. A unit test checks the BL→BR / BL→TL axes against `Face::corners()`.

**Size.** 16 B per quad, i.e. 4 B per vertex. Phase 1 used 4 × 28 B vertices plus 6 × 4 B indices = 136 B per face, so this is **8.5× smaller**. The shared index buffer is a fixed 2.36 MB.

```rust
pub struct QuadDesc { pub pos: UVec3, pub w: u32, pub h: u32, pub face: Face, pub flip: bool,
                      pub layer: u32, pub ao: [u8; 4], pub light: [u8; 4] }
impl Quad { pub fn pack(d: &QuadDesc) -> Quad; pub fn unpack(self) -> QuadDesc; } // debug_assert ranges; roundtrip test
```

### Output
```rust
pub const MAX_QUADS_PER_CHUNK: u32 = (CHUNK_VOLUME as u32 / 2) * 6; // 98,304 (3D checkerboard)
pub struct ChunkMesh {
    pub pos: ChunkPos,
    pub version: u32,
    pub quads: Vec<Quad>,          // sorted by face
    pub face_ranges: [u32; 7],     // quads of face f are quads[face_ranges[f]..face_ranges[f+1]]
}
pub struct MeshScratch { per_face: [Vec<Quad>; 6] }  // reused between calls to avoid allocs
pub fn mesh_chunk(input: &MeshInput, scratch: &mut MeshScratch) -> ChunkMesh;
```

### Algorithm (Phase 2: per-face culling, no merging)
1. Precompute the padded index deltas per face: ±1, ±34, ±1156.
2. Loop `y`, then `z`, then `x` over 0..32. Read `b = blocks[padded_index(x+1, y+1, z+1)]` and skip it if it is air.
3. For each face, `n = blocks[i + delta[f]]`. If `n.is_opaque()`, the face is hidden. Otherwise push a `Quad::pack(...)` with Phase 2 constants into `scratch.per_face[f]`.
4. Concatenate the 6 vectors into `quads` and record `face_ranges`.

- The culling predicate lives in one function, `fn face_visible(block, neighbour) -> bool`. Phase 5 changes it for translucent blocks such as water and glass, and adds a second translucent quad range.
- Phase 6 replaces step 2–4 with binary greedy meshing over the same `MeshInput`. It builds u64 column masks directly from the padded array, and merging must compare layer, AO and light.

---

## 8. GPU residency (`src/chunk_store.rs`) and the allocator (`src/alloc.rs`)

### `RangeAllocator` (pure, in quad units)
```rust
pub struct RangeAllocator { capacity: u32, free: Vec<Range<u32>> } // sorted, coalesced, non-overlapping
impl RangeAllocator {
    pub fn new(capacity: u32) -> Self;
    pub fn alloc(&mut self, len: u32) -> Option<Range<u32>>;  // first fit
    pub fn free(&mut self, r: Range<u32>);                     // insert + coalesce with neighbours; debug_assert no double free
    pub fn grow(&mut self, new_capacity: u32);                 // extends/adds the tail free range
    pub fn used(&self) -> u32; pub fn capacity(&self) -> u32;
}
```
The same type with capacity counted in slots, or a plain `Vec<u32>` free stack, manages slot indices. Use the simple free stack for slots.

### `ChunkStore`
```rust
struct Resident { pos: ChunkPos, version: u32, slot: u32, quads: Range<u32>, face_ranges: [u32; 7] }
pub struct ChunkStore {
    quad_buf: wgpu::Buffer,      // STORAGE | COPY_DST | COPY_SRC, initial 16 MiB = 1,048,576 quads
    quad_alloc: RangeAllocator,
    slot_buf: wgpu::Buffer,      // STORAGE | COPY_DST | COPY_SRC, vec4<i32> per slot, initial 4096 slots (64 KiB)
    free_slots: Vec<u32>, slot_capacity: u32, next_slot: u32,
    index_buf: wgpu::Buffer,     // INDEX, u32, MAX_QUADS_PER_CHUNK*6 indices, written once
    bind_group: wgpu::BindGroup, // group 0: camera uniform (b0), quads (b1), slots (b2); rebuilt on growth
    resident: Vec<Resident>, by_pos: FxHashMap<ChunkPos, usize>,  // dense vec for cache-friendly culling; swap_remove + fix index
}
impl ChunkStore {
    /// Inserts or replaces a chunk's mesh. Empty mesh == remove. Ignores a mesh
    /// older than the resident version (stale worker result). Returns false if ignored.
    pub fn upsert(&mut self, device, queue, mesh: &ChunkMesh) -> bool;
    pub fn remove(&mut self, pos: ChunkPos) -> bool;
    pub fn len(&self) -> usize; pub fn quad_count(&self) -> u64; pub fn gpu_bytes(&self) -> u64;
    /// Appends draws for visible chunks; adjacent visible face ranges are merged into one draw.
    pub fn collect_draws(&self, frustum: &Frustum, cam_block: IVec3, cam_frac: Vec3, out: &mut Vec<Draw>);
}
pub struct Draw { pub indices: Range<u32>, pub slot: u32 }  // draw_indexed(indices, 0, slot..slot+1)
```

**Upsert:**
1. `quads.len() > 0` is guaranteed by the caller; an empty mesh routes to `remove`.
2. Allocate a range. If that fails, `grow`.
3. `queue.write_buffer(quad_buf, range.start * 16, bytes)`.
4. Allocate a slot, or reuse the resident's existing slot, and write `[origin.x, origin.y, origin.z, range.start as i32]` into it.
5. Free the old range, if there was one.

**Why reusing ranges is safe:** `write_buffer` data lands at the start of the next `submit`, after all earlier submissions in queue order. Draws already submitted keep reading the old contents, and this frame's draws no longer reference the old range.

**Growth:**
1. Create a new buffer at `max(2 × old, needed)`, capped at `device.limits().max_storage_buffer_binding_size`.
2. Copy the old buffer into it with `copy_buffer_to_buffer` in a dedicated encoder, then `queue.submit`. Pending `write_buffer`s to the old buffer flush before the copy, so the order is correct.
3. Rebuild the bind group.
4. Above the cap, log an error and skip the chunk. Phase 6 will add multi-page pools.
5. Slots grow the same way.

**Device limits:** `renderer::device_descriptor(adapter, timestamps)` requests `max_storage_buffer_binding_size` and `max_buffer_size` from `adapter.limits()`. Optional features are requested only as `adapter.features() & wanted` (TIMESTAMP_QUERY when `timestamps`). No other features are needed.

**Draw indices.** Within a chunk, face range `[a, b)` maps to indices `6a..6b`. The shared index buffer holds `4q + {0,1,2,0,2,3}`, so `vertex_index >> 2` is the quad index *within the chunk*. The shader adds `slot.w`, so the draw uses `base_vertex = 0`.
- This deliberately doesn't rely on `base_vertex` semantics. The same draw maps 1:1 onto `DrawIndexedIndirectArgs { first_instance: slot, base_vertex: 0 }` for Phase 6 multi-draw-indirect and GPU culling.
- Metal's `instance_id` includes the base instance, and so does WGSL `instance_index`, so the slot arrives correctly. The screenshot checks in §12 verify this.

**Rejected:**
- Immediates (push constants) for the origin: they work on Metal, but would need a second code path for indirect draws.
- Per-chunk vertex buffers: allocation churn while streaming, a bind per draw, and no route to MDI.
- `vi / 6` non-indexed draws: lose post-transform vertex reuse (6 vertex-shader invocations per quad instead of 4).

---

## 9. Shader (`src/shader.wgsl`)

```wgsl
struct Camera { view_proj: mat4x4<f32>, cam_block: vec4<i32> };   // 80 bytes; Rust: #[repr(C)] CameraUniform Pod
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> quads: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> chunks: array<vec4<i32>>;  // xyz origin (blocks), w first quad
@group(1) @binding(0) var block_textures: texture_2d_array<f32>;
@group(1) @binding(1) var block_sampler: sampler;

const CORNERS = array<vec3<f32>, 24>(/* Face::corners() for faces 0..5, in order */);
const UVS = array<vec2<f32>, 4>(vec2(0.,1.), vec2(1.,1.), vec2(1.,0.), vec2(0.,0.));
const SHADE = array<f32, 6>(0.6, 0.6, 1.0, 0.5, 0.8, 0.8);

@vertex fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> VertexOut {
  let c = chunks[slot];
  let q = quads[u32(c.w) + (vi >> 2u)];
  let p = vec3<u32>(extractBits(q.x,0u,5u), extractBits(q.x,5u,5u), extractBits(q.x,10u,5u));
  let w = f32(extractBits(q.x,15u,5u) + 1u);  let h = f32(extractBits(q.x,20u,5u) + 1u);
  let face = extractBits(q.x,25u,3u);         let flip = extractBits(q.x,28u,1u);
  let corner = ((vi & 3u) + flip) & 3u;        // rotating keeps CCW winding, moves the diagonal
  let size = select(select(vec3(w,h,1.), vec3(w,1.,h), face < 4u), vec3(1.,h,w), face < 2u);
  let local = vec3<f32>(p) + CORNERS[face*4u + corner] * size;
  let rel = vec3<f32>(c.xyz - camera.cam_block.xyz) + local;   // integer subtract first: precision far from origin
  out.clip = camera.view_proj * vec4(rel, 1.0);
  out.uv = UVS[corner] * vec2(w, h);           // sampler is Repeat already
  out.layer = extractBits(q.y, 0u, 16u);
  let ao = extractBits(q.z, corner*2u, 2u);    let sky = extractBits(q.w, corner*8u + 4u, 4u);
  out.shade = SHADE[face] * ao_factor(ao) * light_factor(sky);  // both == 1.0 for Phase 2 values
}
```
- `ao_factor(3) = 1.0` and `light_factor(15) = 1.0`. Phase 2 output is therefore **identical** to Phase 1; Phase 5 fills in the real curves.
- The fragment shader is unchanged.
- If naga rejects dynamic indexing of a `const` array, declare the tables as `var<private>` instead. Don't use `switch` chains.
- Group 0 is visible to `VERTEX` only (uniform plus 2 read-only storage buffers). Group 1 is unchanged.

---

## 10. Camera, frustum and face culling

### Camera
```rust
pub struct CamPose { pub pos: Vec3, pub yaw_deg: f32, pub pitch_deg: f32 }
impl Camera {
    pub fn from_pose(p: CamPose) -> Self;
    /// View-projection with the eye at fract(pos), plus the integer block the
    /// eye sits in. Shader positions are relative to that block, so precision
    /// doesn't degrade far from the origin.
    pub fn relative_view_proj(&self, aspect: f32) -> (Mat4, IVec3);
}
```
`view_proj` stays, for tests. `Camera::pos` remains `Vec3`; making it f64 or block+fraction is Phase 3's job, noted in `notes.md`.

### Frustum (`src/frustum.rs`)
```rust
pub struct Frustum { planes: [Vec4; 5] }   // left, right, bottom, top, near; inside if n·p + d >= 0
impl Frustum {
    pub fn from_view_proj(m: Mat4) -> Self;
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool;   // p-vertex test, conservative
}
/// Bit f set => faces of direction f can be front-facing for a camera at `cam`
/// relative to a box [min,max]. +a visible iff cam.a > min.a; -a iff cam.a < max.a.
pub fn visible_face_mask(cam: Vec3, min: Vec3, max: Vec3) -> u8;
```
- Planes use Gribb/Hartmann extraction with `m.row(i)`: L = r3+r0, R = r3−r0, B = r3+r1, T = r3−r1, Near = r3−r2 (reversed-Z, DirectX 0..1).
- **No far plane.** For an infinite reversed-Z projection, r2 = (0,0,0,near)·V is degenerate, and normalising it gives NaN.
- Planes are normalised by `|n|`, guarded by the absent far plane.

**Culling pass, per frame:**
1. Use the relative `view_proj`.
2. Each chunk's AABB is `(origin − cam_block)` to `+32`, as f32.
3. The camera point for the face mask is `pos − cam_block` (i.e. `fract`).
4. Draws are not sorted: Apple TBDR hidden-surface removal makes front-to-back ordering a near no-op. Revisit with GPU culling in Phase 6.

---

## 11. Renderer, app and CLI

**`Renderer::render`:**
```rust
pub fn render(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder,
              target: &wgpu::TextureView, camera: &Camera,
              timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>) -> FrameInfo;
pub struct FrameInfo { pub visible_chunks: u32, pub draw_calls: u32, pub quads: u64, pub cull_time: Duration }
```
- The draw list is a `Vec<Draw>` reused across frames.
- Per frame:
  1. Bind the pipeline, group 0 and group 1, plus the index buffer, once.
  2. Issue one `draw_indexed` per draw.
- The renderer owns the `ChunkStore`, and the wgpu-facing API forwards to it: `renderer.upsert_chunk(device, queue, &mesh)` and `renderer.remove_chunk(pos)`.

**Shared loader** (`worldgen` + `mesh`, wgpu-free), used by app, screenshot and bench:
```rust
pub fn build_meshes(world: &World) -> (Vec<ChunkMesh>, MeshStats);   // par_map over chunk positions; per-chunk timing
```
It lives in `mesh.rs` and uses `parallel::par_map` with one `MeshScratch` per call. Making the scratch thread-local is optional; allocation cost is small next to the meshing itself.

**`par_map`:**
```rust
pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R>;
```
It splits the slice into `available_parallelism()` contiguous blocks using `std::thread::scope` and preserves order. It is not a runtime pool; Phase 3 replaces it with a persistent prioritised worker pool.

**App:**
- Startup: `big_world()`, then `build_meshes`, then upsert all, logging the times.
- The spawn camera is `worldgen::spawn_pose()`.
- Title: `voxen | 144 fps (6.9 ms) | chunks 212/512 | x y z`.
- Fly controls are unchanged. Raise the speed to 20 (sprint ×3) because the world is 10× bigger.

**CLI** (`src/cli.rs`, pure, tested):
```
voxen                                   play
voxen --screenshot <path> [--cam x,y,z,yaw_deg,pitch_deg] [--scene big|phase1]
voxen --bench [--frames N] [--scene big|phase1]
```
```rust
pub enum Scene { Big, Phase1 }
pub enum Command { Play, Screenshot { path: String, cam: Option<CamPose>, scene: Scene }, Bench { frames: u32, scene: Scene } }
pub fn parse(args: &[String]) -> anyhow::Result<Command>;
```
- `--frames` defaults to 300.
- Unknown flags are an error that prints usage.
- A screenshot without `--cam` uses the scene's default pose. For `phase1` that is the Phase 1 `default_camera` pose.
- Screenshots are 1280×720; the bench renders at 1920×1080.

---

## 12. Bench (`src/bench.rs`)

The bench renders offscreen into an `Rgba8UnormSrgb` target at 1920×1080, so there is no surface and no vsync. Numbers are only valid from a `--release` build; the bench prints a warning when `cfg!(debug_assertions)`.

**Output.** Plain `key: value` lines in this order, then a final line `BENCH_JSON {...}` with the same data, so scripts and the notes can diff runs.

1. **Environment:** adapter name, backend, resolution, timestamp support (yes/no), threads.
2. **World:** generation wall time, chunks total / uniform-air / uniform-solid / dense.
3. **Meshing:**
   - wall time;
   - summed per-chunk CPU time, with per-chunk avg and p99;
   - meshed chunks;
   - quads, vertices (4q), indices (6q);
   - GPU bytes: quads 16q + slot table + index buffer;
   - the "Phase-1 format equivalent" bytes (136q) for comparison.
4. **Upload:** time to upsert all chunks.
5. **For each fixed camera**, using a fresh query set:
   - Warm-up: 30 frames, discarded.
   - **Latency mode, N frames:** encode, submit, then `device.poll(PollType::Wait { submission_index: Some(idx), timeout: None })`. Report avg/p50/p99 of:
     - CPU record time (cull + encode);
     - full frame time;
     - GPU pass time, when supported. Pass-level `timestamp_writes` at indices 2i and 2i+1 are resolved after the run into a `QUERY_RESOLVE|COPY_SRC` buffer, copied to `MAP_READ`, and scaled by `queue.get_timestamp_period()`. Samples that are zero or non-monotonic are dropped. When unsupported, print `gpu: n/a`.
   - Also report visible chunks, draw calls and drawn quads.
   - **Throughput mode, N frames:** submit back to back, keeping at most 2 in flight by waiting on the submission index from frame i−2. Report ms per frame.
6. **Edit/remesh test:** 200 deterministic single-block edits near the surface (positions from `hash32`; alternately place stone above the surface and remove the surface block).
   - Each edit runs `set_block`, then `mesh_input` + `mesh_chunk` + `upsert` for every dirty chunk.
   - Report avg/p99 per edit and the average number of dirty chunks.
   - This exercises runtime replace and remove.

**Fixed cameras** (`pub const BENCH_CAMERAS: [(&str, CamPose); 4]`, shared with the screenshot checks). `h(x, z)` means `surface_height`.

| name | pose | stresses |
|---|---|---|
| `spawn` | `spawn_pose()` | typical view |
| `horizon` | (−250, h(−250,0)+6, 0), yaw 0°, pitch −5° | longest view along the world's long axis; worst case for draws and quads |
| `down` | (0, 220, 0), yaw 0°, pitch −89° | wide top-down view, top faces |
| `buried` (named `underground` in the original plan) | (0, 20, 0), yaw 30°, pitch 0° | inside solid stone with no caves: nothing near is visible, so it measures the frame's floor cost. See §16. |

---

## 13. Test plan

### Unit tests (`cargo test`), all pure

**`chunk.rs`:**
- −1 → (chunk −1, local 31); −32 → (−1, 0); −33 → (−2, 31); 31 → (0, 31); 32 → (1, 0).
- Shift and mask agree with `div_euclid`/`rem_euclid` for every value in −100..100 on all axes.
- `join(split(p)) == p`.
- `local_index` is a bijection on 0..32³.
- `Uniform` is promoted to `Dense` on set; `compact` collapses back.
- `version` increments on `set`.

**`world.rs`:**
- `get_block`/`set_block` across negative chunk boundaries.
- Dirty sets: interior voxel → 1; face voxel (local x = 0) → 2, including chunk x−1; edge → 4; corner (0,0,0) → 8, all distinct.
- `mesh_input` copies a neighbour's border voxel into the correct padded cell for each of the 26 directions, using one marker block per direction.
- Below-floor padding is stone and other missing padding is air.
- `mesh_input` returns `None` for an all-air chunk and for a buried uniform-stone chunk.

**`mesh.rs`:**
- `Quad` pack/unpack roundtrip at the field extremes.
- A single block in an empty chunk gives 6 quads, one per face range.
- Two adjacent blocks give 10 quads.
- **Border culling:** a stone block at local x = 31 in chunk A, with stone at x = 0 in neighbour B, emits no +X face. Remove B's block and the +X face appears. Repeat for a chunk at negative coordinates (A = (−1,0,0), B = (0,0,0)) and along Y and Z.
- A world-floor block at y = 0 emits no −Y face.
- `face_ranges` are monotonic and match each quad's face bits.
- A 3D checkerboard gives exactly `MAX_QUADS_PER_CHUNK` quads.
- The u/v-axis convention matches `Face::corners()`: BL→BR is along u and BL→TL along v.
- A CPU decoder that mirrors the shader's corner/size logic reproduces the Phase 1 corner positions for w = h = 1. This guards the WGSL table.

**`frustum.rs`:**
- A point 1e6 ahead is inside (no far plane).
- A point behind the camera is outside.
- Boxes fully left, right, above and below are outside.
- A box straddling a plane is inside.
- A box containing the eye is inside.
- No plane component is NaN.
- 90° yaw rotation swaps which boxes are visible.
- Built from `Camera::relative_view_proj`, so the matrix convention is covered too.
- `visible_face_mask`: a camera above the box excludes −Y; a camera inside the box includes all 6.

**`alloc.rs`:**
- First fit.
- Free coalesces with the left, right and both neighbours.
- Full allocator returns `None`.
- `grow` makes room.
- A random alloc/free fuzz (deterministic hash) never overlaps and keeps `used` consistent.

**`parallel.rs`:** order is preserved for 0, 1 and 1,000 items.

**`noise.rs` / `worldgen.rs`:**
- Deterministic: same inputs give the same output.
- `fbm2` stays within [−1, 1].
- `surface_height` stays within [4, 120] on a grid sample that includes negative coordinates.
- Columns have no holes below the surface.
- `texture::noise` is unchanged (snapshot a few values before refactoring).

**`cli.rs`:** every form shown in §11, `--cam` with negative numbers, and the malformed `--cam 1,2` error.

### Visual checks (headless, Read the PNGs)
Save to `$SCRATCH/phase2/<role>_*.png`.

1. **Baseline first.** Before touching the code, render the Phase 1 screenshot (`<role>_baseline_phase1.png`).
2. **Equality.** After the change, render `--scene phase1` with no `--cam`. It must be visually identical to the baseline: same shading, textures and silhouette. If ImageMagick `compare -metric AE` is available, expect nearly 0 differing pixels; tiny raster differences from the camera-relative transform are acceptable.
3. **Fixed cameras.** All 4 bench cameras on `--scene big`. Look for:
   - no holes or cracks at chunk seams, especially across x = 0 / z = 0, where negative chunks meet;
   - textures upright on side faces (grass edge at the top);
   - per-face shading;
   - plausible hills and beaches;
   - the world's edge walls showing correctly from the horizon view.
4. **Seam close-up:** `--cam -2,<h+4>,-2,45,-60` at the origin seam.
5. **Wrong slot or origin:** if the instance/slot path is wrong, every chunk renders stacked at the origin. That would show up immediately in check 3.

### Bench acceptance (release, Apple M5 Pro)
Record the actual numbers in `notes.md`. The targets are sanity bounds; if one is missed, investigate before moving on.

| Metric | Target |
|---|---|
| Meshing, total wall time (18 threads) | < 400 ms |
| Meshing, per dense chunk | avg < 1.5 ms |
| Total quads | expected 0.6–1.2 M (≈10–20 MB) |
| CPU record time per frame at the `horizon` camera | < 1.0 ms |
| GPU pass at 1080p | < 4 ms on every camera |
| Remesh per edit | p99 < 5 ms |
| Frustum culling | visible chunks clearly < total for `spawn`/`horizon` |

`cargo clippy --all-targets` must be clean, along with `cargo fmt --check` and `cargo test`.

---

## 14. Compatibility with later phases

- **Phase 3 (streaming, workers):**
  - `generate_chunk(pos)` and `mesh_chunk(&MeshInput)` are pure and take owned, `Send` inputs.
  - Workers send `ChunkMesh { pos, epoch }` over a channel. The main thread drains it under a per-frame upload budget; `upsert` already rejects meshes older than the last one applied (§16).
  - Meshing waits until all 26 neighbours exist.
  - `ChunkStore` handles arbitrary add and remove, and the camera-relative rendering keeps far coordinates exact.
  - Still open for Phase 3: f64 or block-split `Camera::pos`, palette compression, and `par_map` replaced by a persistent pool.
- **Phase 4 (edits):** `World::set_block` returns the dirty set, and the caller remeshes and upserts them. The bench edit test already covers this path.
- **Phase 5 (light, AO, water):**
  - The snapshot already has the 26 neighbours that AO and smooth light need.
  - The quad has per-corner AO bits and sky/block light bytes, a flip bit for the AO diagonal, and shader hooks (`ao_factor`, `light_factor`).
  - Translucent blocks add a second quad range and pass, and `face_visible` changes in one place.
- **Phase 6 (greedy, LOD, GPU culling):**
  - The w/h fields and u/v-axis convention support merged quads, and the padded 34³ input maps directly to u64 masks.
  - Draws are already `(index range, slot)` with `base_vertex = 0` and a single pool and bind group, so `multi_draw_indexed_indirect` with `first_instance = slot` drops in.
  - **Caveat (found in review):** a non-zero `first_instance` in indirect args requires the optional `Features::INDIRECT_FIRST_INSTANCE` (wgpu-types 30 `features.rs`; on Metal it's set from `indirect_draw_dispatch`, `wgpu-hal` `metal/adapter.rs`). `device_descriptor` doesn't request it yet. Phase 6 must request it when available and keep today's direct `draw_indexed` loop as the fallback (or move the slot id into the quad stream) for adapters without it.
  - w0 bits 29–31 are reserved for the LOD scale. (Phase 6a used them for y bits 5–7 of LOD tile quads instead; the level is in the slot.)
  - Measure with `InstanceFlags::VALIDATION_INDIRECT_CALL` both on and off.

---

## 15. Implementation checklist (in order)

Each step leaves `cargo test` green.

1. Render and save the Phase 1 baseline screenshot to the scratchpad. Snapshot a few `texture::noise` values into a test.
2. Add `noise.rs` (move `hash32`, point `texture.rs` at it) and `parallel.rs`, with tests.
3. Add `chunk.rs` (constants, `ChunkPos`, helpers, `Chunk`/`ChunkData`), with tests.
4. Rewrite `world.rs` (map, get/set, `DirtyChunks`, `mesh_input`, floor rule) and add `rustc-hash`, with tests.
5. Add `worldgen.rs` (`surface_height`, `generate_chunk`, `big_world`, `phase1_scene`, `spawn_pose`), with tests.
6. Rewrite `mesh.rs` (`Quad` pack/unpack, `MeshInput`, `mesh_chunk`, `build_meshes`, `MeshStats`) and give `Face` `#[repr(u8)]`, `index` and `from_index`, with tests including border and negative-coordinate cases.
7. Add `frustum.rs` and `Camera::relative_view_proj` / `CamPose`, with tests.
8. Add `alloc.rs`, with tests.
9. Add `chunk_store.rs` and rewrite `shader.wgsl`. Update the `renderer.rs` pipeline (no vertex buffers, group 0 layout, `CameraUniform`, `render(&Camera, timestamps) -> FrameInfo`, `device_descriptor`).
10. Add `cli.rs` and update `main.rs`. Update `headless.rs` (`Gpu`, `OffscreenTarget`, scene and camera options).
    - Verify `--scene phase1` against the baseline, then the 4 big-world cameras and the seam close-up. Fix until clean.
11. Update `app.rs` (big world, spawn, title stats, speed). Launch the window briefly (kill within 5 s) to check for startup errors in the log.
12. Add `bench.rs`. Run `cargo run --release -- --bench`, and save the log to `$SCRATCH/phase2/<role>_bench.txt`. Check the §13 targets.
13. Update the docs:
    - **AGENTS.md:** layout table (new files); commands for `--screenshot … --cam`, `--scene` and `--bench`; conventions (chunk size, index order, quad bit layout pointer to this doc, camera-relative rendering, floor rule, slot/instance drawing, wgpu-file list).
    - **README:** only if it lists features or commands.
    - **notes.md:** Phase 2 progress, bench numbers, decisions (32³, vertex pulling plus pool, slot table over immediates, missing-neighbour rules), and the open Phase 3 items.
14. Run `cargo fmt`, `cargo clippy --all-targets`, `cargo test` and a final release bench, then hand off to the orchestrator for commits. Suggested commit split: coords and storage; worldgen; mesher; frustum and allocator; GPU path; tooling; docs.

---

## 16. Implementation notes and deviations (2026-10-14)

Phase 2 is implemented as designed, with these differences. Each was a deliberate call made during implementation.

| Area | Design said | Implemented | Why |
|---|---|---|---|
| Chunk count | "512 chunks cover the 512×128×512 world" | **1,024** chunks (16×4×16) | Arithmetic slip in §2: 16·4·16 = 1,024. Nothing else changes; 417 of them have faces. |
| Terrain amplitudes | `58 + 26·continent + 16·hills·amp + 3·detail` | `60 + 48·continent + 34·hills·amp + 3·detail` | Normalised fBm has a small variance; the original numbers gave a ~40-block range that looked flat in screenshots. The new range is about 32..110, still inside [4, 120] and the 128-block world. |
| Spawn pose | (−160, h+24, −160), yaw 45°, pitch −20° | (−232, h+26, −232), yaw 45°, pitch −18° | §6 asks for a beach and a hilly region in view at spawn. With the retuned terrain, the beach is in the (−x, −z) corner. |
| Bench cameras | `pub const BENCH_CAMERAS` | `pub fn bench_cameras()` in `worldgen.rs` | The poses call `surface_height`, which isn't `const`. |
| Phase 1 camera | `headless::default_camera()` | `worldgen::phase1_pose()`; `headless::default_pose(scene)` picks the pose per scene | Keeps scene data with the world generator. |
| Stale-mesh rule | Per-chunk `Chunk::version`, carried by meshes; ignore a mesh older than the resident one | **World-wide `u64` epoch** (`World::epoch`), bumped on every edit, insert and remove and stamped on each `MeshInput`/`ChunkMesh`. `ChunkStore` records the newest epoch applied per position (uploads *and* empty-mesh removals) and drops older meshes. `Chunk::version` was removed. | Fixed in review round 1. The per-chunk counter failed both ways: a late mesh from before a *neighbour's* edit had the same version and was accepted; and a replaced chunk (regenerated, reloaded) restarted at 0, so its meshes were rejected until it caught up. It also wrapped. Snapshots are taken on the main thread in order, so a higher epoch saw newer data for all 27 chunks. `ChunkStore::remove` (unload) forgets the record; Phase 3 must drop in-flight results for unloaded positions. |
| Floor rule | Missing neighbours below chunk y 0 read as stone | Below the floor is stone **by coordinate**: no chunk can be stored there, `get_block` returns `Stone`, `set_block` refuses edits, dirty sets exclude it | Fixed in review round 1. An edit at y < 0 used to create an air chunk there, switching the rule off and exposing the floor's bottom faces; `get_block` also disagreed with the mesher. |
| `set_block` on unloaded chunks | Creates an air chunk | Returns `None` and changes nothing; `set_block_or_load` builds scenes/tests from nothing | Fixed in review round 1. With Phase 3 generation, the created chunk would be overwritten and the edit lost. Phase 3 can add a pending-edits queue if edits at the loading edge need to survive. |
| Buried-chunk skip | Uniform-opaque centre with 6 uniform-opaque face neighbours | Fully opaque centre (any storage) whose face neighbours' touching border layers are fully opaque, from O(1) counters kept by `Chunk::set` | Fixed in review round 1. Dense terrain chunks above deep stone defeated the old check: 216 of 633 snapshots produced no quads. Now 417 snapshots for 417 meshed chunks, and meshing CPU fell from ~31 to ~22 ms summed. Edits also collapse chunks back to `Uniform` (all air, or a refilled hole). |
| Bench camera `underground` | "inside stone: heavy overdraw" | Renamed **`buried`** | Fixed in review round 1. With no caves, everything near is solid and hidden, so the frame is sky with distant slivers; it measures the per-frame floor cost, not cave rendering. Replace it with a cave view once caves exist. |
| `--cam` validation | — | Rejects non-finite values and \|pitch\| ≥ 90°; a screenshot with nothing in view logs a warning | Such poses silently produced an all-sky PNG with exit 0. |
| `FrameInfo::cull_time` | Cull time | Frustum test plus draw-list build only. The bench reports `cpu_record` separately (cull + encode + `finish`). | |
| Extra API | — | `World::sorted_positions()`, `mesh::remesh()`, `chunk::dense_filled()`, `Chunk::from_dense()`, `parallel::thread_count()` | Small helpers for deterministic ordering, the edit path and tests. |
| Shader tables | — | A unit test parses `CORNERS` and `SHADE` out of `shader.wgsl` and compares them with `Face::corners()`/`Face::shade()` | Keeps the duplicated tables from drifting apart. |

**Verification:**
- `--scene phase1` matches the Phase 1 baseline in all but 53 of 921,600 pixels; only 2 of those differ by more than 16/255. These are raster differences from the camera-relative transform.
- The pool and slot growth paths were exercised by temporarily setting the initial sizes to 4,096 quads and 8 slots. That run grew the pool 7 times and rendered pixel-identical output; the constants were then reverted.
- Release bench (Apple M5 Pro, 1080p):
  - meshing: 2.5 ms wall time, 0.05 ms average per chunk;
  - 505,562 quads, 8.1 MB of quad data;
  - GPU pass: 0.03–0.25 ms;
  - CPU record: 0.04–0.08 ms;
  - edit p99: 0.12 ms.
  - The full numbers are in `notes.md`.
