# Phase 5a design: light, ambient occlusion, day and night

Status: implemented (2026-10-14); deviations and measured numbers are in §20. Owner: lead engineer.

Scope: the "modern light" half of the art direction (notes.md):
- per-voxel sky light and block light (0-15), computed on workers and seamless across columns whatever the load order;
- incremental relighting on edits, visible within 2 frames;
- glowstone and a lamp;
- Minecraft smooth lighting plus 0fps vertex AO, with the diagonal flip;
- a light curve in the shader, with sky light scaled by time of day in the shader;
- a day/night cycle: sun, moon, stars, sunset glow, keyed sky and fog colours;
- fancy (cutout) leaves;
- bench fields, scripts and docs.

This builds on Phases 2-4 (`phase2-chunks.md`, `phase3-streaming.md`, `phase4-player.md`) and keeps them in place:
- the 16-byte quad (§7 of phase 2, which already reserves AO, light and flip);
- `Arc<Chunk>` copy-on-write;
- the world epoch;
- the streamer's per-column state machine, tiers and budgets;
- the synchronous edit remesh;
- the modified-column store.

Water reflection/refraction and saves are Phase 5b.

Everything below is decided. "Rejected" notes give the reason, so later phases don't reopen a choice without new data. Numbers marked *estimate* must be replaced by `--release` bench output in §20 when implemented.

---

## 1. Decisions at a glance

| Area | Decision |
|---|---|
| Light rules | Minecraft Java semantics. Levels 0-15, two channels (sky, block). Entering a cell costs `max(1, light_opacity)`. Opaque blocks have opacity 15 and stop light. **Leaves = 1, water = 1** (Java). Sky light 15 passes **straight down for free** through opacity-0 blocks. Above the world top is sky 15. Below the floor is opaque. Emitters: glowstone 15, lamp 14. |
| Correctness model | **The light of column C is a pure function of the blocks of C and its 8 neighbours.** A useful path is at most 14 steps (each step costs ≥ 1), so every source and optimal path that matters for a voxel in C lies within 15 blocks of C (§5.1). A worker computes C's light from a 62×256×62 window and writes **only C's light**: exact, deterministic, order-independent, lock-free. |
| Column stage | New per-column light stage: `Loaded → Lit`. A light job is submitted when the column and all 8 neighbours are loaded. A column is **mesh-ready when it and all 8 neighbours have light**. Generation covers the mesh disc **dilated by 2** columns; `UNLOAD_MARGIN` 3 → **4**. |
| Storage | `ChunkLight { sky: Nibbles, block: Nibbles }`, where `Nibbles = Uniform(u8) \| Dense(Box<[u8; 16384]>)` (4 bits per voxel). It lives in `World` in a **separate** `FxHashMap<ChunkPos, Arc<ChunkLight>>`, so relighting never copies 32 KiB of blocks. **Stored light inside opaque cells is "don't care"**, which lets surface air collapse to `Uniform(15)` and rock to `Uniform(0)`. Readers go through `effective_light`. |
| Propagator | One generic flood fill (`light::propagate`) over a `LightGrid` trait, used by both the column job (flat window) and edits (3×3-column chunk view). Adding light uses a **16-bucket queue processed from level 15 down**: Dial's algorithm, so each cell is final the first time it is popped. Removal is Seed of Andromeda / Starlight two-phase with the **down-15 sky rule** and **opaque-emitter refill**. |
| Edits | **Incremental, on the main thread**, inside `Streamer::apply_edit`, before remeshing. It runs when all 9 columns around the edit are `Lit`; otherwise the affected columns fall back to an urgent light job. The light dirty set is a 72-bit set over the 3×3×8 chunks. Block-dirty chunks are meshed synchronously (atomic, as in Phase 4). Light-only dirty chunks are meshed synchronously **nearest-first within a 2 ms budget**, and the rest go to a new **urgent mesh lane** (front of the worker board, outside the in-flight cap, applied outside the budget). Visible in ≤ 2 frames. |
| Quad format | Unchanged size (16 B). `w3` keeps `sky<<4 \| block` per corner as the integer part of the **4-sample sum / 4**. `w2` bits 8-23 (reserved until now) hold the **2 fractional bits per channel per corner**, so smooth light keeps quarter-level precision (vanilla does too). `w0` bit 28 (flip) gets used. |
| Smooth light | Per corner, average **C, side1, side2, corner** in the outer layer, separately for sky and block. **Opaque samples are replaced by C.** If both sides are opaque, the corner sample is also C. Emissive blocks' faces get at least their emission in the block channel. |
| AO | 0fps `vertex_ao(s1, s2, c)`, where an occluder is a solid full cube (`is_solid()`, so leaves occlude). Water gets no AO. The **flip** puts the diagonal through the brighter pair, using key `15·ao + max(sky, block)`: `flip = k0 + k2 < k1 + k3`. The AO toggle is a **shader uniform** (strength 0/1), so it needs no remesh. |
| Light curve | Per fragment, from interpolated sky/block levels. Minecraft order: `bright(l) = f/(4−3f)`, then `sky·skyLight(time) + block·warm(block)`, clamp, **gamma ("brightness") after summing** (`mix(x, 1−(1−x)⁴, g)`), then `max(·, ambient)`. All of this happens in perceptual space, and the result is linearised with `pow(·, 2.2)` because the render target is sRGB and albedo is linear. Then × AO × `SHADE`, as today. At level 15 by day this equals 1.0, so lit daytime surfaces keep their Phase 4 colour. |
| Day/night | `DayClock` in the sim, with Minecraft ticks (24,000 per day; 0 = 06:00, 6000 = noon). The default day is **20 min** (1 day tick per sim tick), configurable. The sun follows Minecraft's celestial angle with a **20° path tilt** toward +Z. Sky, horizon, fog and sky-light colours come from **keyframes on sun elevation** and are uniforms only, so changing the time never triggers a remesh. Night sky light is 0.24 (blue-tinted moonlight), never zero. |
| Sky | One fullscreen pass. `sky_base(dir)` (gradient + sunset glow) is shared with fog, and `fs_sky` adds an analytic sun and moon (pixel-art tiles via `textureLoad`), anti-aliased cube-hashed **stable stars**, and a ±0.5/255 screen-space dither. |
| Leaves | `RenderLayer::Cutout`. **Fancy** (default): leaf faces show against any non-opaque neighbour, leaves included. They go in a new **cutout range** drawn by an alpha-tested pipeline after the opaque pass. **Fast**: leaves cull like opaque blocks and go in the opaque per-face ranges with the old opaque tile, which is byte-identical to Phase 4. The toggle remeshes everything in the background. A new `Tex::LeavesCutout` layer uses **coverage-preserving, alpha-weighted mips** (Castaño). |
| Ranges and bound | `face_ranges: [u32; 9]`: opaque faces 0-5, **cutout `[6]..[7]`**, translucent `[7]..[8]`. `MAX_QUADS_PER_CHUNK` = **6 × 32,768 = 196,608** (every voxel showing 6 faces, reachable by fancy leaves), so the index buffer is 4.7 MB. |
| New blocks | `Glowstone` (id 12, emission 15), `Lamp` (id 13, emission 14). Both are opaque, solid full cubes with procedural tiles. They replace Snow and Clay in hotbar slots 8 and 9. |
| Controls | F6 / Shift+F6: time ± 1 hour. F7: pause/run time. F8: AO on/off. F9: fancy/fast leaves. F10: brightness cycle (0 / 0.5 / 1). CLI: `--time <0-24000\|hh:mm>`, `--day-minutes N`, `--no-ao`, `--fast-leaves`, `--brightness X`, `--ambient X`. Scripts: `time`, `ao`, `leaves`, `brightness`, `expect light`, `expect time`. |
| F3 | Time of day (hh:mm, ticks, day, paused), sky/block light at the feet block and at the cell in front of the targeted face, and the graphics settings. |
| New dependencies | None. |

---

## 2. Module layout

| File | Change |
|---|---|
| `src/light/mod.rs` (new) | `Nibbles`, `ChunkLight`, `LightChannel`, constants (`MAX_LEVEL`, `LIGHT_MARGIN`), `effective_light`, compaction. Pure. |
| `src/light/propagate.rs` (new) | `LightGrid` trait, `LevelQueue` (16 buckets), `RemoveQueue`, `propagate_add`, `propagate_remove`. Pure and generic (monomorphised). |
| `src/light/column.rs` (new) | `LightJob`, `ColumnLight`, `LightScratch`, `light_column` (the window job), `light_static(&mut World)` (static scenes/bench, `par_map`). |
| `src/light/edit.rs` (new) | `ChunkView` (3×3×8 `Arc::make_mut` view), `LightDirty` (72-bit set), `relight_edits(world, edits, scratch) -> Option<LightDirty>`. |
| `src/sim/time.rs` (new) | `DayClock`, `parse_time`, `format_time`, `celestial_angle`. GPU-free, part of the sim (server-authoritative later). |
| `src/settings.rs` (new) | `GraphicsSettings { ao, fancy_leaves, brightness, ambient }` and `MeshOpts` (the subset the mesher needs). Pure. |
| `src/block.rs` | `Glowstone`, `Lamp`; `RenderLayer::Cutout` (Leaves); `light_opacity()`, `emission()`, `occludes_ao()`; Leaves `is_opaque() == false`. |
| `src/chunk.rs` | `Chunk` gains an `emitters: u32` counter (O(1) "any emitter?" check for jobs). |
| `src/world.rs` | Light map, `light()`, `set_light()`, `light_at()`, `last_edit_epoch(col)`; `edited_columns` becomes a map col → last edit epoch; `set_block` reports the old block; `Neighbourhood` captures 27 light `Arc`s plus `MeshOpts`. |
| `src/mesh.rs` | `MeshInput.light`, `MeshInput.opts`; smooth light, AO, flip, emissive floor; `QuadDesc` sky/block quarter-levels; cutout range; `face_visible(b, n, opts)`; `merge_key`; new bound. |
| `src/workers.rs` | `Job::Light(LightJob)`, `Output::Light(ColumnLight)`, `JobTarget::Light`, `submit_front`, a per-worker `LightScratch`. |
| `src/stream.rs` | `LightState`, `lit_neighbours`, readiness, ring 2, `UNLOAD_MARGIN = 4`, light scheduling and staleness, `apply_edit` relight, urgent lane, `remesh_all`, stats. |
| `src/session.rs` | Edit records carry old blocks; `fill` thresholds; time and settings plumbing; F3 light fields. |
| `src/atmosphere.rs` | `SkyState::at(ticks)` (sun/moon direction, keyframed colours, glow, stars) and CPU mirrors of `sky_base` and the light curve. Pure, tested. |
| `src/shader.wgsl` | New uniform fields; light decode with fractions; per-fragment curve; `fs_cutout`; `sky_base`; sun, moon, stars and dither in `fs_sky`. |
| `src/renderer.rs` | `CameraUniform` + 5 × vec4 (288 B); cutout pipeline and pass order; `set_environment(&Environment)`. |
| `src/chunk_store.rs` | Third draw list (cutout, front to back); `face_ranges[9]`; bigger index buffer. |
| `src/texture.rs` | `Tex::{Glowstone, Lamp, LeavesCutout, Sun, Moon}` (append-only); cutout mip chain. |
| `src/input.rs`, `src/app.rs` | F6-F10 keys. |
| `src/ui/hud.rs` | F3 time, light and settings lines. |
| `src/cli.rs`, `src/script.rs`, `src/headless.rs` | Flags, script commands, environment for screenshots and scripts. |
| `src/bench.rs` | Light, relight and cutout fields (§15). |
| `scripts/light_*.vxs`, `scripts/day_*.vxs` | Lighting regression scripts (§16.3). |

`wgpu` stays confined to the files listed in AGENTS.md. Everything under `light/`, `sim/time.rs`, `settings.rs` and `atmosphere.rs` is GPU-free and unit-tested.

---

## 3. The light model (`block.rs`, `light/mod.rs`)

```rust
impl Block {
    /// Cost to *enter* this block is max(1, light_opacity); 15 = blocks light.
    pub const fn light_opacity(self) -> u8 { match self { Air => 0, Water | Leaves => 1, _ => 15 } }
    /// Block-light level this block emits (its own cell holds it).
    pub const fn emission(self) -> u8 { match self { Glowstone => 15, Lamp => 14, _ => 0 } }
    /// A full solid cube for vertex AO (vanilla's rule): leaves occlude, water doesn't.
    pub const fn occludes_ao(self) -> bool { self.is_solid() }
}
pub const MAX_LEVEL: u8 = 15;
```

Rules (pinned by tests):
1. **Block light.** `L(v) = max(emission(v), max over neighbours n of L(n) − max(1, op(v)))`, where `op(v) < 15`.
2. **Sky light.** The same, except that a cell with `op(v) == 0` whose **up** neighbour has sky 15 also has 15 (no decay straight down). Above the top (`y ≥ 256`) is a virtual sky 15 cell.
3. Opaque cells (`op = 15`) receive nothing. Their **effective** light is `emission` for block light and 0 for sky:
   ```rust
   pub fn effective_light(b: Block, stored: u8, ch: LightChannel) -> u8 // opaque → emission/0, else stored
   ```
   This is the only legal read. It is what makes the "don't care" storage collapse safe.
4. Below the floor (`y < 0`) is opaque stone.
5. Emitters are opaque in this phase. The propagator still treats an emitter cell as a source even though it is opaque, so a future non-opaque emitter (a torch) needs no new code.

**Why leaves and water cost 1 (Java), not 2 (Bedrock).** Under a costs-all-1 rule, leaves and water still stop the free 15-down (so canopies and seabeds darken with depth: a seabed 15 deep is at 0), and every BFS step is uniform, which keeps the bucket queue tight. Underwater fog already darkens deep water.

---

## 4. Storage (`light/mod.rs`, `world.rs`)

```rust
pub enum Nibbles { Uniform(u8), Dense(Box<[u8; CHUNK_VOLUME / 2]>) }   // byte i>>1, low nibble = even i
pub struct ChunkLight { pub sky: Nibbles, pub block: Nibbles }
impl Nibbles {
    pub fn get(&self, i: usize) -> u8;
    pub fn set(&mut self, i: usize, v: u8);          // densifies a Uniform on first differing write
    /// Collapse to Uniform(v) when every *non-opaque* voxel of `blocks` holds v
    /// (opaque voxels are don't-care). O(32768), run once per job output / edit end.
    pub fn compact(&mut self, blocks: &Chunk);
    pub fn unpack_into(&self, out: &mut [u8; CHUNK_VOLUME]); // for the mesh snapshot
}
pub const FULL_SKY: ChunkLight = { sky: Uniform(15), block: Uniform(0) };
```
- Index = `local_index` (x + 32z + 1024y, Y outermost), as for blocks. Dense arrays come from a `vec!` (never `Box::new([..])`).
- **World:** `lights: FxHashMap<ChunkPos, Arc<ChunkLight>>` is kept beside `chunks`.
  - `remove_chunk` removes both. `insert_chunk` removes any stale light at that position: a freshly inserted column has no light until its job applies.
  - `set_light(pos, Arc<ChunkLight>)` and every relight **bump `World::epoch`**, so background meshes snapshotted before a light change come back `Stale` against the synchronous remesh. This is the Phase 2 staleness rule, unchanged.
  - `light_at(p) -> Option<(u8, u8)>` returns the effective (sky, block) at a world block, with sky 15 above the top and `None` when the chunk is unlit or unloaded. F3 and `expect light` use it.
- **Missing light when meshing.** A chunk with no light entry reads as `FULL_SKY`. That is the Phase 4 look, and it keeps `World::mesh_input` tests and tiny scenes working without a light pass. The streamer never meshes without light (debug-asserted in `debug_check_ready`). Static scenes (`big`, `phase1`, bench static region) call `light::light_static(&mut world)` once after building.
- **Memory** (*estimate*, verify in bench): dense sky chunks are the surface layer, canopies, water and cave openings, about 2-3 per column. At R12 with the ring-2 disc (~800 columns), that is ~2,000 × 16 KiB ≈ **32 MB**. Block light is dense only near emitters. Target `mem.light_bytes` ≤ 48 MB at R12.

Rejected:
- **Light inside `Chunk`.** Every relight would `Arc::make_mut` 32 KiB of blocks that a mesh job still holds.
- **A u8 per voxel.** It doubles memory for no measurable speed: the job works in its own u8 window and only packs at the end.

---

## 5. Column light job (worker, `light/column.rs`)

### 5.1 Why a 3×3 window is exact

Take a voxel v in column C.
- Every contribution to `L(v)` is `level(s) − cost(path)`, where every step costs ≥ 1. The free 15-down only happens inside the **sky-exposed set**, which is computed per (x,z) from that vertical line alone.
- So any contribution ≥ 1 comes from a source within path length 14, and its whole path stays within 14 blocks of v. Sky sources are taken as the boundary cells of the sky-exposed set.
- With a **margin of `LIGHT_MARGIN = 15`** around C, the window therefore holds every relevant source and every optimal path.
- Restricting the fill to the window gives a result ≤ the truth (it sees fewer paths) and ≥ the truth (it sees all the optimal ones). It is **exact**.
- Cells outside the window count as opaque. Margin cells may come out wrong (too dark), but are never written back.

Consequences:
- The light is a pure function of 72 chunks, so it is deterministic regardless of thread scheduling and load order. There are no writes into neighbours, no edge queues and no locks.
- A neighbour that loads later doesn't invalidate C's light, because C's job already waited for it.

Rejected: Minecraft/Starlight-style propagation into already-lit neighbours. It would need main-thread serialisation or locks, it is order-dependent, and it needs per-direction completeness bookkeeping (Luanti) for the benefit of skipping the margin work.

### 5.2 Types

```rust
pub struct LightJob {
    pub col: ColumnPos,
    pub epoch: u64,               // World::epoch at capture
    pub load_epoch: u64,          // C's load_epoch at capture (staleness)
    /// [column dz+1][dx+1] (row-major, dz outer), each COLUMN_CHUNKS chunks
    /// bottom-up. None = missing (static scenes only): reads as air.
    pub chunks: Box<[[Option<Arc<Chunk>>; COLUMN_CHUNKS]; 9]>,
}
pub struct ColumnLight {
    pub col: ColumnPos, pub epoch: u64, pub load_epoch: u64,
    pub chunks: [Arc<ChunkLight>; COLUMN_CHUNKS],
    pub visits: u32,              // BFS pops (bench)
}
#[derive(Default)] pub struct LightScratch { /* opacity + level windows, queues, heightmaps; ~2.1 MB, reused */ }
pub fn light_column(job: &LightJob, s: &mut LightScratch) -> ColumnLight;
```

### 5.3 Algorithm

The window is `W = 62 × 256 × 62` (x, z ∈ [−15, 47) relative to C's origin). Index `x + 62·z + 3844·y` (Y outermost), so u32 entries fit in 20 bits.

1. **Gather opacity** into `op: [u8; W]` using a 256-entry `Block → light_opacity` LUT. Row by row, each row spans 2-3 chunks.
   - Uniform chunks fill their rows with one `fill`.
   - Missing chunks (static only) count as air.
   - While gathering, record per window column `top_solid` (the highest y with `op > 0`; −1 if none) by scanning chunks top-down. All-air uniform chunks are skipped 32 at a time.
2. **Sky, vertical:** for each (x,z), `h = top_solid + 1`. Cells `y ≥ h` get 15; the rest get 0. `sky: [u8; W]` is zeroed once per job, and the 15-runs are written with `fill` on each row.
3. **Sky seeds.** Only boundary cells of the sky-exposed set go into bucket 15:
   - the cell `(x, h, z)` if `h > 0` and `op(x, h−1, z) < 15`, i.e. leaves or water below;
   - for each of the 4 lateral neighbours n: the cells `(x, y, z)` for `y ∈ [h, h(n))` where `op(n at y) < 15`.

   This is Starlight's heightmap seeding. Interior sky cells are never queued, so a plain under open sky costs zero BFS.
4. **Sky fill:** `propagate_add` (§5.4). It walks under overhangs and canopies, through water, and into cave mouths.
5. **Block light:** skipped when every one of the 72 chunks has `emitters == 0`, which is almost always the case for generated terrain. Otherwise seed each emitter cell `(level = emission)` and run `propagate_add`.
6. **Write out** C's region (x, z ∈ [15, 47) of the window) into 8 `ChunkLight`s.
   - A fast path writes `Uniform(15)` for a chunk whose 1024 columns all have `h ≤` the chunk bottom (all sky), and `Uniform(0)` for fully opaque chunks.
   - Otherwise pack nibbles and `compact` against the chunk's blocks.

**Cost** (*estimate*):
- gather ≈ 0.15-0.3 ms (half the chunks are uniform);
- vertical ≈ 0.05 ms;
- BFS: plains and hills ≈ 0, a forest ≈ 5-15k visits, ocean ≈ 115k visits (62² × ~30 water cells, about 1 ms);
- pack ≈ 0.1 ms.

Target `light.per_column` **avg ≤ 1.0 ms, p99 ≤ 3.0 ms** (generation is 0.72 / 1.25 ms).

Lever if it is missed (ocean p99), not built now: precompute attenuated vertical runs and seed only cells whose lateral neighbour run is darker than `level − 1`. Prelighting without that seeding is **wrong** (§19).

### 5.4 The propagator (`light/propagate.rs`)

```rust
pub trait LightGrid {
    /// Packed cell id ↔ coordinates are grid-specific; neighbours return None outside.
    fn neighbour(&self, cell: u32, dir: usize) -> Option<u32>;  // dir = Face index
    fn opacity(&self, cell: u32) -> u8;
    fn emission(&self, cell: u32) -> u8;
    fn get(&self, cell: u32) -> u8;           // stored level (callers apply effective_light rules via opacity)
    fn set(&mut self, cell: u32, v: u8);       // grids record dirtiness themselves
    fn above_top(&self, cell: u32) -> bool;   // up neighbour is the virtual sky (sky channel)
}
pub struct LevelQueue { buckets: [Vec<u32>; 16] }   // push(cell, level); pop highest level first
pub fn propagate_add<G: LightGrid>(g: &mut G, q: &mut LevelQueue, sky: bool) -> u32 /*pops*/;
pub fn propagate_remove<G: LightGrid>(g: &mut G, rq: &mut Vec<(u32, u8)>, q: &mut LevelQueue, sky: bool) -> u32;
```

**Adding light.** Pop `(c, l)`. Skip it unless `g.get(c) == l`: it was raised again after being queued (Starlight's pop-time check). Then for each direction, with neighbour `n` where `op(n) < 15`:
- compute `cand = if sky && dir == Down && l == 15 && op(n) == 0 { 15 } else { l.saturating_sub(max(1, op(n))) }`;
- if `cand > g.get(n)`, set it and push `(n, cand)`.

Since cand < l except for the 15-down case (same bucket), the buckets drain monotonically and each cell is final when first popped.

**Removing light.** Pop `(c, old)`. For each neighbour `n`, where `nl = g.get(n)`:
- **Opaque emitter** (`op(n) == 15 && emission(n) > 0`, block channel): push `(n, emission)` to the add queue. It re-propagates into the cleared region.
- **Opaque** otherwise: skip.
- **Removed** if `nl != 0` and either `nl < old`, or (sky, `dir == Down`, `old == 15`, `nl == 15`). The second case is the **down-15 rule**: without it, sealing a shaft leaves the column below at 15. Set n to 0 and push `(n, nl)`.
- **Refill** else if `nl >= old` and `nl > 0`: push `(n, nl)` to the add queue (a brighter independent source).

When the remove queue is empty, run `propagate_add`.

Queue entries are a `u32` cell plus a `u8` level. No hashing appears anywhere in an inner loop.

---

## 6. Streaming integration (`stream.rs`, `workers.rs`)

### 6.1 States

```rust
enum LightState {
    Needed,                    // no light yet
    InFlight,                  // first job running
    Lit,                       // light present and consistent with the blocks
    Stale,                     // light present but a non-incremental change invalidated it; meshes still shown
    StaleInFlight,             // Stale with a job running
    Failed,                    // job panicked: never ready, visible hole (as for generation)
}
struct Column { /* existing */ light: LightState, lit_neighbours: u8, light_ticket: u64 }
fn has_light(s) -> bool { matches!(s, Lit | Stale | StaleInFlight) }
fn mesh_ready(c) -> bool { c.is_loaded() && has_light(c.light) && c.lit_neighbours == 8 }
```

- `lit_neighbours` counts the 8 neighbours with `has_light`. It is incremented when a neighbour first gets light and decremented when a neighbour with light unloads. The debug check recomputes it from the map.
- `mesh_ready` replaces `loaded_neighbours == 8` in `scan`, `apply_edit`, `column_complete` and `debug_check_ready`.

### 6.2 Rings

- `generate_wanted(d, r)`: within **Chebyshev distance 2** of the mesh disc. `column_offsets(r)` covers `−r−2..=r+2`.
- Light candidates: loaded columns with `loaded_neighbours == 8`, which in steady state is the disc dilated by 1.
- Mesh candidates: the disc R.
- `UNLOAD_MARGIN = 4`. Generation reaches R + 2√2 ≈ R + 2.83, which leaves 1.17 columns of hysteresis. *Estimate:* +16% generated columns at R12.

### 6.3 Scheduling

- `Candidate.kind`: 0 = mesh, 1 = light, 2 = generate (ties finish later stages first). Tiers and distance are unchanged.
- A light candidate is a `Loaded` column with `loaded_neighbours == 8` and `light ∈ {Needed, Stale}`.
- On submit:
  - capture the `LightJob` (72 `Arc` clones, `World::epoch`, `load_epoch`);
  - set `InFlight` / `StaleInFlight`;
  - `light_ticket = epoch`.
- **Urgent light:** a column made `Stale` by an edit fallback (§7.4) is submitted with `submit_front` outside the cap.

### 6.4 Applying a light result (`apply_light`, inside the apply budget)

The result applies iff all of these hold:
- the column is loaded with the same `load_epoch`;
- its state is `InFlight` or `StaleInFlight` with `light_ticket == result.epoch`;
- for every one of the 9 columns: `world.last_edit_epoch(col) <= result.epoch`, and the column is still loaded with `load_epoch <= result.epoch`. A reloaded neighbour has the same content, but discarding is cheap and obviously safe.

If it doesn't apply: back to `Needed` / `Stale`, so it is resubmitted (count `light_discarded`).

If it applies:
- **`InFlight → Lit`:** `world.set_light` for the 8 chunks, `lit_neighbours += 1` on each loaded neighbour, `idle = false`. No meshes need marking: no neighbour could be mesh-ready without this column's light.
  - *Reload case.* When this column loads again, the Phase 3 rule already marked the neighbours' meshes `Needed`, and they stay unscheduled until ready.
- **`StaleInFlight → Lit`:** compare old and new per chunk (equality of `Nibbles`, fast for uniform). For each changed chunk, mark it and the neighbour chunks whose padding touches it urgent-dirty (§7.5). For simplicity, all 26 neighbours that exist.

### 6.5 Staleness bookkeeping in `World`

- `edited_columns: FxHashMap<ColumnPos, u64>` maps a column to the epoch of its last `set_block`. It replaces the set.
- `take_column_edited` keeps its meaning (remove and return `bool`), and `last_edit_epoch(col)` returns the value or 0.
- Every write path goes through `set_block`, so no caller can skip it.

### 6.6 Unload, restore, sweep, settle

- **Unload:** remove chunks and lights. Decrement `lit_neighbours` of loaded neighbours if this column `has_light`. Modified columns go to the store as today, **blocks only**: light is derivable, so restored columns are relit by a job and are correct by construction.
- **Sweep `retain_queued`:** keep `Job::Light` iff its column is loaded with the job's `load_epoch` and `light_ticket == epoch`.
- **`is_settled`:**
  - every offset in the ring-2 disc is loaded or failed;
  - every column with `loaded_neighbours == 8` within the ring-1 disc has light;
  - every column within R is `column_complete`.

  `column_complete` uses `mesh_ready`. "Never can be, because a neighbour failed" now includes `LightState::Failed` within the 3×3 and generation failures within the 5×5.
- **Panics:** `JobTarget::Light { col, epoch }` → `LightState::Failed`. The hole is visible, which matches the generation policy.

---

## 7. Incremental relight on edits (`light/edit.rs`, `stream.rs`, `session.rs`)

### 7.1 Inputs

- `World::set_block` keeps returning `Option<DirtyChunks>`, and `DirtyChunks` gains `pub old: Block` (the block before the edit).
- `EditRecord { pos: IVec3, old: Block }`.
- `Session::remesh` and `fill` build `&[EditRecord]`. The `Streamer::apply_edit` signature becomes:
```rust
pub fn apply_edit(&mut self, world: &mut World, edits: &[EditRecord], block_dirty: &[ChunkPos], sink: &mut impl MeshSink) -> EditReport;
pub struct EditReport { pub sync_chunks: u32, pub urgent_chunks: u32, pub relight: Duration, pub light_chunks: u32, pub fallback: bool }
```

### 7.2 `ChunkView`: direct access, no gather

- Window origin = (edit column − 1).origin. Coordinates x, z ∈ [0, 96), y ∈ [0, 256). Cell id = `x | z << 7 | y << 14` (22 bits).
- Slot = `(x>>5) + 3·(z>>5) + 9·(y>>5)`, local = `local_index`.
- Holds `[Option<&Chunk>; 72]` (blocks, read) and `[Option<&mut ChunkLight>; 72]` (via `Arc::make_mut`, taken lazily on first write to a slot, which needs a split borrow over `World`'s two maps).
- Writes record the changed cell's chunk **and** its padding neighbours in `LightDirty` (u128 bitset over the 72 slots; the same border rule as `set_block`).
- Changes never reach the outer border of the ±1 columns: an edit at x = 31 changes at most x = 45, while that column's outer border is x = 63. So the padding neighbours always lie inside the view.
- Missing slots (static scenes at the region edge) read as air with sky 15 and ignore writes. That is consistent with "missing neighbours are air". *Review round 1:* a `World::streamed()` world requires light, and `relight_edits` refuses a view holding a loaded chunk without light (`RelightRefused::Unlit`) instead of reading it as open sky.
- *Review round 1:* the view generalises to the edited columns' bounding box (at most 2 × 2) plus one column around it: 3×3 to 4×4 columns, from `view_columns(edits)`. Cell ids keep 7 bits per horizontal axis (128 blocks = 4 columns) and the dirty set stays a `u128` (4 × 4 × 8 slots, a fixed stride-4 layout; a smaller view leaves slots unused). A batch across one column border (a fill, a structure, Phase 5b's water flow) relights incrementally like a single-column one.
- At the end, `compact` each written chunk.

### 7.3 Per edit (`relight_edits`)

For each `EditRecord { pos: p, old }` with `new = world.get_block(p)`, and for each channel where `op` or `emission` changed:
1. `old_level = effective(old, stored(p))`. **Remove:** `set(p, 0)`; if `old_level > 0`, push `(p, old_level)` to the remove queue.
2. **Re-seed p:**
   - block channel with `emission(new) > 0`: `set(p, emission)` and push it to the add queue;
   - otherwise, if `op(new) < 15`: push every neighbour with `effective > 1` (including opaque emitters with their emission, and the virtual sky above the top as a 15 into p) to the add queue. The add pass then flows into p, including 15-down from the cell above.
3. `propagate_remove`, then `propagate_add`.

Edits are applied in order (`fill` lists them y-major from the bottom). Each edit's relight sees the previous edits' results, so a sequence of edits equals one from-scratch light pass (tested in §16.1).

### 7.4 When incremental is not allowed (fallback)

Incremental needs every column of the view (§7.2: the edits' 2 × 2 box plus a ring) to be `Lit` (not `Stale`, not unlit), and at most `INCREMENTAL_MAX = 512` edits in the call. *Review round 1:* the edit count doesn't bound the flood fill (one block opening a tall cavern cost ~2.7 ms, a 512-block batch over it 15-17 ms), so the relight also stops at `RELIGHT_BUDGET` (3 ms from the start of `apply_edit`, checked every 1,024 cells); the half-settled view then takes this fallback too, and the chunks it already wrote are remeshed urgently. Otherwise:
- every loaded column with light in the union of those 3×3s goes to `Stale` (or stays `StaleInFlight`) and is submitted to the urgent light lane;
- the block-dirty chunks are still remeshed synchronously (with old light), so geometry is never cracked;
- light catches up when the job lands (≤ 2-3 frames).

A player's own edits always qualify: reach is ≤ 5 and R ≥ 4, so the 5×5 around the player is loaded, which makes the 3×3 lit. Large script `fill`s and edits at the loading edge take the fallback. Rapid edits to a `StaleInFlight` area discard and resubmit, because `last_edit_epoch` advances. That only happens in pathological scripts.

### 7.5 Remesh scheduling

1. **Block-dirty chunks (≤ 8):** synchronous, as in Phase 4 (atomic, no crack). Their snapshots already contain the new light.
2. **Light-only dirty chunks**, sorted by distance from the edit (then position): mesh synchronously until **`EDIT_SYNC_BUDGET = 2 ms`** of main-thread time (relight included) is spent. The rest go to the **urgent lane**.
3. **Urgent lane:**
   - `mark_dirty_urgent(chunks)` sets `MeshState::Needed` and adds the chunk to `urgent: FxHashSet<ChunkPos>`.
   - At the start of `schedule`, before the scan, every urgent `Needed` chunk of a mesh-ready column is captured and submitted with `WorkerPool::submit_front` (pushed to the board's front in reverse order, so it keeps its order), **outside the in-flight cap**.
   - In `apply_meshes`, urgent results are applied first and outside the budget, then removed from the set.
   - Result: on screen the next frame (≤ 2 frames from the edit).

`WorkerPool::submit_front(jobs)` takes one lock and does one wake-up, like `submit_batch`. `in_flight` still counts them.

**Main-thread cost** (*estimate*):
- break/place on the surface: 10-50 µs relight + 1-4 chunks;
- an emitter in a cave: ~3.6k cells (the diamond of radius 14) ≈ 50-100 µs;
- worst single edit, opening or sealing a 200-deep 1×1 shaft (cylinder of radius 14 × 200): ~80-150k cells ≈ 1-2 ms.

These are bounded by geometry, because one voxel changes light only within 14 of its vertical line. Bench targets: `edit.relight` p99 ≤ 1 ms, `edit.shaft_*` max ≤ 3 ms.

---

## 8. Meshing (`mesh.rs`, `world.rs`)

### 8.1 Snapshot

```rust
pub struct MeshInput {
    pub pos: ChunkPos, pub epoch: u64,
    pub blocks: Box<[Block; PADDED_VOLUME]>,
    /// Effective light per padded voxel, `sky << 4 | block` (opaque voxels: 0 sky, emission block).
    pub light: Box<[u8; PADDED_VOLUME]>,
    pub opts: MeshOpts,               // { fancy_leaves: bool }
}
```

- `Neighbourhood` captures `lights: [Option<Arc<ChunkLight>>; 27]` and `opts`.
- `to_mesh_input` fills `light` the same way as `blocks`: row copies (`unpack` for dense) for the centre, and the shell for the 26 neighbours.
- Absent light: above the top or unlit = `0xF0` (`FULL_SKY`); below the floor = `0x00`.
- Opaque voxels are written as their effective value, so the mesher never sees don't-care values. The extra snapshot cost is about 40 KB of writes per chunk.

### 8.2 Face rule and layers

```rust
pub fn face_visible(block: Block, neighbour: Block, opts: MeshOpts) -> bool {
    let hides = |n: Block| n.is_opaque() || (!opts.fancy_leaves && n == Block::Leaves);
    match block.layer() {
        Invisible => false,
        Opaque => !hides(neighbour),
        Cutout => if opts.fancy_leaves { !neighbour.is_opaque() } else { !hides(neighbour) },
        Translucent => neighbour != block && !hides(neighbour),
    }
}
```

- Fancy: leaves show faces against air, water and **other leaves**, and stone shows faces against leaves. Fast: leaves behave exactly like Phase 4's opaque leaves.
- Destinations:
  - opaque → per-face ranges;
  - **leaves fancy → cutout range** using `Tex::LeavesCutout`;
  - **leaves fast → opaque per-face ranges** using `Tex::Leaves`;
  - water → translucent.
- `face_ranges: [u32; 9]`: `CUTOUT = 6`, `TRANSLUCENT = 7`.
- `Chunk` counters (`non_opaque`, `opaque_faces`) use `is_opaque()`, where leaves are now false. The buried-chunk skip becomes slightly more conservative near canopies, which is harmless.

`MAX_QUADS_PER_CHUNK = 6 × CHUNK_VOLUME = 196,608`. A chunk full of fancy leaves, or a leaves/water 3D checkerboard, reaches it (the test builds the leaves case). The shared index buffer becomes 196,608 × 6 × 4 B = 4.7 MB.

### 8.3 Corner samples

- The outer cell is `C = i + FACE_DELTA[f]`.
- For corner k in `Face::corners()` order (BL, BR, TR, TL), the tangents are `t1 = ±u` and `t2 = ±v`. Signs: BL (−,−), BR (+,−), TR (+,+), TL (−,+). Here `u = corners[1] − corners[0]` and `v = corners[3] − corners[0]`.
- `const CORNER_DELTAS: [[[isize; 3]; 4]; 6]` holds the padded deltas of side1, side2 and corner relative to C. It is built at compile time from the same data as `Face::corners()`, and a test checks it against `corners()`.
- Per visible face this is 4 corners × 3 reads of `blocks` and `light`, all inside the 34³ snapshot (the padding includes the diagonals).

### 8.4 AO, smooth light, emissive floor, flip

```rust
fn vertex_ao(s1: bool, s2: bool, c: bool) -> u8 { if s1 && s2 { 0 } else { 3 - (s1 as u8 + s2 as u8 + c as u8) } }
// per corner, per channel (sky = light >> 4, block = light & 15), in quarter levels 0..=60:
let a = L(C);
let b = if opaque(side1) { a } else { L(side1) };
let c = if opaque(side2) { a } else { L(side2) };
let d = if (opaque(side1) && opaque(side2)) || opaque(corner) { a } else { L(corner) };
let sum = a + b + c + d;                        // 0..=60
// emissive faces: block_sum = max(block_sum, 4 * emission(block))
// water: ao = [3; 4] (no AO on liquids); smooth light still applies
let k = |i| 15 * ao[i] as u32 + max(sky[i], block[i]) as u32;
let flip = k(0) + k(2) < k(1) + k(3);           // diagonal through the brighter pair; ties: no flip
```

- `opaque(x)` here means `light_opacity == 15`, so leaves and water are not substituted.
- AO occluders use `occludes_ao()`.
- **Flip.** The index pattern `[0,1,2, 0,2,3]` puts the default diagonal on corners 0-2, and the shader's `corner = (vi + flip) & 3` moves it to 1-3. With one dark corner at 0, `k0 + k2 < k1 + k3`, so the code flips and the dark corner sits in one triangle only. This matches Sodium's `orientByBrightness` for this index order.
- ~~AO is always computed; the toggle is a uniform~~ *Review round 1:* AO is part of `MeshOpts`. With AO off every corner is 3, so the flip follows light alone (an AO-chosen diagonal left a light-only crease) and AO never splits a Phase 6 merge. Toggling remeshes in the background, like the leaves mode.
- *Review round 1:* emitter faces also set `FLAG_EMISSIVE` (w1 bit 17), the explicit signal Phase 6 bloom needs (a stone face beside glowstone decodes almost the same light). It is part of `merge_key`.

### 8.5 Quad format (§7 of phase 2, updated there too)

| word | bits | field |
|---|---|---|
| w0 | 28 | flip (now used) |
| w2 | 0-7 | AO, 2 bits × 4 corners (unchanged) |
| w2 | 8 + 4k .. 9 + 4k | corner k sky fraction (`sky_sum & 3`) |
| w2 | 10 + 4k .. 11 + 4k | corner k block fraction (`block_sum & 3`) |
| w2 | 24-31 | reserved |
| w1 | 17 | `FLAG_EMISSIVE` (review round 1): a face of a light-emitting block |
| w3 | 8k .. 8k + 7 | corner k: `(sky_sum >> 2) << 4 \| (block_sum >> 2)` (unchanged meaning: integer levels) |

Phase 5b adds w1 bits 18 + 3k .. 20 + 3k (corner k's water depth, water quads only); see `docs/design/phase5b-persistence-water.md` §11.3. W1 bits 30-31 stay reserved.

`QuadDesc` replaces `light: [u8; 4]` with `sky: [u8; 4]` and `block: [u8; 4]`, both in quarter levels 0..=60. `LIGHT_FULL_SKY` becomes `SKY_FULL = 60`. The shader reconstructs `level = f32(hi * 4 + frac) / 4.0`.

**Phase 6 hook:** `pub fn merge_key(d: &QuadDesc) -> u64` packs layer, ao[4], sky[4], block[4] and lowered. Greedy merging must compare it (flip follows from it). It goes in now, with a test.

### 8.6 Cost

*Estimate:* mesh per chunk rises from 0.13 to 0.25-0.35 ms avg. Target **avg ≤ 0.35 ms, p99 ≤ 0.7 ms**.

Lever: a per-snapshot "AO occluder / light-opaque" bit byte array built once during `to_mesh_input`, so the corner loop reads one byte instead of matching on `Block`.

---

## 9. Textures (`texture.rs`)

Append to `Tex` (the enum order is the layer):

| Tex | Content |
|---|---|
| `Glowstone` | Warm crystal blotches: per 2×2 cluster pick from 3 tones (255,214,120), (232,170,80), (255,240,180); thin darker (150,100,50) cracks from hash lines. Reads bright at any light level, because its faces are emissive. |
| `Lamp` | A 2-px dark wood frame (96,62,36) with a cross bar at the centre and 4 warm panes (255,190,90) → (255,225,150) radial highlight per pane. |
| `LeavesCutout` | Identical RGB to `Leaves` level 0; gap pixels (`noise < 0.2`) get **alpha 0**, the rest alpha 255. |
| `Sun` | Sky only: a 10×10 white-yellow (255,250,220) core, a 1-px (255,220,140) rim, transparent elsewhere. Square, pixel-art. |
| `Moon` | Sky only: a 10×10 pale (220,225,240) disc with 3 darker (170,175,195) craters, transparent elsewhere. Full moon, no phases. |

- **Cutout mips (`LeavesCutout` only):**
  - RGB is averaged **alpha-weighted** in linear space (`Σ rgb_lin·α / Σ α`, falling back to the plain mean when Σα = 0);
  - alpha is averaged, then rescaled with Castaño's **coverage preservation**: binary-search `k` so the fraction of texels with `k·α ≥ 0.5` matches level 0's coverage, and store `clamp(k·α)`.
  - Test: coverage per mip is within ±1/texel-count of level 0.
- Other layers keep the existing downsample.
- `Tex::Leaves` stays opaque and unchanged, so **fast leaves are byte-identical** to Phase 4 (apart from lighting).
- The existing "only water has alpha" test becomes "only Water, LeavesCutout, Sun and Moon have alpha".

---

## 10. Shader and renderer (`shader.wgsl`, `renderer.rs`, `chunk_store.rs`)

### 10.1 Camera uniform (288 B, + 5 × vec4; the field-order test is updated)

```wgsl
struct Camera {
    view_proj, inv_view_proj, cam_block, eye_frac, sky_horizon, sky_zenith, fog,   // unchanged
    sun_dir: vec4<f32>,     // xyz = unit sun direction, w = star brightness (0 day .. 0.5 night)
    sky_light: vec4<f32>,   // rgb = sky-light multiplier at this time (perceptual), w = min ambient (perceptual)
    block_light: vec4<f32>, // rgb = block-light tint scale (1,1,1), w = brightness/gamma k in [0,1]
    glow: vec4<f32>,        // rgb = sunset glow colour × strength (linear), w = HG g (0.76)
    misc: vec4<f32>,        // x = AO strength (0|1), y = pixel angle (2·tan(fov/2)/height), z = celestial angle (rad), w = 1 if sky bodies visible (0 underwater)
};
```

### 10.2 Vertex and fragment

- `VertexOut` adds `@location(4) light: vec3<f32>` = (sky level, block level, AO factor) and keeps `shade` = `SHADE[face]`.
- Both levels are decoded with fractions (§8.5). AO factor = `pow(0.4 + 0.2·ao, 2.2)` (AO off is baked into meshes as ao = 3 since review round 1; `misc.x` is reserved).
- The curve is applied **per fragment** on the interpolated levels. Per-vertex curves washed gradients out.

```wgsl
fn bright(l: f32) -> f32 { let f = l / 15.0; return f / (4.0 - 3.0 * f); }          // Minecraft curve
fn warm(b: f32) -> vec3<f32> { return vec3(b, b * ((b * 0.6 + 0.4) * 0.6 + 0.4), b * (b * b * 0.6 + 0.4)); }
fn light_mult(sky: f32, blk: f32) -> vec3<f32> {
    var p = bright(sky) * camera.sky_light.rgb + warm(bright(blk)) * camera.block_light.rgb;
    p = clamp(p, vec3(0.0), vec3(1.0));
    let g = camera.block_light.w;
    p = mix(p, 1.0 - pow(1.0 - p, vec3(4.0)), g);                  // brightness slider, after the sum
    // review round 1: a grey lift of luminance, scaled by the slider (was max(p, ambient))
    let floor = camera.sky_light.w * (0.75 + 0.5 * g);
    p = min(p + max(floor - dot(p, LUMA), 0.0), vec3(1.0));
    return pow(p, vec3(2.2));                                       // perceptual → linear (sRGB target)
}
// fs_main / fs_cutout / fs_water: rgb = albedo * light_mult(..) * ao * shade, then apply_fog.
```

- At sky 15 by day (`sky_light = 1`) the result is exactly 1.0. Lit daytime surfaces keep their Phase 4 colour, and AO and shadows are the visible change.
- *Review round 1, the floor.* A per-channel `max(p, ambient)` clamped green and blue of block light's warm edge to the same floor while red stayed above it: a maroon/magenta ring between orange and grey. Adding a grey offset up to the floor luminance keeps R ≥ G ≥ B all the way down. And with the floor after the lift, an unlit cave was byte-identical at every brightness; the slider now scales the floor (×0.75 at 0, ×1 at the default 0.5, so default caves are unchanged, ×1.25 at 1).
- `atmosphere::light_mult` is the CPU mirror. Its test pins sample values (levels 0/7/14/15 × gamma 0/0.5/1) and the WGSL lines, like `sky_gradient`.

**Defaults:**
- brightness 0.5 (Minecraft's default slider);
- ambient **0.15** (stone at level 0 ≈ sRGB 19/255: dark, not black);
- block tint (1, 1, 1). The warm curve does the tinting, and the field exists for Phase 6 HDR's ×1.5.

**Cutout:**
```wgsl
@fragment fn fs_cutout(in: VertexOut) -> @location(0) vec4<f32> {
    let c = textureSample(block_textures, block_sampler, in.uv, in.layer); // before discard: uniform control flow
    if c.a < 0.5 { discard; }
    ...
}
```
**Never put `discard` in `fs_main`.** On Apple's TBDR GPUs it disables hidden-surface removal for the whole draw.

### 10.3 Pass order and draws

- Pass order: **opaque** (`Greater`, write, back cull, front to back) → **cutout** (same depth state, back cull, front to back) → sky → water → outline.
  - Cutout uses back culling because fancy leaves emit both inner faces.
  - The cutout pass comes before the sky because it writes depth, as opaque does.
- `ChunkStore::collect_draws(frustum, …, opaque, cutout, translucent)` adds one draw per chunk with cutout quads. There is no per-direction split: leaves are a minority.
- `FrameInfo` adds `cutout_draws` and `cutout_quads`.

### 10.4 Sky (`fs_sky`) and fog

```wgsl
fn sky_base(dir: vec3<f32>) -> vec3<f32> {        // gradient (unchanged formula) + glow; fog uses this
    var c = mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t(dir.y));
    let ct = dot(dir, camera.sun_dir.xyz);
    let band = pow(1.0 - clamp(dir.y, 0.0, 1.0), 3.0);
    c += camera.glow.rgb * band * (hg(ct, camera.glow.w) + 0.25 * hg(ct, 0.3));
    return c;
}
fn hg(cos_t: f32, g: f32) -> f32 {                // normalised Henyey–Greenstein: 1 at the sun
    let g2 = g * g;
    return (1.0 - g2) / pow(1.0 + g2 - 2.0 * g * cos_t, 1.5) * (1.0 - g) / (1.0 + g);
}
```

`apply_fog` mixes toward `sky_base(normalize(view))`, so fog turns orange toward a setting sun. `fs_sky` = `sky_base(dir)` plus the following, all gated by `misc.w`:
- **Sun and moon.** For a body direction `s` (sun = `sun_dir`, moon = `−sun_dir`), build a basis `u = normalize(cross(s, X_tilted))` and `v = cross(u, s)`. If `dot(dir, s) > 0`, project gnomonically: `p = (dot(dir,u), dot(dir,v)) / dot(dir, s)`. *Review round 1:* the basis is `u` horizontal (`(−s.z, 0, s.x)`), `v = u × s`, so the square stays upright against the horizon (the path-tied basis turned it ~25° at sunrise); texels are read "sharp bilinear" (flat inside, a one-pixel blend across texel edges, so edges don't crawl as the sky turns); the sun tile has a hot core (concentric rings); and `sky_base` adds a halo at every elevation (`0.3·e^(−a/0.05) + 0.06·e^(−a/0.25)`, `a` ≈ the angle to the sun, warm white, faded out below the horizon and underwater), so fog in front of the sun matches it.
  - Inside `|p| < S` (sun 0.12, moon 0.08), take `texel = floor((p / S · 0.5 + 0.5) · 16)` and read it with `textureLoad(block_textures, texel, layer, 0)`: exact pixels, no mips.
  - The sun is **added** (it can exceed 1 under HDR later); the moon is mixed in by alpha.
  - Both are faded by `smoothstep(−0.02, 0.02, s.y)` so they sink into the horizon colour.
- **Stars.**
  - Rotate with the sky: `sd = R_x(−misc.z) · dir` (the same tilt basis as the sun path).
  - Map to a cube face, `cell = floor((uv · 0.5 + 0.5) · 192)`, and hash `(face, cell)` with PCG (u32 wrapping).
  - 3% of cells get a star, jittered within 0.15..0.85 of the cell. Each has a stable size (0.15-0.25 of a cell) and tint (10% warm, 10% blue) from more hash bits.
  - ~~Anti-aliasing: `r_eff = max(r, 0.75 · misc.y)`, intensity × `(r/r_eff)²`, `smoothstep(r_eff, 0, dist)`.~~ *Review round 1:* that cone, sampled at pixel centres, lost ~98% of a star centred on a pixel corner, so stars pulsed as the sky turned (29 of 515 changed energy by > 30% in one tick) and shimmered on mouse look. Now each star is a point of fixed energy (0.6 r², r its angular radius in pixels) spread by a box at least 2 pixels wide and integrated exactly over each pixel: the summed and the peak brightness are independent of the sub-pixel position (0 of ~1,000 stars change by > 30% per tick or per 0.05° of yaw; p5-p95 0.94-1.06). The pixel offset comes from the view ray's screen-space derivatives (`dpdx`/`dpdy` of `dir`, taken in uniform control flow), and the pixel's cell plus its 8 neighbours are checked so a footprint may cross a cell edge.
  - Brightness `sun_dir.w · smoothstep(0, 0.1, dir.y)`. No twinkle.
- **Dither:** add `(ign(frag_xy) − 0.5) / 255` (interleaved gradient noise, screen-space, stable). This avoids banding in 8-bit night gradients until the Phase 6 HDR target.

**Underwater:** unchanged (both sky colours = water colour, short fog), plus `misc.w = 0` and `sun_dir.w = 0`. The clear colour stays the horizon keyframe.

### 10.5 Renderer API

```rust
pub struct Environment { pub time: f64 /* day ticks, fractional */, pub settings: GraphicsSettings }
impl Renderer { pub fn set_environment(&mut self, env: &Environment); }  // used by render() for the uniform
```

`render` computes `atmosphere::SkyState::at(env.time)` on the CPU in f64 once per frame and uploads it as f32.

---

## 11. Day/night (`sim/time.rs`, `atmosphere.rs`)

### 11.1 Clock

```rust
pub const DAY_TICKS: f64 = 24_000.0;
pub struct DayClock { pub ticks: f64 /* total since day 0 06:00 */, pub rate: f64 /* day ticks per sim tick */, pub paused: bool }
impl DayClock {
    pub fn new(start: f64, day_minutes: f64) -> Self;           // rate = 24000 / (day_minutes·60·20); 20 min → 1.0
    pub fn tick(&mut self);                                     // += rate unless paused (called from Sim::tick)
    pub fn time_of_day(&self) -> f64;                           // ticks.rem_euclid(24000)
    pub fn day(&self) -> u64;
    pub fn at(&self, alpha: f64) -> f64;                        // render time: ticks + rate·alpha (smooth sun)
    pub fn skip_hours(&mut self, h: i32);                       // ±1000 per hour, clamped ≥ 0 total
}
pub fn parse_time(s: &str) -> anyhow::Result<f64>;              // "0".."24000" or "hh:mm": ((h−6) mod 24)·1000 + round(m·1000/60)
pub fn format_time(t: f64) -> String;                          // "hh:mm"
```

- `Sim` owns the `DayClock`.
- Play starts at **1000 (07:00)**. Headless (`--screenshot`, `--script`, `--bench`) defaults to **6000 (noon), paused**, which keeps regression output stable. `--time` overrides both.
- `--day-minutes` (default 20, range 1..=1440).

### 11.2 Sun

- Minecraft's celestial angle: `f = frac(t/24000 − 0.25)` and `a = f + ((1 − (cos(πf) + 1)/2) − f)/3`, so 0 = noon.
- `θ = 2πa`, `s0 = (−sin θ, cos θ, 0)`. East is +X: at 06:00 `s0.x > 0`.
- `sun_dir = R_x(20°) · s0`, tilting the path toward +Z (south).
- Moon = `−sun_dir`.

### 11.3 Keyframes on sun elevation `h = sun_dir.y`

Stored as sRGB, converted to linear on the CPU, and smoothstep-interpolated between neighbouring keys. Sky light is perceptual (§10.2).

| h | zenith (sRGB) | horizon (sRGB) | sky light rgb × I |
|---|---|---|---|
| ≥ 0.40 day | 0.33 0.56 0.92 (= Phase 3) | 0.72 0.84 0.96 (= Phase 3) | (1, 1, 1) × 1.0 |
| 0.10 golden | 0.30 0.48 0.80 | 0.92 0.78 0.60 | (1.00, 0.93, 0.82) × 0.85 |
| 0.00 sunset | 0.20 0.28 0.52 | 0.95 0.55 0.32 | (1.00, 0.75, 0.60) × 0.55 |
| −0.10 dusk | 0.08 0.10 0.24 | 0.35 0.22 0.30 | (0.60, 0.62, 0.85) × 0.32 |
| ≤ −0.25 night | 0.012 0.016 0.040 | 0.040 0.050 0.095 | (0.60, 0.68, 1.00) × 0.24 |

- Noon reproduces Phase 3/4's sky colours exactly, so the noon sky stays pixel-identical apart from the sun disc. Glow is 0 at noon.
- Night sky light 0.24 is the moonlight floor. After the default brightness curve, open terrain at midnight is about 0.45 perceptual (Minecraft-like). It never goes to zero.
- **Glow:** `c = cos(2πa)`. If `|c| < 0.4`: `q = c/0.4·0.5 + 0.5` and `alpha = (1 − (1 − sin(πq))·0.99)²`, else 0. `glow.rgb = (1.0, 0.42, 0.12) × alpha × 0.8`, `glow.w = 0.76`.
- **Stars:** `s = clamp(1 − (cos(2πa)·2 + 0.25), 0, 1)`, `sun_dir.w = s² · 0.5`.
- `misc.z = θ` (rotates the star field with the sun).

```rust
pub struct SkyState { pub sun_dir: Vec3, pub horizon: Vec3, pub zenith: Vec3, pub sky_light: Vec3, pub glow: Vec3, pub glow_g: f32, pub stars: f32, pub celestial: f32 }
impl SkyState { pub fn at(time_of_day: f64) -> SkyState; }
```

---

## 12. Settings, controls, CLI, scripts, F3

```rust
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphicsSettings { pub ao: bool /*true*/, pub fancy_leaves: bool /*true*/, pub brightness: f32 /*0.5*/, pub ambient: f32 /*0.15*/ }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MeshOpts { pub fancy_leaves: bool, pub ao: bool /* review round 1 */ }
```

- **Keys** (`input.rs`, handled in `app.rs` like `-`/`=`, since they are UI, not sim actions):

  | Key | Action |
  |---|---|
  | F6 | +1 hour (Shift+F6: −1 hour) |
  | F7 | pause/run time |
  | F8 | AO on/off (baked into meshes since review round 1: remeshes like F9) |
  | F9 | fancy/fast leaves: `Streamer::set_mesh_opts`, which marks every `Done` chunk `Needed` (background, nearest first) |
  | F10 | brightness 0 → 0.5 → 1 |

  The time keys go through `Sim` (`DayClock`) so that a future server owns time.
- **CLI** (`WorldOpts` gains `time: Option<f64>`, `day_minutes: f64` and `gfx: GraphicsSettings`, used by play, screenshot, script and bench):
  - `--time <0-24000|hh:mm>`, `--day-minutes N`;
  - `--no-ao`, `--fast-leaves`, `--brightness X` (0..=1), `--ambient X` (0..=0.5).
- **Script** (`script.rs`):
  - `time <T>` (set; time is paused in scripts unless `time run`), `time run`, `time pause`;
  - `ao on|off`, `leaves fancy|fast` (remeshes and settles), `brightness X`;
  - `expect light X Y Z <sky> <block>` (exact, via `World::light_at`), `expect time <T>` (±1 tick).
- **F3** (`DebugInfo` + `hud.rs`). Left column:
  - `Time: 14:25 (8417) day 3 [paused]`
  - `Light: feet S15 B0  target S12 B14`. The target is the cell across the hit face, where a placed block would go. `--` when unlit.
  - `Gfx: AO on, fancy leaves, bright 0.50, amb 0.15`

  Right column streaming line: `lit L / loaded N, light jobs J`.

---

## 13. Threading model and determinism

- **Workers:** generation, column light (pure function of 72 chunks) and meshing (pure function of the snapshot). No job mutates shared state.
- **Main thread:**
  - inserts generated columns;
  - applies light results (`set_light`: 8 `Arc` swaps + counter updates);
  - runs incremental relight for edits (bounded: §7.5);
  - applies meshes under the budget, with urgent meshes outside it.
- **Determinism:**
  - column light is order-independent (§5.1);
  - incremental relight equals from-scratch (tested);
  - meshes depend only on snapshots;
  - headless settles every tick.

  So `--screenshot` and scripts stay byte-identical across runs and across worker counts (tested).

---

## 14. Compatibility with later phases

- **Phase 5b (water reflection/refraction, saves).**
  - Saves store blocks only. Light is recomputed by the `Lit` stage on load, so a saved column is always lit correctly with no light format to version.
  - `fs_water` already receives the light varyings.
  - The modified-column store is unchanged.
- **Phase 6 (greedy/binary meshing, LOD, HDR, shadows, GPU culling).**
  - Greedy merges only on equal `merge_key` (AO + light with fractions). Smooth-lit caves will merge less; open sky (all 60/AO 3) merges fully. The later lever is to sample light per fragment from a 3D per-chunk light texture, which drops light from the key. That fits beside this storage.
  - HDR: the sun is additive and `block_light.rgb` can become 1.5. The curve's final `pow` moves into the tonemap.
  - Shadows: `sun_dir` already exists, and the shadow pass reuses `fs_cutout`'s discard for leaves.
  - MDI: three draw lists (opaque, cutout, translucent).
  - LOD: far chunks take sky light from their column heightmap (`Uniform(15)` above, 0 below). A `Job::Light` variant per LOD level is unnecessary.
- **Multiplayer.** Light is derived from blocks, so clients compute it. `DayClock` is sim state the server will own and broadcast as ticks.

---

## 15. Bench additions (`bench.rs`; `key: value` and `BENCH_JSON`)

| Key | Meaning |
|---|---|
| `light.per_column` avg/p50/p99/max | worker time of column jobs (static region via `light_static`, and fly-throughs) |
| `light.visits` avg/p99 | BFS pops per column |
| `light.static_ms` | wall time of `light_static` for the static region |
| `light.dense_sky_chunks`, `light.dense_block_chunks`, `mem.light_bytes` | storage |
| `light.discarded`, `light.relight_jobs` | stale results; fallback jobs |
| `edit.relight` avg/p99/max (µs) | incremental relight time in the 200-edit stream test |
| `edit.light_chunks` avg, `edit.sync_chunks` avg, `edit.urgent_chunks` avg | dirty fan-out |
| `edit.total_main` avg/p99/max | relight + synchronous meshing per edit (the frame-blocking cost) |
| `edit.shaft_open`, `edit.shaft_seal` avg/max | worst case: 20 × break/place the stone cap of a 1×1 air shaft from y = 10 to the surface, in a settled session |
| `edit.glow_place`, `edit.glow_remove` avg/max | 20 × glowstone in a sealed 9×5×9 cave room |
| `mesh.per_chunk` (existing) | must include AO/light cost |
| per camera: `cutout_draws`, `cutout_quads`, `gpu_pass` | cutout cost (`forest` camera added) |
| `fly*.settle_ms`, `fly*.lit_per_s`, `jump12_24.fill` | stage throughput |
| `edit.cavern_open*`, `edit.corner_glow*` (review round 1): main thread, `_relight`, `_light/sync/urgent_chunks`, `_fallbacks`, `_frames_to_land` | the cross-column edits: 4 × 4 views, the sync budget, the urgent lane |
| `fly*.stream.recv` (review round 1) | taking results off the pool (must never wait) |
| `mem.quads_per_disc_column` (review round 1) | what `QUADS_PER_COLUMN_EST` estimates |

Every fly-through and the jump run at **noon (paused)**, so the numbers compare with Phase 4. `--time` changes it.

---

## 16. Test plan

### 16.1 Unit tests (pure, `cargo test`)

**`light/`**
- `Nibbles` get/set roundtrip; a Uniform densifies on a differing write.
- `compact`: collapses, opaque cells are don't-care, and an emitter inside stays readable via `effective_light`.
- **Sky basics** (a single column with a 9-column flat world):
  - 15 down through air to the ground;
  - leaves: 14, then 13 below the canopy, with a lateral fill of 14 next to open sky;
  - water: −1 per block, a seabed 15 deep at 0;
  - world top = 15;
  - nothing below the floor.
- **Block basics:**
  - glowstone: 15 at the cell, 14 at its neighbours, the diamond falloff (Manhattan), 0 at distance 15;
  - the lamp reaches 13 at its neighbours;
  - a wall stops light;
  - leaves cost 1.
- **Window exactness:** `light_column` for C equals brute-force from-scratch light computed on a 5×5-column world (Bellman-Ford over the whole world), compared on C, over 50 seeded random block fields (caves, leaves, water, emitters near borders and corners).
- **Load-order independence:** a streamer with a fake generator, settled with worker counts 1/2/7 and two camera approach paths, gives identical `ChunkLight` bytes (and mesh bytes) for every column in the inner disc.
- **Incremental equals from-scratch:** 500 seeded random place/break edits in a 3×3-column lit world give, after each edit, light equal to `light_static`. Edits include:
  - cave ceiling opened and sealed;
  - leaves and water placed under sky;
  - emitters placed and removed, and placed next to other emitters (the opaque-emitter refill case);
  - edits at x = 0/31 and z = 0/31, including the column corner;
  - edits at y = 0 and 255.
- **Named cases** (each asserts specific levels):
  - opening a cave ceiling pours 15 down the shaft and 14.. laterally;
  - sealing it (placing stone back) turns the whole shaft dark (the **down-15 removal** rule; this test fails without it);
  - glowstone across a column corner reaches all 4 columns, and removing it clears all 4;
  - removing one of two adjacent emitters keeps the other's field.
- **Dirty set:** a light change at a padding cell marks both chunks. A chunk-corner change marks up to 8. The 72-bit set never needs a slot outside 3×3.
- **Staleness:** an edit while a light job is in flight → the result is discarded, resubmitted, and the final light matches from-scratch.
- **Fallback:** an edit next to an unlit column → the lit columns go `Stale`, the urgent job lands, and the light equals from-scratch.

**`mesh.rs`**
- `vertex_ao`: none = 3, one side = 2, side + corner = 1, both sides = 0 (even with a corner).
- An inner corner (a block in an L) gives AO 0 on the shared corner; water quads give AO 3.
- **Flip:** one dark corner → the diagonal avoids it, for each of the 4 corners and each face. Uniform → no flip. Extend the `decode_corner` test to the flipped vertex order + ao/light lookup.
- **Smooth light:** an opaque side sample is substituted by C; both sides opaque → the corner is C; dark air is not substituted (it averages down); fractions survive (sum 59 → w3 nibble 14, frac 3).
- Emissive faces: glowstone faces have block sum ≥ 60 on every corner.
- Quads at a chunk-border corner read the neighbour chunks' padded light (three chunks with distinct light constants).
- `Quad` roundtrip with sky/block 0..60, flip and AO extremes; `merge_key` distinguishes light fractions.
- Fancy/fast face rule table (leaves|leaves, stone|leaves, water|leaves, leaves|water). A full leaves chunk in fancy mode = `MAX_QUADS_PER_CHUNK` quads.
- `CORNER_DELTAS` match `Face::corners()`.

**`sim/time.rs`, `atmosphere.rs`, `texture.rs`, `renderer.rs`, `cli.rs`, `script.rs`**
- `parse_time`: `"06:00" → 0`, `"12:00" → 6000`, `"18:00" → 12000`, `"00:00" → 18000`, `"05:59" → 23983`, `"24000"` accepted, `"25:00"`/`"-1"` rejected. `format_time ∘ parse_time` roundtrip.
- `DayClock`: 20 min → rate 1.0; pause; `skip_hours`; `at(alpha)` interpolates.
- `celestial_angle`: 6000 → 0, 18000 → 0.5. Sun: up at noon, down at midnight, east (+X) at 06:00, west at 18:00, with z > 0 at noon (tilt).
- `SkyState::at(6000)` equals the Phase 3 constants (sky colours, sky light 1, glow 0, stars 0). Night sky light ≥ 0.2. Keyframe interpolation is continuous: no jump over a fine sweep of `t`.
- `light_mult` CPU mirror pinned at sample points, with the WGSL lines `include_str!`-checked.
- Uniform layout test (288 B, field order).
- `LeavesCutout` mip coverage within tolerance. `Leaves` is byte-identical to its Phase 4 snapshot. Glowstone, Lamp, Sun and Moon snapshot hashes.
- CLI: `--time 18:30`, `--time 13000`, bad values; flags. Script: every new command parses, errors name the line.

### 16.2 Visual checks (headless, release; read every PNG)

All runs go in the scratchpad `phase5a/`, filenames prefixed by role.
- **Spawn at four times:** `--screenshot --time 06:00 / 12:00 / 18:00 / 00:00`.
  - Sunrise glow on the east horizon at 06:00, and on the west at 18:00.
  - Noon looks like Phase 4 except for AO and shadows, and the sky is identical apart from the sun.
  - Midnight: blue-dark terrain, readable silhouettes, stars, the moon, no star flicker (compare two renders 1 tick apart while paused: identical).
- **Poses:**
  - `cave` (dark, ambient visible, not black);
  - `forest` (fancy leaves with holes, AO under canopies; repeat with `--fast-leaves` and compare with the Phase 4 forest shot);
  - `underwater` (seabed darkens with depth);
  - `mountain` at 18:00 (fog colour toward the sun).
- **AO close-up:** a staircase and an L-corner; the diagonal flip shows no streaks.
- **Seams:** a glowstone at a column corner (script), viewed from the 4 sides: no light seam at chunk borders.
- **Determinism:** the spawn PNG is byte-identical across 2 runs and across `VOXEN_WORKERS=1` vs default.

### 16.3 Gate scripts (`scripts/`, run from the scratchpad)

| Script | Covers |
|---|---|
| `light_cave_open.vxs` | Builds a sealed room under the surface; `expect light` 0 inside; breaks the ceiling; `expect light` 15 down the shaft and 14 beside it; `shot`. |
| `light_cave_seal.vxs` | Continues: places the cap back; `expect light` 0 down the shaft (down-15 removal); `shot`. |
| `light_emitters.vxs` | Glowstone then lamp in the dark room; `expect light` 15/14/13 at distances 0/1/2 (block channel); removes the glowstone, so the lamp's field remains; `shot` at midnight and at noon. |
| `light_border.vxs` | Glowstone at a column corner (31, y, 31); `expect light` in all 4 columns; break it; `expect` 0; `shot`. |
| `light_leaves.vxs` | A leaf canopy over flat ground: `expect light` 14 under 1 leaf, 13 under 2; `leaves fancy` shot, `leaves fast` shot; `ao off` shot. |
| `day_cycle.vxs` | Spawn at `time 06:00`, `12:00`, `18:00`, `00:00`; `shot` each (with F3 at 00:00); `expect time`. |

### 16.4 Bench acceptance (release, M5 Pro, 1080p)

Step 0 of §18 records Phase 4 baselines on the same machine. Targets:

| Metric | Target |
|---|---|
| `light.per_column` | avg ≤ 1.0 ms, p99 ≤ 3.0 ms |
| settle at R12 (`fly*.settle_ms`, screenshot settle) | ≤ 2 × Phase 4 |
| `mesh.per_chunk` | avg ≤ 0.35 ms, p99 ≤ 0.7 ms |
| `edit.relight` | p99 ≤ 1 ms |
| `edit.shaft_*`, `edit.glow_*` | max ≤ 3 ms |
| `edit.total_main` | p99 ≤ 4 ms |
| fly `frame_cpu` p99 | ≤ Phase 4 + 0.5 ms |
| fly `frames_over_16_6` | not attributable to stream/edit (`stream.tick` p99 ≤ Phase 4 + 0.3 ms) |
| fly holes inside fog start | 0 |
| fly600 `lag_blocks` max | ≤ Phase 4 + 16 |
| `gpu_pass` per camera (hot) | ≤ 1.3 × Phase 4 |
| `mem.light_bytes` at R12 | ≤ 48 MB |

Windowed frame timing (autopilot) stays deferred to the human, as in Phase 4.

---

## 17. Risks and decisions under watch

- **Settle time.** Light adds a dependent stage and a ring of generation. If settle exceeds 2×, levers in order:
  1. ocean seeding (§5.3 lever);
  2. skip the light job's margin columns' BFS when the margin is all sky (uniform air above `top_solid`);
  3. per-chunk sky "all-15" flags from generation, to skip gather.
- **Main-thread relight spikes** from the shaft worst case: bounded (≤ ~150k cells) and measured. If `edit.shaft_*` max > 3 ms, move edits with > 32k removal cells to an urgent worker relight of the 3×3 (the fallback path already exists).
- **Mesh cost growth** from AO/light: the occluder-bits lever (§8.6).
- **Cutout overdraw** on TBDR: one pipeline only for leaves, and discard never in the opaque pipeline. Measure the `forest` camera.
- **Uniform toggles vs remesh:** only `fancy_leaves` remeshes (background, nearest first, a brief mix of modes on screen; accepted).
- **The F-key row on macOS** may need Fn. The README says so.

---

## 18. Implementation checklist (in order; tests with each step)

0. **Baselines:** on the current tree, `--bench` (R12 and R24), spawn/forest/cave screenshots and every gate script. Logs and PNGs go in the scratchpad `phase5a/impl_baseline_*`.
1. **Blocks and textures:**
   - `light_opacity`, `emission`, `occludes_ao`;
   - `RenderLayer::Cutout`; Leaves non-opaque;
   - `Glowstone`, `Lamp` (ids 12, 13);
   - `Tex` additions and tiles; the hotbar change;
   - update the `block.rs`/`texture.rs` tests.
2. **`light/mod.rs` storage** + tests.
3. **`light/propagate.rs`** + **`light/column.rs`** (`light_column`, `light_static`) + the brute-force exactness tests.
4. **World:** light map, `light_at`, `last_edit_epoch` map, `DirtyChunks::old`, `Neighbourhood` light capture, `MeshInput.light`/`opts`, missing-light rules.
5. **Mesher:** face rule with `MeshOpts`, cutout range and `[u32; 9]`, new bound, AO, smooth light, emissive floor, flip, fraction bits, `merge_key` + tests. Update phase2 §7's table.
6. **Shader/renderer/chunk_store:** uniform, light decode and curve, `fs_cutout`, pipeline and pass order, cutout draw list, index buffer size. Static scenes call `light_static`. Screenshot the `big` scene at noon and look.
7. **Workers + streamer:** `Job::Light`, scratch, `submit_front`, `LightState`, readiness, ring 2, `UNLOAD_MARGIN = 4`, scheduling, `apply_light` staleness, unload/restore, settle + tests (load-order determinism, staleness, existing stream tests updated for ring 2).
8. **Incremental relight:** `ChunkView`, `relight_edits`, the `apply_edit` rewrite (EditRecord, budget, urgent lane, fallback), `Session` plumbing + random-edit and named tests.
9. **Day/night:** `DayClock` in `Sim`, `SkyState`, `sky_base`, glow, sun/moon, stars, dither, fog + tests; screenshots at four times.
10. **Settings and controls:** `GraphicsSettings`, F6-F10, CLI flags, `Environment`, F3 lines, script commands + tests.
11. **Cutout mips** (coverage-preserving) + test; forest screenshots fancy vs fast.
12. **Scripts** (§16.3): run all old and new scripts and read every PNG.
13. **Bench fields** (§15). Run R12/R24 and compare against step 0. Tune via the §17 levers if needed.
14. **Docs:**
    - AGENTS.md: layout rows; light/leaves/ranges/bound/uniform/pass-order invariants; remove "leaves are opaque" and "light_factor(15) placeholder";
    - README: controls and flags;
    - notes.md: decisions, bench table, session log;
    - this doc: §20 deviations and measured numbers.

    `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.

---

## 19. Resolved differences from the research reports

- **Report 1, analytic vertical pass through water/leaves ("a flat ocean costs zero BFS"):** not adopted. Prelighting attenuated runs and then early-outing on "neighbour ≥ candidate" stops propagation: a pocket beside a prelit water column is never reached, because the prelit cells are never queued. Only sky-15 cells are prelit, and the BFS walks water. The correct variant (seeding prelit cells whose lateral neighbour is darker than level − 1) is the documented lever.
- **Report 1, FIFO add queue:** replaced by a **16-bucket queue** (Dial). Each cell is final on its first pop, which suits both the job and edits, and the Starlight pop-time check is kept anyway.
- **Report 1, "relight edits larger than ~4k voxels via jobs":** made concrete as `INCREMENTAL_MAX = 512` edits per call, or any unlit column in a 3×3 → `Stale` + an urgent light job.
- **Report 1, the light dirty set fed to `mark_dirty` (tier 0):** replaced by a **synchronous 2 ms budget plus an urgent lane** (front of the board, outside the cap, applied outside the budget). Tier 0 can sit behind up to `max_in_flight` queued jobs.
- **Report 2, the AO toggle via remesh or mesher flag:** made a **shader uniform** instead (no remesh). Only fancy/fast leaves remeshes.
- **Report 2, fancy leaves with the existing leaves texture:** a separate `LeavesCutout` layer instead, so fast leaves stay byte-identical and each mode gets correct mips (the alpha-weighted RGB would brighten fast leaves at distance).
- **Report 2, `MAX_QUADS_PER_CHUNK` "raise or test":** raised to the general 6 × volume bound (4.7 MB of indices), which also covers future glass.
- **Reports 2/3, the light curve:** Minecraft's order (gamma *after* summing sky and block; report 3 applied it per channel), plus an explicit **perceptual → linear `pow 2.2`**. Neither report addressed this, and without it every level would read too bright against Minecraft (multiplying linear albedo by 0.5 looks like 0.73).
- **Report 3, the ambient default of 0.03-0.05 linear:** now 0.15 *perceptual* (≈ 0.015 linear). This is the same intent, expressed in the space where the curve lives.
- **Report 3, moon phases and moon-phase light:** dropped (a single full moon, constant night light 0.24). They add tiles and state for no lighting gain.
- **Report 3, the sun path tilt of 20-25° (BSL −20..−40):** fixed at **20°** toward +Z.

---

## 20. Implementation notes and deviations

Implemented 2026-10-14 (258 unit tests after review round 1). 249 unit tests (light: brute-force window exactness over 50 random worlds, 500 random incremental edits vs from-scratch, named cave/seal/corner/emitter cases, load-order independence across worker counts and approach paths, in-flight staleness, fallback, urgent lane, leaves-mode remesh). All 20 gate scripts pass (6 new lighting ones). Screenshots are byte-identical across runs and worker counts.

### 20.1 Measured (release, M5 Pro, 16 workers, 1080p, default seed)

Logs: session scratchpad `phase5a/impl_bench_final_r12.txt`, `impl_bench_final_r24.txt`; Phase 4 baseline `impl_baseline_bench_r12.txt` (same machine). *Review round 1:* those two logs predate the last `stream.rs` change of the implementation (the `QUADS_PER_COLUMN_EST` raise: they still show mid-stream pool growth and a smaller pool). The numbers after review round 1, from the shipped code, are in §20.4.

| Metric | Target | Phase 4 | Phase 5a |
|---|---|---|---|
| `light.per_column` (static region, all cores) | avg ≤ 1.0, p99 ≤ 3.0 ms | | 0.35 / 1.21 ms |
| `light.per_column` (fly600, utility QoS) | | | 0.74 / 3.15 ms |
| settle R12 (`fly50/200/600.settle_ms`) | ≤ 2 × Phase 4 | 28 / 47 / 38 ms | 52 / 72 / 63 ms (1.85× / 1.53× / 1.63×) |
| settle R24 (`r24.settle_ms`) | | 122 ms | 195 ms (1.6×) |
| `mesh.per_chunk` | avg ≤ 0.35, p99 ≤ 0.7 ms | 0.137 / 0.62 | 0.222 / 0.53 ms |
| `edit.relight` (200 surface edits) | p99 ≤ 1 ms | | 4 µs avg, 29 µs p99, 32 µs max |
| `edit.shaft_open` / `shaft_seal` max | ≤ 3 ms | | 0.88 / 0.77 ms |
| `edit.glow_place` / `glow_remove` max | ≤ 3 ms | | 0.24 / 0.23 ms |
| `edit.total_main` | p99 ≤ 4 ms | | 0.52 ms (max 0.57) |
| fly `frame_cpu` p99 (50/200/600) | ≤ Phase 4 + 0.5 ms | 1.33 / 2.28 / 2.32 | 1.33 / 1.49 / 1.44 ms |
| fly `stream.tick` p99 | ≤ Phase 4 + 0.3 ms | 0.30 / 0.35 / 0.33 | 0.34 / 0.41 / 0.48 ms |
| fly holes inside fog start | 0 | 0 | 0 |
| fly600 `lag_blocks.max` | ≤ Phase 4 + 16 (31.8) | 15.8 | **34.6-35.3** (miss, see 20.3) |
| `gpu_pass` per camera (hot) | ≤ 1.3 × Phase 4 | spawn 0.169, horizon 0.128, down 0.466, cave 0.115 | fancy 0.227 / 0.196 / 0.596 / 0.155 (1.28-1.53×); fast leaves 0.213 / 0.165 / 0.554 / 0.142 (1.19-1.29×) |
| `mem.light_bytes` at R12 | ≤ 48 MB | | 9-12 MB (R24: 35-42 MB) |

Also: `light.visits` 9.1k avg / 52k p99 per column; dense sky chunks ≈ 1 per column; dense block-light chunks 0 in generated terrain; `light.discarded` 0 and `light.relight_jobs` 0 in the edit bench (every player edit relit incrementally, `edit.urgent_chunks` 0: the light fan-out fits the 2 ms sync budget); `fly600.lit_per_s` 488.

### 20.2 Deviations

- **Ambient default 0.25, not 0.15.** At 0.15 a torch-less cave rendered at sRGB ≈ 8/255 (black on screen); 0.25 gives ≈ 25/255 stone with visible AO. Still configurable (`--ambient`).
- **AO steps are linearised** (`pow(0.4 + 0.2·ao, 2.2)`): Minecraft's 1/0.8/0.6/0.4 act on gamma-space colour; applied to our linear albedo they darkened corners by only 8% (invisible).
- **Sun and moon are painted with their alpha (`mix`), not added**, at half-size 0.1 / 0.07 (design 0.12 / 0.08): the added sun washed its rim into one white square. Phase 6 HDR can make it additive again. The body basis uses the sun path's axis `R_x(20°)·Z` as u (the design's `cross(s, X_tilted)` degenerates at sunrise and sunset); stars rotate with `R_z(−θ)·R_x(−20°)`.
- **The dither is applied in output (sRGB) space** via `pow 1/2.2` and back, so it is ±0.5 of an 8-bit step at every brightness.
- **One relight batch per `apply_edit` call.** Relighting edits one by one after all blocks are set would read the stale ("don't care") light of later edits' cells; the batch removes all old light first, then seeds and re-adds (tested equal to from-scratch). ~~Incremental only when every edit lies in one column~~ *Review round 1:* incremental for edits within 2 × 2 columns (a 4 × 4 view, §7.2); wider fills take the fallback (urgent light jobs).
- **The light job window is 64 wide** (a sentinel ring, no x/z bounds checks), and it **skips everything above the highest top** (open sky reads as 15) and above emitter reach for block light. This halved the job (0.53 → 0.35 ms avg) without changing results (the exactness tests cover it). Chunks holding one value are emitted as `Uniform` without packing.
- ~~**Workers run at utility QoS on macOS**~~ *Review round 1: per-job lanes* (`workers::Lane`, `qos::set_worker_qos(lane)`): interactive jobs (the urgent lane, tiers 0-1: within 2 columns or in view) run at the default class, bulk (tier 2) at utility; a worker switches class only when the lane changes. All-utility starved as soon as anything else used the CPU (§20.4). `VOXEN_WORKER_QOS=default|utility` forces one class.
- **`VertexOut` folds the face shade into `light.z`** (AO × shade): one varying fewer.
- **`apply_fog` skips the sky colour** (two HG terms) for unfogged fragments.
- **Underwater fog colour darkens with the sky light** (it stayed noon-bright at night); unchanged at noon.
- **`merge_key` returns `u128`** (73 bits: layer, lowered, 4 × AO, 4 × 6-bit sky and block quarter levels).
- **`relight_edits` returns `Relight { dirty: Vec<ChunkPos>, visits }`**; the 72-slot dirty set is a `u128` inside `ChunkView`.
- **`QUADS_PER_COLUMN_EST` 4,500 → 6,500**: fancy leaves raise forest-heavy flights to ~4,300 quads per column, and the pool grew mid-stream (a full-pool copy). Static uploads reserve their quads (+25% for edits). *Review round 1:* per column of the mesh disc + 2 (was the unload ring R + 4), since meshes beyond R are now dropped at each sweep (§20.4).
- **`World::reserve` reserves the light map too** (a light-map rehash on a render-distance jump was a 22 ms tick).
- **The shaft bench measures a 1×1 shaft in rock**: light can't spread sideways there, so the worst case is far cheaper than the design's "cylinder of radius 14" estimate. *Review round 1:* the bench adds a cavern at a column corner and glowstone at a column and chunk-y corner (§20.4).

### 20.3 Misses and levers

- **fly600 `lag_blocks.max` 35 blocks (target 31.8).** Holes never come inside the fog start (0 frames), so nothing is visible. *Review round 1:* with per-job lanes 25.7-34.8 over four idle R12 runs (all-utility 28.2-35.4 in the same session: the idle metric is noisy), 25.8 at R24 under 12 busy loops (all-utility: 434.6 and 62 hole frames).
- **GPU pass 1.28-1.53× with fancy leaves** (1.19-1.29× with fast leaves). ~~the cost is more geometry and varyings~~ *Review round 1, corrected attribution:* with fast leaves the quads per camera are identical to Phase 4 and the pass is still 1.13-1.29×, so about 20% is the new vertex and fragment path itself (light decode with fractions, wider varyings, the per-fragment curve; moving the curve per vertex measured the same, so it is not one term); fancy leaves add their geometry and cutout overdraw on top. AO off saves nothing on the GPU (it never did: it was a uniform `mix`; now ao = 3 is baked). Levers: a Minecraft-style lightmap texture lookup instead of the curve, Phase 6 greedy meshing, cave culling. Absolute cost at R12: 0.03-0.13 ms per frame.
- Windowed frame timing with lighting is deferred to the human (agents never open the window).

### 20.4 Review round 1

Fixes (each with a regression test where it is pure logic):
- **Worker QoS lanes** (§20.2). Under 12 busy shell loops at R24 (`--fly-seconds 5`), per-lane vs all-utility: fly settle 530-580 vs 680-2,320 ms, `r24.settle` 563 vs 3,187 ms, jump 12 → 24 0.85 vs 1.92 s, fly600 lag 25.8 vs 434.6 blocks with 0 vs 62 hole frames. Idle R12, four runs each: `frame_cpu` p99 1.28-1.84 ms per lane vs 1.18-1.41 all-utility (target ≤ 2.82).
- **Result queue.** The `mpsc` channel's receiver spins while a sender finishes writing a slot it reserved, and a starved worker made the frame thread wait 5-80 ms in `try_recv` under load (priority inversion). Results now go into a `Mutex<Vec<Done>>` that the frame thread only `try_lock`s (a contended frame takes its results next frame). New bench field `stream.recv`: max 0.04-0.07 ms in every run, 0.036 ms under 12 loops; `stream.tick` max under load 0.49-0.73 ms.
- **Relight view over 2 × 2 columns and `RELIGHT_BUDGET`** (§7.2, §7.4). A cross-border fill relights incrementally (test `cross_border_fill_relights_incrementally`); a relight past 3 ms hands its view to light jobs (test `relight_over_budget_falls_back`).
- **Missing light fails closed** in streamed worlds (`World::streamed`, `MeshPlan::Unlit`, `RelightRefused::Unlit`).
- **AO baked into meshes** (`MeshOpts::ao`, §8.4), **`FLAG_EMISSIVE`** (§8.5).
- **Shader:** energy-conserving stars, upright anti-aliased sun with a hot core and a halo, a luminance-based ambient floor scaled by brightness (§10.2, §10.4). **Distant water turns opaque** between half the fog start and the fog start (not underwater): at a grazing view the seabed behind the unfogged surface was already fogged toward the sky, a lavender band along the sea horizon at sunset (Phase 4 had a darker-blue one).
- **GPU memory follows the mesh disc.** Meshes beyond R are dropped at each sweep (the fog ends inside R) and remeshed on return; the pool is reserved for the disc + 2 columns × 6,500. Per disc column: 3,100-3,900 (fly50/600, R24 settle), 4,700-4,800 in fly200 (forests) at both R12 and R24, so a smaller estimate grew the pool mid-flight at R24 (tried: 4,000 + 30,000/R). R24: pool 210 MiB (was 243), `r24.mem.gpu_allocated_bytes` 225 MB (was 260; Phase 4 167), total 441 MB (was 475); R12 fly 69 MB allocated (was 88-115 with growth). No mid-stream growth in the R12 or R24 runs.

New bench cases (§15), release, idle R12 (`fix1/fix_qos_lane_2.txt`; logs in the session scratchpad `phase5a/fix1/`):

| case | main thread avg / max | relight avg / max | light chunks | sync / urgent | frames to land |
|---|---|---|---|---|---|
| `edit.cavern_open` (cap of a 30×60×30 cavern at a column corner) | 2.20 / 2.27 ms | 1.22 / 1.60 ms | 12 | 5.3 / 6.7 | 2 |
| `edit.cavern_open_undo` (seal) | 2.43 / 2.61 ms | | | | 2 |
| `edit.corner_glow` (column + chunk-y corner, inside the cavern) | 2.97 / 3.32 ms | 0.34 / 0.49 ms | 8 | 8 / 0 | 0 |
| `edit.corner_glow_undo` | 2.81 / 3.48 ms | | | | 0 |

At R24 (more streaming in the background) the same cases read 2.2-4.8 ms. **New miss:** `corner_glow` is over the 3 ms single-edit target at its max. The relight is 0.3 ms; the rest is the 8 block-dirty chunks meshed synchronously (needed for a crack-free corner edit), each a cavern chunk with many faces (~0.33 ms). Levers: mesh the block-dirty set in parallel, or Phase 6's faster mesher. The cavern relight (1.2-2.1 ms) stays inside `RELIGHT_BUDGET` (0 fallbacks).

Rejected or deferred:
- Sky light split into ambient + direct sun: a Phase 6 shadow prerequisite, not a 5a defect (note below).
- The GPU shading cost: attribution corrected (§20.3); the lightmap texture is the lever, not done in this round.

**Phase 6 note (shadows).** `light_mult` uses one isotropic sky term, calibrated so daytime level 15 = 1.0. Real-time sun shadows can't multiply that whole term (shadowed surfaces would lose the sky ambient too): it must become ambient sky + direct sun (N·L × shadow, from the same `SkyState::sun_dir`), which changes the noon calibration and the `sky_light` keyframes.

