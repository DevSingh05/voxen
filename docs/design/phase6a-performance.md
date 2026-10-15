# Phase 6a design: greedy meshing, GPU-driven culling, far-terrain LOD

Status: implemented (2026-10-15); measured numbers and deviations in §20. Owner: lead engineer. Numbers marked *estimate* are the design's. Measured `--release` numbers, tuned constants and deviations go in §20 once implemented.

Scope:
- **Greedy meshing.** Coplanar faces are merged only when the merged quad shades exactly like the faces it replaces. This is proved by a rasterising unit test and by screenshots against the unmerged path. `MeshOpts::greedy` turns merging off for comparison.
- **Faster edits.** The up-to-8 chunks an edit dirties are remeshed in parallel on a small pool of interactive threads. The worst edit (glowstone at a chunk corner in a cavern) must stay under 3 ms.
- **GPU-driven chunk culling.** A compute pass does frustum and face-direction culling per *meshlet* (≤ 128 quads) and compacts the survivors in order. All opaque terrain is then drawn with **one** `draw_indexed_indirect`. The CPU direct-draw path stays as the reference and the automatic fallback.
- **Far-terrain LOD.** Rings of heightmap tiles (2×, 4×, 8×, optionally 16× coarser horizontally, vertical resolution kept at 1 block) are sampled from the deterministic worldgen on the workers and meshed by a heightmap mesher that shares the greedy merge and the light/AO rules.
  - With the default 3 levels the horizon is ≥ 4× the full-detail radius at every R, and 8× at R 12.
  - Ownership is decided per footprint. Skirts close the borders, and dithered cross-fades hide ownership changes.
  - The fog end moves out with a hole guarantee proved like Phase 3's.
  - Player edits survive at LOD distance through per-column surface summaries.
- Bench fields, gate scripts and documentation updates.

This builds on Phases 2-5b and keeps them in place:
- the 16-byte quad (bits 29-31 of word 0, reserved since Phase 2, are taken; nothing else moves);
- the pooled quad buffer, slot table and shared index buffer;
- `Arc<Chunk>` snapshots and the world epoch;
- the streamer's column state machine and worker lanes;
- the synchronous edit path;
- the light curve, fog and pass order;
- persistence (no format change).

Everything below is decided. "Rejected" notes give the reason, so later phases don't reopen a choice without new data.

---

## 1. Decisions at a glance

| Topic | Decision | Why |
|---|---|---|
| Merge rule | Two faces merge iff their packed attribute words (w1, w2, w3) are equal. A merge along u also needs every channel to satisfy c0 == c1 and c3 == c2; a merge along v needs c0 == c3 and c1 == c2. | Equal keys alone stretch one AO gradient over a wide quad. Under the axis rule the field inside each triangle is the same affine function, and the flip is provably false (§3.2). |
| Mesher | Bitmask visibility (u64 rows over the padded snapshot), then per-slice greedy over a 32×32 key grid. Greedy off = the same code with no extension. | Per-face neighbour lookups disappear. `corner_light` stays the cost centre, so mesh time stays ≈ Phase 5b. |
| Reference | The Phase 5b per-face mesher moves to `mesh/reference.rs` (`#[cfg(test)]`). The greedy-off output must equal it as a multiset over the static region. | Proves the bitmask culling equals `face_visible` at scale. |
| Texture tiling | No shader change: `uv = UVS[corner] * (w, h)` with a repeating sampler. No `fract`. | Continuous UVs give continuous derivatives, so there are no mip seams. |
| T-junctions | Opaque and cutout quads are pushed out in their plane by 1/64 px (screen-space ε) in the vertex shader. Water is not. | Merged quads create T-junctions. A sub-pixel overlap closes rasteriser cracks invisibly. |
| Vertex decode | One `vertex()` function for chunk and LOD quads, chosen by the slot (`origin.y < 0` ⇒ LOD level `−origin.y`). `vs_main` loses its inline copy. | The byte-identical-to-5a reason for the copy no longer holds, since merged quads change pixels anyway. |
| Edit latency | `SyncMesher`: 7 persistent user-interactive threads plus the main thread mesh an edit's batch (block-dirty plus nearest light-dirty, ≤ 16) in parallel. | 8 cavern chunks take 3-6 ms serially and ≈ 1 chunk time in parallel. |
| GPU culling | Meshlets of ≤ 128 quads with their own AABB. 3 compute dispatches (cull + local scan, group scan, scatter) give an **in-order** visible list, then one `draw_indexed_indirect` with 768 indices per instance. | On Metal `multi_draw_indexed_indirect` is a CPU loop and `MULTI_DRAW_INDIRECT_COUNT` doesn't exist. A single indirect draw is O(1) CPU on every backend and needs no `INDIRECT_FIRST_INSTANCE`. |
| What stays on the CPU path | Cutout, water and fading draws, plus everything when the GPU path is off. | Back-to-front order (water), discard overdraw (cutout), few draws. |
| Path choice | `--draw-path auto\|direct\|gpu`. In play, `auto` picks gpu when the downlevel flags allow it; headless tools pick direct (the deterministic reference). | The direct path is sorted, so it gives byte-identical PNGs with any worker count. |
| Occlusion (Hi-Z / cave culling) | Not in 6a. The bench measures `dark_quads` (the share of drawn quads with no light at any corner) to size it. | Hi-Z pops one frame late, TBDR already rejects hidden fragments, and greedy cuts vertex work. Cave culling gets measured, not guessed. |
| LOD cell | Level L cell = 2^L × 2^L blocks horizontally, 1 block vertically. A tile is 32×32 cells, full height (one slot). | Exact heights keep sea level and silhouettes. One slot per tile keeps draws low. |
| LOD source | Pure worldgen sampling at cell min-corners (a coarse sample is one of the finer samples), plus surface summaries for modified columns. | Deterministic, cheap (no voxels), and edits don't vanish at distance. |
| LOD mesher | A dedicated heightmap mesher. It calls `face_visible` for every pair, shares the greedy merge, `vertex_ao`, the smooth-light corner rule and the water-depth rule, and emits skirts at quadrant edges. | A volumetric remesh of 8 sections per tile costs ≈ 10× more. Skirts can't be expressed in the voxel rule. |
| Rings | Level 1 covers a disc of r tiles (including under full detail, as a fallback). Level L ≥ 2 covers an annulus from r/2 − 2 to r tiles, with r = max(12, R/2 + 3). | Clipmap layout: every level has about the same tile count and ≈ 4 px cells at its inner edge. |
| Ownership | Per *footprint*: quadrant q of a level-L tile is the footprint of one level-(L−1) tile (one column for L1). It is drawn iff the tile is ready and the footprint isn't covered by finer levels. | No overlap, no z-fighting, no discard in the steady state. The CPU picks ranges; the GPU path checks a 4-bit mask. |
| Seams | Skirts on every quadrant edge, down to `min(h_a, h_b) − (4·2^L + 4)`. Greedy merges never cross quadrant lines. | Closes height steps between levels. A test bounds the true deficit. |
| Popping | A 0.5 s complementary-dither cross-fade on every ownership change, through a `fade` pipeline used only by fading draws. Retiring meshes stay until their fade ends. | Opaque cross-fade without blending or z-fighting: each pixel belongs to exactly one representation. |
| Fog | Fog end = (r − 1.5)·32·2^Lmax, with the same proof as `fog_range`. The distant-water-opaque rule keys on the full-detail fog start (new uniform). | 8× the full-detail fog end at R 12. Water keeps the 5b look. |
| Quality toggle | `--lod 0..=4` (default 3), F4 cycles it, script `lod N`. | Off = Phase 5b behaviour. |

---

## 2. Module layout

| File | Change |
|---|---|
| `src/mesh.rs` → `src/mesh/mod.rs` (moved with `git mv`) | Types, `Quad` (y high bits), `QuadDesc`, `face_visible`, `corner_light`, `smooth_corner`, water depth, `attr_key`, `mesh_chunk` (now greedy), `ChunkMesh` (+ `unit_faces`, `dark_quads`, `meshlets`). |
| `src/mesh/greedy.rs` (new) | Block-class masks, visible-face masks, the 32×32 bit transpose, `SliceGrid`, `merge_slice` (used by chunks and LOD). |
| `src/mesh/reference.rs` (new, `#[cfg(test)]`) | The Phase 5b per-face mesher, verbatim, as a test oracle. |
| `src/meshlet.rs` (new, pure) | `MeshletLocal`, `build_meshlets`, the GPU `Meshlet` layout (32 B), the CPU reference `meshlet_visible`. |
| `src/sync_mesh.rs` (new) | `SyncMesher`: persistent interactive helper threads for edit remeshes. |
| `src/gpu_cull.rs` (new, wgpu) | Meshlet buffer + CPU mirror, visible list, indirect args, cull pipelines and dispatch, `DrawPath`. |
| `src/cull.wgsl` (new) | `cull_local`, `cull_scan`, `cull_scatter`. |
| `src/lod/mod.rs` (new, pure) | `LodKey`, `Footprint`, ring maths, `lod_fog_end`, constants. |
| `src/lod/sample.rs` (new, pure) | `LodGrid` sampling from `Generator` (+ summaries), `ColumnSummary`. |
| `src/lod/mesh.rs` (new, pure) | `mesh_tile` → `LodMesh` (skirts, quadrant ranges). |
| `src/lod/coverage.rs` (new, pure) | Ownership masks, event-driven updates, fades, nearest uncovered footprint. |
| `src/lod/rings.rs` (new, pure, generic over `MeshSink`) | `LodRings`: tile state machine, scheduling, apply budget, unload, retirement. Owned by `Streamer`. |
| `src/stream.rs` | Owns `LodRings`; `Job::Lod`/`Job::Summary`; `drawn`/`retiring` per column; parallel `apply_edit`; LOD-aware hole queries and settle; `MeshSink` additions. |
| `src/workers.rs` | `Job::Lod { ticket, key, source, overrides }`, `Job::Summary { col, chunks }`, `Output::Lod`, `Output::Summary`. |
| `src/worldgen/mod.rs` | `ColumnSource::lod_grid` (default `None`; `Generator` implements it). |
| `src/worldgen/terrain.rs` | `ClimateCache` (a reusable grid cache), `pub(crate)` `height`/`local_fields`/`column_info` for the LOD sampler. |
| `src/save/io.rs`, `src/save/store.rs` | `IoRequest::Summary(col)`: read + decode + summarise a stored column on the I/O thread. No format change. |
| `src/chunk_store.rs` | LOD residency (`upsert_lod`, `remove_lod`), `slot_info` buffer (owner mask, fades), meshlet registration, LOD and fade draw lists. |
| `src/renderer.rs` | Unified decode pipelines (opaque, cutout, fade, water, meshlet), CameraUniform 304 → 320 B (`lod` vec4), `DrawPath`, compute + render recording, `FrameInfo` additions. |
| `src/shader.wgsl` | `vertex()` (scale, y high bits, ε), `vs_main`, `vs_fade`/`fs_fade`, `vs_meshlet`, water far rule on `lod.x`. |
| `src/atmosphere.rs` | `view_fog(R, levels)`. `follow_fog_end` is unchanged and fed the LOD-aware hole distance. |
| `src/settings.rs` | `MeshOpts::greedy`; `GraphicsSettings::{greedy, lod_levels, draw_path}`. |
| `src/cli.rs`, `src/input.rs`, `src/app.rs`, `src/session.rs`, `src/script.rs`, `src/headless.rs`, `src/ui/hud.rs` | Flags, F4, fades with dt, fog target, script commands, F3 lines. |
| `src/bench.rs` | §15. |
| `scripts/lod_*.vxs`, `scripts/greedy_*.vxs` | §14.3. |

Archived (moved, logged in `archive/README.md` with date 2026-10-15):
- `vs_main`'s inline copy of the vertex body → `archive/src/shader_vs_main_inline_phase5b.wgsl`, with the `vertex_bodies_match` test;
- `merge_key` and its test → `archive/src/mesh_merge_key_phase5a.rs` (replaced by `attr_key`).

---

## 3. Greedy meshing (`mesh/mod.rs`, `mesh/greedy.rs`)

### 3.1 Quad format (Phase 2 §7, updated there too)

Only word 0 bits 29-31 change. They were reserved "LOD level" and now hold **y bits 5-7** for LOD quads (0 in chunk quads). The LOD level lives in the slot (§4.1).

| word | bits | field |
|---|---|---|
| w0 | 0-4 | x (chunk: block 0..31; LOD: cell 0..31) |
| w0 | 5-9 | y bits 0-4 |
| w0 | 10-14 | z |
| w0 | 15-19 | w − 1 along the face's u axis (merged extent, 1..32) |
| w0 | 20-24 | h − 1 along v |
| w0 | 25-27 | face |
| w0 | 28 | flip |
| w0 | 29-31 | **y bits 5-7 (LOD only; y 0..255)** |
| w1-w3 | | unchanged (layer, flags, depth, AO, light) |

`Quad::pack` debug-asserts `pos.y < 256` and `pos.x, pos.z < 32`. `mesh_chunk` never emits y ≥ 32, and a test asserts it.

### 3.2 The merge rule and its proof

**Key.** `attr_key(q: Quad) -> [u32; 3] = [w1, w2, w3]` of the packed *unit* quad. Equal words ⇔ equal layer, lowered, emissive, the 4 depths, 4 AO, 4 sky and 4 block values.

**Uniformity flags,** computed once per face from the `QuadDesc` arrays. Each test runs over the four channels AO, sky, block and depth:
- `uc` (may merge along u): `c[0] == c[1] && c[3] == c[2]`;
- `vc` (may merge along v): `c[0] == c[3] && c[1] == c[2]`.

They are functions of the key, so they are stored beside it (`SliceGrid::flags`), not in it.

**Rule.** A w×h rectangle of visible faces in one slice merges iff:
- all keys are equal;
- w > 1 ⇒ `uc`;
- h > 1 ⇒ `vc`.

**Proof sketch (in the doc comment of `merge_slice`).**
- Let every channel satisfy `uc`. The value depends only on v: `c0 = c1 = a`, `c3 = c2 = b`.
- Each unit face interpolates a → b along v, so the merged quad, with the same corner values, interpolates a → b along v too.
- Both triangulations are affine in v, hence identical at every point.
- `flip_diagonal` weights `k(i) = 15·ao + max(sky, block)`. Then `k0 + k2 = k1 + k3`, so the flip is false for both the unit faces and the merged quad.
- The same argument holds for `vc` with u and v swapped. Both together mean a constant field.
- Texture: block j of the merged quad gets `uv ∈ [j, j+1]` along each axis, which wraps to the unit face's texels in the same orientation. That holds even where the face's u axis points along −world (X faces' u = −Z): position and UV both come from the same `UVS[corner] * size`.

**Lowered water** (`FLAG_LOWERED_TOP` is in the key):
- a lowered face never merges vertically with an unlowered one;
- two lowered faces are never vertically adjacent (only the top water cell is lowered);
- horizontal merges of lowered side faces lower the whole top edge, as the unit faces did.

**Water depth** is in the key and in the uniformity flags, so the shore gradient keeps its per-block shape.

### 3.3 Visible-face masks

The block classes come from a `const CLASS: [u8; 256]` table built from `Block::ALL`:
- `OPAQUE = 1` (`is_opaque`);
- `LEAVES = 2` (`layer() == Cutout`);
- `WATER = 4` (`layer() == Translucent`).

Pass 1, over the padded snapshot: for each padded row (y, z) in 0..34², build three `u64` masks over x in 0..34: `o`, `l`, `w`. Then:
- `hides = o | (if fast leaves { l } else 0)`;
- `cut_hide = o` (what hides a fancy leaf).

The neighbour mask `n_f(y, z)` for face f is:
- ±X: the same row shifted by ∓1;
- ±Y: row (y ± 1, z);
- ±Z: row (y, z ± 1).

Bits 1..=32 of the row are the chunk's x 0..31, so every mask is finally `>> 1` and truncated to `u32`.

Visible faces of the blocks in the chunk (rows y, z in 1..=32):

| layer | visible toward f |
|---|---|
| opaque | `o & !hides_n` |
| leaves (fancy) | `l & !cut_hide_n` |
| leaves (fast) | `l & !hides_n` (emitted into the opaque per-face lists, as today) |
| water | `w & !w_n & !hides_n` |

AGENTS.md says culling is decided in one place. This table is a *derived* form of `face_visible`, and `greedy::tests::masks_match_face_visible` checks it exhaustively: for every (block, neighbour) in `Block::ALL²` × both leaf modes × 6 faces, a 3×3×3 snapshot meshed through the masks must show the face iff `face_visible` says so. Adding a block with a new layer fails this test until the table learns it. The face rule itself stays in `face_visible`.

`b.texture(face) == None` faces are dropped at key time, as today.

### 3.4 Slices and the key grid

| face | slice axis | grid u | grid v | rows come from |
|---|---|---|---|---|
| ±Y | y | x | z | mask rows (y, z) directly (bits = x) |
| ±Z | z | x | y | mask rows (y, z) for fixed z (bits = x) |
| ±X | x | z | y | for each y: 32×32 bit transpose of rows (y, z = 0..32) |

The transpose is Hacker's Delight `transpose32`: 5 rounds of masked swaps.

For each face direction f and slice s (ascending), and each v row (ascending):
- walk the set bits with `trailing_zeros`;
- compute `corner_light` and `corner_depths` exactly as today, including the emissive floor;
- pack the unit quad and store `key[v][u] = attr_key`, `flags[v][u] = uc | vc << 1`, `row_mask[v] |= 1 << u`.

`SliceGrid { rows: [u32; 32], keys: [[[u32; 3]; 32]; 32], flags: [[u8; 32]; 32] }` is about 13.5 KB, reused from `MeshScratch` and resident in L1.

### 3.5 `merge_slice`

```rust
/// Greedy merge of one slice: consumes `grid.rows`, calls `emit(u, v, w, h, key)`
/// in v-major, then u, order. `cut_u`/`cut_v`: bit k set = no merge across the
/// line between cells k-1 and k (LOD quadrant lines; 0 for chunks). `nv` ≤ 32.
pub fn merge_slice(grid: &mut SliceGrid, nv: usize, greedy: bool, cut_u: u32, cut_v: u32,
                   emit: &mut impl FnMut(u32, u32, u32, u32, &[u32; 3]))
```

```
for v in 0..nv:
  while rows[v] != 0:
    u = rows[v].trailing_zeros(); k = keys[v][u]; f = flags[v][u]
    w = 1
    if greedy && f.uc: while u+w < 32 && cut_u bit (u+w) clear && rows[v] bit (u+w) && keys[v][u+w] == k: w++
    span = ((1 << w) - 1) << u      // u64 arithmetic for w = 32
    rows[v] &= !span; h = 1
    if greedy && f.vc: while v+h < nv && cut_v bit (v+h) clear && rows[v+h] & span == span
                             && keys[v+h][u..u+w] all == k:
                         rows[v+h] &= !span; h++
    emit(u, v, w, h, k)
```

The emitted `QuadDesc`:
- position: the grid (s, u, v) mapped back to xyz;
- `w`, `h` as merged;
- flip: `flip_diagonal` of the key's decoded corners (false whenever w > 1 or h > 1, as proved).

The packed words 1-3 are the key itself. Only word 0 is rebuilt.

Outputs go to `per_face[f]`, `cutout` or `translucent` exactly as today, so `face_ranges` is unchanged. Order is fixed by (f, s, v, u), so meshes are deterministic.

**Greedy off** (`MeshOpts::greedy = false`, `--no-greedy`, script `greedy off`): the same pass with no extension, so every face is 1×1. It remeshes everything like F8.

### 3.6 Extra mesh outputs

`ChunkMesh` gains:
- `unit_faces: u32`: visible faces before merging, for the merge ratio with no second mesh;
- `dark_quads: u32`: quads whose 4 corners have sky = block = 0, the occlusion-potential metric (§6.5);
- `meshlets: Vec<MeshletLocal>` (§6.1), built on the worker.

### 3.7 Cost (*estimate*)

- Masks: 34² rows × 3 class lookups per voxel ≈ 39k table reads, ≈ 15 µs.
- Visible masks: 6 × 32² row ops, about 2 µs.
- Keys: unchanged `corner_light` per visible face.
- Merge: a few compares per face.

Expected per chunk ≈ the 5b 0.224 ms avg / 0.363 p99 or better. Target: **avg ≤ 0.224 ms, p99 ≤ 0.53 ms** (the 5a/5b envelope).

Optional, only if the target misses: a per-slice 33×33 vertex AO grid (AO depends only on the vertex for a given face direction), which saves about 3/4 of the AO lookups.

### 3.8 T-junctions

Merged quads leave vertices on other quads' long edges, both in-plane and at chunk borders. These rasterise with sub-pixel cracks that show the sky.

`vertex()` pushes opaque and cutout corners outward along the quad's u and v axes by `ε = TJ_EPS_PX · pixel_angle · max(|rel|, 1)`, with `TJ_EPS_PX = 1/64` (uniform `lod.y`, so a test can set 0):
- UVs are not changed, which compresses them by < 1e-4 texel;
- the normal axis is not moved;
- water gets no ε, because a double blend would be visible;
- it applies with greedy on or off, so the comparison in §14.2 isolates merging.

Overlapping coplanar opaque slivers resolve by draw order, which the direct path keeps deterministic (§7.4).

---

## 4. Unified vertex decode (`shader.wgsl`)

### 4.1 Slot table and slot info

`chunks[slot]: vec4<i32>` (binding 2, unchanged size):
- chunk: `(origin.x, origin.y, origin.z, first_quad)`, with origin.y in {0, 32, …, 224} ≥ 0;
- LOD tile: `(tile_origin.x, −L, tile_origin.z, first_quad)`, L in 1..=4. The world floor is y 0, so a negative y can only be LOD.

New binding 3 `slot_info: array<vec2<u32>>` (vertex + fragment + compute), written from a CPU mirror with one write per frame like the slots:
- `x` bits 0-3: owner mask per quadrant (chunks: 0xF). Read by the cull shader only; the direct path already omits unowned ranges.
- `y`: 4 fade bytes, quadrant q at bits 8q..8q+7:
  - 0 = none;
  - 1..=127 = fade *in*, keep the pixel when `ign < code / 128`;
  - 129..=255 = fade *out*, keep it when `ign ≥ (code − 128) / 128`.

  Chunk slots use byte 0.

### 4.2 `vertex(qi: u32, corner_vi: u32, slot: u32, expand: bool) -> VertexOut`

```wgsl
let c = chunks[slot];
let level = u32(max(-c.y, 0));
let s = f32(1u << level);                            // horizontal cell size
let q = quads[qi];
let p = vec3<u32>(extractBits(q.x, 0u, 5u),
                  extractBits(q.x, 5u, 5u) | (extractBits(q.x, 29u, 3u) << 5u),
                  extractBits(q.x, 10u, 5u));
// … w, h, face, flip, corner, size, unit as today …
let scale = vec3(s, 1.0, s);
var local = (vec3<f32>(p) + unit * size) * scale;
local.y -= f32(lowered) * (2.0 / 16.0) * unit.y;      // absolute 2/16, never scaled
// UV: block-wrapped. The u/v world axes of this face, scaled.
let uv_scale = select(select(vec2(s, 1.0), vec2(s, s), face == 2u || face == 3u),
                      vec2(s, 1.0), face < 2u);      // X faces: u = z (×s), v = y (×1)
let origin = vec3<i32>(c.x, max(c.y, 0), c.z);
let rel0 = vec3<f32>(origin - camera.cam_block.xyz) + local;
// T-junction ε (§3.8): outward along u and v only.
…
out.uv = UVS[corner] * vec2(w, h) * uv_scale;
```

The rest (light, AO, flip) is unchanged.
- `vs_main(vi, slot)`: `qi = u32(chunks[slot].w) + (vi >> 2)`, calls `vertex(qi, vi & 3, slot, true)`.
- `vs_water` calls it with `expand = false`.
- `vs_fade` adds a flat `slot` and `quadrant` (LOD: `(x ≥ 16) | (z ≥ 16) << 1` in cells; chunks: 0).
- `fs_fade` = `fs_main` plus the dither test against `slot_info[slot].y` byte `quadrant`.
- `vs_meshlet` is in §6.

`mesh::tests` mirror the decode on the CPU (`decode_corner_f` gains scale and y bits). New tests:
- `lod_decode_matches_pack` (y up to 255, scale 2..16);
- `uv_scale_per_face`;
- `chunk_quads_have_no_y_high_bits`.

### 4.3 Camera uniform (304 → 320 B)

New field `lod: vec4<f32>` at the end:
- x = distance where water turns opaque (= `fog_range(R).0`, the full-detail fog start; replaces `camera.fog.x` in `fs_water`'s `far` rule);
- y = `TJ_EPS_PX`;
- z, w reserved.

The field-order test is updated.

---

## 5. Edit latency (`sync_mesh.rs`, `Streamer::apply_edit`)

```rust
/// Meshes a batch of captured neighbourhoods in parallel on persistent
/// helper threads at user-interactive QoS, the calling thread included.
/// Results come back in input order. Never used by workers.
pub struct SyncMesher { /* Arc<Shared { jobs: Mutex<Batch>, cv: Condvar, done: Condvar }>, threads */ }
impl SyncMesher {
    pub fn new(threads: usize) -> Self;         // threads = min(7, available_parallelism − 1); 0 = serial
    pub fn mesh_all(&mut self, jobs: Vec<Neighbourhood>) -> Vec<ChunkMesh>;
}
```

- **Work distribution:** an atomic next-index over the batch. Each thread keeps its own `MeshScratch`, and the caller works too.
- **Threads:** woken by `notify_all`, parked otherwise, no spinning. Each sets `qos::set_user_interactive()` at start.
- `VOXEN_SYNC_MESH=N` overrides the thread count; 0 meshes serially, for A/B runs.

`apply_edit` changes only in its remesh part:
1. Light, as today.
2. `batch` = every ready block-dirty chunk, then the light-dirty chunks nearest first, while `batch.len() < SYNC_BATCH_MAX` (16) **and** `start.elapsed() < EDIT_SYNC_BUDGET` at the time of choosing. The rest go urgent, as today.
3. Capture a `Neighbourhood` per chunk (`world.mesh_plan`) on the main thread, call `mesh_all`, then upsert the results in batch order.

A chunk whose column isn't ready still falls back to `mark_dirty`. Epoch and stale rules are unchanged.

*Estimate,* corner glow: relight ≤ 0.95 ms + wake ≈ 0.03 ms + one chunk time (greedy, ≤ 0.6 ms in a cavern) + 8 upserts ≈ 0.1 ms ≈ **1.7 ms max**, against the 3 ms target.

---

## 6. GPU-driven culling (`meshlet.rs`, `gpu_cull.rs`, `cull.wgsl`)

### 6.1 Meshlets

```rust
/// Up to 128 quads of one face range (and one LOD quadrant), with a tight
/// box in quad-local units. Built by the mesher on the worker.
pub struct MeshletLocal { pub first: u32 /* relative to the mesh */, pub count: u8 /* 1..=128 */,
                          pub face: u8, pub quadrant: u8, pub lo: [u16; 3], pub hi: [u16; 3] }
pub const MESHLET_QUADS: u32 = 128;
pub fn build_meshlets(quads: &[Quad], ranges: &[(Range<u32>, u8 /*face*/, u8 /*quadrant*/)]) -> Vec<MeshletLocal>;
```

- Chunks: one entry per opaque face range (6). Cutout and water are not meshletised.
- LOD: one entry per (face, quadrant) opaque range (24).
- `lo`/`hi`: x and z in cells, y in blocks, hi exclusive. They come from decoding each quad's corners (with the w/h extent and the lowered top ignored, which is conservative).

GPU layout, 32 bytes (`array<Meshlet>`):

| word | bits | field |
|---|---|---|
| 0 | 0-31 | slot |
| 1 | 0-31 | first quad, absolute in the pool (`slot.w` + relative) |
| 2 | 0-6 | count − 1 |
| 2 | 7-9 | face |
| 2 | 10-11 | quadrant |
| 2 | 31 | free entry (1 = skip) |
| 3 | — | reserved 0 |
| 4 | 0-8 / 9-17 / 18-26 | lo x / y / z |
| 5 | same | hi x / y / z |
| 6-7 | — | reserved 0 |

`ChunkStore` keeps a `RangeAllocator` over meshlets (each resident chunk or tile owns a range) and a CPU mirror:
- `upsert` writes the entries;
- `remove` marks them free (bit 31);
- writes go through a `DirtyRanges` list (coalescing gaps < 4 KiB, at most 32 `write_buffer` calls per frame, merged into one span past that).

Buffers grow by doubling, which rebuilds the bind group.

### 6.2 The cull pass (`cull.wgsl`, workgroup 256)

Params uniform:
```wgsl
struct CullParams { planes: array<vec4<f32>, 5>, cam_block: vec4<i32>, cam_frac: vec4<f32>,
                    count: u32, groups: u32, _pad: vec2<u32> };
```

**`cull_local`** (`groups = ceil(count / 256)` workgroups). For thread i < count, `vis = meshlet_visible(i)`:
1. not free;
2. `(slot_info[slot].x >> quadrant) & 1`;
3. no fade on that quadrant (fading draws go through the CPU fade list);
4. the box in camera-relative space is inside the 5 frustum planes (`intersects_aabb`'s p-vertex test);
5. the face-direction test from `visible_face_mask` against the same box.

The box is built as follows:
- `origin = (c.x, max(c.y, 0), c.z) − cam_block` in i32;
- then f32 `min = origin + lo·(s, 1, s)` and `max = origin + hi·(s, 1, s)`.

A workgroup inclusive scan in shared memory (Hillis-Steele, 8 steps) gives each thread its local offset. The thread writes `local[i] = vis << 31 | offset_before`, and thread 255 writes `sums[group]`.

**`cull_scan`** (1 workgroup) runs an exclusive scan over `sums` in tiles of 256 (any group count), writes the group bases back into `sums`, and writes `args.instance_count = total`.

**`cull_scatter`** (`groups` workgroups): if `local[i]` is visible, `visible[sums[group] + offset] = i`.

The output order is meshlet index order, deterministic for a given meshlet layout. No atomics.

`args` is a `DrawIndexedIndirectArgs { index_count: 768, instance_count, first_index: 0, base_vertex: 0, first_instance: 0 }`. It is created with `INDIRECT | STORAGE | COPY_DST`, and the CPU initialises every field except `instance_count`.

### 6.3 The draw

```wgsl
@vertex fn vs_meshlet(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    let m = meshlets[visible[inst]];
    let q = vi >> 2u;
    if q > extractBits(m.info, 0u, 7u) { return degenerate(); }  // clip (0,0,0,1) on all 4 corners
    return vertex(m.first + q, vi & 3u, m.slot, true);
}
```

`pass.draw_indexed_indirect(&args, 0)` with the existing shared index buffer: the first 768 indices are the 4q + {0,1,2,0,2,3} pattern for q < 128, so the post-transform cache still reuses each quad's 4 vertices.
- One draw covers all opaque chunk and LOD terrain.
- Cutout, sky, water, fade and outline follow as today.
- `INDIRECT_FIRST_INSTANCE` is not needed, because `first_instance` is 0.

### 6.4 Recording and selection

`Renderer::render` (GPU path):
1. `chunks.flush` (slots, slot_info, meshlets);
2. write `CullParams`;
3. a compute pass with the 3 dispatches (optional timestamp writes);
4. the world pass: `draw_indexed_indirect` (opaque), then the CPU lists for fade, cutout, sky, water and outline.

The CPU still loops over residents for cutout, water and fade (frustum only), but records no opaque draws.

```rust
pub enum DrawPath { Direct, Gpu }
pub fn gpu_path_supported(adapter: &wgpu::Adapter) -> bool  // downlevel INDIRECT_EXECUTION | COMPUTE_SHADERS, not DeviceType::Cpu
```

- `--draw-path auto` → `Gpu` in the window when supported, and `Direct` in `--screenshot`, `--script` and the static bench cameras unless `--draw-path gpu` is given.
- Validation stays at the default (`VALIDATION_INDIRECT_CALL` on): one indirect call per frame makes its cost negligible.
- **Selection rule (decided):** `auto` keeps `Gpu` in play if the bench shows `frame_cpu` p99 and `gpu_pass` avg of the GPU path within 1.05× of direct at R 12 and R 24. Otherwise the implementer flips `auto` to `Direct` on that backend and records the numbers in §20. Either way both paths ship and are gated.

### 6.5 Occlusion: measured, not built

`FrameInfo::dark_quads` sums `ChunkMesh::dark_quads` over drawn opaque ranges (direct path; the per-chunk count is used as is). The bench prints `cam.*.dark_share` and `fly*.dark_share`. If the R 24 spawn share is > 30%, a later phase builds CPU cave culling (connectivity graph, deterministic, no frame latency) before Hi-Z.

---

## 7. Far-terrain LOD (`lod/`)

### 7.1 Keys, levels, rings (`lod/mod.rs`)

```rust
pub const MAX_LEVELS: u8 = 4;
pub const DEFAULT_LEVELS: u8 = 3;
pub const TILE_CELLS: i32 = 32;                  // quadrant = 16 cells
pub const MIN_RING_TILES: i32 = 12;
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct LodKey { pub level: u8, pub x: i32, pub z: i32 }
impl LodKey {
    pub const fn cell(self) -> i32;             // 1 << level
    pub const fn size(self) -> i32;             // 32 << level blocks
    pub fn origin(self) -> IVec2;               // (x, z) * size
    pub fn containing(level: u8, x: i32, z: i32) -> LodKey;  // >> (5 + level)
    pub fn parent(self) -> LodKey;              // level + 1, coords >> 1
    pub fn quadrant_of_child(self) -> u8;       // (x & 1) | (z & 1) << 1
    pub fn footprint(self, q: u8) -> Footprint;
}
pub enum Footprint { Column(ColumnPos), Tile(LodKey) } // level 1 → Column; L ≥ 2 → Tile(level − 1)
pub fn ring_tiles(r_chunks: u32) -> i32;      // max(12, R/2 + 3)
pub fn wanted(level: u8, d2: i32, r: i32) -> bool;     // L1: d2 ≤ r²; L ≥ 2: (r/2 − 2)² ≤ d2 ≤ r²
pub fn keep(level: u8, d2: i32, r: i32) -> bool;       // unload outside: d2 > (r+2)², or (L ≥ 2) d2 < (r/2 − 4)²
pub fn lod_fog_end(r_chunks: u32, levels: u8) -> f32;  // (ring_tiles − 1.5) · (32 << levels); levels 0 → fog_range(R).1
```

d is the tile offset from the camera's tile at that level (Euclidean, integer, like `columns_within`).

| R | r | L1 radius | L2 | L3 (default horizon) | fog end | × full-detail fog end |
|---|---|---|---|---|---|---|
| 12 | 12 | 768 | 1,536 | 3,072 | 2,688 | 8.0× |
| 24 | 15 | 960 | 1,920 | 3,840 | 3,456 | 4.8× |
| 32 | 19 | 1,216 | 2,432 | 4,864 | 4,480 | 4.6× |
| 64 | 35 | 2,240 | 4,480 | 8,960 | 8,576 | 4.3× |

L1 always covers the full-detail disc with ≥ 192 blocks to spare (64r ≥ 32R + 192).

*Estimate,* tile counts at R 12: L1 ≈ 452, L2 ≈ 402, L3 ≈ 402, so ≈ 1,256 tiles.

**Hole proof (test `lod::tests::rings_cover_fog`).** Brute force, for R in {4, 12, 24, 32, 64} and levels 1..=4:
- eye positions are sampled over the camera's Lmax tile (corners, edges, centre), with the camera tiles of the finer levels derived from the eye;
- every column whose nearest point lies within `lod_fog_end` must be in the wanted set of some level (columns within R count for full detail).

This is the `fog_range` argument applied per level. The (r/2 − 2) inner hole leaves ≥ 1.5 tiles of overlap with the finer disc.

### 7.2 Sampling (`lod/sample.rs`)

```rust
pub struct LodSample { pub h: u8, pub info: ColumnInfo, pub canopy: Option<(u8, u8)> /* leaf y range */,
                       pub trunk: Option<(u8, u8)>, pub water_top: u8 /* 0 = none */ }
pub struct LodGrid { pub key: LodKey, pub samples: Box<[LodSample; 34 * 34]> } // cells −1..=32
pub struct ColumnSummary { /* per (x, z) of a 32×32 column: */ pub h: [u8; 1024], pub top: [Block; 1024],
                           pub under: [Block; 1024], pub water_top: [u8; 1024], pub epoch: u64 }
pub fn sample_tile(g: &Generator, key: LodKey, overrides: &Overrides, cache: &mut ClimateCache) -> LodGrid;
```

Sample (i, j) is the block column at `origin + (i, j)·cell`, the cell's **min corner**. Level L+1 samples are a subset of level L's, so a coarse height always equals one of the finer heights.
- **L1 and L2 (exact).** `ClimateCache` holds the 4-spaced climate grid over the tile plus a 12-block margin (L1 ≈ 22², L2 ≈ 38² evaluations). Heights, jittered biome, the slope (from the exact 1-block neighbours) and `tree_prob` come from the same functions as `sample_column`. Test `l1_l2_samples_equal_sample_column` (3 seeds, every sample of 4 tiles each).
- **L ≥ 3 (approximate).** Samples sit on climate grid points (cell ≥ 8, a multiple of `GRID` = 4), so `climate_at_grid` is evaluated once per sample and the **height is still exact**. The biome uses the unjittered climate, and slope = max |Δh| to the 4 neighbouring samples divided by the cell size, rounded up.
- **Surface blocks:** `column_block(y, &info)` for the top 4 layers, stone below. Clay comes from `info` as usual.
- **Water:** for `h < SEA_LEVEL`, cells h+1..=63 are water and `water_top = 63`.
- **Trees, L1 and L2:** the real candidates (`trees::candidate`, `grows` without the cave test) in the 5×5 cells within `REACH` of the tile.
  - A sample whose column lies inside a crown gets `canopy` = that crown's y range at that column: lower layers top−2..top−1 everywhere in the 5×5 minus dropped corners, plus top..top+1 for |dx|, |dz| ≤ 1.
  - A sample on the trunk gets `trunk` = h+1..top−1.
- **Trees, L ≥ 3:** statistical. `canopy = (h+3, h+6)` iff `hash32(x, z, Layer::Trees ^ L) % 256 < tree_prob · CANOPY_K / 256`. `CANOPY_K` is calibrated by test `canopy_cover_matches` against L2's exact canopy fraction over forest tiles (±20%).
- **Overrides (§7.7):** a sample inside a column with a summary takes h, top, under and water_top from the summary, with no trees.

*Estimate* per tile: L1 0.4 ms, L2 1.0 ms, L3/L4 0.6 ms.

### 7.3 The LOD mesher (`lod/mesh.rs`)

```rust
pub struct LodMesh { pub key: LodKey, pub ticket: u64, pub quads: Vec<Quad>,
                     /// quads of (face f in 0..7, quadrant q) = ranges[4f+q]..ranges[4f+q+1]; f = 6: water
                     pub ranges: [u32; 29], pub y_range: [(u8, u16); 4] /* per quadrant, skirts included */,
                     pub unit_faces: u32, pub meshlets: Vec<MeshletLocal> }
pub fn mesh_tile(grid: &LodGrid, opts: MeshOpts, scratch: &mut LodScratch) -> LodMesh;
```

**Cells.** The block at (i, y, j) is the stack resolved from the sample:
- the trunk log in its range;
- leaves in the canopy range;
- water from h+1..=water_top;
- `column_block` at y ≤ h;
- air otherwise.

**Faces** (inner cells i, j in 0..32), every pair decided by `face_visible(block, neighbour, opts)`:
- top and bottom faces at each run boundary in the column's stack (ground top, canopy top and bottom, water top);
- side faces toward each neighbour sample over the y range where the pair is visible.

Leaves use `Tex::Leaves` (the fast tile) in the opaque lists in either leaf mode. At ≥ 2 blocks per cell, cutout holes would shimmer, and discard costs HSR. The `face_visible` call uses fast-leaves rules for LOD.

**Skirts.** On every quadrant edge (cell lines 0, 16, 32 in x and z), the neighbour across the edge counts as **air** for side faces of opaque cells:
- visibility, AO and light are all computed that way;
- the faces run from the cell's top down to `skirt_bottom = max(0, min(h_a, h_b) − SKIRT_DROP(L))`, with `SKIRT_DROP(L) = 4·2^L + 4` (12, 20, 36, 68) and a, b the two samples on either side of the edge;
- water never gets a skirt: across an edge it counts as water, so there are no internal water walls.

Skirts face outward from their quadrant, toward the finer region (which is nearer the camera), and are back-face culled from elsewhere. Skirts between two quadrants of the same level sit inside solid terrain and are hidden by depth. Test `skirt_depth_covers_terrain` checks, for 3 seeds × the mountain, snowy and coast poses' tiles at L1-L4, that the full-detail height (via `sample_column`) at every block along every quadrant edge is ≥ `skirt_bottom`. If a deficit is found, the constant rises and the test records the measured maximum.

**Light (synthetic, block light 0):**
- sky 15 in air, including inside solid cells, which only skirt faces read;
- water cell y: `15 − (64 − y)` (14 at the surface, −1 per block, as full detail's opacity-1 water);
- leaves cells 14;
- air under a canopy (above h, below the canopy) 13.

Per-corner smooth light and AO use the shared `smooth_corner(lc, [s1, s2, d])` and `vertex_ao` (factored out of `corner_light`) over the heightmap occupancy. AO follows `MeshOpts::ao`.

**Depth:** water top faces use the 4-cell corner average of `min(water_top − h, 7)`, as `corner_depths`.

**Merging:** the same `merge_slice`, with `cut_u`/`cut_v` = the quadrant line (bit 16).
- Tops: one slice per y with any top face (ascending).
- Sides: bands of 32 rows of y (`cut_v` every 32, so h ≤ 32 fits the 5-bit field).

Output is sorted face-major, then quadrant, as `ranges` says. The water range is index 6.

*Estimate:* ≈ 1.5-3k quads per tile after merging, ≈ 0.3 ms mesh time.

### 7.4 Residency and draws (`chunk_store.rs`)

LOD tiles share the quad pool, slot table, index buffer, belt and meshlet buffer with chunks:

```rust
pub fn upsert_lod(&mut self, device, queue, mesh: &LodMesh) -> Upsert;   // stale by ticket per key
pub fn remove_lod(&mut self, key: LodKey) -> bool;
pub fn set_lod_draw(&mut self, key: LodKey, state: DrawState);           // owner mask + 4 fades
pub fn set_column_fade(&mut self, col: ColumnPos, fade: Fade);           // its resident chunk slots
pub fn reserve_lod_quads(&mut self, device, queue, quads: u64);
```

**Direct path `collect_draws`** additionally iterates LOD residents with a non-zero owner mask:
- per owned quadrant q: box = the quadrant footprint × `y_range[q]` → frustum test → `visible_face_mask`;
- then for f in 0..6, for q owned and visible, take range (f, q); contiguous ranges ((f, q) → (f, q+1), (f, 3) → (f+1, 0)) merge into one draw;
- the sort key is the quadrant centre's squared distance, then the key;
- opaque LOD draws join `draws` (same pipeline), water ranges join `translucent`.

Fading slots and quadrants go to `fade` (drawn with the fade pipeline after opaque, front to back) instead of `draws`. All sorts keep the Phase 3 tie-break (distance, then position or key), so the direct path is byte-deterministic.

**Draw count** (*estimate*, R 12, horizon camera): about 600 LOD draws on the direct path, about 0.1 ms of `collect_draws`. On the GPU path they cost nothing.

**Pool sizing:** `reserve_quads_for(R) + LOD_QUADS_PER_TILE_EST (2,500) × tile_count(R, levels)`, adjusted once from the bench. The binding limit is checked as today.

### 7.5 Ownership and coverage (`lod/coverage.rs`)

Definitions (pure, over a `CoverageInput` trait so tests use fakes):
- `drawn(col)`: the streamer's column is within R, loaded, and every chunk has had a mesh applied since load. It is sticky across later remeshes, so an edit never hands a column to LOD, and it is cleared when the column retires or unloads.
- `ready(t)`: the LOD tile's current mesh is applied and its overrides are current (§7.7).
- `covered(Column c) = drawn(c)`.
- `covered(Tile t) = ready(t) || all q: covered(t.footprint(q))` (recursive, bounded by the level).
- `owned(t, q) = ready(t) && !covered(t.footprint(q))`.

**Updates are event-driven:**
- a change of `drawn(c)` recomputes the mask of `LodKey::containing(1, c)`;
- a change of `ready(t)` (applied, unloaded) recomputes t's mask and its parent's;
- if a tile's `covered` value changes, its parent is recomputed too, up to Lmax.

A camera tile crossing changes nothing by itself; wanted sets change only through ready and unload. Each update calls `sink.set_lod_draw` only on a mask change. *Estimate:* < 20 µs a frame in flight.

**Holes:** `nearest_uncovered(view, all_around) -> Option<f32>` walks the wanted Lmax tiles nearest first. A ready tile is fully covered; otherwise it recurses into quadrants that aren't covered, down to columns. The first uncovered footprint gives the distance (nearest point of its square, like `nearest_hole`). `Streamer::nearest_hole[_all_around]` call it when LOD is on, so the bench's `hole_inside_fog_start_frames` counts true holes.

### 7.6 Fades and retirement

Each owned bit that flips starts a fade of `FADE_SECONDS = 0.5`:
- **1 → 0** (finer arrives): the coarse quadrant fades out. Inside the footprint, the finer owner fades in: the 8 chunk slots of the column, or the finer tile's owned quadrants. If the finer coverage is composite (a not-ready finer tile whose children cover), the switch is instant. That case is rare and logged in stats.
- **0 → 1** (finer leaves): happens only through **retirement**, so the finer geometry still exists.
  - A full-detail column that leaves the disc (the sweep's drop beyond R) becomes `Retiring`: its meshes stay, `drawn` is false, and it fades out while L1 fades in. Its meshes are removed when the fade ends.
  - If its L1 tile isn't ready, the column keeps `drawn` (and its meshes) until it is, so no hole ever opens.
  - LOD tiles past `keep` retire the same way.
  - Unload at R + 4 (`UNLOAD_MARGIN`) cuts a retirement short.

Progress advances in `Session::frame` by wall `dt` (`Streamer::advance_fades(dt, sink)`) and maps to the fade codes (§4.1). `settle` completes all fades at once, so screenshots and scripts never contain a fade.

The dither is `ign(pixel)`, the same interleaved gradient noise the sky uses. Fade-in and fade-out at the same progress are complementary, so each pixel shows exactly one representation: no blend, no z-fight. The `fade` pipeline (opaque state plus `discard`) is used only by fading draws, so HSR stays on for everything else.

### 7.7 Edits at LOD distance (overrides)

The Phase 5b §15 rule says player builds must not vanish at the LOD boundary. LOD samples generation directly for unmodified columns (identical to what generation would produce), and **summaries** for modified ones:
- `ColumnSummary`: per block column, the highest non-air non-water y, its block, the block under it, and the water top (2.1 KB).
  - Built by `Job::Summary { col, chunks: [Arc<Chunk>; 8] }` on a worker (bulk lane) for loaded or memory-store columns.
  - Built by `IoRequest::Summary(col)` (read + decode + summarise) on the I/O thread for disk-only stored columns.
- `Streamer::summaries: FxHashMap<ColumnPos, Arc<ColumnSummary>>`, kept for every column in the store (memory + disk index) once requested. It only grows with edits.
- A tile request lists the stored columns its samples touch (`store.contains`, a hash lookup per column of the footprint plus a 1-sample pad).
  - If any summary is missing or older than the column's `last_edit_epoch`, the tile waits (`WaitingSummaries`) and the summaries are requested.
  - The job carries `Overrides = Arc<[(ColumnPos, Arc<ColumnSummary>)]>`.
- A summary refresh for a column bumps the ticket of every resident tile overlapping it (re-request, then fade-free replace).
- When a modified column crosses R outward, its summary is requested at once. The column stays `drawn` until its L1 tile is ready with that summary (§7.6).
- `load.summary_us` and `lod.summaries` go into the bench. **No region format change** in 6a. `PAYLOAD_FORMAT 2` (stored summaries) waits until `load.summary_us` × stored columns shows up in `lod.settle_ms`.

### 7.8 Scheduling (`lod/rings.rs`, inside `Streamer::tick`)

Tile states: `Missing → WaitingSummaries → Queued/InFlight { ticket } → Ready { applied ticket } → Retiring`.

Each tick, after the full-detail scheduling:
1. Refill up to `LOD_IN_FLIGHT = max(2 × workers, 16)` outstanding LOD jobs.
2. Order: L1 tiles whose footprints contain a non-drawn column within R in view (hole cover, `Lane::Interactive`), then all tiles by (level, distance) (`Lane::Bulk`).
3. Results are applied within `LOD_APPLY = 16 tiles, 0.5 ms, 2 MiB` a frame. The headless settle uses `UNLIMITED`.
4. Unload sweep on camera-tile crossing per level (only that level's ring).
5. Jobs go out in the same `submit_batch` as full-detail work, appended after it, so full detail always gets the board first.

**Settle** (`is_settled`) additionally requires every wanted tile `Ready`, no `WaitingSummaries`, no retirement, and no fades.

**`set_lod_levels(n)`** (F4, script `lod N`, `--lod N`):
- lowering retires the dropped levels' tiles, and the fog target shrinks at once;
- raising schedules the new levels, and the fog follows outward through `follow_fog_end` with `nearest_uncovered_all_around`.

### 7.9 Fog and water

- `atmosphere::view_fog(R, levels) -> (f32, f32) = fog_ending_at(lod_fog_end(R, levels))`. Without LOD it equals `fog_range(R)`.
- The app's `follow_fog` uses this target. At startup the fog starts at the full-detail end and follows outward as rings become ready: a reveal, never a hole.
- `CameraUniform.lod.x = fog_range(R).0`, the full-detail fog start, drives `fs_water`'s `far` opacity. Distant water (full detail and LOD) stays opaque beyond it, so the 5b sunset fix keeps its look. A check against the `ocean_down` and `night_ocean_down` cameras and a sunset sea shot is in §14.2.
- Underwater fog is unchanged (`fog.w`).
- Day and night come free: LOD tops carry sky light 15 and go through `lit()`.

### 7.10 Cost and memory (*estimate*, R 12, 3 levels, 16 workers)

| Item | Estimate | Budget (acceptance) |
|---|---|---|
| tiles | ≈ 1,256 | — |
| gen + mesh per tile | 0.7-1.3 ms | `lod.job.p99` ≤ 3 ms |
| settle (headless, after full detail) | ≈ 1.6 s CPU ÷ 16 ≈ 110 ms | `lod.settle_ms` ≤ 300 ms |
| quads | ≈ 2.5 M (40 MB) | `lod.gpu_bytes` ≤ 64 MiB |
| CPU memory (metadata + summaries) | < 2 MB | `lod.cpu_bytes` ≤ 16 MiB |
| fly600 steady state | ≈ 400 tiles/s ≈ 0.5 core | `fly600.lod.lag_tiles` ≤ 1 per level |

If `fly*.gpu_pass` with LOD exceeds §14.4, `DEFAULT_LEVELS` drops to 2. The horizon is then 1,344 blocks at R 12, still 4.0×.

---

## 8. Streamer and sink interface changes

```rust
pub trait MeshSink {
    fn upsert(&mut self, mesh: &ChunkMesh) -> Upsert;
    fn remove(&mut self, pos: ChunkPos);
    fn upsert_lod(&mut self, mesh: &LodMesh) -> Upsert { let _ = mesh; Upsert::Refused }
    fn remove_lod(&mut self, key: LodKey) { let _ = key; }
    fn set_lod_draw(&mut self, key: LodKey, state: DrawState) { let _ = (key, state); }
    fn set_column_fade(&mut self, col: ColumnPos, fade: Fade) { let _ = (col, fade); }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DrawState { pub owned: u8, pub fades: [Fade; 4] }
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Fade { #[default] None, In(u8), Out(u8) }   // progress 0..=127
```

The stream tests' recording sink implements all of these, so coverage, retirement and fades are tested GPU-free.

`ColumnSource::lod_grid(&self, key, overrides, cache) -> Option<LodGrid>` defaults to `None`, which disables LOD for fake sources unless a test fake implements it.

`StreamStats` gains:
- `lod_tiles[4]`, `lod_ready[4]`, `lod_quads`, `lod_in_flight`, `lod_pending`;
- `lod_rejected`, `lod_stale`;
- `fades_active`, `instant_switches`;
- `summaries`, `summary_waits`.

---

## 9. Settings, CLI, keys, scripts, HUD

- `MeshOpts { fancy_leaves, ao, greedy }` (greedy default true).
- `GraphicsSettings` adds `greedy: bool`, `lod_levels: u8` (default 3) and `draw_path: DrawPathChoice` (Auto, Direct, Gpu).
- CLI (all modes that render): `--no-greedy`, `--lod 0..=4`, `--draw-path auto|direct|gpu`. `--scene big|phase1` ignore `--lod`; there is no streamer there.
- **F4** cycles LOD 3 → 4 → 0 → 1 → 2 → 3. Greedy and the draw path have no key; they are debug flags.
- Script commands:
  - `greedy on|off` (remesh + settle);
  - `lod N`;
  - `drawpath direct|gpu`;
  - `expect covered` (no uncovered footprint within the fog end);
  - `expect quads < N` (resident opaque + cutout + water quads, for merge regressions).

  The parser tests are extended.
- F3 lines:
  - `mesh: 1.84x merged (612k quads)`;
  - `lod: 3 lv, 1256 tiles (L1 452 L2 402 L3 402), 2.4M quads, fog 2688`;
  - `draw: gpu, 1 opaque draw, 37k meshlets (9.2k visible)` or `draw: direct, 742 draws`.
- Title: unchanged fields, plus `lod N` when on.

---

## 10. Threading model and determinism

| Thread | Work | QoS |
|---|---|---|
| frame (main) | as 5b; plus coverage, fades, LOD apply, meshlet bookkeeping, the edit batch's share of meshing | user-interactive |
| `voxen-sync-mesh-*` (7, new) | edit-batch meshing only, parked otherwise | user-interactive |
| workers | as 5b; plus LOD tile jobs (bulk; hole-cover tiles interactive) and summary jobs (bulk) | per lane |
| `voxen-io` | as 5b; plus summary reads | utility |

**Determinism:**
- **Meshes** are pure functions of their inputs; output order is fixed.
- **LOD grids and meshes** are pure functions of (seed, key, overrides). Readiness only decides *when* a tile appears, and `settle` waits for all of them and completes fades.
- **The direct path** sorts every list with position tie-breaks. Byte-identical PNGs across runs and with `VOXEN_WORKERS=1` remain gates.
- **The GPU path** draws in meshlet-index order. Meshlet ranges are assigned on upload, so they depend on arrival order. It is byte-identical with `VOXEN_WORKERS=1`. With many workers it may differ from itself and from direct only at depth-tie pixels: the ε overlaps and edges. The gate (§14.2) bounds that at ≤ 0.01% of pixels.
- **The sync mesher** returns results in input order; upserts happen in that order.

---

## 11. Compatibility with later phases

- **Phase 5c water flow:**
  - flow corner heights go in w2 0-7 and 24-31 of water quads, so they are part of `attr_key` and merges stay exact;
  - the uniformity flags gain the flow-height channel, so a sloped flowing surface merges only along its level direction;
  - `CLASS` gets the new water ids as `WATER`, and the exhaustive mask test covers them.
- **Phase 6b, HDR + bloom:** `FLAG_EMISSIVE` survives merging (it is in the key). The fade and meshlet paths share `fs_main`'s output, so the HDR target switch is one place.
- **Phase 6b, shadows:**
  - the cull compute takes any frustum through `CullParams`, so shadow cascades reuse it with a second params and visible buffer (the face test flips to the light direction);
  - far cascades draw LOD tiles;
  - sky light splitting into ambient + direct (5a §20.4) stays a mesher-key change: more channels in the key and the flags.
- **SSR/refraction:** unaffected. Water stays on the CPU back-to-front path.
- **A second translucent block (glass):** a new class bit plus the exhaustive test. Water is still never meshletised.
- **Cave culling:** a per-chunk 15-bit connectivity mask fits in `ChunkMesh` (computed by the mesher from the same class masks: a flood fill over non-opaque bits). The BFS would run before `collect_draws` and before writing `slot_info` (a "visible" bit next to the owner mask), so both paths honour it.
- **Multiplayer:** the server owns summaries the way it owns the column store. Clients get summaries for LOD over the network, keyed like columns.
- **Bigger R:** at R ≥ 48, `collect_draws` was the limit (notes). The GPU path removes opaque draw recording, and LOD lets a smaller R look farther.

---

## 12. Rejected alternatives

- **Pure binary greedy (AND/shift runs over block types).** It can't carry per-corner light keys, and its v2 drops baked AO.
- **AO out of the quad (per-fragment from occupancy).** It would bring opaque merging near 3.5×, but it is a separate project (a per-chunk occupancy texture and a new shader model). Revisit if 6a's 1.8× isn't enough.
- **`multi_draw_indexed_indirect` per chunk with `INDIRECT_FIRST_INSTANCE`.** wgpu-hal Metal loops `draw_count` encodes on the CPU, so it costs more than direct draws of the visible set.
- **`MULTI_DRAW_INDIRECT_COUNT`.** Not on Metal. The single meshlet draw is GPU-driven on every backend.
- **Atomic compaction.** Nondeterministic order, which threatens screenshot gates.
- **Hi-Z.** One-frame-late pops (or a two-phase re-test doubling the work), a stored depth target, a pyramid build, and TBDR already removes hidden fragments. Measure `dark_share` first.
- **Cubic LOD cells.** 8-block stair steps on mountains at 1,500 blocks (≈ 2 blocks/px) are visible, and sea level would quantise.
- **Re-voxelising LOD tiles into `MeshInput`s for the chunk mesher.** About 8 sections × 34³ per tile, and skirts can't be expressed in the voxel face rule.
- **Per-column ownership texture read in the vertex shader** (research #3). It needs merges cut at every column line, which loses more merging at L3/L4, plus a texture fetch per vertex. Quadrant footprints give the same exactness with CPU range selection and a 4-bit mask on the GPU.
- **Fragment `discard` for ownership.** It disables HSR for the whole terrain pipeline. Discard is confined to fading draws.
- **Biome jitter and the cave check at L ≥ 3.** 4-5× the climate cost for invisible detail at ≥ 1,500 blocks.
- **Region format 2 summaries now.** Decode-on-demand on the I/O thread is ≈ 0.1 ms per stored column. Format work waits for a measured need.

---

## 13. Risks and decisions under watch

| Risk | Watch | Fallback |
|---|---|---|
| ε expansion visible (texture sliver at grazing angles) | §14.2 diff at `grazing` and `horizon` | ε 1/128 px, or only on merged edges |
| Skirt deficit at cliffs | `skirt_depth_covers_terrain` max | raise `SKIRT_DROP` |
| LOD GPU cost | `fly*.gpu_pass` with LOD vs without | `DEFAULT_LEVELS` 2 |
| Fade cost (discard draws) | `fade_draws` per frame, `gpu_pass` in fly600 | shorter fade, or instant switch beyond the L2 inner radius |
| GPU path slower on Metal | §6.4 rule | `auto` → direct, recorded |
| Mesh time over budget | `mesh.per_chunk` | vertex AO grid (§3.7) |
| Summary waits delay rings near big builds | `summary_waits` | format 2 summaries |
| Ownership flicker at hysteresis edges | stats `instant_switches`, fly screenshots | wider `keep` margin |

---

## 14. Test plan

### 14.1 Unit tests (pure, `cargo test`)

Mesh:
- `masks_match_face_visible`: exhaustive pairs × leaf modes × faces (§3.3).
- `greedy_off_equals_reference`: multiset equality of quads vs `reference::mesh_chunk` over the static region (seed default) and synthetic cases (checkerboards, leaves, water shores, emitters, chunk borders), both leaf modes, AO on and off.
- `merged_equals_unmerged_raster`: for every merged quad, sample each covered block at a 4×4 grid plus its corners. Interpolate (ao, sky, block, depth) using the merged quad's flip and triangle split, and compare with the unit face of the greedy-off mesh covering that point; the difference must be ≤ 1e-6. Also compare layer, lowered, emissive and the wrapped UV (`fract` within 1e-6). Covered faces must partition exactly: no overlap, no gap. Runs over the static region (3 seeds) plus hand cases: an AO wall base, a stair, a shore gradient, an emitter at a corner, AO off.
- `merged_flip_is_false`; `uniformity_flags`; `merge_respects_cuts`; `merge_order_is_fixed`.
- `quad_y_high_bits_roundtrip`; `chunk_quads_have_no_y_high_bits`; `lod_decode_matches_pack`; `uv_scale_per_face`.
- `merge_ratio_static_region ≥ 1.7` (release-only `#[ignore]` measurement plus a debug-safe small-region check ≥ 1.5).
- `dark_quads_counts_unlit`.

Meshlets:
- `build_meshlets_cover_ranges` (every quad exactly once, count ≤ 128, never crossing face or quadrant);
- `meshlet_box_contains_quads`;
- `meshlet_visible_matches_collect_draws` (CPU reference vs the direct path's chunk set for random cameras);
- `meshlet_layout_32_bytes` (and the WGSL struct text test, like `ui.wgsl`'s).

Sync mesher: `results_in_input_order`, `serial_and_parallel_identical`, `zero_threads_serial`.

LOD:
- `rings_cover_fog` (§7.1); `wanted_keep_hysteresis`; `fog_end_at_least_4x` (R 4..64, default levels);
- `l1_l2_samples_equal_sample_column`; `l3_heights_exact`;
- `canopy_cover_matches`; `samples_are_nested` (level L+1 sample = level L sample at the same block);
- `mesh_tile_faces_use_face_visible` (randomised grids vs a brute-force voxel expansion through `face_visible`, skirts excluded);
- `skirts_on_every_quadrant_edge`; `no_merge_across_quadrants`; `skirt_depth_covers_terrain`;
- `lod_light_rules` (water 14 at the surface, −1 per block; canopy 14/13);
- `lod_mesh_deterministic`.

Coverage:
- `owned_iff_ready_and_not_covered` (randomised fakes vs a brute-force definition);
- `event_updates_match_full_recompute`;
- `nearest_uncovered_matches_brute_force`;
- `retiring_column_keeps_drawn_until_l1_ready`; `fades_complementary` (fade-in code t and fade-out code t keep disjoint, complete pixel sets over an 8×8 IGN tile);
- `settle_completes_fades`.

Streamer (recording sink, fake LOD source):
- LOD tiles scheduled after full-detail work;
- in-flight cap and apply budget;
- unload by `keep`;
- `set_lod_levels` up and down;
- summaries requested for stored columns, and the tile waits;
- a stale summary re-requests the tile;
- hole queries with LOD;
- edits keep `drawn`.

Edits: `apply_edit_parallel_matches_serial` (same meshes and upserts as `VOXEN_SYNC_MESH=0`).

Shader/uniform: `camera_uniform_layout` (320 B, `lod` last); `cull_wgsl_params_layout`.

### 14.2 Visual checks (headless, release, read every PNG)

Put everything in `…/scratchpad/phase6a/`. Diff with the existing `pngdiff.py`.

1. **Greedy vs unmerged:** `--screenshot` at all `--poses` plus a new `grazing` pose (eye 1.7 above plains, pitch −2°), at noon and midnight, with `--no-greedy` vs default (`--lod 0 --draw-path direct`). Acceptance:
   - ≥ 99.5% of pixels identical;
   - ≥ 99.95% within 2 levels;
   - **no isolated sky-coloured pixel** in terrain: a pixel equal to the fog/sky colour with ≥ 6 of 8 neighbours non-sky, counted by a script;
   - every differing pixel cluster inspected.
2. **ε on vs off** (uniform `lod.y = 0` via `VOXEN_TJ_EPS=0`) at `grazing`: sparkle count with ε must be 0.
3. **GPU vs direct:** same poses with `--draw-path gpu`. ≤ 0.01% pixels differ, all at edges. `VOXEN_WORKERS=1 --draw-path gpu` twice: identical.
4. **LOD:**
   - spawn, coast, mountain, snowy, desert and forest at R 12, levels 0 / 3 / 4;
   - a high-altitude pose (y 250, pitch −20°) showing every ring;
   - sunset and midnight sea toward the horizon;
   - the full-detail/L1 border over a cliff (mountain pose turned along a ridge) and over a coastline.

   Look for cracks, holes, colour shifts at ring borders, the water band, fog edge and tree density. Compare day/night.
5. **Determinism:** spawn and forest with default settings twice, and with `VOXEN_WORKERS=1`: byte-identical.
6. **5b regression with LOD off:** `--lod 0 --no-greedy --draw-path direct` vs the Phase 5b binary. Only ε and vertex-decode pixels may differ (≤ 0.1%, inspected).

### 14.3 Gate scripts (`scripts/`, run from the scratchpad)

- All 27 existing scripts must pass. Shots change where far terrain is now drawn or quads merged: inspect every PNG and update expectations only with a reason in §20.
- New:
  - `greedy_compare.vxs`: shots with `greedy on`/`greedy off` at a wall base, a stair and a shore; `expect quads` drops.
  - `lod_border.vxs`: cliff and coastline border shots at R 12, `expect covered`.
  - `lod_toggle.vxs`: `lod 0` → `lod 3` → `lod 1`, shots plus `expect covered` after each.
  - `lod_edit_far.vxs`: build a 9×9 stone tower, fly 30 columns away so the column is L1-owned, shot shows the tower.
  - `edit_corner_parallel.vxs`: the corner-glowstone cavern edit. The shot matches a `VOXEN_SYNC_MESH=0` run byte for byte.

### 14.4 Bench acceptance (release, M5 Pro, 1080p, seed default, A/B against the Phase 5b binary in the same session)

Phase 5b baseline (`phase5b/fixer/bench/fixer_bench.txt`):

| key | 5b |
|---|---|
| `mesh.per_chunk` avg / p99 | 0.224 / 0.363 ms |
| `mesh.quads` (static) | 1,091,691 |
| `cam.{spawn,horizon,down,cave,forest}.gpu` avg | 0.240 / 0.206 / 0.620 / 0.160 / 0.397 ms |
| `cam.{…}.cpu_record` avg | 0.063 / 0.059 / 0.132 / 0.071 / 0.096 ms |
| `edit.corner_glow` avg / max | 3.41 / 6.33 ms |
| `edit.cavern_open` max | 5.84 ms |
| `fly{50,200,600}.frame_cpu` p99 | 2.65 / 3.30 / 2.46 ms |
| `fly{50,200,600}.gpu_pass` avg | 2.21 / 3.04 / 2.31 ms |
| `fly{50,200,600}.hole_inside_fog_start_frames` | 0 / 1 (the known edit artefact) / 0 |
| `fly600.lag_blocks` max | 25.7 |
| `jump12_24.fill_ms` | 855 |

Targets:

| key | target |
|---|---|
| `mesh.merge_ratio` (static) | ≥ 1.7 |
| `mesh.per_chunk` | avg ≤ 0.224 ms, p99 ≤ 0.53 ms |
| `cam.*.gpu` (greedy, direct, no LOD) | ≤ 0.85× 5b each of spawn/horizon/down/forest; stretch ≤ 0.78× (≈ Phase 4) |
| `cam.*.cpu_record` + `encode_ms` (gpu path) | ≤ direct path |
| `edit.corner_glow` max | < 3.0 ms (p99 too) |
| `edit.cavern_open` max | ≤ 5b |
| `fly*.frame_cpu` p99 (LOD on, auto path) | ≤ 5b + 0.3 ms (paced-run noise ±0.5; rerun on an idle machine before calling a miss) |
| `fly*.hole_inside_fog_start_frames` | 0 (LOD-aware holes) |
| `fly*.gpu_pass` avg | LOD off ≤ 0.85× 5b; LOD 3 ≤ 1.3× 5b |
| `lod.settle_ms` (R 12) | ≤ 300 ms after full detail |
| `lod.gpu_bytes` / `lod.cpu_bytes` (R 12) | ≤ 64 / 16 MiB |
| determinism | §14.2 item 5 byte-identical |

---

## 15. Bench additions (`bench.rs`; `key: value` and `BENCH_JSON`)

Static region:
- `mesh.unit_faces`, `mesh.quads`, `mesh.merge_ratio`, `mesh.merge_ratio.{opaque,cutout,translucent}`;
- `mesh.per_chunk.*` (greedy) and `mesh_nogreedy.per_chunk.*`.

Per camera, for `direct` and `gpu`:
- `cam.X.{visible_chunks, quads, draws, cull_ms, cpu_record, encode_ms, gpu, gpu_cull, dark_share}`;
- `cam.X.merge_ratio` (`unit_faces / quads` over drawn ranges);
- for gpu: `cam.X.meshlets`, `cam.X.meshlets_visible`, `cam.X.cull_mismatch` (a GPU readback of `instance_count` vs the CPU reference count; must be 0).

Edits (existing keys, plus):
- `edit.corner_glow.serial_max_us` (with `VOXEN_SYNC_MESH=0` semantics via `SyncMesher::new(0)`);
- `edit.sync_batch.avg`.

LOD (fresh streamed session at spawn, R 12, levels 3, then 4):
- `lod.levels`, `lod.ring_tiles`, `lod.tiles.L{1..4}`, `lod.fog_end`;
- `lod.gen_per_tile` avg/p99, `lod.mesh_per_tile` avg/p99, `lod.job` p99;
- `lod.quads`, `lod.quads.L{n}`, `lod.merge_ratio`;
- `lod.gpu_bytes`, `lod.cpu_bytes`;
- `lod.settle_ms` (from the full-detail settle to all tiles ready);
- `lod.summaries`, `load.summary_us`;
- camera `lod_horizon` (spawn, pitch −5°, both paths): `draws`, `quads`, `gpu`.

Fly-throughs (LOD on by default):
- `fly*.lod.{tiles_per_s, lag_tiles.L{n}, fades_active.max, instant_switches, fade_draws.avg}`, `fly*.dark_share`;
- new runs `fly200_nolod`, and `fly600_gpu` / `fly600_direct` (path A/B).

`jump12_24` with LOD on, plus `lod_jump0_3.fill_ms` (levels 0 → 3: fog-out time).

Header: `features: indirect_first_instance=… multi_draw_indirect_count=… draw_path=…`, recorded for the log.

---

## 16. Implementation checklist (in order; tests with each step; `cargo test`, clippy `-D warnings`, fmt clean at every step)

1. `git mv src/mesh.rs src/mesh/mod.rs`. Copy the current per-face `mesh_chunk` body into `mesh/reference.rs` (`#[cfg(test)]`). Add `Quad` y high bits, `attr_key`, the uniformity flags and `smooth_corner` (factored out of `corner_light` with no output change: the reference test proves it). Archive `merge_key` (§2).
2. `mesh/greedy.rs`: `CLASS`, masks, transpose, `SliceGrid`, `merge_slice`. Rewrite `mesh_chunk` over them with `MeshOpts::greedy`; add `unit_faces` and `dark_quads`. Tests §14.1 (mesh). Bench `mesh.*`; check the mesh-time target before going on.
3. Shader: unified `vertex()` (scale, y bits, ε), `lod` uniform, `fs_water` far on `lod.x`. Archive the inline `vs_main` copy. CLI `--no-greedy`, script `greedy`, `expect quads`. Visual §14.2 items 1, 2 and 6; record the merge pixel stats.
4. `sync_mesh.rs` and the parallel `apply_edit` batch. Tests and the edit bench keys; corner glow < 3 ms.
5. `meshlet.rs` (pure) and meshlets from the mesher. `gpu_cull.rs` + `cull.wgsl` + `vs_meshlet`. `DrawPath` and `--draw-path`. Bench per-camera A/B and `cull_mismatch`; visual §14.2 item 3. Apply the §6.4 selection rule.
6. `lod/mod.rs` ring maths and the fog proof test. `lod/sample.rs` with `ClimateCache` (terrain helpers `pub(crate)`). Sampling tests.
7. `lod/mesh.rs` (heightmap faces, skirts, light, greedy with cuts, quadrant ranges, meshlets). Tests.
8. Workers `Job::Lod`; `ColumnSource::lod_grid`; `lod/rings.rs` scheduling, apply and unload inside `Streamer`; `MeshSink` additions; `ChunkStore` LOD residency and direct-path LOD draws. Full ownership without fades (instant switches) first. `view_fog`, the LOD-aware hole queries, app/headless fog targets and settle. `--lod`, F4, script `lod`/`expect covered`.
9. `lod/coverage.rs` event-driven masks (replacing step 8's full recompute, which stays as the test oracle). Retirement of columns and tiles; fades (`slot_info` fade bytes, the `fade` pipeline, `advance_fades`, settle completion). Tests.
10. GPU path: LOD meshlets, `slot_info` owner masks in `cull_local`, fade exclusion.
11. Overrides: `ColumnSummary`, `Job::Summary`, `IoRequest::Summary`, tile waits and re-requests, retirement waiting on summaries. Tests; `lod_edit_far.vxs`.
12. HUD F3 lines, title, README controls and flags; all bench keys (§15); gate scripts (§14.3); every existing script re-run and inspected.
13. Full bench A/B vs 5b at R 12 and R 24 (and with `--lod 4`). Visual pass §14.2 items 4-5. Fill §20. Update AGENTS.md (§17), notes.md (decisions table, roadmap, bench section, session log) and the Phase 2 doc's quad table.

---

## 17. AGENTS.md updates (in step 13)

- **Layout table:**
  - `src/mesh/` (`mod.rs`, `greedy.rs`, `reference.rs`), `src/meshlet.rs`, `src/sync_mesh.rs`, `src/gpu_cull.rs`, `src/cull.wgsl`;
  - `src/lod/` (`mod.rs`, `sample.rs`, `mesh.rs`, `coverage.rs`, `rings.rs`);
  - this doc.
- **Commands:** `--no-greedy`, `--lod N`, `--draw-path`, F4, the new script commands, and the bench key groups.
- **Conventions:**
  - **Greedy merge rule:** equal packed words 1-3, plus the u/v uniformity flags; merging never crosses LOD quadrant lines; the bitmask table is derived from `face_visible` and pinned by the exhaustive test (the one-place rule stays); greedy-off must equal `mesh/reference.rs`.
  - **Quad w0 bits 29-31** = y bits 5-7 (LOD only). The slot's `origin.y < 0` means LOD level `−y`, with horizontal scale `2^L` for positions and UVs and the lowered top kept at an absolute 2/16.
  - **T-junction ε** (1/64 px, opaque and cutout only, never water).
  - **Draw paths:**
    - direct = the sorted reference (screenshots, scripts);
    - gpu = meshlets (≤ 128 quads, 32-byte layout pinned by a test) culled by an in-order 3-dispatch compaction and one `draw_indexed_indirect` (768 indices). No atomics, no `first_instance`.
    - Cutout, water and fades are always direct.
    - This replaces the "maps 1:1 onto MDI / request `INDIRECT_FIRST_INSTANCE`" lines.
  - **LOD:**
    - rings, min-corner sampling, exact heights;
    - ownership by quadrant footprint (`owned = ready ∧ ¬covered`);
    - `drawn` columns are sticky across edits;
    - skirts and their test;
    - fades (complementary IGN dither, settle completes them);
    - retirement (never remove finer geometry before its coarser replacement is ready);
    - fog end `(r − 1.5)·32·2^Lmax` and the coverage-based hole guarantee;
    - water opacity on the full-detail fog start;
    - summaries for modified columns (no format change).
  - **Edit remesh** runs on `SyncMesher` (the batch ≤ 16, results in order). Workers never use it.
  - **Pass order:** opaque (direct draws or the one indirect draw) → fade → cutout → sky → water → outline → UI.

---

## 18. Resolved differences from the research reports

- **Report 1 (meshing):** adopted as written. The key is the packed words instead of a u128 plus flag bits: the same information, and emitting needs no repacking. The T-junction fix is made unconditional (with a measured sparkle gate) rather than conditional on seeing sparkles, and ε is screen-space rather than a fixed 1/1024 block, so it holds at LOD distances. Water is excluded as the report says.
- **Report 2 (culling):** its tier 2 (meshlets, one indirect draw) is the GPU path, made *indexed* (768 indices over the shared buffer) to keep 4 vertex invocations per quad instead of 6. Its tier 3 (MDI_COUNT) is rejected: the single draw already serves Vulkan/DX12, and the Mac can't test it. `VALIDATION_INDIRECT_CALL` stays on (one call per frame). CPU cave culling is deferred behind the `dark_share` measurement, not built now.
- **Report 3 (LOD):**
  - adopted: 2^L × 1 cells, min-corner nested sampling, L1 under the disc as a fallback, skirts, worldgen-only data, the `(r − 1.5)·T` fog end, and the water rule keyed to the full-detail radius;
  - changed:
    - ownership granularity is the quadrant (one finer footprint) instead of every 32-block column, so L2+ merges aren't cut 4× and no ownership texture is needed;
    - LOD L lives in the slot, and bits 29-31 carry y high bits, making a tile one full-height slot;
    - trees are exact candidates at L1/L2 (consistent across the full-detail border) and statistical beyond;
    - ring radius r = max(12, R/2 + 3) keeps ≥ 4× at large R;
    - added cross-fades for the "no popping" requirement;
    - added summaries for edited columns, honouring the Phase 5b §15 source rule without the format change it suggested.

---

## 19. Requirement trace

| Req | Where |
|---|---|
| 1 greedy, proof, tiling, toggle, numbers | §3, §4, §14.1, §14.2 items 1-2, §15 |
| 2 GPU culling, fallback, face mask, measurements | §6, §15 |
| 3 LOD ≥ 4×, seamless, fog, memory, toggle | §7, §9, §14 |
| 4 edit < 3 ms | §5, §14.4 |
| 5 GPU cost vs 5b | §14.4, §15 |
| 6 no regressions | §14.2-14.4 |
| 7 bench, docs, scripts | §15, §14.3, §17, step 13 |

---

## 20. Implementation notes and deviations

Implemented 2026-10-15. All numbers: `--release`, Apple M5 Pro (Metal), 1920×1080, 16 workers, seed default, R 12 unless noted; the Phase 5b baseline is `phase5b/fixer/bench/fixer_bench.txt` (R 12) and a 5b binary run in the same session (`phase6a/bench/impl_5b_r24.txt`, R 24). Logs: `phase6a/bench/impl_final_r12.txt`, `impl_final_r24.txt`, `impl_fly_fade2.txt` in the scratchpad.

### 20.1 Measured vs §14.4

| key | 5b | 6a | target | |
|---|---|---|---|---|
| `mesh.per_chunk` avg / p99 | 0.224 / 0.363 ms | 0.153 / 0.459 ms | ≤ 0.224 / 0.53 | ✓ |
| `mesh.quads` (static) | 1,091,691 | 709,694 | | |
| `mesh.merge_ratio` (opaque / cutout / water) | | 1.54 (1.86 / 1.09 / 1.00) | ≥ 1.7 | miss overall, ✓ opaque (§20.3) |
| `cam.{spawn,horizon,down,cave,forest}.gpu` | 0.240 / 0.206 / 0.620 / 0.160 / 0.397 | 0.156 / 0.164 / 0.355 / 0.099 / 0.209 | ≤ 0.85× (stretch 0.78×) | ✓ 0.53-0.80× |
| same, `gpu_path.gpu` / `cpu_record` (direct → gpu) | | 0.134 / 0.163 / 0.350 / 0.087 / 0.214; record 0.058 → 0.046, 0.048 → 0.045, 0.092 → 0.056, 0.052 → 0.043, 0.051 → 0.054 | ≤ direct | ✓ |
| `cam.*.gpu_path.cull_mismatch` | | 0 everywhere; `gpu_cull` 0.010-0.011 ms (0.022 at `lod_horizon`) | 0 | ✓ |
| `edit.corner_glow` avg / max | 3.41 / 6.33 ms | 0.32 / 0.34 ms (serial: 0.88 / 0.91) | < 3 ms | ✓ |
| `edit.cavern_open` max | 5.84 ms | 0.77 ms | ≤ 5b | ✓ |
| `fly{50,200,600}.frame_cpu` p99 | 2.65 / 3.30 / 2.46 | 0.69 / 0.99 / 1.23 | ≤ 5b + 0.3 | ✓ |
| `fly*.hole_inside_fog_start_frames` | 0 / 1 / 0 | 0 / 0 / 0 (LOD-aware) | 0 | ✓ |
| `fly*.gpu_pass` avg, LOD off (`fly200_nolod`) | 3.04 | 2.40 (0.79×) | ≤ 0.85× | ✓ |
| `fly*.gpu_pass` avg, LOD 3, R 12 | 2.21 / 3.04 / 2.31 | 3.8 / 4.5-5.0 / 4.4-4.8 (1.5-2.0×) | ≤ 1.3× | **miss** (§20.3) |
| same at R 24 | 5.60 / 6.19 / 5.55 | 6.08 / 6.40 / 6.07 (1.03-1.09×) | ≤ 1.3× | ✓ |
| `lod.settle_ms` (after full detail) | | 93 (R 24: 149; `--lod 4`: 139) | ≤ 300 | ✓ |
| `lod.gpu_bytes` / `cpu_bytes` | | 53.4 MB / 79 KB (R 24: 88 MB) | ≤ 64 / 16 MiB at R 12 | ✓ |
| `lod.job` p99 | | 2.17 ms (gen 0.89 + mesh 1.76 p99) | ≤ 3 ms | ✓ |
| `fly600.lag_blocks` max | 25.7 | 25.2 | | |
| `jump12_24.fill` / `fog_out` | 855 / 853 ms | 1,337 / 820 ms (the R 24 rings settle too) | | |
| `lod_jump0_3.fill` / `fog_out` | | 1,803 / 1,287 ms | | |
| determinism | | direct path byte-identical twice and with `VOXEN_WORKERS=1` (spawn, forest, mountain) | | ✓ |

Static LOD cost at full clocks: `cam.lod_horizon.gpu` 0.73 ms, `cam.lod_fly_view.gpu` 0.91 ms (R 12, 3 levels; 4 levels 0.92 / 1.11 ms). The paced fly-throughs run the GPU at low clocks between 60 Hz frames (see AGENTS.md), which multiplies every pass.

### 20.2 Final constants

- `TJ_EPS_PX` = 1/64 px. With the texture moved along with the corner (a deviation, §20.4) merging changes 0.24% of spawn pixels against `--no-greedy` (all sub-texel edge pixels), and the epsilon closed every crack the eye-0 render showed (28 sky pixels in the spawn view → 3, all at real silhouettes).
- `SKIRT_DROP(L)` = 4·2^L + 4 (12, 20, 36, 68). `skirt_depth_covers_terrain` measures the worst margin over the mountain, snowy and coast tiles of 3 seeds at L1-L4: skirts end at least 11 blocks below the real terrain beside every quadrant edge.
- `CANOPY_K` = 880 (statistical canopy fraction over forests: 0.177 vs level 2's exact 0.177).
- `LOD_QUADS_PER_TILE_EST` = 2,400 / 4,000 / 5,400 / 6,000 per level (measured 1,820 / 2,620 / 3,750 / 4,070 at spawn).
- `QUADS_PER_COLUMN_EST` unchanged (6,500): merged meshes are smaller, so it now has ~1.5× headroom.
- `LOD_AO_MAX_LEVEL` = 1 (AO only at level 1, §20.4).
- `FADE_SECONDS` = 0.5; `SYNC_BATCH_MAX` = 16; `SyncMesher` helpers min(7, cores − 1).

### 20.3 Misses and why

- **Merge ratio 1.54 < 1.7.** Opaque terrain merges 1.86×; fancy leaves (29% of the static quads) merge only 1.09× (their corners' light and AO vary leaf to leaf), and chunk water is never merged (§20.4). The design's 1.8× estimate assumed water merging and counted opaque terrain. Fast leaves merge more.
- **LOD GPU cost at R 12: 1.5-2.0× the 5b fly-throughs (target 1.3×).** At R 12 the LOD rings multiply the drawn ground about 50× (fog end 384 → 2,688 blocks): terrain quads in view go from ~0.1 M to ~0.9 M. The fog cull (§20.4) and AO limited to level 1 took ~15% off; most of what is left is the side faces of 8-16-block cells (L3/L4: ~2,500 of ~3,700 quads per tile, 1-3 per cell side) and skirts (~10% of the LOD pass, measured by disabling them). At R 24 the same rings cost 1.03-1.09× (full detail dominates there). The design's fallback (2 levels) was measured: 1.2-1.4× at R 12, but its horizon is only 2.4-3× the full-detail fog end at R ≥ 24, below requirement 3's 4×, so **3 levels stay the default** and `--lod 2` / F4 is the quality toggle. Levers for later: per-edge skirt ranges drawn only toward a finer neighbour (−10%), merged side faces of distant cells regardless of their soil texture bands, CPU cave culling (`dark_share` is 0.46-0.63 at the static cameras, above the 30% threshold of §6.5).
- **GPU-path determinism.** With `VOXEN_WORKERS=1` the GPU path differed between two runs in a few pixels of 921,600 (within 2 levels): result application batching depends on timing (`try_lock`), so the meshlet table order does too. Headless tools default to the direct path, which is byte-identical.

### 20.4 Deviations

- **Texture coordinates move with the T-junction epsilon** (§3.8 said UVs stay): the texture stays anchored to the world, so the expansion only grows coverage and doesn't shift texel edges (without it, 2.7-5% of pixels flipped texels against 5b).
- **Chunk water never merges.** Merged water left T-junction cracks (dark seabed specks on the sea) and the epsilon would double-blend near water; LOD water merges and gets the epsilon (it is opaque beyond the full-detail fog start).
- **Fog culling** (not in the design): geometry wholly past the fog end (horizontally; 3× the short fog under water) is skipped on both paths and in the cull shader (`cam_frac.w`): it would be exactly the sky colour. 99.7-99.98% of pixels identical, the rest within 2 levels (the sky's dither).
- **AO only at level 1** in LOD tiles (`LOD_AO_MAX_LEVEL`): a one-cell AO gradient on 4-16-block cells is no real shadow; −14% LOD quads.
- **Skirt shading:** skirt faces have no AO and open-sky light (water light under the sea) instead of reading the far side's cells, so they merge.
- **Summaries for disk-only columns** reuse the existing `IoRequest::Load` with ticket bit 63 (the I/O thread reads and decodes, a worker summarises) instead of a new `IoRequest::Summary`.
- **Ownership** is computed by event chains as designed; the brute-force definition is the test oracle (`owned_partitions_the_covered_area`). While a level-1 tile is missing, a coarser quadrant over partly drawn columns overlaps them for a moment instead of leaving a hole (documented in `coverage.rs`).
- **Fades:** a tile shown for the first time with no coarser tile drawn under it (the outer edge of the last ring) appears without a fade (nothing to fade against); fading LOD ranges merge across quadrants (each vertex reads its quadrant's code). Columns not yet complete under a ready level-1 tile are hidden (`set_column_draw`) so partial chunks never overlap the tile. `VOXEN_LOD_FADES=0` makes every handover instant (A/B).
- **Retirement** never waits for a replacement nothing wants (a teleport: the parent or children aren't kept there).
- **Duplicate LOD requests:** a finished tile waits in the apply queue as `landed`; no new request is made until it is applied (re-requesting it made an older result land after a newer one).
- **The meshlet cull** also tests the fog distance; `CullParams.cam_frac.w` carries it. No `INDIRECT_FIRST_INSTANCE` requested (not needed).
- **Bench:** `cam.lod_fly_view` (the fly start's view) added; `VOXEN_BENCH_ONLY` selects sections; `mesh_nogreedy.per_chunk` measures the same bitmask pass without merging (0.148 ms avg), not the Phase 5b mesher.
- **F3:** the LOD line drops the per-level tile counts (it reached the frame graph); the bench reports them (`lod.tiles.L*`). "Chunks drawn" counts chunks only (LOD tiles apart).
- **Shader validation in tests** (`renderer::tests::shaders_validate`, naga dev-dependency) catches WGSL errors without a GPU.

### 20.5 Gates run

- `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (354 tests, 1 ignored measurement) clean.
- All 27 Phase 4-5b gate scripts pass, plus the 6 new ones (`greedy_compare`, `lod_border`, `lod_toggle`, `lod_edit_far`, `lod_edit_far_disk`, `edit_corner_parallel`; the latter byte-identical with `VOXEN_SYNC_MESH=0`). Every shot was compared with the Phase 5b binary's: the differences are the far terrain now drawn beyond 384 blocks (LOD), sub-texel edge pixels from the epsilon, and the F3 overlay's new lines; inspected, none is a regression.
- Visual: all `--poses` greedy vs `--no-greedy` vs 5b; LOD at spawn, coast, mountain, snowy, desert (`--lod 4`), forest, a 250-block-high view, the full-detail border over land and sea, a sunset and a midnight sea; a mid-flight frame with fades in progress (complementary dither, no hole).

## 21. Review round 1 (2026-10-15)

Release, Apple M5 Pro, R 12, 16 workers; Phase 5b binary run alternately in the same session (`phase6a/fix1/bench/` in the scratchpad: `fx_5b_*.txt`, `fx_6a_*`, `fx_6b_*`, `fx_fin_*.txt`, `fx_lod.txt`, `fx_fin_jp.txt`). Same-session runs varied by up to ±1 ms in `frame_cpu` p99 (machine clock state), so pairs are compared, not single runs; pairs 1-4 ran intermediate builds of this round (`fx_6a_*`, `fx_6b_*`), 5-6 the final one (`fx_fin_*`).

### 21.1 Changes

- **Determinism:** draw lists sort with a total order (key, position, index range; `SortedDraw::order`), so equal-key draws (a LOD tile's water and fade runs) no longer follow mesh arrival. `--lod 4` at the review's pose: 6 of 6 runs byte-identical (was 2 hashes in 8). Test `draw_order_is_total`.
- **Uploads:** slot, slot-info and meshlet writes (and the camera, outline and cull uniforms, `ChunkStore::stage`) are belt copies in the per-frame upload command buffer; no `queue.write_buffer` per frame. `DirtyRanges` bridges the smallest gaps down to 64 copies instead of one span over the whole table.
- **GPU path, four lists:** meshlets now also cover the cutout range (`FACE_ANY`, no face test) and each LOD quadrant's water (`MeshletClass`). `cull.wgsl` compacts in order into four lists (`DrawList`: opaque, fading, cutout, LOD water; a vec4 workgroup scan) with four indirect draws; fading quadrants and slots go to the fade list. Only chunk water (sorted, blended) stays on the CPU: `cam.lod_horizon.gpu_path.draw_calls` 583 → 71, `fly600.lod.fade_draws` 780 → 0 on the GPU path. `cull_mismatch` (now per list) 0.
- **Views:** `frustum::ViewCull` (6-plane `Frustum`, eye, distance cull with `INFINITY` = off, `FaceCull::{Eye, Off}`) feeds `collect_draws`, the cull and its CPU reference (`meshlet::meshlet_list`). `GpuCull` holds pipelines and layouts; `CullView` one view (params, scratch, lists, args, and render group 0 = camera + lists). `ChunkStore`'s group is geometry only (quads, slots, slot info, meshlets). The vertex epsilon gained a constant term in blocks (`lod.w`, 0 for the camera) for orthographic views. A Phase 6b cascade is another `CullView` with its own `ViewCull`.
- **LOD water is opaque:** drawn with the water shading in an opaque-state pipeline (depth write, before the sky; `MeshletClass::LodWater` on the GPU path), and the LOD mesher no longer emits solid faces behind water (`lod_face_visible`). Beyond the full-detail fog start it already rendered at alpha 1; in the rare fallback where a level-1 tile covers ground nearer than that, its water is now opaque too. LOD quads at R 12 −18% (3.33 M → 2.72 M; `LOD_QUADS_PER_TILE_EST` recalibrated to 2,200 / 2,800 / 3,500 / 3,800); `cam.lod_horizon.gpu` 0.73 → 0.65 ms, `cam.lod_fly_view.gpu` 0.91 → 0.87 ms.
- **Builds at LOD distance:** `ColumnSummary` keeps the top 4 blocks and a body block (majority of the 32 below them), so a tower keeps its material; emitter faces in LOD tiles carry their emission as block light and `emissive` (a glowstone tower stays lit at night); an override cell takes its highest column when it stands a cell width above the corner sample (`sample_cell`: 1×1 pillars off the sample grid survive at every level). Summary 4 KB → 7 KB.
- **Trees:** canopies without a sampled trunk reach the ground at levels ≥ 2 (no leaf slabs floating over the sky). With it the 500-800-block forest band at R 12 is within 2-6 levels of full detail (R 32) instead of 6-8 (`VOXEN_HAZE=0`, review camera `0.5,200,0.5,200,-11`).
- **Haze:** with LOD the fog gets aerial perspective from the full-detail fog start: `max(fade, HAZE_MAX · (1 − e^−(d − start)/scale))`, `HAZE_MAX` 0.5, scale 0.45 × (LOD fog end − start) (~0.25 at 1,000 blocks at R 12). Nearer pixels and LOD-off views are unchanged; `VOXEN_HAZE=0` turns it off.
- **Stream tick:** the rings' stand-in during scheduling is `LodRings::empty` (a placeholder `LodRings::new` sorted ~2,000 ring offsets every frame), fade and retirement loops run in set order without per-frame sorts (removals sorted), `update_column_show` skips drawn, shown columns without a tile lookup, `update_stats` is one pass.
- **Bench:** fly runs add `full_lag_blocks.{p50,max,frames_nonzero}` and `full_hole_inside_fog_start_frames` (full detail against `fog_range(R)`, the Phase 5b metric) beside the LOD-aware keys; `cam.*.gpu_path.meshlets_visible.{cutout,lod_water}`.
- **Gate:** `scripts/gpu_path.vxs` with `expect paths_match` (renders the view on both paths; fails beyond 2 levels on more than 0.05% of pixels): border land and sea, spawn, a glowstone build at LOD distance by day and night, a 250-block-high horizon. All six views: 0 pixels beyond 2 levels.

### 21.2 Numbers (same-session pairs, 5b → round 1)

| key | 5b | round 1 | review (6a) |
|---|---|---|---|
| `fly{50,200,600}.frame_cpu` p99 (final binary, pair 5) | 1.72 / 1.72 / 2.30 | 1.61 / 2.11 / 2.60 | 1.95-2.02 / 3.12-3.51 / 4.02-4.16 vs 5b 1.29-1.47 / 1.47-1.61 / 1.51-2.28 |
| same, pair 6 (clocks rose mid-run) | 1.42 / 2.34 / 2.38 | 1.47 / 0.85 / 1.26 | |
| `fly{50,200,600}.frame_cpu` avg (pairs 1-5; in pair 6 the clocks rose) | 0.64-0.86 / 0.81-0.99 / 0.76-1.09 | 0.61-0.95 / 1.05-1.21 / 1.28-1.46 | 2.01-2.07 at fly600 |
| `fly600.render_submit` avg | 0.53-0.80 | 0.74-0.83 | 1.38-1.42 |
| `fly600.stream.tick` p99 | 0.46-0.51 | 0.77-0.82 | 0.80-0.89 |
| `fly600.stream.apply` avg | 0.06-0.08 | 0.33-0.38 | |
| `fly{50,200,600}.gpu_pass` avg | 1.9-2.5 / 2.7-3.1 / 2.3-2.5 | 3.1-3.7 / 3.6-4.8 / 3.3-4.8 | 3.7-3.9 / 4.5-4.8 / 4.3-4.7 |
| `fly200_nolod.frame_cpu` p99 / `gpu_pass` avg | (fly200) 1.44-2.34 / 2.7-3.1 | 1.37-2.06 / 2.2-2.5 | 1.85-2.09 / 2.43-2.60 |
| `fly600.full_lag_blocks.max` / full holes | 25.73 / 0 | 25.73 / 0 | (not reported) |
| `r24.mem.gpu_allocated_bytes` | 225 MB | 319 MB (pool 295 MiB) | 353 MB (328 MiB) |

### 21.3 Still open

- **`frame_cpu` p99 at speed is ~0.3 ms over 5b in the slower pair** (fly200 +0.4, fly600 +0.3) and below it in the other: within this session's noise, but the averages show a steady +0.2-0.35 ms at fly200/fly600. Most of it is `stream.apply` (+0.25-0.3 ms avg): LOD tiles stream in at speed (uploads and meshlet packing within `LOD_APPLY`'s 0.5 ms budget). Levers: pack meshlets on the worker, apply fewer coarser tiles per frame.
- **LOD GPU cost at R 12 is still 1.3-1.9× 5b paced** (static: 0.65 ms horizon). Remaining levers: per-edge skirts drawn only toward a finer neighbour (needs per-edge ranges selected at draw time on both paths, since ownership changes without a remesh; measured ~10% of the LOD pass in §20.3), cave culling.
- **Settle and render-distance jumps wait for the LOD rings** (`r24.settle_ms` 189 → 354, `jump12_24.fill` 854 → 1,354 ms, `fog_out` unchanged at ~820 ms): screenshots and scripts must show the finished horizon. Play is not gated on it (the player spawns on loaded terrain; the fog follows outward as rings land).

## 22. Review round 2 (2026-10-15)

- **Screenshot determinism with LOD:** not a streaming race. With identical draw lists, uniform bytes and GPU buffer contents (all three dumped and the quad pool, slot table and slot info read back and compared with the CPU mirrors per run), re-rendering the same frame in one process gave 1-11 pixels off by one level over the first 2-4 frames and then a fixed image, at `--lod 0` too; which early variant a run's first frame got varied (Metal driver side, not our inputs). LOD scenes have more edge pixels, so it showed there most. Shots now re-render until the pixels repeat 3 times (`headless::until_stable`, at most 16 frames, used by `--screenshot`, script `shot` and `expect paths_match`). Review pose `--lod 4`: 5 of 5 identical and the same with `VOXEN_WORKERS=1` (3 of 3); mountain at LOD 3 5 of 5; spawn and `--lod 0` 3 of 3.
- **Quad pool reserve:** `reserve_quads_with_lod` covered only the wanted tiles, but tiles stay resident out to `keep` on the trailing side while moving (fly200: 1,565 tiles for 1,233 wanted, 3.94 M LOD quads against 3.47 M reserved; the pool then found no 8,616-quad gap with 586 k free and grew mid-flight). It now reserves the wanted tiles plus half of the keep band per level (R 12, 3 levels: 4.31 M LOD quads, pool +13 MB).
- Not changed: the paced LOD GPU cost (§21.3, the horizon's price; levers listed there), the 1.54 merge ratio (§20.3; reported as required), the indirect-draw deviation (§6) and a single descheduled `mesh.per_chunk.max_ms` outlier.
