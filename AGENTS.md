# voxen: agent guide

A Minecraft-inspired voxel sandbox in Rust. Custom engine on `wgpu` + `winit` + `glam`; no game engine framework.

## Commands
- `cargo run [-- --seed N --render-distance N]`: play an infinite streamed world (click to grab the mouse, Esc to release).
  - `--seed` takes decimal or `0x` hex (`u64`, default `0x5EED_0003`); `--render-distance` is 4..=64 chunks (default 12 = 384 blocks).
  - Keys: `-`/`=` change the render distance by 2; `Tab` held = ×10 fly speed (200 b/s); Ctrl = ×3.
  - The title shows fps, render distance, chunks drawn/loaded, jobs running/pending, meshes refused by the GPU store (only if any) and the position.
- `cargo run --release`: what to use for any performance claim
- `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt`
- `VOXEN_VSYNC=0 cargo run --release`: uncapped FPS
- `VOXEN_WORKERS=N`: worker threads for generation and meshing (default: cores − 2, at least 1)

### Headless tools
- **Screenshot:** `cargo run --release -- --screenshot out.png [--cam x,y,z,yaw_deg,pitch_deg] [--scene stream|big|phase1] [--seed N] [--render-distance N]` renders one 1280×720 frame to a PNG.
  - **Use this to visually verify rendering changes**; you can't see the window.
  - `stream` (default) is the real streamed world. It *settles* first (every column around the camera generated, meshed and uploaded), so output is deterministic: two runs give byte-identical PNGs.
  - Without `--cam`, it uses the scene's default pose: spawn for `stream`/`big`, the Phase 1 camera for `phase1`.
  - Yaw 0 looks toward +X and yaw 90 toward +Z. Pitch is in degrees, with negative looking down. `--cam` is f64, so `1000000.3,...` works.
  - `big` is the static 16×16-column region around spawn; `phase1` the small Phase 1 world (before/after comparisons).
- **Poses:** `cargo run --release -- --poses [--seed N]` prints named `--cam` poses (`spawn`, `coast`, `mountain`, `snowy`, `desert`, `forest`, `cave`, `underwater`, `far_pos`, `far_neg` at ±1,000,000) as `name: x,y,z,yaw,pitch`.
- **Benchmark:** `cargo run --release -- --bench [--frames N] [--fly-seconds S] [--scene big|phase1] [--seed N] [--render-distance N]` renders offscreen at 1920×1080 with no vsync. `N` defaults to 300, `S` to 20. It reports:
  - adapter, backend, threads and workers;
  - static region: generation (`gen.per_column` avg/p50/p99/max), chunk counts by storage kind, meshing (per chunk, quads, `mesh.translucent_quads`), GPU bytes, upload time;
  - per fixed camera (`spawn`, `horizon`, `down`, `cave`): visible chunks, draws, quads, CPU record, frame time, GPU pass (`TIMESTAMP_QUERY`), throughput with 2 frames in flight;
  - a 200-edit remesh test;
  - **fly-throughs** `fly50.*` and `fly200.*` (+X) and `fly600.*` (diagonal, the Ctrl+Tab speed) (big only): a fresh streamed session flies for `S` simulated seconds, paced to 60 Hz wall clock. Keys: `settle_ms`, `frame` (work incl. GPU wait), `frames_over_16_6`, `frame_cpu` (tick + record + submit, what blocks a pipelined game), `stream.tick`/`apply`/`schedule`/`sweep`, `render_submit`, `gpu_wait`, `gpu_pass`, generated/meshed per second, `worker_util`, `lag_blocks` (how far loading lags behind the fog end), `hole_inside_fog_start_frames`, `pending`, `in_flight`, `rejected` and `mem.*`. `frame`/`frames_over_16_6` include a blocking GPU wait the game never does; judge against `frame_cpu` and `gpu_pass`;
  - a **render-distance jump** `jump12_24.*`: settle at R 12, raise to 24, paced frames until settled (`fill`, `fog_out` = when the trailing fog reaches its end, tick/frame_cpu);
  - a **render-distance probe** `r24.*` (and `r32.*` when `--render-distance` > 24): settle time, memory and static frame times.

  Output is `key: value` lines and a final `BENCH_JSON {...}` line to diff runs. Debug builds print a warning; only quote `--release` numbers.
  - On macOS the paced `frame`/`gpu_wait` numbers include CPU/GPU clock ramp-down and GPU wake-up latency between 60 Hz frames (`gpu_pass` is the GPU's own execution time). Compare `frame_cpu` and `gpu_pass` against the 16.6 ms budget too.

## Layout
| File | Purpose |
|---|---|
| `src/main.rs` | entry point; dispatches on the parsed CLI command; raises the frame thread's QoS |
| `src/cli.rs` | pure argument parsing (`Command`, `Scene`, `WorldOpts`) |
| `src/app.rs` | window, event loop, surface, input dispatch, streamer in the frame loop, render-distance keys, title |
| `src/qos.rs` | marks the frame thread user-interactive on macOS (FFI, no crate) |
| `src/renderer.rs` | opaque/sky/water pipelines, camera uniform, world pass, culling → draws, `RendererSink`; window-independent |
| `src/chunk_store.rs` | GPU residency: pooled quad buffer (StagingBelt uploads), slot table with a CPU mirror, shared index buffer, upsert/remove, opaque and translucent draw lists |
| `src/shader.wgsl` | vertex pulling (decodes packed quads, lowered water tops), fog, sky, water fragment |
| `src/atmosphere.rs` | sky colours, `fog_range(R)` and its guarantee, CPU mirror of the sky gradient |
| `src/texture.rs` | procedural 16×16 block textures → texture array with mips |
| `src/block.rs` | `Block` ids, `RenderLayer`, `Face` geometry, which texture each face uses |
| `src/chunk.rs` | chunk size constants, `ChunkPos`, `ColumnPos`, world↔chunk↔local helpers, `Chunk` storage |
| `src/world.rs` | `World` = map of `Arc<Chunk>`; block get/set, dirty chunks, `mesh_plan` → `Neighbourhood` capture, world floor/top rules |
| `src/mesh.rs` | packed `Quad` format, `MeshInput` → `ChunkMesh` (face rule, translucent range), parallel `build_meshes` |
| `src/workers.rs` | persistent `WorkerPool`: job board, result channel, busy time, panic capture |
| `src/stream.rs` | `Streamer`: column state machine, priority scan, budgeted apply, unload hysteresis, settle, stats; `MeshSink` |
| `src/worldgen/mod.rs` | `Generator` (seed), `generate_column`, `ColumnSource`, static `big` region, spawn/bench/named poses, Phase 1 scene |
| `src/worldgen/terrain.rs` | climate grid, height splines and ridges, biomes, `ColumnData`, point sampler, surface blocks |
| `src/worldgen/caves.rs` | cheese + spaghetti caves on a 4×4×4 lattice, `cave_at` |
| `src/worldgen/trees.rs` | deterministic oak trees across chunk borders |
| `src/noise.rs` | `hash32`, `splitmix64`, layer seeds, integer-lattice gradient noise (`grad2/3`, `fbm2g/3g`, `ridged2`) |
| `src/frustum.rs` | frustum planes for reversed-Z infinite projection, AABB test, face-direction mask |
| `src/alloc.rs` | first-fit range allocator for the GPU quad pool |
| `src/parallel.rs` | `par_map` on scoped threads (static `big` region and `build_meshes` only; streaming uses `workers.rs`) |
| `src/camera.rs` | f64 camera (`CamPose`, `eye_split`, camera-relative view-projection), fly controller |
| `src/headless.rs` | headless `Gpu`, `OffscreenTarget` readback, `StreamSession`, scene loading, `--screenshot`, `--poses` |
| `src/bench.rs` | `--bench` (static part, fly-throughs, render-distance probe) |
| `docs/design/` | design docs per phase; read the relevant one before changing a subsystem |

## Conventions and invariants
- Right-handed, **+Y up**, 1 unit = 1 block. Block (x,y,z) spans `[x, x+1)`.
  - Float position to block: `pos.floor().as_ivec3()`, never `as i32`, which truncates toward zero.
- **World height is fixed: y ∈ [0, 256)**, chunk y 0..8 (`WORLD_TOP_CHUNK_Y`). Below the floor is stone by coordinate, at or above the top is air by coordinate (nothing stored, edits refused). A loaded column always stores all 8 chunks (`COLUMN_CHUNKS`).
- **Chunks are cubic 32³** (`CHUNK_BITS = 5`).
  - `chunk = world >> 5` and `local = world & 31`, the same as `div_euclid`/`rem_euclid`, so it is correct for negative coordinates.
  - Storage index is `x + z*32 + y*1024` (Y outermost).
  - `ChunkData` is `Uniform(Block)` or `Dense(Box<[Block; 32768]>)`. Build dense arrays with `chunk::dense_filled`, never `Box::new([..])`, which can overflow the stack.
- **The world stores `Arc<Chunk>`.** A mesh job captures a `Neighbourhood` (27 `Arc` clones, stamped with the epoch) on the main thread via `World::mesh_plan`; the worker builds the padded snapshot. Edits use `Arc::make_mut`, which copies a chunk only while a worker still holds it.
- **Meshing reads an owned padded 34³ `MeshInput`.** It holds the chunk plus one voxel layer from all 26 neighbours, so culling is correct across chunk borders and the mesher can run on any thread.
  - Missing neighbours are air.
  - **World floor:** everything below `WORLD_FLOOR_CHUNK_Y` (0) is solid, immutable stone, by coordinate: no chunk is stored there, `get_block` returns `Stone`, edits are refused. The world's underside makes no faces.
  - `World::set_block` edits only loaded chunks (`None` otherwise; it never creates one, since generation would overwrite it). It returns every chunk whose snapshot contains the voxel: up to 8, including edge and corner neighbours. Remesh all of them. `set_block_or_load` is only for building small scenes and tests from nothing.
  - **Staleness is a world-wide epoch,** bumped on every edit, insert and remove and stamped on each `MeshInput`/`ChunkMesh`. `ChunkStore::upsert` drops a mesh older than the last one applied at that position. Remove geometry by upserting an empty mesh (`mesh::remesh` returns one), which keeps that ordering; `ChunkStore::remove` is for unloading.
  - `Chunk` keeps O(1) counters (air, non-opaque, per-face "border layer fully opaque" bits) and collapses back to `Uniform` after edits; `mesh_input` uses them to skip buried chunks without a snapshot.
  - Hidden-face culling is decided in exactly one place: `mesh::face_visible`. Opaque faces show against any non-opaque block; water (translucent) only against a *different* non-opaque block (never water|water or water|stone).
- **Streaming (`stream.rs`).** Readiness is per column: a column's chunks are meshed only when all 8 horizontal neighbour columns are loaded. Generation covers the mesh disc (R) dilated by one column; unload happens beyond R+3 (hysteresis).
  - A mesh result is applied only if its column is loaded and `epoch ≥ load_epoch` (the epoch right after the column's chunks were inserted); a generation result only if its ticket matches. `ChunkStore` epochs still order results per position.
  - The vertical window `|cy − cam_cy| ≤ V` uses the camera's chunk y **clamped into the world** (0..8), so a camera above the top or below the floor still meshes the terrain.
  - The main thread never blocks on workers. At most `max(8 × workers, 64)` jobs are outstanding (work is refilled once per frame, so this cap is a throughput limit: keep it deep enough for 600 b/s). Jobs go to the board as one `submit_batch` per frame; priority is the submission order (tier 0 = within 2 columns, 1 = in the frustum, 2 = rest, then distance). Results are applied under a per-frame budget (`ApplyBudget::FRAME`: 64 columns, 2 ms / 4 MiB of quads).
  - A mesh the `MeshSink` refuses (GPU pool at the device limit, oversized mesh) is counted in `StreamStats::rejected`, not retried.
  - Chunks that can't have faces are resolved without a job (empty mesh). A panicking job marks its column `Failed` (visible hole), never retried.
- **GPU format: 16-byte `Quad`s pulled from a storage buffer** (4 B per vertex). The bit layout is in `docs/design/phase2-chunks.md` §7.
  - `Quad::pack` and the WGSL decode must change together. Unit tests pin the shader's `CORNERS`/`SHADE` tables to `Face` data.
  - A quad's `w`/`h` run along the face's u/v axes, which match `Face::corners()` BL→BR and BL→TL, so merged quads (Phase 6) need no format change.
  - AO bits (3 = none) and light bytes (`0xF0` = full sky) are reserved. The shader's `ao_factor(3)` and `light_factor(15)` must stay 1.0 until Phase 5.
  - Word 1 bit 16 (`FLAG_LOWERED_TOP`) lowers a quad's `y = 1` corners by 2/16 (water surfaces); bits 17–31 are reserved.
- **Mesh ranges:** `ChunkMesh::face_ranges: [u32; 8]`. Opaque face `f` is `[f]..[f+1]` (f in 0..6); translucent quads are `[6]..[7]`.
  - `MAX_QUADS_PER_CHUNK = 3 × 33 × 32² = 101,376` (one quad per face-plane cell under the face rule; a stone/water checkerboard reaches it). A second translucent block type must revisit it.
- **One pooled quad buffer plus a chunk slot table.** Each draw is `draw_indexed(6a..6b, base_vertex 0, slot..slot+1)` against a shared static index buffer.
  - The shader reads `chunks[instance_index]` for the chunk origin and the first quad in the pool.
  - Don't switch to `base_vertex` or per-chunk buffers. This layout maps 1:1 onto multi-draw-indirect.
  - Indirect draws with a non-zero `first_instance` need the optional `Features::INDIRECT_FIRST_INSTANCE` (not requested yet). Phase 6 must request it and keep the direct-draw path as the fallback.
  - The shared index buffer covers `MAX_QUADS_PER_CHUNK`; `upsert` refuses bigger meshes.
  - Quad uploads go through a `StagingBelt` into one upload encoder; slot writes go to a CPU mirror. `ChunkStore::flush` (called by `render`) submits both once per frame. `reserve_quads` pre-sizes the pool from the render distance so growth (a full-pool copy) stays out of flight.
- **Camera precision:** `Camera::pos` is a `DVec3` (f64). It is split only at render time (`eye_split`) into an integer block and an f32 fraction in [0, 1); exact far beyond ±1,000,000 blocks.
- **Camera-relative rendering:** the uniform carries `cam_block` (an integer eye block), and the view matrix uses only the eye's fractional offset. The shader computes `chunk_origin - cam_block` in integers before converting to float.
- **Worldgen precision:** noise takes integer lattice coordinates plus a small f32 offset (`LatticePos2/3`) on power-of-two wavelengths. **Never compute `x * freq` on world-space floats** in generation. Generation is a pure function of `(seed, column)`, with no trig/exp/powf.
- **Reversed-Z** depth: `Depth32Float`, clear to `0.0`, compare `Greater`, infinite far plane. Don't "fix" this to standard Z.
  - Frustum culling therefore has no far plane: it is degenerate and would produce NaN.
- **Pass order** (one render pass): opaque (`Greater`, depth write on, back-face culling, chunks sorted front to back, ties by position, so output is deterministic) → sky (fullscreen triangle at depth 0, `GreaterEqual`, no depth write) → water (alpha blend, `Greater`, depth write off, no culling, chunks sorted back to front). Water must come after the sky because it writes no depth.
- **Fog** is cylindrical, toward the sky colour along the same ray. `atmosphere::fog_range(R)` ends at `(R − 1.5)·32` blocks, which a test proves never reveals an unmeshed column *of a settled disc*. When R changes the game moves the fog end with `atmosphere::follow_fog_end` (in at once; out only up to `Streamer::nearest_hole_all_around`) and calls `Renderer::set_atmosphere(fog_ending_at(end))`.
- **Sky** gradient is `mix(horizon, zenith, 1 − (1 − y)²)` (finite slope at the horizon; `sqrt` drew a crease). `atmosphere::sky_color` mirrors it and a test pins both.
- **Leaves are opaque** ("fast leaves"). Cutout leaves need an alpha-tested pipeline and a non-opaque face rule.
- Render targets are **sRGB views**; clear colors and shader outputs are linear.
- Front faces are **CCW**, back-face culling on. `Face::corners()` order is BL, BR, TR, TL seen from outside (a unit test enforces this).
- Textures are a `texture_2d_array`, one layer per `Tex` variant. The enum order *is* the layer index. `Block` ids and `Tex` are append-only. Only the water tile has alpha (`WATER_ALPHA`).
- No asset files: textures are generated in code.
- Keep `wgpu` usage in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `app.rs`, `headless.rs` and `bench.rs`. Game logic (chunks, world, worldgen, meshing, frustum, allocator, workers, streamer, atmosphere) stays GPU-agnostic and unit-testable; the streamer reaches the GPU only through `MeshSink`.
- `wgpu` is v30. Its API differs from most online tutorials (e.g. `CurrentSurfaceTexture` enum, `queue.present()`, `Option<&BindGroupLayout>` in pipeline layouts, `immediate_size`). Check `~/.cargo/registry/src/*/wgpu-30*/` rather than guessing.

## Git
- Small, focused commits with imperative subjects ("Add chunk meshing").
- **Do not add AI author/co-author trailers** to commits or PRs.
- `notes.md` is private and gitignored. Never commit it.

## Never delete; archive instead
- Don't delete files or run destructive commands (`rm -rf`, `git reset --hard`, `git checkout -- .`, force push).
- Anything obsolete or superseded is **moved** to `archive/` (keeping its relative path where sensible), with a line in `archive/README.md`: date, original path, reason. `archive/` is local-only except its README.

## Art direction
Pixel-art 16×16 blocks with modern lighting: smooth light, AO, sky/block light, fog, shadows, water, HDR and bloom. Expensive effects must have a quality toggle; performance is the headline goal.
