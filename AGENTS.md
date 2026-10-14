# voxen: agent guide

A Minecraft-inspired voxel sandbox in Rust. Custom engine on `wgpu` + `winit` + `glam`; no game engine framework.

## Commands
- `cargo run [-- --seed N --render-distance N --ui-scale N --frame-latency 1|2]`: play an infinite streamed world as a physical player (click to grab the mouse, Esc to release).
  - `--seed` takes decimal or `0x` hex (`u64`, default `0x5EED_0003`); `--render-distance` is 4..=64 chunks (default 12 = 384 blocks); `--ui-scale` 1..=16 fixes the UI scale, capped at the default (the largest integer keeping a 320×240 virtual screen) so the HUD always fits; `--frame-latency` sets `desired_maximum_frame_latency` (default 2).
  - Controls are in README (W/A/S/D, Space jump/swim/fly up, Shift sneak/fly down, Ctrl sprint, Tab turbo in fly, F or double-tap Space fly, left click break, right click place, middle click pick, 1-9/wheel hotbar, F1 hide HUD, F3 debug, `-`/`=` render distance).
  - The title shows fps, mode (or "Loading terrain"), render distance, chunks drawn/loaded, jobs running/pending, meshes refused by the GPU store (only if any) and the position.
- **Windowed frame timing:** `cargo run --release -- --autopilot --log-frame-times out.csv [--log-seconds S] [--render-distance N] [--frame-latency 1|2]`.
  - `--autopilot` flies a fixed deterministic path (10 s each at 10.9, 21.8 and 109 b/s, with a break/restore edit every 10 ticks) from the moment the spawn area has streamed in, then exits.
  - `--log-frame-times` records every real (vsynced) frame after that settle: CSV `frame,t,interval_ms,acquire_ms,sim_ms,ticks,edit_ms,stream_ms,ui_ms,record_ms,submit_ms,gpu_ms,upload_bytes,meshes_applied,pending,in_flight`, plus a summary (stdout and `<csv>.summary.txt`: interval p50/p95/p99/max, `over_1_5_period`, cpu/gpu percentiles, the 10 worst intervals with their dominant component, `FRAMES_JSON`). `interval_ms` is acquire-to-acquire, the presented cadence proxy; `gpu_ms` is the world pass (timestamp queries, read back without blocking).
  - **Agents never run this (or any windowed mode).** Windows pop up over the user's desktop; the binary refuses from agent shells. Only the human runs windowed frame timing; agents build and unit-test the tooling and report the measurement as deferred.
- `cargo run --release`: what to use for any performance claim
- `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt`
- `VOXEN_VSYNC=0 cargo run --release`: uncapped FPS
- `VOXEN_WORKERS=N`: worker threads for generation and meshing (default: cores − 2, at least 1)

### Headless tools
- **Input scripts:** `cargo run --release -- --script scripts/walk.vxs [--seed N] [--render-distance N] [--ui-scale N]` drives a play session headlessly: teleport, look, hold actions for N ticks, break/place/pick, `set`/`fill` blocks, `shot PATH` (world + outline + UI) and `expect ...` (non-zero exit with the line number when false). Language: `src/script.rs` and `docs/design/phase4-player.md` §9.2.
  - Streaming settles every tick and shots render the current tick, so two runs give byte-identical PNGs.
  - `shot` paths are relative to the working directory: **run scripts from the scratchpad**, never write PNGs into the repo.
  - `scripts/*.vxs` are the Phase 4 gate scripts (HUD, crosshair, outline cases, chunk-corner break, pillar, walk, sneak edge, fly toggle, underwater, edit persistence). Run them all after gameplay/UI changes and look at every PNG.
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
  - a 200-edit remesh test (static region, `edit.remesh`), and Phase 4's `edit.stream_remesh` (200 edits through `Streamer::apply_edit` in a settled stream session) and `edit.corner_remesh` (20 chunk-corner edits, 8 dirty chunks each);
  - `sim.tick` (µs per 20 Hz tick, walking and jumping on the static region), `raycast.avg` (µs per ray), `ui.build` (the F3-on HUD batch) and `ui.gpu` (the UI pass);
  - **fly-throughs** `fly50.*` and `fly200.*` (+X) and `fly600.*` (diagonal, the Ctrl+Tab speed) (big only): a fresh streamed session flies for `S` simulated seconds, paced to 60 Hz wall clock. Keys: `settle_ms`, `frame` (work incl. GPU wait), `frames_over_16_6`, `frame_cpu` (tick + record + submit, what blocks a pipelined game), `stream.tick`/`apply`/`schedule`/`sweep`, `render_submit`, `gpu_wait`, `gpu_pass`, generated/meshed per second, `worker_util`, `lag_blocks` (how far loading lags behind the fog end), `hole_inside_fog_start_frames`, `pending`, `in_flight`, `rejected` and `mem.*`. `frame`/`frames_over_16_6` include a blocking GPU wait the game never does; judge against `frame_cpu` and `gpu_pass`;
  - a **render-distance jump** `jump12_24.*`: settle at R 12, raise to 24, paced frames until settled (`fill`, `fog_out` = when the trailing fog reaches its end, tick/frame_cpu);
  - a **render-distance probe** `r24.*` (and `r32.*` when `--render-distance` > 24): settle time, memory and static frame times.

  Output is `key: value` lines and a final `BENCH_JSON {...}` line to diff runs. Debug builds print a warning; only quote `--release` numbers.
  - On macOS the paced `frame`/`gpu_wait` numbers include CPU/GPU clock ramp-down and GPU wake-up latency between 60 Hz frames (`gpu_pass` is the GPU's own execution time). Compare `frame_cpu` and `gpu_pass` against the 16.6 ms budget too.

## Layout
| File | Purpose |
|---|---|
| `src/main.rs` | entry point; dispatches on the parsed CLI command; raises the frame thread's QoS |
| `src/cli.rs` | pure argument parsing (`Command`, `Scene`, `WorldOpts`, `PlayOpts`) |
| `src/app.rs` | window, event loop, surface (sRGB + gamma views), input dispatch, the play `Session`, world + UI passes, render-distance keys, title, windowed frame timing (`--log-frame-times`, GPU timestamp ring, `--autopilot` exit) |
| `src/session.rs` | `Session`: world + streamer + sim + fixed clock + camera + target; `frame()`, `step()`, `update_view()`, `command()`, `fill()`, autopilot; GPU-free (generic over `MeshSink`), shared by the window and `--script` |
| `src/sim/mod.rs` | `Sim` (tick counter, player, `Hotbar`, prev/cur snapshots, held repeats, edit validation), `TickInput`, `Command`, `EditTarget`, `AppliedEdit`, `render_eye`, `teleport`, `set_scripted` |
| `src/sim/clock.rs` | `FixedClock`: 20 Hz accumulator, `advance(dt)`, `alpha()` |
| `src/sim/physics.rs` | `BlockSource`, `Aabb`, `clip_axis`, `move_box` (swept axis clipping), `box_free`, `sneak_back_off`, `region_loaded`, `in_water`, `eye_in_water`; the `Fake` test world |
| `src/sim/player.rs` | `Player`, `MoveMode`, Minecraft movement constants, `Player::tick` (walk/water/fly, toggles, freeze, spawn) |
| `src/sim/raycast.rs` | `raycast` (f64 Amanatides–Woo DDA) → `Hit` |
| `src/input.rs` | key map, held keys + latched press edges, mouse buttons, wheel steps → `TickInput` |
| `src/ui/mod.rs` | `UiQuad` (48-byte GPU layout), `UiBatch` (rect, invert rect, text, isometric block icon; ordered `UiRun`s), `ui_scale`, `effective_ui_scale` |
| `src/ui/font.rs` | hand-authored 5×8 ASCII glyphs, atlas builder, widths |
| `src/ui/hud.rs` | crosshair, hotbar, held-item name, F3 lines and frame graph, underwater tint → `UiBatch` |
| `src/ui_pass.rs` | the UI render pass: alpha and invert pipelines, font atlas, quad storage buffer |
| `src/ui.wgsl` | UI vertex pulling and fragment modes (solid, glyph, block texture) |
| `src/outline.wgsl` | selection outline: 12 edges as screen-space quads, near-plane clipped |
| `src/frame_log.rs` | `FrameSample`, `FrameRing` (F3 graph), CSV lines, summary with hitch attribution |
| `src/autopilot.rs` | the deterministic `--autopilot` path and edit schedule |
| `src/script.rs` | `--script` parser (`Step`, `Expect`, `Actions`) |
| `scripts/*.vxs` | gate scripts for gameplay, outline and UI (run from the scratchpad) |
| `src/qos.rs` | marks the frame thread user-interactive on macOS (FFI, no crate) |
| `src/renderer.rs` | opaque/sky/water/outline pipelines, camera and outline uniforms, `WorldOverlay` (outline, underwater fog), world pass, culling → draws, `RendererSink`; window-independent |
| `src/chunk_store.rs` | GPU residency: pooled quad buffer (StagingBelt uploads), slot table with a CPU mirror, shared index buffer, upsert/remove, opaque and translucent draw lists |
| `src/shader.wgsl` | vertex pulling (decodes packed quads, lowered water tops), fog, sky, water fragment |
| `src/atmosphere.rs` | sky colours, `fog_range(R)` and its guarantee, CPU mirror of the sky gradient |
| `src/texture.rs` | procedural 16×16 block textures → texture array with mips |
| `src/block.rs` | `Block` ids, `RenderLayer`, gameplay predicates (`is_solid`, `is_targetable`, `is_replaceable`, `name`), `Face` geometry, which texture each face uses |
| `src/chunk.rs` | chunk size constants, `ChunkPos`, `ColumnPos`, world↔chunk↔local helpers, `Chunk` storage |
| `src/world.rs` | `World` = map of `Arc<Chunk>`; block get/set, `block_if_loaded`, `highest_solid`, dirty chunks, `mesh_plan` → `Neighbourhood` capture, world floor/top rules |
| `src/mesh.rs` | packed `Quad` format, `MeshInput` → `ChunkMesh` (face rule, translucent range), parallel `build_meshes` |
| `src/workers.rs` | persistent `WorkerPool`: job board, result channel, busy time, panic capture |
| `src/stream.rs` | `Streamer`: column state machine, priority scan, budgeted apply, unload hysteresis, settle, stats, synchronous edit remesh (`apply_edit`), modified-column store; `MeshSink`, `Upsert` |
| `src/worldgen/mod.rs` | `Generator` (seed), `generate_column`, `ColumnSource`, static `big` region, spawn/bench/named poses, Phase 1 scene |
| `src/worldgen/terrain.rs` | climate grid, height splines and ridges, biomes, `ColumnData`, point sampler, surface blocks |
| `src/worldgen/caves.rs` | cheese + spaghetti caves on a 4×4×4 lattice, `cave_at` |
| `src/worldgen/trees.rs` | deterministic oak trees across chunk borders |
| `src/noise.rs` | `hash32`, `splitmix64`, layer seeds, integer-lattice gradient noise (`grad2/3`, `fbm2g/3g`, `ridged2`) |
| `src/frustum.rs` | frustum planes for reversed-Z infinite projection, AABB test, face-direction mask |
| `src/alloc.rs` | first-fit range allocator for the GPU quad pool |
| `src/parallel.rs` | `par_map` on scoped threads (static `big` region and `build_meshes` only; streaming uses `workers.rs`) |
| `src/camera.rs` | f64 camera (`CamPose`, `eye_split`, camera-relative view-projection, look rotation) |
| `src/headless.rs` | headless `Gpu`, `OffscreenTarget` (sRGB + gamma view, readback), `StreamSession`, scene loading, `--screenshot`, `--poses`, `run_script` (`--script` executor) |
| `src/bench.rs` | `--bench` (static part, fly-throughs, render-distance probe) |
| `docs/design/` | design docs per phase; read the relevant one before changing a subsystem |

## Conventions and invariants
- **Simulation (Phase 4, `docs/design/phase4-player.md`).** Game logic ticks at a fixed **20 Hz** (`sim::clock`, Minecraft's rate, so its per-tick constants are used unchanged and pinned by tests). Rendering interpolates the eye between the last two ticks (`Sim::render_eye(alpha)`); mouse look is per frame, never interpolated.
  - `src/sim/` is GPU-free and window-free: it consumes `TickInput` (actions, not keys) and `Command`s, and edits only through `EditTarget`. Keep it that way (multiplayer later).
  - Click press edges are applied immediately (`Session::command`, validated against the current tick: block unchanged, within reach + 1, never inside the player's box); held repeats are tick-paced (break every 5, place every 4 ticks).
  - Collision is swept axis clipping (Y, then the larger of X/Z, then the other) with cell ranges shrunk by `EPS = 1e-7`; a clipped Y move snaps the feet to the exact integer plane. No auto-step.
  - **`World::block_if_loaded` = `None` means not loaded: solid for collision, a stop for the raycast.** Never treat unloaded terrain as air in gameplay. The player freezes (no physics) while any column its swept box touches is unloaded.
  - Water uses the lowered 14/16 surface for both swimming (`in_water`) and the underwater view (`eye_in_water`).
- **Edits:** `World::set_block` → `Streamer::apply_edit`, which meshes every dirty chunk (≤ 8) **synchronously on the main thread** and upserts them together, so an edit (including a chunk-corner one) shows in the next present with no crack. In-flight background results for those chunks arrive with an older epoch and are reported `Upsert::Stale` (counted in `stale_dropped`, not `rejected`). A chunk whose column isn't ready falls back to `mark_dirty`.
  - `World::set_block` records the edited column (`take_column_edited`), so *every* write path persists; restored columns are flagged `modified`. On unload such a column's 8 `Arc<Chunk>`s go to the in-memory modified-column store and come back from it instead of being regenerated (Phase 5 saves put disk I/O behind it). The store keeps an entry until the restored column is actually inserted (a column swept away while queued restores again).
  - `MeshSink::upsert` returns `Upsert { Applied, Stale, Refused }`; only `Refused` counts as `rejected`.
- **Selection outline** (`outline.wgsl`): 12 edges expanded to screen-space quads, pulled toward the eye by 1/256 (view-space shrink) so they pass `GreaterEqual` against their own faces; **no depth bias** (wgpu 30 forbids it on line topologies; unnecessary here). Segments are clipped to the near plane in clip space. Drawn last in the world pass. Black at alpha 0.67 in linear space (= Minecraft's 0.4 in gamma space).
- **UI pass** (`ui_pass.rs`): a second render pass after the world pass, on a **non-sRGB (gamma) view** of the same texture (`format.remove_srgb_suffix()`, listed in the surface's `view_formats`, needs `DownlevelFlags::SURFACE_VIEW_FORMATS`). UI colours are sRGB bytes and blend in gamma space; the crosshair uses `OneMinusDst` inversion over a translucent black outline drawn first (`crosshair_outline_rects`; pure inversion vanishes on mid-grey stone). `UiBatch` records quads in submission order as pipeline runs (`UiRun`), so later UI always draws on top. Without gamma views it falls back to linearised colours and a white outlined crosshair.
  - Quads are 48-byte `UiQuad`s in one storage buffer (one `write_buffer` per frame), vertex pulled; `ui.wgsl`'s struct is checked by a test. Positions are integer physical pixels: layout in virtual pixels × an integer UI scale, so glyphs stay crisp. Pipelines are created at startup.
- **Underwater:** `WorldOverlay::underwater` sets `fog.w = 1` (spherical fog to 24 blocks toward a water colour, which also becomes both sky colours); air output is unchanged (Phase 3 screenshots stay byte-identical).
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
- **Pass order** (world pass): opaque (`Greater`, depth write on, back-face culling, chunks sorted front to back, ties by position, so output is deterministic) → sky (fullscreen triangle at depth 0, `GreaterEqual`, no depth write) → water (alpha blend, `Greater`, depth write off, no culling, chunks sorted back to front) → selection outline (`GreaterEqual`, no depth write). Water must come after the sky because it writes no depth. Then the UI pass (gamma view, no depth).
- **Fog** is cylindrical, toward the sky colour along the same ray. `atmosphere::fog_range(R)` ends at `(R − 1.5)·32` blocks, which a test proves never reveals an unmeshed column *of a settled disc*. When R changes the game moves the fog end with `atmosphere::follow_fog_end` (in at once; out only up to `Streamer::nearest_hole_all_around`) and calls `Renderer::set_atmosphere(fog_ending_at(end))`.
- **Sky** gradient is `mix(horizon, zenith, 1 − (1 − y)²)` (finite slope at the horizon; `sqrt` drew a crease). `atmosphere::sky_color` mirrors it and a test pins both.
- **Leaves are opaque** ("fast leaves"). Cutout leaves need an alpha-tested pipeline and a non-opaque face rule.
- Render targets are **sRGB views**; clear colors and shader outputs are linear.
- Front faces are **CCW**, back-face culling on. `Face::corners()` order is BL, BR, TR, TL seen from outside (a unit test enforces this).
- Textures are a `texture_2d_array`, one layer per `Tex` variant. The enum order *is* the layer index. `Block` ids and `Tex` are append-only. Only the water tile has alpha (`WATER_ALPHA`).
- No asset files: textures are generated in code.
- Keep `wgpu` usage in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `ui_pass.rs`, `app.rs`, `headless.rs` and `bench.rs`. Game logic (chunks, world, worldgen, meshing, frustum, allocator, workers, streamer, atmosphere, sim, session, UI layout, script parsing, frame log) stays GPU-agnostic and unit-testable; the streamer and session reach the GPU only through `MeshSink`.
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

## No on-screen windows
`src/main.rs` refuses to open the game window unless stdin is an interactive terminal **and** none of `CLAUDECODE`, `CLAUDE_CODE_ENTRYPOINT`, `AI_AGENT` is set (`cli::window_allowed`, fail closed). Unsetting a variable does not make a window acceptable. **Never set `VOXEN_ALLOW_WINDOW=1`**; that override is for the human only (e.g. launching from an IDE).
**Do not launch the windowed game** (`cargo run` without `--screenshot`/`--script`/`--bench`, or any `--autopilot`/windowed frame-time run), and never try to work around the refusal. It pops up over the user's desktop. Verify everything headlessly: unit tests, `--screenshot`, `--bench`, `--script`. Windowed measurements (e.g. Phase 4 requirement 6, the autopilot frame-time runs) are **deferred to the human**: only the human runs them; agents build and unit-test the tooling and report the measurement as deferred. Reviewers and gates must not fail a phase for that missing measurement.
