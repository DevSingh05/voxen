# voxen: agent guide

A Minecraft-inspired voxel sandbox in Rust. Custom engine on `wgpu` + `winit` + `glam`; no game engine framework.

## Commands
- `cargo run`: play (click to grab the mouse, Esc to release)
- `cargo run --release`: what to use for any performance claim
- `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt`
- `VOXEN_VSYNC=0 cargo run --release`: uncapped FPS (shown in the window title with visible/total chunks)

### Headless tools
- **Screenshot:** `cargo run --release -- --screenshot out.png [--cam x,y,z,yaw_deg,pitch_deg] [--scene big|phase1]` renders one 1280×720 frame to a PNG.
  - **Use this to visually verify rendering changes**; you can't see the window.
  - Without `--cam`, it uses the scene's default pose: spawn for `big`, the Phase 1 camera for `phase1`.
  - Yaw 0 looks toward +X and yaw 90 toward +Z. Pitch is in degrees, with negative looking down.
  - `--scene phase1` is the small Phase 1 world. Use it for before/after comparisons.
- **Benchmark:** `cargo run --release -- --bench [--frames N] [--scene big|phase1]` renders offscreen at 1920×1080 with no vsync. `N` defaults to 300. It reports:
  - adapter and backend;
  - world generation, and chunk counts by storage kind;
  - meshing (wall time, per-chunk average and p99, quads/vertices/indices, GPU bytes);
  - upload time;
  - per fixed camera (`spawn`, `horizon`, `down`, `buried`):
    - visible chunks, draw calls and quads;
    - CPU record time and full frame time (avg/p50/p99, one frame in flight);
    - GPU pass time from `TIMESTAMP_QUERY` (or `n/a`);
    - throughput ms/frame with 2 frames in flight;
  - a 200-edit remesh test.

  Output is `key: value` lines and a final `BENCH_JSON {...}` line to diff runs. Debug builds print a warning; only quote `--release` numbers.

## Layout
| File | Purpose |
|---|---|
| `src/main.rs` | entry point; dispatches on the parsed CLI command |
| `src/cli.rs` | pure argument parsing (`Command`, `Scene`) |
| `src/app.rs` | window, event loop, surface, input dispatch, frame timing |
| `src/renderer.rs` | pipeline, camera uniform, world pass, culling → draws; `device_descriptor()`; window-independent |
| `src/chunk_store.rs` | GPU residency: pooled quad buffer, chunk slot table, shared index buffer, upsert/remove, draw list |
| `src/shader.wgsl` | vertex pulling (decodes packed quads) and fragment shader |
| `src/texture.rs` | procedural 16×16 block textures → texture array with mips |
| `src/block.rs` | `Block` ids, `Face` geometry, which texture each face uses |
| `src/chunk.rs` | chunk size constants, `ChunkPos`, world↔chunk↔local helpers, `Chunk` storage |
| `src/world.rs` | `World` = map of chunks; block get/set, dirty chunks, padded `mesh_input` snapshots |
| `src/mesh.rs` | packed `Quad` format, `MeshInput` → `ChunkMesh` (hidden-face culling), parallel `build_meshes` |
| `src/worldgen.rs` | terrain heightmap, chunk generation, test worlds, spawn and bench camera poses |
| `src/noise.rs` | `hash32`, 2D value noise and fBm (shared by textures and terrain) |
| `src/frustum.rs` | frustum planes for reversed-Z infinite projection, AABB test, face-direction mask |
| `src/alloc.rs` | first-fit range allocator for the GPU quad pool |
| `src/parallel.rs` | `par_map` on scoped threads (startup only; Phase 3 brings a worker pool) |
| `src/camera.rs` | camera math (`CamPose`, camera-relative view-projection), fly controller |
| `src/headless.rs` | headless `Gpu`, `OffscreenTarget` readback, scene loading, `--screenshot` |
| `src/bench.rs` | `--bench` |
| `docs/design/` | design docs per phase; read the relevant one before changing a subsystem |

## Conventions and invariants
- Right-handed, **+Y up**, 1 unit = 1 block. Block (x,y,z) spans `[x, x+1)`.
  - Float position to block: `pos.floor().as_ivec3()`, never `as i32`, which truncates toward zero.
- **Chunks are cubic 32³** (`CHUNK_BITS = 5`).
  - `chunk = world >> 5` and `local = world & 31`, the same as `div_euclid`/`rem_euclid`, so it is correct for negative coordinates.
  - Storage index is `x + z*32 + y*1024` (Y outermost).
  - `ChunkData` is `Uniform(Block)` or `Dense(Box<[Block; 32768]>)`. Build dense arrays with `chunk::dense_filled`, never `Box::new([..])`, which can overflow the stack.
- **Meshing reads an owned padded 34³ `MeshInput`.** It holds the chunk plus one voxel layer from all 26 neighbours, so culling is correct across chunk borders and the mesher can run on any thread.
  - Missing neighbours are air.
  - **World floor:** everything below `WORLD_FLOOR_CHUNK_Y` (0) is solid, immutable stone, by coordinate: no chunk is stored there, `get_block` returns `Stone`, edits are refused. The world's underside makes no faces.
  - `World::set_block` edits only loaded chunks (`None` otherwise; it never creates one, since generation would overwrite it). It returns every chunk whose snapshot contains the voxel: up to 8, including edge and corner neighbours. Remesh all of them. `set_block_or_load` is only for building small scenes and tests from nothing.
  - **Staleness is a world-wide epoch,** bumped on every edit, insert and remove and stamped on each `MeshInput`/`ChunkMesh`. `ChunkStore::upsert` drops a mesh older than the last one applied at that position. Remove geometry by upserting an empty mesh (`mesh::remesh` returns one), which keeps that ordering; `ChunkStore::remove` is for unloading.
  - `Chunk` keeps O(1) counters (air, non-opaque, per-face "border layer fully opaque" bits) and collapses back to `Uniform` after edits; `mesh_input` uses them to skip buried chunks without a snapshot.
  - Hidden-face culling is decided in exactly one place: `mesh::face_visible`.
- **GPU format: 16-byte `Quad`s pulled from a storage buffer** (4 B per vertex). The bit layout is in `docs/design/phase2-chunks.md` §7.
  - `Quad::pack` and the WGSL decode must change together. Unit tests pin the shader's `CORNERS`/`SHADE` tables to `Face` data.
  - A quad's `w`/`h` run along the face's u/v axes, which match `Face::corners()` BL→BR and BL→TL, so merged quads (Phase 6) need no format change.
  - AO bits (3 = none) and light bytes (`0xF0` = full sky) are reserved. The shader's `ao_factor(3)` and `light_factor(15)` must stay 1.0 until Phase 5.
- **One pooled quad buffer plus a chunk slot table.** Each draw is `draw_indexed(6a..6b, base_vertex 0, slot..slot+1)` against a shared static index buffer.
  - The shader reads `chunks[instance_index]` for the chunk origin and the first quad in the pool.
  - Don't switch to `base_vertex` or per-chunk buffers. This layout maps 1:1 onto multi-draw-indirect.
  - Indirect draws with a non-zero `first_instance` need the optional `Features::INDIRECT_FIRST_INSTANCE` (not requested yet). Phase 6 must request it and keep the direct-draw path as the fallback.
  - The shared index buffer covers `MAX_QUADS_PER_CHUNK` (the opaque-only checkerboard bound); `upsert` refuses bigger meshes. Phase 5 translucency must revisit it.
- **Camera-relative rendering:** the uniform carries `cam_block` (an integer eye block), and the view matrix uses only the eye's fractional offset. The shader computes `chunk_origin - cam_block` in integers before converting to float.
- **Reversed-Z** depth: `Depth32Float`, clear to `0.0`, compare `Greater`, infinite far plane. Don't "fix" this to standard Z.
  - Frustum culling therefore has no far plane: it is degenerate and would produce NaN.
- Render targets are **sRGB views**; clear colors and shader outputs are linear.
- Front faces are **CCW**, back-face culling on. `Face::corners()` order is BL, BR, TR, TL seen from outside (a unit test enforces this).
- Textures are a `texture_2d_array`, one layer per `Tex` variant. The enum order *is* the layer index.
- No asset files: textures are generated in code.
- Keep `wgpu` usage in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `app.rs`, `headless.rs` and `bench.rs`. Game logic (chunks, world, worldgen, meshing, frustum, allocator) stays GPU-agnostic and unit-testable.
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
