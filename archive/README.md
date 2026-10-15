# archive/

Old, superseded, or no-longer-needed files are moved here instead of being deleted.
Nothing in this folder is used by the build. Each moved item is logged below
(date, original path, reason).

## Log
- 2026-10-14 | src/worldgen.rs (Phase 2 terrain) | superseded by the Phase 3 generator in src/worldgen/ (copy at archive/src/worldgen_phase2.rs)
- 2026-10-14 | src/noise.rs `value2`, `fbm2`, `lattice` and their tests (Phase 2 value noise) | unused after the Phase 3 generator switched to integer-lattice gradient noise; moved to archive/src/noise_value_phase2.rs
- 2026-10-14 | src/camera.rs `FlyController` and its two tests (Phase 3 free-fly camera) | replaced in play by the Phase 4 player simulation (src/sim/); nothing else used it; moved to archive/src/fly_controller_phase3.rs
- 2026-10-15 | src/mesh.rs `merge_key` and its test `merge_key_distinguishes_light_fractions` (Phase 5a greedy hook) | replaced by `mesh::attr_key` (packed quad words 1-3) in the Phase 6a greedy mesher; moved to archive/src/mesh_merge_key_phase5a.rs
- 2026-10-15 | src/shader.wgsl `vs_main`'s inline vertex body and src/mesh.rs test `vertex_bodies_match` | Phase 6a decodes chunk and LOD quads with one `vertex()` function; moved to archive/src/shader_vs_main_inline_phase5b.wgsl
- 2026-10-15 | src/renderer.rs `count_slots` | chunks in view are counted while culling (`ViewStats::chunks`, both draw paths); moved to archive/src/renderer_count_slots_phase5b.rs
- 2026-10-15 | src/shadow_pass.rs, src/shader.wgsl (Phase 6b shadow atlas: all cascades as tiles of one Depth16 atlas, rendered in one pass with viewports and a depth-0 tile clear) | saved ~0.3 ms of paced frame-thread time but cost 5-10% GPU throughput (world pass 0.21 → 0.28 ms, tonemap timing likewise at spawn); reverted to the 2D-array cascades, one pass per layer; copies in archive/src/phase6b_shadow_atlas/
