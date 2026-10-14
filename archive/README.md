# archive/

Old, superseded, or no-longer-needed files are moved here instead of being deleted.
Nothing in this folder is used by the build. Each moved item is logged below
(date, original path, reason).

## Log
- 2026-10-14 | src/worldgen.rs (Phase 2 terrain) | superseded by the Phase 3 generator in src/worldgen/ (copy at archive/src/worldgen_phase2.rs)
- 2026-10-14 | src/noise.rs `value2`, `fbm2`, `lattice` and their tests (Phase 2 value noise) | unused after the Phase 3 generator switched to integer-lattice gradient noise; moved to archive/src/noise_value_phase2.rs
- 2026-10-14 | src/camera.rs `FlyController` and its two tests (Phase 3 free-fly camera) | replaced in play by the Phase 4 player simulation (src/sim/); nothing else used it; moved to archive/src/fly_controller_phase3.rs
