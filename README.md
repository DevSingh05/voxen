# voxen

A fast, Minecraft-inspired voxel sandbox written in Rust.

The goal is a refined take on the block-building genre: high frame rates, long render distances, and no garbage-collector stutter, built on a small custom engine (`wgpu` + `winit`) rather than a general-purpose game engine.

> Early development. Currently: an infinite, seeded world streamed around a free-fly camera on worker threads, with continents, oceans, mountains, biomes, caves, trees, translucent water, a sky gradient and distance fog.

## Running

Requires [Rust](https://rustup.rs).

```sh
cargo run --release [-- --seed N --render-distance N]
```

`--seed` picks the world (decimal or `0x` hex). `--render-distance` is in chunks of 32 blocks (4 to 64, default 12).

| Control | Action |
|---|---|
| Click | Capture mouse |
| Mouse | Look |
| W A S D | Move |
| Space / Shift | Up / down |
| Ctrl | Fly faster (×3) |
| Tab | Fly much faster (×10) |
| `-` / `=` | Render distance down / up |
| Esc | Release mouse |

The window title shows FPS, render distance, chunks drawn and loaded, and background jobs. Set `VOXEN_VSYNC=0` to uncap the frame rate and `VOXEN_WORKERS=N` to choose the number of worker threads.

### Headless tools

```sh
cargo run --release -- --screenshot out.png [--cam x,y,z,yaw_deg,pitch_deg] [--scene stream|big|phase1] [--seed N] [--render-distance N]
cargo run --release -- --poses [--seed N]      # named camera poses for --cam
cargo run --release -- --bench [--frames N] [--fly-seconds S] [--render-distance N]
```

## Roadmap

- [x] Window, camera, textured blocks
- [x] Chunks and an efficient chunk mesher
- [x] Infinite procedural terrain, generated on background threads
- [ ] Player physics, breaking and placing blocks
- [ ] Lighting, day/night, water, saving worlds
- [ ] Greedy meshing, LOD, very long render distances
- [ ] Mobs, items, crafting, multiplayer

*voxen is not affiliated with Mojang or Microsoft.*
