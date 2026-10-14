# voxen

A fast, Minecraft-inspired voxel sandbox written in Rust.

The goal is a refined take on the block-building genre: high frame rates, long render distances, and no garbage-collector stutter, built on a small custom engine (`wgpu` + `winit`) rather than a general-purpose game engine.

> Early development. Currently: a 512×128×512 chunked terrain world with a free-fly camera.

## Running

Requires [Rust](https://rustup.rs).

```sh
cargo run --release
```

| Control | Action |
|---|---|
| Click | Capture mouse |
| Mouse | Look |
| W A S D | Move |
| Space / Shift | Up / down |
| Ctrl | Fly faster |
| Esc | Release mouse |

FPS and visible/total chunks are shown in the window title. Set `VOXEN_VSYNC=0` to uncap it.

### Headless tools

```sh
cargo run --release -- --screenshot out.png [--cam x,y,z,yaw_deg,pitch_deg] [--scene big|phase1]
cargo run --release -- --bench [--frames N]
```

## Roadmap

- [x] Window, camera, textured blocks
- [x] Chunks and an efficient chunk mesher
- [ ] Infinite procedural terrain, generated on background threads
- [ ] Player physics, breaking and placing blocks
- [ ] Lighting, day/night, water, saving worlds
- [ ] Greedy meshing, LOD, very long render distances
- [ ] Mobs, items, crafting, multiplayer

*voxen is not affiliated with Mojang or Microsoft.*
