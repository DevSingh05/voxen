# voxen: agent guide

A Minecraft-inspired voxel sandbox in Rust. Custom engine on `wgpu` + `winit` + `glam`; no game engine framework.

## Commands
- `cargo run`: play (click to grab the mouse, Esc to release)
- `cargo run --release`: what to use for any performance claim
- `cargo run -- --screenshot out.png`: render one frame headlessly to a PNG. **Use this to visually verify rendering changes**; you can't see the window.
- `cargo test`, `cargo clippy --all-targets`, `cargo fmt`
- `VOXEN_VSYNC=0 cargo run --release`: uncapped FPS (shown in the window title)

## Layout
| File | Purpose |
|---|---|
| `src/main.rs` | entry point, CLI flags |
| `src/app.rs` | window, event loop, surface, input dispatch, frame timing |
| `src/renderer.rs` | all GPU state for drawing the world; window-independent |
| `src/shader.wgsl` | block vertex and fragment shader |
| `src/texture.rs` | procedural 16×16 block textures → texture array with mips |
| `src/block.rs` | `Block` ids, `Face` geometry, which texture each face uses |
| `src/mesh.rs` | world → vertex/index buffers (hidden-face culling) |
| `src/world.rs` | block storage (temporary fixed grid; chunks come next) |
| `src/camera.rs` | camera math, fly controller |
| `src/headless.rs` | offscreen render → PNG |

## Conventions and invariants
- Right-handed, **+Y up**, 1 unit = 1 block. Block (x,y,z) spans `[x, x+1)`.
- **Reversed-Z** depth: `Depth32Float`, clear to `0.0`, compare `Greater`, infinite far plane. Don't "fix" this to standard Z.
- Render targets are **sRGB views**; clear colors and shader outputs are linear.
- Front faces are **CCW**, back-face culling on. `Face::corners()` order is BL, BR, TR, TL seen from outside (a unit test enforces this).
- Textures are a `texture_2d_array`, one layer per `Tex` variant. The enum order *is* the layer index.
- No asset files: textures are generated in code.
- Keep `wgpu` usage in `renderer.rs`/`texture.rs`/`app.rs`/`headless.rs`. Game logic (world, blocks, meshing) stays GPU-agnostic and unit-testable.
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
