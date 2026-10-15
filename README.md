# voxen

A fast, Minecraft-inspired voxel sandbox written in Rust.

The goal is a refined take on the block-building genre: high frame rates, long render distances, and no garbage-collector stutter, built on a small custom engine (`wgpu` + `winit`) rather than a general-purpose game engine.

> Early development. Currently: an infinite, seeded world streamed on worker threads (continents, oceans, mountains, biomes, caves, trees, translucent water, distance fog) that you walk, swim and fly through as a player with Minecraft-style physics, breaking and placing blocks, with a pixel-art HUD (crosshair, hotbar, F3 debug overlay). Lit like Minecraft with a modern touch: sky light and block light (glowstone, lamps) flood-filled on worker threads and updated instantly on edits, smooth lighting with ambient occlusion, see-through fancy leaves, and a day/night cycle with a sun, moon, stars, sunset skies and a moonlit night grade. Animated water that is clear at the shore and deep blue offshore, with a Snell's window when you look up from below. Worlds save to disk (`--world`): only the blocks you changed are stored, written crash-safely on a background thread. Built for speed: faces with identical shading are merged into larger quads, opaque terrain can be culled and drawn by the GPU in a single call, edits are remeshed in parallel, and far terrain is drawn as coarser level-of-detail rings out to 4-8 times the full-detail distance, with dithered cross-fades as detail changes. Rendered in HDR with real-time sun shadows (cascaded shadow maps with crisp, pixel-locked edges), a gentle tonemap and bloom around glowstone, lamps and the sun, with an in-game settings menu whose choices are remembered.

## Running

Requires [Rust](https://rustup.rs).

```sh
cargo run --release [-- --seed N --render-distance N --ui-scale N --world DIR --autosave S]
```

`--world DIR` plays (and keeps) a saved world: the directory is created if it doesn't exist, and holds `world.meta` (seed, time of day, player position, flight mode and hotbar) and `region/` files with only the columns you edited; everything else regenerates from the seed. The game autosaves every `--autosave S` seconds of game time (default 45, `0` = off) and saves when you close the window. A crash or a killed process loses at most the edits since the last autosave; files are never left half-written (each is written to a temporary file, synced and renamed, keeping the previous version as `.bak`). A damaged region file is detected by its checksums, set aside as `.corrupt-<time>` (never deleted) and its columns regenerate. A world remembers its seed: `--seed` with a different value is refused, and so is a world created by a build whose terrain generator differs. Without `--world` nothing is written.

`--seed` picks the world (decimal or `0x` hex). `--render-distance` is in chunks of 32 blocks (4 to 64, default 12). `--ui-scale` fixes the HUD's pixel scale (default and maximum: the largest that keeps a 320×240 virtual screen).

### Settings

Esc opens the game menu (the game pauses; the world keeps loading behind it): **Back to Game**, **Settings...** and **Quit** (**Save and Quit** with `--world`). The settings screen has render distance, LOD distance, shadows (off / low / high), bloom on/off and strength, brightness, field of view, UI scale, smooth lighting (AO), fancy/fast leaves, vsync and the draw path. Use the mouse (click buttons, drag sliders; the render distance, LOD and UI scale sliders apply when released) or the keyboard (arrows or W/S to move, ←/→ or A/D to change a value, Shift for bigger steps, Enter to press, Esc to go back). Losing window focus also opens the menu.

Settings are saved when you leave the menu and when the game closes, to a small text file (`key = value`, versioned):

- macOS: `~/Library/Application Support/voxen/settings.txt`
- Linux: `$XDG_CONFIG_HOME/voxen/settings.txt` (or `~/.config/voxen/settings.txt`)
- Windows: `%APPDATA%\voxen\settings.txt`
- or the directory in `VOXEN_CONFIG_DIR`.

Command-line flags override the file for that session only (they are not saved unless you change the same setting in the menu). `--settings FILE` uses another file, `--no-settings` neither reads nor writes one. The F-keys and `-`/`=` change the same settings.

Time and graphics (every mode): `--time <0-24000|hh:mm>` sets the time of day (play starts at 07:00), `--day-minutes N` the real length of a day (default 20), `--no-ao` turns ambient occlusion off, `--fast-leaves` draws opaque leaves, `--brightness 0..1` is Minecraft's brightness slider (default 0.5) and `--ambient 0..0.5` the darkness floor in caves (default 0.25). `--lod 0..4` sets how many far-terrain LOD levels are drawn beyond the render distance (default 3: at the default render distance the horizon is 2,688 blocks away; 0 = none), `--no-greedy` turns face merging off (it looks the same; for comparisons), and `--draw-path auto|direct|gpu` picks how opaque terrain is culled (`auto`: on the GPU where supported). `--shadows off|low|high` sets the sun-shadow quality (default high: 4 cascades of 2048² out to 336 blocks at the default render distance; low: 2 of 1024² out to 160 blocks), `--bloom on|off` and `--bloom-strength 0..1` (default 0.5) the glow around bright light, `--fov 30..110` the vertical field of view (default 70) and, when playing, `--vsync on|off`.

| Control | Action |
|---|---|
| Click | Capture mouse (the grabbing click does nothing else) |
| Mouse | Look |
| W A S D | Walk (in water: swim) |
| Space | Jump; swim up in water; fly up |
| Space, Space (double tap) or F | Toggle flying |
| Shift | Sneak (slower, won't walk off edges); fly down |
| Ctrl, or W W (double tap) | Sprint (fly: ×2) |
| Tab | Turbo fly (×10, fly mode only) |
| Left click (hold to repeat) | Break block |
| Right click (hold to repeat) | Place the selected block |
| Middle click | Pick the targeted block into the hotbar |
| 1-9, mouse wheel | Select hotbar slot |
| F1 | Hide the HUD |
| F3 | Debug overlay (FPS, frame-time graph, position, chunk, facing, biome, target, time of day, light levels, graphics settings, streaming, GPU) |
| F6 / Shift+F6 | Time of day +1 hour / −1 hour |
| F7 | Pause / run the time of day |
| F8 | Ambient occlusion on / off |
| F9 | Fancy / fast leaves |
| F10 | Brightness: 0 → 0.5 → 1 |
| F4 | Far-terrain LOD levels: 3 → 4 → 0 → 1 → 2 |
| `-` / `=` | Render distance down / up |
| Esc | Game menu and settings (pauses; Esc again resumes) |

On a Mac keyboard the F-keys may need the Fn key.

The game runs at a fixed 20 ticks per second (Minecraft's rate) and renders at the display rate, interpolating between ticks. The player waits ("Loading terrain") while the ground under it streams in. The window title shows FPS, mode, render distance, chunks drawn and loaded, and background jobs. Set `VOXEN_VSYNC=0` to uncap the frame rate and `VOXEN_WORKERS=N` to choose the number of worker threads.

### Headless tools

```sh
cargo run --release -- --screenshot out.png [--cam x,y,z,yaw_deg,pitch_deg] [--scene stream|big|phase1] [--seed N] [--render-distance N]
cargo run --release -- --poses [--seed N]      # named camera poses for --cam
cargo run --release -- --bench [--frames N] [--fly-seconds S] [--render-distance N] [--world EMPTY_DIR]
cargo run --release -- --script scripts/walk.vxs [--seed N] [--ui-scale N] [--world DIR]   # headless input script (PNGs + checks)
cargo run --release -- --autopilot --log-frame-times frames.csv [--log-seconds S] [--frame-latency 1|2]
```

`--script` plays a scripted session without a window (teleport, hold keys for N ticks, break/place, set the time, graphics settings, LOD levels, face merging and draw path, the menu (`menu open`, `menu key ...`, `menu click/drag`) and any setting (`setting shadows low`), screenshots of world + HUD + menu, expectations including light levels, settings and pixel comparisons with earlier shots; with `--world`, `save`, `reload` and `expect source`); see `scripts/` and `src/script.rs`. Headless tools never touch your settings file; a script given `--settings FILE` loads it and saves it when the menu closes. `--screenshot` and `--script` accept `--world` too (a screenshot without `--cam` then shows the saved player's view); `--bench --world` needs a missing or empty directory and measures saving and loading there. Headless tools draw at noon with time paused unless `--time` (or the script's `time`) says otherwise. `--autopilot` flies a fixed 30-second path with periodic edits and exits; with `--log-frame-times` it records every real (vsynced) frame's timing to a CSV and prints a percentile summary with the worst hitches attributed to their cause.

## Roadmap

- [x] Window, camera, textured blocks
- [x] Chunks and an efficient chunk mesher
- [x] Infinite procedural terrain, generated on background threads
- [x] Player physics, breaking and placing blocks, HUD
- [x] Lighting (sky and block light, smooth lighting, ambient occlusion), day/night
- [x] Saving worlds; animated water with a shoreline, underwater view, moonlit nights
- [ ] Flowing water, water reflections
- [x] Greedy meshing, GPU-driven culling, far-terrain LOD
- [x] Sun shadows, HDR with tonemapping and bloom, settings menu
- [ ] Mobs, items, crafting, multiplayer

*voxen is not affiliated with Mojang or Microsoft.*
