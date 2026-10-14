# Phase 4 design: being a player

Status: design (2026-10-14). Owner: lead engineer.
Scope:
- a fixed-timestep simulation, separate from rendering;
- a physical player (AABB vs voxel collision, walk, sprint, sneak, jump, swim, fly);
- breaking and placing blocks through a DDA raycast, with edits remeshed in the same frame;
- a selection outline;
- a pixel-art UI pass: crosshair, hotbar with block icons, bitmap font, F3 debug overlay, underwater tint;
- windowed frame-time instrumentation (`--autopilot`, `--log-frame-times`) and headless input scripts (`--script`).

This builds on Phase 3 (`docs/design/phase3-streaming.md`). `World` with `Arc<Chunk>` copy-on-write, the streamer, the epoch staleness rules, `ChunkStore` and the f64 camera all stay. The Phase 3 §11 prerequisites (edits survive unloading, `block_if_loaded`, edit remesh priority with atomic apply) are built here.

Everything below is decided. "Rejected" notes give the reason, so later phases don't reopen a choice without new data. Gameplay constants are Minecraft Java's (per tick, at 20 Hz). Tests pin them, because they are the reference that makes the physics checkable.

---

## 1. Decisions at a glance

| Area | Decision |
|---|---|
| Timestep | **20 Hz fixed** (`TICK = 0.05 s`), Fix-Your-Timestep accumulator, frame dt clamped to 0.25 s, at most 5 ticks per frame. The rendered eye is **interpolated** between the previous and current tick (`alpha = acc / TICK`). Mouse look is applied per frame and never interpolated. |
| Why 20 Hz | Every Minecraft movement constant is per tick at 20 Hz, so they are used unchanged and tests can check against known numbers (4.317 b/s walk, 1.2522 jump apex, −3.92 b/t terminal). Matches a future network snapshot rate. Cost: ≤ 50 ms movement latency, the same as Minecraft. 60 Hz was rejected: the constants would have to be refitted (cube roots of drags, new gravity) and lose their external reference. |
| Sim/render split | `src/sim/` is GPU-free and window-free. It owns `Player`, `Hotbar` and the edit rules, takes a `TickInput` (actions, not keys) and mutates `World`. Rendering reads the sim only through `Sim::render_eye(alpha)`. A `Session` (GPU-free, generic over `MeshSink`) glues world, streamer, sim and camera; the app and the headless script runner both drive it. |
| Clicks | Break/place **press edges run immediately in the frame** they arrive (validated against the current tick state), so an edit is visible in that same frame. Held repeats are paced in ticks (break every 5, place every 4). Movement stays tick-only. |
| Collision | Minecraft-style **axis clipping** specialised for unit voxels: Y first, then the larger of X/Z, then the other. A sweep covers the whole displacement, so nothing tunnels at any speed. `EPS = 1e-7` on cell ranges so touching faces never count (no corner/seam snagging). A clipped Y move **snaps the feet to the exact integer plane**. |
| Unloaded terrain | `World::block_if_loaded → Option<Block>`; `None` is **solid** for collision and **stops** the raycast. The player is **frozen** (no physics tick, `prev = cur`) while any column under its swept box is not loaded. |
| Auto-step | **None** (Minecraft has none for full blocks). `STEP = 0.6` is only the sneak-edge probe depth, ready for slabs. |
| Water | Minecraft rules: accel 0.02, drag 0.8 on all axes, gravity 0.005, Space adds 0.04 per tick, exit hop `vy = 0.3` at a ledge. "In water" uses the lowered 14/16 top, same test for physics and the underwater view. |
| Fly | Creative fly with collision: accel 0.05 (×2 sprint, ×10 Tab turbo), drag 0.91, vertical ±0.15 then ×0.6, no gravity. Toggle: **F** or **double-tap Space** (7 ticks). Landing exits fly (not in turbo). Phase 3's `FlyController` stays only for `--bench` and `--screenshot`. |
| Raycast | f64 Amanatides–Woo DDA from the eye, **reach 5.0 inclusive**, ties broken x → y → z, ≤ 64 steps. Air and water pass through. `None` (unloaded) and below the floor end the ray with no hit. |
| Edit remesh | **Synchronous on the main thread**, inside `Streamer::apply_edit`: every dirty chunk (≤ 8) is meshed and upserted in the same call, so one edit is atomic and shows on the next present. Falls back to `mark_dirty` only for a chunk whose column isn't ready. In-flight background results for those chunks are dropped as **`Stale`** by `ChunkStore`. |
| Edits survive unload | `Column::modified`; on unload a modified column's 8 `Arc<Chunk>` move into an in-memory **modified-column store**; a later load takes them from the store with no generation job. |
| `MeshSink::upsert` | Returns `Upsert { Applied, Stale, Refused }`; only `Refused` counts as `rejected`. |
| Outline | 12 edges as screen-space quads (72 vertices from `vertex_index`, no buffers), box inflated by 0.002, eye-relative positions scaled by `VIEW_SHRINK = 1 − 1/256`, segments clipped to the near plane in clip space. Black, alpha 0.4, `GreaterEqual`, no depth write, no depth bias, drawn after water in the world pass. Width `max(2, round(height_px / 540))` px. |
| UI pass | A second render pass on a **non-sRGB (gamma) view** of the same target, `LoadOp::Load`, no depth. UI colours are sRGB bytes and blend in gamma space like every 2D toolkit and Minecraft. One storage buffer of 48-byte `UiQuad`s per frame (one `write_buffer`), vertex pulling, two pipelines (alpha blend, invert). |
| UI scale | Integer: largest `s` with `w/s ≥ 320 && h/s ≥ 240` (physical px), ≥ 1. `--ui-scale N` overrides. |
| Crosshair | Plus sign, 9 virtual px arms, 1 px thick, drawn as 3 non-overlapping rects with blend `OneMinusDst / OneMinusSrc`: `out = 1 − dst` **in gamma space** (Minecraft's look), over a black alpha-160 outline (fixer round 1: pure inversion maps sRGB ≈ 128 stone to itself). |
| Font | Hand-authored 5×8 ASCII glyphs (`[u8; 8]` per glyph, rows top-down, bit 4 = leftmost column), packed into a 128×48 `R8Unorm` atlas, proportional advance. No font files, nothing copied from Minecraft. |
| Hotbar | 182×22 virtual px, 9 slots 20 px apart, selection frame 24×24, keys 1–9 and wheel. Icons are drawn live as 3 parallelograms sampling the block texture array (isometric 2:1, shades 1.0/0.8/0.6). |
| F3 | Translucent line panels, two columns, plus a 1-px-per-frame frame-time graph (up to 240 samples) with refresh-period and 2× lines. |
| Underwater | `fog.w = 1` in the camera uniform: spherical fog toward a water colour, 0 → 24 blocks, and the sky pass paints that colour. Plus a full-screen UI tint (alpha 0.15). |
| Frame timing | `--log-frame-times <csv>` records every windowed frame (interval acquire → acquire, plus acquire, sim, edit, stream, ui, record, submit, GPU pass, uploads) after the startup settle, for `--log-seconds N` (default 30). `--autopilot` flies a fixed 30 s path with periodic edits, then exits and prints a summary. `--frame-latency 1|2`. |
| Scripts | `--script <file>`: a line-based command language driving the same `Session` headlessly (teleport, hold actions for N ticks, break, place, select, F3, `shot`, `expect`). Streaming **settles every tick**, so runs are deterministic and PNGs byte-identical. |
| New dependencies | None. |

---

## 2. Module layout

`wgpu` stays in `renderer.rs`, `chunk_store.rs`, `texture.rs`, `app.rs`, `headless.rs`, `bench.rs`, plus the new `ui_pass.rs`. Everything else is GPU-agnostic and unit-tested.

| File | Purpose |
|---|---|
| `src/sim/mod.rs` | `Sim` (tick counter, player, hotbar, prev/cur snapshots, repeat timers), `TickInput`, `Command`, `AppliedEdit`, `Hotbar`, `Sim::tick`, `Sim::command`, `Sim::render_eye`. |
| `src/sim/clock.rs` | `FixedClock`: the accumulator, `advance(dt) -> u32` ticks, `alpha()`. |
| `src/sim/physics.rs` | `BlockSource` trait, `Aabb`, `clip_axis`, `move_box`, `sneak_back_off`, `region_loaded`, `in_water`. Pure. |
| `src/sim/player.rs` | `Player`, `MoveMode`, movement constants, `Player::tick` (walk/water/fly rules), spawn placement. |
| `src/sim/raycast.rs` | `raycast(src, origin, dir, reach) -> Option<Hit>` (DDA). |
| `src/session.rs` | `Session`: world + streamer + sim + clock + camera + current target; `frame()` and `command()`; GPU-free, generic over `MeshSink`. Shared by `app.rs` and the script runner. |
| `src/input.rs` | Extended: held keys plus press latches, mouse buttons, wheel accumulation, `Input::take_tick_input`. |
| `src/ui/mod.rs` | `UiQuad` (GPU layout), `UiBatch` builder (rect, text, icon, invert rect), `ui_scale`. Pure. |
| `src/ui/font.rs` | `GLYPHS`, atlas bitmap builder, `glyph_advance`, `text_width`. Pure. |
| `src/ui/hud.rs` | Layout of crosshair, hotbar, held-block name, F3 text lines, frame graph, underwater tint → `UiBatch`. Pure. |
| `src/ui_pass.rs` | wgpu: UI pipelines (alpha, invert), font atlas texture, quad storage buffer, `prepare` + `draw`. |
| `src/ui.wgsl` | UI vertex pulling and fragment modes. |
| `src/outline.wgsl` | Selection outline (screen-space edge quads). |
| `src/frame_log.rs` | `FrameSample`, `FrameRing` (F3 graph and 1 s avg/max), CSV line formatting, percentile summary and hitch attribution. Pure. |
| `src/autopilot.rs` | Pure path `autopilot_pose(tick) -> AutoPose` and the edit schedule. |
| `src/script.rs` | Script parser (`parse_script -> Vec<Step>`), pure; executed by `headless::run_script`. |
| `scripts/*.vxs` | Committed gate scripts (§9.3). |

Changed: `world.rs` (`block_if_loaded`, `highest_solid`), `block.rs` (`is_solid`, `is_targetable`, `is_replaceable`, `name`), `stream.rs` (`apply_edit`, modified-column store, `Upsert`), `chunk_store.rs` (`upsert` returns `Upsert`; frame upload byte counter), `renderer.rs` (outline pipeline, `WorldOverlay`, underwater uniform, block texture accessors), `shader.wgsl` (underwater fog via `fog.w`), `app.rs` (session, input wiring, UI pass, timing), `headless.rs` (gamma view on `OffscreenTarget`, `run_script`), `cli.rs`, `bench.rs`, `main.rs`.

---

## 3. Simulation and timestep

### 3.1 `FixedClock` (`sim/clock.rs`)

```rust
pub const TICK_HZ: u32 = 20;
pub const TICK: f64 = 1.0 / TICK_HZ as f64;
/// Longest frame the clock accepts; a longer stall (window drag, breakpoint)
/// is slowed down instead of fast-forwarded.
pub const MAX_FRAME: f64 = 0.25;
/// Ticks per frame at most; the rest of the backlog is dropped.
pub const MAX_TICKS_PER_FRAME: u32 = 5;

pub struct FixedClock { acc: f64 }
impl FixedClock {
    /// Adds a frame's dt and returns how many ticks to run now.
    pub fn advance(&mut self, dt: f64) -> u32;   // acc += min(dt, MAX_FRAME); n = floor(acc / TICK) capped; acc -= n*TICK; if capped, acc = acc.min(TICK - f64::EPSILON)
    /// Interpolation factor in [0, 1) for rendering between prev and cur.
    pub fn alpha(&self) -> f64;                  // (acc / TICK).clamp(0.0, 1.0)
}
```

### 3.2 State separation

```rust
pub struct Sim {
    pub tick: u64,
    pub player: Player,
    pub hotbar: Hotbar,
    prev: Snapshot,           // render state at the previous tick
    cur: Snapshot,            // render state at the latest tick
    next_break: Option<u64>,  // tick at which a held break repeats
    next_place: Option<u64>,
    pub edits: u64,           // applied edits (stats, F3)
    pub slot_changed_at: u64, // tick of the last hotbar change (held-item name fade)
}
#[derive(Clone, Copy)] struct Snapshot { feet: DVec3, eye_height: f64 }

impl Sim {
    pub fn new(spawn_guess: DVec3, yaw: f32, pitch: f32) -> Self;
    /// One 50 ms step: player movement, toggles, hotbar, held repeats.
    pub fn tick(&mut self, world: &mut impl EditTarget, input: &TickInput) -> TickEvents;
    /// A press edge, applied now (not on the next tick).
    pub fn command(&mut self, world: &mut impl EditTarget, cmd: Command) -> Option<AppliedEdit>;
    /// Eye for rendering: lerp of prev/cur feet and eye height, in f64.
    pub fn render_eye(&self, alpha: f64) -> DVec3;
    /// Teleports without interpolating across the jump (prev = cur).
    pub fn teleport(&mut self, feet: DVec3);
}

/// What the sim needs from the world: reads (`BlockSource`) and edits.
pub trait EditTarget: BlockSource { fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks>; }
impl EditTarget for World { .. }   // World::set_block

pub struct AppliedEdit { pub pos: IVec3, pub block: Block, pub dirty: DirtyChunks }
pub struct TickEvents { pub edits: Vec<AppliedEdit> /* held repeats; usually 0 or 1 */, pub frozen: bool }
```

`Session` turns every `AppliedEdit` into `streamer.apply_edit(...)` right away (§5.5). The sim never sees the streamer or the GPU.

Yaw and pitch: `Camera` stays the owner (mouse deltas are applied in `device_event`, per frame, as today). Each `TickInput` copies the camera's yaw/pitch; the tick uses them for the wish direction and stores them on the player (for a future server/other clients).

`prev = cur` is set on teleport, spawn placement, fly toggle and every frozen tick, so the view never streaks.

### 3.3 Input: actions, latches and double taps

`TickInput` is the whole per-tick input, in actions (what a network client would send):

```rust
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct TickInput {
    pub forward: bool, pub back: bool, pub left: bool, pub right: bool,
    pub jump: bool, pub sneak: bool, pub sprint: bool, pub turbo: bool,
    /// Press edges since the previous tick (latched; consumed by one tick).
    pub forward_pressed: bool, pub jump_pressed: bool, pub toggle_fly: bool,
    pub break_held: bool, pub place_held: bool,
    pub slot: Option<u8>,   // 0..9 from keys 1-9
    pub wheel: i32,         // + = next slot (wheel down), − = previous
    pub yaw: f32, pub pitch: f32,
    /// The target shown on screen at the last frame (from `Session`).
    pub target: Option<Hit>,
}

pub enum Command { Break(Hit), Place(Hit), Pick(Hit) }
```

`Input` (in `input.rs`) gains:
- `pressed: HashSet<KeyCode>`: keys pressed since the last `take_tick_input` (set on a non-repeat press);
- `buttons: [bool; 3]` held (left, right, middle);
- `wheel_steps: i32` and `wheel_px: f64` (trackpad accumulator);
- `take_tick_input(&mut self, yaw, pitch, target) -> TickInput`: builds from held keys and **clears the latches**. When a frame runs several ticks the first one consumes the edges; held keys apply to all. When a frame runs zero ticks the latches wait.
- `wheel(delta: MouseScrollDelta, scale_factor: f64)`: `LineDelta(_, y)`: `steps -= y.signum() * max(1, |y|.round())`; `PixelDelta(p)`: accumulate `p.y / scale_factor` logical px and step once per 20 logical px (trackpads otherwise jump several slots per gesture). Pure helper `wheel_steps(acc, delta) -> (i32, f64)`, unit-tested.

Key mapping (one table in `input.rs`, mirrored in README): W/A/S/D move, Space jump/swim/fly up, ShiftLeft sneak/fly down, ControlLeft sprint, Tab turbo (fly only), F toggle fly, Digit1–9 slot, F1 hide HUD, F3 debug, `-`/`=` render distance, Esc release mouse. Mouse: left break, right place, middle pick block, wheel slot.

Double taps are counted **in ticks** by the sim: `Player::last_forward_press: Option<u64>` and `last_jump_press`. A second `forward_pressed` within `DOUBLE_TAP_TICKS = 7` (350 ms) starts sprinting; a second `jump_pressed` within 7 ticks toggles fly.

The click that grabs the mouse is consumed by the grab and never reaches `Input` (as today). Releasing the grab (Esc, focus loss) clears `Input`.

### 3.4 One frame (`Session::frame`)

```rust
pub struct FrameReport { pub ticks: u32, pub sim: Duration, pub edit: Duration, pub stream: Duration,
                         pub remeshed: u32, pub frozen: bool }

pub fn frame(&mut self, dt: f64, input: &mut Input, aspect: f32, sink: &mut impl MeshSink) -> FrameReport
```

1. `n = clock.advance(dt)`; for each tick: `ti = input.take_tick_input(camera.yaw, camera.pitch, self.target)`; `events = sim.tick(&mut world, &ti)`; for each edit: `streamer.apply_edit(&mut world, edit.pos, &edit.dirty, sink)`.
2. `camera.pos = sim.render_eye(clock.alpha())`.
3. `streamer.tick(&mut world, &StreamView::new(&camera, aspect), sink)`.
4. `self.target = raycast(&world, camera.pos, camera.forward().as_dvec3(), REACH)` (from the interpolated eye: what you see is what you edit).
5. `self.eye_in_water = physics::eye_in_water(&world, camera.pos)`.

Press edges for break/place/pick do not wait for a tick: `app.rs` calls `session.command(Command::Break(t), sink)` from the `MouseInput` handler when `session.target` is `Some(t)`. `Sim::command` validates against the current tick state (block at `t.pos` unchanged, target within `REACH + 1` of the current tick eye, placement rules) and arms the repeat: `next_break = Some(tick + 5)` / `next_place = Some(tick + 4)`. In `Sim::tick`, while `break_held` and `tick >= next_break`, it breaks `input.target` and re-arms; releasing the button clears it. Edits are therefore visible in the frame of the click, and repeats are deterministic in ticks.

---

## 4. Player physics

### 4.1 Constants (`sim/player.rs`; Minecraft Java, per tick)

```rust
pub const HALF_WIDTH: f64 = 0.3;        // AABB 0.6 x 1.8 x 0.6
pub const HEIGHT: f64 = 1.8;
pub const EYE: f64 = 1.62;
pub const EYE_SNEAK: f64 = 1.54;        // 1.8-era: the box stays 1.8 tall, no "can stand up" check
pub const GRAVITY: f64 = 0.08;
pub const VERTICAL_DRAG: f64 = 0.98;    // vy = (vy - g) * 0.98, after the move
pub const JUMP_VY: f64 = 0.42;          // apex 1.2522, 12-tick flat jump
pub const SPRINT_JUMP_BOOST: f64 = 0.2; // along facing
pub const INPUT_SCALE: f64 = 0.98;      // per-axis input magnitude
pub const SNEAK_INPUT: f64 = 0.3;
pub const GROUND_ACCEL: f64 = 0.1;      // 0.1 * (0.6 / slip)^3 with slip 0.6
pub const AIR_ACCEL: f64 = 0.02;        // 0.026 sprinting
pub const SPRINT_MULT: f64 = 1.3;
pub const GROUND_DRAG: f64 = 0.546;     // slip 0.6 * 0.91
pub const AIR_DRAG: f64 = 0.91;
pub const CUTOFF: f64 = 0.003;          // |v| below this (per axis) becomes 0
pub const WATER_ACCEL: f64 = 0.02;
pub const WATER_DRAG: f64 = 0.8;        // all three axes
pub const WATER_GRAVITY: f64 = 0.005;   // 0.08 / 16
pub const WATER_SWIM_UP: f64 = 0.04;    // per tick while Space is held
pub const WATER_EXIT_HOP: f64 = 0.3;
pub const WATER_TOP: f64 = 0.875;       // 14/16: the lowered surface (`FLAG_LOWERED_TOP`)
pub const FLY_ACCEL: f64 = 0.05;        // x2 sprint, x10 turbo
pub const FLY_DRAG: f64 = 0.91;
pub const FLY_VERTICAL: f64 = 0.15;     // then vy *= 0.6
pub const FLY_VERTICAL_DRAG: f64 = 0.6;
pub const TURBO: f64 = 10.0;
pub const STEP: f64 = 0.6;              // sneak probe depth (no auto-step)
pub const DOUBLE_TAP_TICKS: u64 = 7;
pub const REACH: f64 = 5.0;
pub const BREAK_REPEAT_TICKS: u64 = 5;
pub const PLACE_REPEAT_TICKS: u64 = 4;
```

Resulting speeds (displacement per tick at steady state, tested): walk 0.2159 b/t = **4.317 b/s**, sprint **5.612**, sneak **1.295**, fly **10.9** (sprint 21.8, turbo 109, sprint turbo 218), water swim horizontal ≈ 1.96, water sink −0.025 b/t, swim-up steady +0.135 b/t, free-fall terminal −3.92 b/t (78.4 b/s).

Note: the steady-state stored horizontal velocity is *after* drag (0.1179 for walking); the speed is the per-tick displacement `v + accel` (0.2159). Tests measure displacement.

### 4.2 `Player`

```rust
pub enum MoveMode { Walk, Fly }

pub struct Player {
    pub feet: DVec3,          // bottom centre of the AABB, f64
    pub vel: DVec3,           // blocks per tick
    pub yaw: f32, pub pitch: f32,
    pub mode: MoveMode,
    pub on_ground: bool,
    pub in_water: bool,
    pub horizontal_collision: bool,
    pub sprinting: bool,
    pub sneaking: bool,
    pub frozen: bool,         // waiting for terrain to load
    pub spawned: bool,        // false until the spawn column is loaded
    last_forward_press: Option<u64>,
    last_jump_press: Option<u64>,
}
impl Player {
    pub fn aabb(&self) -> Aabb;          // feet ± (0.3, 0, 0.3) .. + 1.8, rebuilt every tick from f64 feet
    pub fn eye_height(&self) -> f64;     // EYE or EYE_SNEAK
}
```

### 4.3 Tick order (`Player::tick(&mut self, src: &impl BlockSource, input: &TickInput, tick: u64)`)

1. **Spawn.** If `!spawned`: if the spawn column is loaded, `feet.y = highest_solid(x, z) + 1` (scanning down from y 255; `World::highest_solid`), `spawned = true`, `prev = cur`; else stay frozen. The spawn guess comes from `worldgen::spawn_pose` (`sample_column(...).h + 1`), so the rendered eye is already right while waiting.
2. **Freeze.** `swept = aabb.expand_towards(vel).inflate(1.0)`; if `!region_loaded(src, swept)` (any column the swept box's xz range touches has no chunk), set `frozen = true`, `vel = 0`, `prev = cur`, return. F3 and the title show "Loading terrain". `None` = solid is the second line of defence.
3. **Toggles.** `toggle_fly` or a second `jump_pressed` within 7 ticks flips `mode` (entering fly zeroes `vel.y`). Sprint starts on `sprint` held or a forward double tap, if `forward && !sneaking`; it stops when `!forward`, `sneaking` or (walk mode) `horizontal_collision`. `sneaking = input.sneak && mode == Walk`.
4. **Cut-off.** Per axis, `|v| < CUTOFF → 0`.
5. **Input vector.** `strafe = (right − left) · 0.98`, `fwd = (forward − back) · 0.98`, times `SNEAK_INPUT` when sneaking. If `strafe² + fwd² > 1` normalise. Rotate by yaw with the camera's convention: `forward_dir = (cos yaw, 0, sin yaw)`, `right_dir = (−sin yaw, 0, cos yaw)`.
6. **Mode rules** (the ground state used for accel and drag is `on_ground` from *before* this tick's move, as in Minecraft):
   - **Walk, not in water:** jump if `jump && on_ground` → `vy = 0.42`, plus `0.2 · forward_dir` when sprinting. `accel = on_ground ? 0.1 : 0.02` (×1.3 / 0.026 sprinting); `vel.xz += wish · accel`.
   - **Walk, in water:** `vel.xz += wish · 0.02`; if `jump`, `vy += 0.04`.
   - **Fly:** `a = 0.05 · (sprinting ? 2 : 1) · (turbo ? 10 : 1)`; `vel.xz += wish · a`; `vy += 0.15 · t` if jump, `−= 0.15 · t` if sneak (`t = turbo ? 10 : 1`).
7. **Sneak back-off** (walk, on ground, sneaking, `vel.y ≤ 0`): `sneak_back_off(src, aabb, &mut vel.xz)` (§4.5).
8. **Move.** `res = move_box(src, aabb, vel)`; `feet` from the new box (with the exact Y snap). Each clipped axis zeroes that velocity component. `on_ground = res.hit.y && vel_before.y < 0`; `horizontal_collision = res.hit.x || res.hit.z`.
9. **Post-move:**
   - Walk, in water: `vel *= 0.8`; `vy −= 0.005`. **Exit hop:** if `horizontal_collision` and the box moved by `(vx, vy + 0.6 − (feet.y − old_feet.y), vz)` is free, `vy = 0.3`.
   - Walk, not in water: `vy = (vy − 0.08) · 0.98`; `vel.xz *= on_ground_before ? 0.546 : 0.91`.
   - Fly: `vel.xz *= 0.91`; `vy *= 0.6`. If `on_ground` after the move and not turbo, `mode = Walk`.
10. `in_water = physics::in_water(src, aabb)` for the next tick. Store `cur = Snapshot { feet, eye_height }` (after `prev = cur`, done at the start of the tick).

Moves longer than 64 blocks on an axis are clamped (never reached: turbo sprint fly is 10.9 b/t). The sweep itself has no tunnelling limit.

### 4.4 Collision (`sim/physics.rs`)

```rust
/// Block reads for gameplay. `None` = not loaded: solid for collision, a ray stop.
pub trait BlockSource { fn block(&self, p: IVec3) -> Option<Block>; }
impl BlockSource for World { fn block(&self, p: IVec3) -> Option<Block> { self.block_if_loaded(p) } }

pub const EPS: f64 = 1e-7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb { pub min: DVec3, pub max: DVec3 }

fn solid(src: &impl BlockSource, p: IVec3) -> bool { src.block(p).is_none_or(Block::is_solid) }

/// How far the box can move along `axis` (0, 1, 2) toward `d`, plus the
/// plane it stopped against (exact integer), if any.
pub fn clip_axis(src: &impl BlockSource, b: &Aabb, axis: usize, d: f64) -> (f64, Option<i32>);

pub struct MoveResult { pub moved: DVec3, pub hit: BVec3, pub snapped_y: Option<i32> }
/// Y, then the larger of |dx|/|dz|, then the other; the box moves after each.
pub fn move_box(src: &impl BlockSource, b: Aabb, d: DVec3) -> (Aabb, MoveResult);
```

`clip_axis`:
1. Cross-axis cells: for each other axis `a`, `floor(min[a] + EPS) ..= ceil(max[a] − EPS) − 1`. A box exactly touching a face doesn't include the neighbour (no snagging on seams and corners).
2. Along the axis, for `d > 0`: layers `c` from `ceil(max − EPS)` to `floor(max + d − EPS)`, nearest first. At the first layer with any solid cell: `d = c − max`, plane = `c`, stop. For `d < 0`: layers from `floor(min + EPS) − 1` down to `floor(min + d + EPS)`; on a solid layer `d = (c + 1) − min`, plane = `c + 1`. Cells the box already overlaps are never in range, so an embedded box can move out.
3. If `|d| < EPS`, return 0.
4. Coordinates: floats to cells with `floor()` only, never `as i32`.

**Exact snap.** When the Y move is clipped, the box is placed with `min.y = plane` (falling) or `max.y = plane` (rising), and `feet.y = plane` / `plane − 1.8` directly instead of `feet.y + d`. Resting feet are then exact integers, which placement under your own feet relies on. X/Z are not snapped (0.3 isn't representable); placement uses an EPS-shrunk box for them (§5.3).

Chunk borders need no special case: `block_if_loaded` splits with `>> 5` / `& 31`. Precision: f64 feet at 1e6 have ~1.2e-10 ulp, far below `EPS`.

### 4.5 Sneak edge back-off

`sneak_back_off(src, b, &mut dx, &mut dz)` (Azalea's `maybe_back_off_from_edge`): while `dx ≠ 0` and the box moved by `(dx, −STEP, 0)` overlaps no solid cell, shrink `dx` toward 0 by 0.05 (snap to 0 once `|dx| ≤ 0.05`); same for `dz`; then the same for `(dx, dz)` together. `None` counts as solid, so the probe never lets you sneak into an unloaded column. "Overlaps no solid" is a pure helper `box_free(src, aabb) -> bool` over the EPS-shrunk cell range.

### 4.6 Water

- `in_water(src, b)`: any cell in the box shrunk by 0.001 is `Water` with `b.min.y < cell.y + 0.875`.
- `eye_in_water(src, eye)`: `block(floor(eye)) == Some(Water)` and `eye.y < floor(eye.y) + 0.875`. The same rule drives the underwater fog, so physics and visuals agree at the surface.
- No flowing water; the hotbar has no water (§7.6).

### 4.7 Fly and noclip

Fly collides (the Phase 4 goal says "with collision"). There is no in-game noclip: being stuck isn't possible since an embedded box can always move out, and teleports go through `Sim::teleport`. Bench fly-throughs and `--screenshot` keep the Phase 3 `FlyController` (no physics), so their numbers stay comparable.

---

## 5. Interaction and edits

### 5.1 Block predicates (`block.rs`)

```rust
impl Block {
    /// Collides (everything but air and water). Leaves are solid.
    pub const fn is_solid(self) -> bool { !matches!(self, Block::Air | Block::Water) }
    /// The raycast stops on it.
    pub const fn is_targetable(self) -> bool { self.is_solid() }
    /// Placing into it is allowed.
    pub const fn is_replaceable(self) -> bool { matches!(self, Block::Air | Block::Water) }
    /// Display name for F3 and the held-item label ("Snowy Grass").
    pub const fn name(self) -> &'static str;
}
```

### 5.2 Raycast (`sim/raycast.rs`)

```rust
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit { pub pos: IVec3, pub block: Block, pub face: Option<Face>, pub t: f64 }

/// First targetable block along the ray within `reach` (inclusive), or None.
/// `dir` need not be normalised. Stops with None on an unloaded cell or below the floor.
pub fn raycast(src: &impl BlockSource, origin: DVec3, dir: DVec3, reach: f64) -> Option<Hit>;
```

Algorithm (all f64):
1. `d = dir.normalize()` (zero → None). `cell = origin.floor().as_ivec3()`.
2. Start cell: if targetable → `Hit { face: None, t: 0 }`; `None` → return None. (Air/water: continue.)
3. Per axis: `step = signum(d)` (0 when `d == 0`), `t_delta = 1/|d|` (`+∞` when 0), `t_max = (d > 0 ? floor(o) + 1 − o : o − floor(o)) / |d|` (`+∞` when 0; never compute `0 · ∞`).
4. Loop ≤ 64: pick the axis with the smallest `t_max`, ties in order x, y, z (`<=`). If `t_max > reach` → None. Step that axis; `face` = the face whose normal is `−step` on that axis (entering +X from −X hits the `NegX` face). Read the cell: `None` or `y < 0` → None; targetable → `Hit { t: t_max_before_step }`; else `t_max[axis] += t_delta[axis]`.
5. Above the world top cells read as air, so rays continue.

A ray exactly through an edge or corner steps x first (zero-measure; matches Minecraft and is deterministic).

### 5.3 Break, place, pick (`Sim::command` and held repeats)

- **Break:** the block at `hit.pos` must still equal `hit.block` and be targetable; `world.set_block(pos, Air)`. Breaking at y < 0 is impossible (the ray never returns it); above 255 there is nothing.
- **Place:** needs `hit.face`. Target `p = hit.pos + face.normal()`. Refused unless:
  - `world.block(p)` is `Some(b)` with `b.is_replaceable()` (unloaded, below the floor and above the top are refused; `set_block` also returns `None` there);
  - the unit box of `p` does not **strictly** overlap the player AABB shrunk by `EPS` on every axis (`a.min < b.max && b.min < a.max`). With the exact Y snap, a player standing at `feet.y = 64.0` may place at y 63 and, mid-jump, at the cell under the feet: pillar jumping works.
  - The selected hotbar block is the placed block.
- **Pick (middle click):** if `hit.block` is in the hotbar, select that slot; otherwise put it in the selected slot.
- Validation also requires `distance(tick eye, hit.pos + 0.5) ≤ REACH + 1` (protects held repeats while moving; matches a server's check).
- Every applied edit returns `AppliedEdit { pos, block, dirty }`.

### 5.4 World additions (`world.rs`)

```rust
/// Like `get_block`, but `None` for a missing chunk inside the world's height.
/// Below the floor: `Some(Stone)`; at or above the top: `Some(Air)`.
pub fn block_if_loaded(&self, p: IVec3) -> Option<Block>;
/// Highest solid block at (x, z), if the column is loaded (spawn, autopilot edits).
pub fn highest_solid(&self, x: i32, z: i32) -> Option<i32>;
```

### 5.5 Synchronous edit remesh (`Streamer::apply_edit`)

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Upsert { Applied, Stale, Refused }
pub trait MeshSink { fn upsert(&mut self, mesh: &ChunkMesh) -> Upsert; fn remove(&mut self, pos: ChunkPos); }

impl Streamer {
    /// Marks the edited column modified and remeshes every dirty chunk now,
    /// on this thread, so the whole edit lands in one frame. Returns the
    /// chunks meshed synchronously.
    pub fn apply_edit(&mut self, world: &mut World, edited: IVec3, dirty: &DirtyChunks,
                      sink: &mut impl MeshSink) -> u32;
}
```

Steps:
1. `columns[ColumnPos::of_block(edited)].modified = true` (only the owner column; neighbours' data didn't change).
2. For each dirty `pos`: if its column `is_loaded() && loaded_neighbours == 8`, run `world.mesh_plan(pos)`:
   - `Job(nb)`: `mesh_chunk(&nb.to_mesh_input(), &mut self.edit_scratch)` and `sink.upsert`;
   - `Empty { epoch }`: `sink.upsert(&ChunkMesh::empty(pos, epoch))`;
   - `Absent`: skip.
   Then `MeshState`: `Done | Needed → Done`, `InFlight | InFlightDirty → InFlight` (the sync mesh reflects the current world; the late background result carries an older epoch and `ChunkStore` reports it `Stale`).
   Otherwise (column not ready): `mark_dirty(&[pos])`.
3. Never apply part of the dirty set: all sync upserts go through the same `StagingBelt` encoder and slot mirror and are submitted together by `ChunkStore::flush` before the frame's draw. Breaking a border voxel therefore updates owner and neighbour in the same frame (no see-through crack).

`apply_meshes` maps `Upsert::Stale → stats.stale_dropped += 1`, `Refused → stats.rejected += 1`. `ChunkStore::upsert` returns `Upsert` (stale check → `Stale`; oversize or pool limit → `Refused`).

Cost: Phase 3 meshing is 0.13 ms avg / 0.23 ms p99 per chunk; an average edit dirties ~1.2 chunks (≈ 0.2–0.3 ms), a corner voxel 8 (≈ 1.8 ms worst). At ≤ 5 edits/s that is negligible. **Rejected:** an urgent lane on the worker board: all workers can be busy for ~1.25 ms, the result waits for the next `tick`, and atomic group-apply would need extra bookkeeping; sync meshing has 0 frames of latency and atomicity for free. Phase 5's wider light dirty sets get a budget: sync up to 2 ms, then `mark_dirty` the rest (the API already takes any list).

### 5.6 Modified-column store (edits survive unload)

- `Column { modified: bool, .. }`, set by `apply_edit` and on restore. Fixer round 1: `World::set_block` also records the edited column (`World::take_column_edited`, drained at unload), so a write path that skips `apply_edit` (scripts, Phase 5 water/light/loading) still persists.
- `Streamer { saved: FxHashMap<ColumnPos, [Arc<Chunk>; COLUMN_CHUNKS]>, .. }`.
- `unload`: if `modified`, take the 8 `Arc<Chunk>`s from `world.remove_chunk` into `saved` before forgetting the column.
- `schedule`: when a column is wanted for generation and `saved` has it, create `Column::generating(ticket)` and push `(ticket, col, GeneratedColumn { chunks }, ZERO)` straight onto `ready_columns` (no job). `apply_columns` then inserts it exactly like a generated column (same neighbour remesh rules) and sets `modified = true`. Fixer round 1: `schedule` clones the `Arc`s and `saved` keeps the entry until `apply_columns` inserts it; removing it at schedule time lost the edits when the queued column was swept and wanted again (it regenerated).
- Memory is unbounded in Phase 4 (a column is ≤ 8 × 32 KiB); `stats.saved_columns` reports it. Phase 5 saves put disk I/O behind the same map.

---

## 6. Selection outline

### 6.1 Uniform and pipeline (`renderer.rs`)

```rust
/// Must match `struct Outline` in outline.wgsl (a test parses the WGSL fields).
#[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OutlineUniform {
    block: [i32; 4],    // xyz = target block − cam_block (integers), w = 1 if drawn
    params: [f32; 4],   // x = inflate (0.002), y = width_px, z = viewport w, w = viewport h
}

/// Per-frame world overlays (default: none, so --screenshot output is unchanged).
#[derive(Clone, Copy, Default)]
pub struct WorldOverlay { pub outline: Option<IVec3>, pub underwater: bool }

pub fn render(&mut self, queue, encoder, target, camera, overlay: &WorldOverlay,
              timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>) -> FrameInfo
```

Pipeline: layout `[chunk_layout (camera uniform at binding 0), outline_layout]`; topology `TriangleList`, `cull_mode: None`; depth `Depth32Float`, `depth_write_enabled: Some(false)`, `depth_compare: Some(GreaterEqual)`, `bias: default` (**wgpu 30 forbids depth bias on line topologies, and we don't need it on triangles**); blend `ALPHA_BLENDING`; colour `vec4(0, 0, 0, 0.4)`. Drawn as `draw(0..72, 0..1)` after water in the same pass, only when `block.w == 1`. Created at startup.

### 6.2 Shader (`outline.wgsl`)

- `edge = vi / 6`, `k = vi % 6`; per-k `(end, side)` = `(0,−1) (1,−1) (1,+1) (0,−1) (1,+1) (0,+1)`; the 12 edges are a const table of corner index pairs over the 8 corners of `[−inflate, 1 + inflate]³ + block.xyz`.
- Shrink toward the eye: `q' = eye_frac + (q − eye_frac) · VIEW_SHRINK`, `VIEW_SHRINK = 1 − 1/256` (positions are relative to `cam_block`, so this is Minecraft's view-space shrink). Relative, so it is safe with the infinite reversed-Z projection.
- `ca = view_proj · q'a`, `cb = view_proj · q'b`. **Near clip:** `clip.w` is the view depth; with `W_MIN = 0.051` (near = 0.05): both below → emit a degenerate vertex; one below → move it to `t = (W_MIN − ca.w) / (cb.w − ca.w)` along the segment.
- Screen: `sa = ca.xy / ca.w · 0.5 · viewport` (same for b); `dir = normalize(sb − sa)` (fallback `(1, 0)` when shorter than 1e-4 px); `perp = (−dir.y, dir.x)`. Offset in px = `side · w/2 · perp + (end == 0 ? −1 : 1) · w/2 · dir` (the extension closes the corners into square joints). `out = c + vec4(offset / (0.5 · viewport) · c.w, 0, 0)`: depth unchanged.
- Width `w = max(2, round(height_px / 540))` (2 px at 720p/1080p, 3 at 1800p).

Back edges are hidden by the block's own faces (the 1/256 shrink is ≤ 0.023 blocks at reach); edges on the ground plane pass `GreaterEqual` because they are pulled toward the eye.

---

## 7. UI

### 7.1 Pass and colour space

- `UiRenderer` (in `ui_pass.rs`) draws one render pass after the world pass on a **gamma view** of the same texture (`format.remove_srgb_suffix()`), `LoadOp::Load`, `StoreOp::Store`, no depth.
- The surface config adds the gamma format to `view_formats` (allowed in wgpu 30: only sRGB-ness may differ; needs `DownlevelFlags::SURFACE_VIEW_FORMATS`, which Metal/Vulkan/DX12 have). `OffscreenTarget` gets `view_formats: [Rgba8Unorm]` and a `gamma_view`.
- In gamma space, UI colours are plain sRGB bytes, alpha blending looks like any 2D UI, and the invert blend is `1 − dst` on encoded values (Minecraft's look). In linear space mid-grey would invert to itself and the crosshair would vanish on stone and sky.
- **Fallback** if the downlevel flag is missing (GL): UI draws on the sRGB view with colours linearised on the CPU, and the crosshair becomes white with a 1-px dark outline (no invert). Logged once.
- Pipelines (both created at startup, never lazily): `ui_alpha` (`ALPHA_BLENDING`) and `ui_invert` (colour `{ src: OneMinusDst, dst: OneMinusSrc, op: Add }`, alpha `{ src: Zero, dst: One, op: Add }`). Draw order: submission order, one draw per `UiRun` (consecutive quads of one pipeline), so later UI (menus) covers the crosshair.

### 7.2 Quad format (`ui/mod.rs`, mirrored by `struct UiQuad` in `ui.wgsl`; a test parses the WGSL fields)

```rust
#[repr(C)] #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiQuad {          // 48 bytes, storage-buffer stride 48
    pub origin: [f32; 2],    // physical px, top-left origin, y down
    pub axis_u: [f32; 2],    // corner(u, v) = origin + u * axis_u + v * axis_v, u, v in {0, 1}
    pub axis_v: [f32; 2],
    pub uv_min: [f32; 2],    // source texels (font atlas px, or 0..16 block texels)
    pub uv_size: [f32; 2],
    pub color: u32,          // sRGB RGBA8, r in the low byte (unpack4x8unorm)
    pub mode: u32,           // bits 0-1: 0 solid, 1 glyph, 2 block texture; bits 8-15: texture layer
}
```

`UiBatch { quads: Vec<UiQuad>, invert: Vec<UiQuad> }` with `rect(x, y, w, h, rgba)`, `invert_rect(..)`, `text(x, y, s, rgba, shadow: bool, scale) -> width`, `icon(x, y, block, scale)`. Positions in the builder are virtual px × `scale` → integer physical px. `finish() -> (&[UiQuad], &[UiRun])` (fixer round 1: quads kept in submission order with pipeline runs, not two lists).

Uniform: `struct Ui { screen: vec4<f32> }` = `(w, h, 1/w, 1/h)` (16 B). Bindings: group 0 = uniform, storage `array<UiQuad>`, font atlas `texture_2d<f32>` (R8Unorm), block `texture_2d_array<f32>`, the block sampler (Renderer exposes the block texture view and sampler).

Vertex: `q = quads[ii]`, `(u, v)` from `vi` via `[0,1,2,0,2,3]` over corners `(0,0) (1,0) (1,1) (0,1)`; `p = origin + u·axis_u + v·axis_v`; `ndc = (p.x · 2/w − 1, 1 − p.y · 2/h)`; pass `uv = uv_min + (u, v) · uv_size`.
Fragment:
- solid: `color`.
- glyph: `a = textureLoad(font, vec2<i32>(floor(uv)), 0).r`; `vec4(color.rgb, color.a · a)`. Integer scale and integer positions put every pixel centre on one texel: pixel-exact, no sampler.
- block: `textureSampleLevel(blocks, sampler, uv / 16, layer, 0.0)` (returns linear), multiply rgb by `color.rgb` (the face shade, linear), convert to sRGB with the exact piecewise function, alpha = texel alpha × `color.a`.

Buffer: preallocated for 8192 quads (384 KiB), doubled if exceeded (logged; never expected). One `queue.write_buffer` per frame.

### 7.3 UI scale

`pub fn ui_scale(w: u32, h: u32) -> u32 { max(1, min(w / 320, h / 240)) }` on physical size, recomputed on `Resized` and `ScaleFactorChanged`; `--ui-scale N` (1..=16) overrides, capped at that value so the HUD fits (`effective_ui_scale`). 1280×720 → 3; 1920×1080 → 4; 2880×1800 (Retina) → 7.

### 7.4 Font (`ui/font.rs`)

- `pub const GLYPHS: [[u8; 8]; 95]` for ASCII 32..=126. Each row byte uses bits 4..0 (bit 4 = leftmost of 5 columns); rows 0..6 are the body with the baseline under row 6, row 7 is the descender (g j p q y , ;). Hand-authored in this file, in the style of the procedural textures.
- Atlas: 128×48 `R8Unorm`, 16×6 cells of 8×8 px; glyph `i = c − 32` at cell `(i % 16, i / 16)`, top-left aligned; 255 = ink.
- `glyph_width(c)` = highest set column + 1 (space = 3); `advance = width + 1`; unknown chars render as `?`. `text_width(s) = Σ advance − 1`. Line height 10 virtual px.
- Shadow: the string again at (+1, +1) virtual px in `color × 0.25` first (used for the held-item name).

### 7.5 Crosshair

Centre `cx = (w / 2)` and `cy = (h / 2)` in physical px, rounded down to whole pixels. With `s` = UI scale: the horizontal bar is `(cx − 4s, cy, 9s, s)`, the top arm `(cx, cy − 4s, s, 4s)` and the bottom arm `(cx, cy + s, s, 4s)`. **Three non-overlapping rects**: overlapping invert quads would cancel at the centre. Colour white.

### 7.6 Hotbar and icons

- Default slots: Grass, Dirt, Stone, Sand, Gravel, Log, Leaves, Snow, Clay. `Hotbar { slots: [Block; 9], selected: u8 }` lives in the sim (a server would know the held item). `select(i)`, `scroll(steps)` wraps (`rem_euclid(9)`), unit-tested.
- Layout in virtual px, bar centred: `x0 = (W − 182) / 2`, `y0 = H − 22 − 1`. Background `rect(x0, y0, 182, 22)` sRGB `(26, 26, 26, 180)`; slot wells `rect(x0 + 2 + 20i, y0 + 2, 18, 18)` `(64, 64, 64, 200)`; icons at `(x0 + 3 + 20i, y0 + 3)`, 16 px. Selection frame: a 24×24 ring at `(x0 − 1 + 20i, y0 − 1)`, 2 px white `(255, 255, 255, 255)` outside, 1 px `(0, 0, 0, 200)` inside it.
- Held-item name: centred `text_width` above the bar at `y0 − 12`, white with shadow, shown for 40 ticks after a slot change (alpha fades over the last 10).
- Icon geometry (icon space, size 16, scaled by `s`; `origin, axis_u, axis_v`):
  - top (`Face::PosY` texture, shade 1.0): `(0,4), (8,−4), (8,4)`;
  - left (`Face::PosZ`, shade 0.8): `(0,4), (8,4), (0,8)`;
  - right (`Face::PosX`, shade 0.6): `(8,8), (8,−4), (0,8)`.
  Texture `uv_min (0,0)`, `uv_size (16,16)`, texture v down the face, so grass sides have the grass on the top edge. Drawn live from the block array every frame (27 quads); crisp at any scale, no icon atlas or offscreen pass.

### 7.7 F3 overlay

Toggle F3 (default off; F1 hides everything except F3). Lines are drawn on per-line panels `(80, 80, 80, 144)` with text `(224, 224, 224, 255)`, 2 px from the edges, 10 px per line, no shadow.

Left column:
```
voxen 0.1.0  20 TPS
{fps} fps  {avg:.2} ms avg  {max:.2} ms max (1 s)
XYZ: {x:.3} / {y:.3} / {z:.3}
Block: {bx} {by} {bz}  [{fx:.2} {fy:.2} {fz:.2}]
Chunk: {cx} {cy} {cz}  local {lx} {ly} {lz}
Facing: {east|south|west|north} ({+X|+Z|-X|-Z})  yaw {:.1} pitch {:.1}
Biome: {name}
Mode: {walk|fly}{ sprint}{ sneak}{ ground}{ water}{ LOADING TERRAIN}
Target: {x} {y} {z} {Block} face {+Y} {t:.2} m      (or "Target: none")
Render distance: {R} chunks ({R*32} blocks)
Chunks: {drawn} drawn / {loaded} loaded, {columns} columns, {saved} saved
Jobs: {in_flight} running, {pending} pending{, N refused}
Edits: {n}  last remesh {ms:.2} ms ({chunks} chunks)
```
Right column (right-aligned): `GPU: {adapter name}`, `Backend: {Metal} {Fifo|Immediate} latency {n}`, `Display: {w}x{h} @ {hz} Hz  UI scale {s}`.

Facing follows Minecraft: +X east, +Z south, −X west, −Z north (yaw 0 = +X). The biome comes from `worldgen::terrain::sample_column`, cached per block column (recomputed only when the player's block x/z changes).

Frame graph (bottom-left, above nothing else; the hotbar is centred): `n = min(240, (W − 182) / 2 − 4)` latest samples, bar `i` 1 virtual px wide, height `min(ms · 2, 60)` virtual px, green `(64, 200, 64)` ≤ 1× the refresh period, yellow ≤ 2×, red above; 1-px lines at 1× and 2× the period, alpha 160. Period from `window.current_monitor()?.refresh_rate_millihertz()` (fallback 60 Hz).

Text is ASCII only. Building the F3 batch allocates nothing per frame after warm-up (reused `String` and `Vec`).

### 7.8 Underwater

- Camera uniform layout unchanged (the field test still passes). When `overlay.underwater`, the renderer writes `sky_horizon = sky_zenith = WATER_FOG` (sRGB `(0.07, 0.20, 0.42)` linearised) and `fog = (0, 24, 1/24, 1)`.
- `shader.wgsl`: `fog.w == 1` switches the fog distance from cylindrical to spherical (`length(view)`), one `select`. The sky pass then paints the water colour. Air output is unchanged, so Phase 3 screenshots stay byte-identical.
- UI tint: a full-screen `rect` `(18, 51, 107, 38)` first in the batch.

---

## 8. Frame timing, autopilot and hitches

### 8.1 Measurement (`frame_log.rs`, `app.rs`)

Per windowed frame:

```rust
pub struct FrameSample {
    pub t: f64,           // s since logging started
    pub interval_ms: f64, // acquire-return to acquire-return (the presented cadence proxy)
    pub acquire_ms: f64,  // time blocked in get_current_texture (vsync back-pressure, not a hitch)
    pub sim_ms: f64, pub ticks: u32, pub edit_ms: f64, pub stream_ms: f64,
    pub ui_ms: f64,       // building the UI batch
    pub record_ms: f64,   // world + UI pass recording, encoder.finish
    pub submit_ms: f64,   // queue.submit + present
    pub gpu_ms: Option<f64>, // world pass GPU time (TIMESTAMP_QUERY), ~2 frames late
    pub upload_bytes: u64, pub meshes_applied: u32, pub pending: u32, pub in_flight: u32,
}
```

- `FrameRing` (240 samples) feeds F3 (avg/max over the last second, graph).
- GPU time: with `--log-frame-times` the device requests `TIMESTAMP_QUERY`; a ring of 3 resolve + readback buffers, `map_async` with a callback, `device.poll(Poll)` each frame as today, a slot skipped if still mapped. Never a blocking poll.
- `ChunkStore::take_upload_bytes()` reports belt bytes since the last call.
- macOS facts (wgpu-hal 30 source): Metal offers only `Fifo` and `Immediate`; `maximum_frame_latency` is 1..=2 and drawables = latency + 1; `get_current_texture` blocks in `nextDrawable`. wgpu exposes no `presentedTime`, so the acquire-to-acquire interval is the proxy, cross-checked with `MTL_HUD_ENABLED=1` or `xcrun xctrace record --template 'Game Performance'`.

### 8.2 CLI and output

- `--log-frame-times <path.csv>`: start logging once the initial area has settled (the startup fill is reported separately as `startup_ms`), for `--log-seconds N` (default 30), then write the CSV and print the summary. Without `--autopilot` the game keeps running.
- CSV header (exact): `frame,t,interval_ms,acquire_ms,sim_ms,ticks,edit_ms,stream_ms,ui_ms,record_ms,submit_ms,gpu_ms,upload_bytes,meshes_applied,pending,in_flight`.
- Summary (stdout and `<path>.summary.txt`), `key: value` lines plus `FRAMES_JSON {...}`: `frames`, `period_ms`, `interval.p50/p95/p99/max`, `over_1_5_period` (count and %), `cpu.p99` (`sim + edit + stream + ui + record + submit`), `gpu.avg/p99/max`, `acquire.p50`, and the 10 worst intervals with their dominant component (`hitch: frame 812 t=13.52 interval 41.3 ms; stream 0.4, record 0.3, acquire 38.9 ...`).
- `--frame-latency 1|2` (default 2) sets `desired_maximum_frame_latency` to compare.

### 8.3 Autopilot (`autopilot.rs`, `--autopilot`)

Pure `autopilot_pose(tick) -> AutoPose { feet: DVec3, yaw: f32, pitch: f32 }`, from spawn:
- altitude `feet.y = min(spawn_h + 40, 240)`, heading `yaw = 30° + 25° · sin(2π · t / 10 s)`, pitch −20°;
- speed segments: 0–10 s at 10.9 b/s (fly), 10–20 s at 21.8 b/s (fly sprint), 20–30 s at 109 b/s (turbo). Position is the integral (closed form per segment), so it is exact and deterministic.
- `Session` applies it each tick through `Sim::set_scripted(pose)` (sets `cur` without resetting `prev`, so interpolation runs as in play; physics and freezing are bypassed).
- Every 10 ticks it toggles the top solid block of the column under the player (break, then restore 10 ticks later) through the real `apply_edit` path, so sync remeshing shows up in the log.
- At 30 s it writes the log (if any) and exits. `--log-seconds` shortens the run.
- Operator note (2026-10-14): agents never open the window (it popped up over the user's desktop repeatedly). Windowed runs are for the human only; agents build and unit-test this tooling and leave the measurement deferred.

### 8.4 Hitch procedure (implementation step, results go in §16 and notes.md)

1. **Human only** (agents never open the window, §8.3): run `--autopilot --log-frame-times` at R 12 and 24, latency 2 and 1, vsync on, release build. Agents use the headless `--bench` fly-through keys for attribution instead.
2. Report p50/p95/p99/max interval and `over_1_5_period`.
3. For each listed hitch, read the dominant component. Known suspects and their fixes:
   - `stream_ms` spike on column crossing → `Streamer::sweep` (0.5 ms at R24): unload only the trailing ring.
   - `record_ms`/`submit_ms` spike with large `upload_bytes` → cap belt bytes per frame (`ApplyBudget::bytes`), or a larger `BELT_CHUNK` to avoid belt growth.
   - Pool growth (`reserve_quads` miss) → raise `QUADS_PER_COLUMN_EST`.
   - `edit_ms` > 2 ms → corner edits; check sync mesh cost.
   - `acquire_ms` long but CPU and GPU short → a real missed vsync elsewhere (compositor, App Nap) or GPU clock ramp-down; confirm with the Metal HUD before changing code.
   - First-use spikes → anything created lazily (pipelines, buffers) moves to startup.
4. Fix what the data points to, rerun, record before/after.

---

## 9. Tooling

### 9.1 CLI (`cli.rs`)

```
voxen [--seed N] [--render-distance N] [--ui-scale N] [--frame-latency 1|2]
      [--autopilot] [--log-frame-times <csv>] [--log-seconds N]            play
voxen --screenshot <path> [--cam ...] [--scene ...] [--seed N] [--render-distance N]   (unchanged)
voxen --script <file> [--seed N] [--render-distance N] [--ui-scale N]     headless input script
voxen --bench ... (unchanged flags)    voxen --poses [--seed N]
```

`Command::Play { world, play: PlayOpts { ui_scale: Option<u32>, frame_latency: u32, autopilot: bool, log_frame_times: Option<String>, log_seconds: f64 } }` and `Command::Script { path, world, ui_scale }`. All forms unit-tested like the existing ones. `--screenshot` output is byte-identical to Phase 3 (no UI, no outline).

### 9.2 Script language (`script.rs`)

One command per line, `#` comments, whitespace-separated, case-sensitive. Numbers are f64 or i32 as noted. Parse errors name the line.

| Command | Effect |
|---|---|
| `size W H` | Render size (default 1280 720); only before the first `shot`. |
| `spawn` | Player at the spawn (the default start), walk mode. |
| `tp X Y Z [YAW PITCH]` | Teleport the feet (f64) and optionally look (degrees). |
| `look YAW PITCH` | Set the look (degrees; yaw 0 = +X, pitch < 0 looks down). |
| `mode walk\|fly` | Set the move mode. |
| `hold ACTIONS N` | Run N ticks holding a comma list of `forward back left right jump sneak sprint turbo break place`; press edges on the first tick (so `break`/`place` act immediately, then repeat). |
| `tick N` | Run N ticks holding nothing. |
| `select N` | Hotbar slot 1–9. `give BLOCK` puts a block (by `Debug` name, e.g. `Stone`) in the selected slot. |
| `break` / `place` / `pick` | A press-edge command on the current target. |
| `set X Y Z BLOCK` | Direct edit through `apply_edit`. |
| `ui on\|off`, `f3 on\|off` | HUD (default on) and debug overlay (default off). |
| `shot PATH` | Render world + outline + UI to a PNG. |
| `expect block X Y Z BLOCK`, `expect feet X Y Z TOL`, `expect target X Y Z\|none`, `expect mode walk\|fly`, `expect ground true\|false` | Fail the run (non-zero exit) with the line number if false. |

Execution (`headless::run_script`): one `Session` with a headless `RendererSink`. Every tick calls `streamer.settle` instead of `tick` (unlimited budget; cheap once settled), and `alpha = 1` (render the current tick), so a script is deterministic: two runs give byte-identical PNGs. In script mode the F3 timing fields come from a fixed synthetic series (`fps 60`, a constant 16.67 ms graph with one fixed 33 ms spike so the colours show); GPU name and backend are real.

### 9.3 Gate scripts (`scripts/`)

| Script | Checks |
|---|---|
| `ui_hud.vxs` | Spawn, `f3 on`, shot: crosshair on terrain and sky, hotbar icons, F3 text and graph. |
| `crosshair_grey.vxs` | Crosshair against a stone wall and against sky (must be visible on both). |
| `outline_face.vxs` | Looking at a block face from 3 blocks. |
| `outline_grazing.vxs` | Grazing angle along a wall: no z-fighting, no flicker of hidden edges. |
| `outline_feet.vxs` | Looking straight down at the block underfoot. |
| `outline_near.vxs` | Target beside the head (near-plane clip case): no screen-crossing streaks. |
| `outline_negative.vxs` | Target at x = −1, z = −1 and at `tp 1000000.3 …`. |
| `break_border.vxs` | Break a voxel at local x = 31 / z = 0 (chunk corner); shot shows the hole with the neighbour's faces, no crack; `expect block … Air`. |
| `place_pillar.vxs` | Jump + place under the feet 5 times; `expect feet` rises by 5; placement inside the player refused. |
| `walk.vxs` | `hold forward 100` on flat ground; `expect feet` ≈ 21.6 blocks ahead (±0.5). |
| `sneak_edge.vxs` | Sneak off a pillar edge for 40 ticks: `expect ground true` and the feet inside the top face's bounds + 0.3. |
| `fly_toggle.vxs` | Double-tap jump → `expect mode fly`; descend onto ground → `expect mode walk`. |
| `underwater.vxs` | Eye below the sea surface: blue fog, tint, seabed fades. |
| `edit_persist.vxs` | Place a block, teleport R+4 columns away, `tick 5`, teleport back, `expect block` (modified-column store). |

### 9.4 Bench additions (`bench.rs`)

- `edit.stream_remesh` avg/p99/max: a `StreamSession` settled at spawn, 200 deterministic edits through `Streamer::apply_edit` (including the sink upload). Target **p99 < 1 ms**.
- `edit.corner_remesh` avg/max: 20 edits at chunk corners (8 dirty chunks). Target **max < 2.5 ms**.
- `sim.tick` avg/p99: 10,000 walking ticks with jumps on the static region. Target **avg < 20 µs**.
- `raycast` avg: 10,000 rays from spawn in random directions. Target **< 2 µs**.
- `ui.build` avg: building the F3-on batch. Target **< 0.1 ms**. `ui.gpu` (timestamp around the UI pass at 1080p). Target **< 0.1 ms**.
- Existing keys stay; fly-throughs still use `FlyController`.

---

## 10. Compatibility with later phases

- **Phase 5 (light, AO, day/night, saves).** `apply_edit` takes any dirty list with a 2 ms sync budget, so a light-change dirty set (wider than 8) falls back to `mark_dirty` for the rest. The modified-column store is where disk saves plug in (`saved` → load on demand). Underwater fog already uses the sky/fog uniforms that day/night will drive. Cutout leaves stay solid for collision (`is_solid` is separate from `is_opaque`).
- **Phase 6 (greedy, LOD, GPU culling, HDR).** Outline and UI don't touch the quad format. With an HDR offscreen target, the outline stays in the world pass and the UI pass runs after tonemapping on the swapchain's gamma view, unchanged.
- **Phase 7+ (mobs, items, multiplayer).** `physics::move_box` takes any `Aabb`, so mobs reuse it with their own sizes. The sim consumes `TickInput` and `Command`s and validates edits (reach, block unchanged, no overlap), which is the server's job in multiplayer; clients send the same inputs and interpolate snapshots exactly like `render_eye`. `Hotbar` becomes the first inventory row.

---

## 11. Test plan

### 11.1 Unit tests (pure, `cargo test`)

Fake world: `struct Fake(HashMap<IVec3, Block>, Option<HashSet<IVec2>> /* unloaded columns */)` implementing `BlockSource` and `EditTarget`.

Clock: 60 Hz frames give 20 ticks/s exactly over 1000 frames; a 1 s stall yields ≤ 5 ticks and alpha < 1; alpha in [0, 1).

Physics and player:
- free fall reaches −3.92 b/t (±1e-3); a 30 b/tick and a 1000 b/tick fall onto a 1-thick floor stop on top with `feet.y` exactly the integer;
- jump apex 1.2522 (±1e-3), flat jump lands after 12 ticks, walking + jumping gets onto a 1-block ledge but never onto a 2-block wall;
- walk/sprint/sneak/fly displacement after 100 ticks: 0.2159 / 0.2806 / 0.0648 / 0.544 b/t (±1e-3);
- landing exactly on y = 64.0 at x = 31.999, 32.0, −0.3, −1e6 + 0.5; feet `== 64.0` exactly;
- ceiling bonk zeroes `vy` and leaves the head exactly at the plane;
- sliding diagonally along a wall and into an inside corner (two walls): no sticking, keeps the parallel component;
- a seam between two blocks under a sliding box: no snag (speed unchanged across x = 32);
- a box starting embedded 0.2 into a wall can move out;
- identical results at the origin and at a ±1e6 offset (translation invariance);
- sneak stops within 0.3 of the edge on all four sides and at a corner; never into an unloaded column;
- an unloaded column under the box freezes the player (`frozen`, `vel = 0`, `prev == cur`); `None` blocks movement;
- water: sink speed −0.025, Space rise +0.135 b/t (±1e-3), exit hop fires at a 1-block ledge;
- sprint double-tap within 7 ticks starts sprint, at 8 it doesn't; jump double-tap toggles fly; fly landing exits fly, not in turbo;
- placement under the feet allowed when `feet.y` is an integer, refused when it overlaps; placement into unloaded/above-top refused.

Raycast: ±X/±Y/±Z axis rays (face per entry axis); 45° 2D and 3D diagonals with the x → y → z tie order; origin exactly on integer planes with both signs; negative coordinates (−0.5, −1e6 + 0.25); a target at exactly 5.0 hits, at 5.0 + 1e-9 misses; zero direction components; start cell solid (`face: None`); unloaded cell stops with None; below the floor gives None; zero direction gives None.

Streamer (fake generator + recording sink, existing harness):
- an edit at an x = 31 / z = 0 corner upserts every dirty chunk within the same `apply_edit` call;
- a later in-flight result for that chunk is reported `Stale` (counted in `stale_dropped`, not `rejected`);
- an `InFlightDirty` chunk ends up `Done` after the stale result arrives;
- an edit next to a not-ready column falls back to `Needed`;
- edit, unload past R+3, reload: the block is still edited and no generation job was submitted for that column.

UI and input: `ui_scale` table (640×480 → 2, 1280×720 → 3, 2880×1800 → 7, 100×100 → 1); glyph widths, space, unknown → `?`, `text_width`; every glyph's ink stays in 5 columns; hotbar wrap-around (scroll ±1 at both ends, ±10); `wheel_steps` for line and pixel deltas; crosshair rects don't overlap; `UiQuad` is 48 B and matches the WGSL field list; `OutlineUniform` matches WGSL; F3 facing names for yaw 0/90/180/270; frame summary percentiles and `over_1_5_period` on a fixed series; CSV header and line format.

Script: parser accepts every command and reports line numbers for errors; a script run on a fake-world `Session` (no GPU) for `walk`, `place_pillar`, `fly_toggle` and `edit_persist` expectations.

CLI: every new flag, conflicts (`--script` with `--screenshot`), bad values.

### 11.2 Visual checks (headless; read every PNG)

All `scripts/*.vxs` shots (§9.3). Plus: `--screenshot` spawn and `phase1` byte-identical to the Phase 3 baselines; each script run twice gives byte-identical PNGs (`cmp`); UI at `--ui-scale 1` and at 7 (`size 2880 1800`) is pixel-crisp (no half-texel blur in glyphs).

### 11.3 Bench and windowed acceptance (release, M5 Pro)

The two autopilot rows are measured by the human only; agents never run them and never fail the phase for their absence (§8.3).

| Key | Target |
|---|---|
| `edit.stream_remesh.p99` | < 1 ms |
| `edit.corner_remesh.max` | < 2.5 ms |
| `sim.tick.avg` | < 20 µs |
| `raycast.avg` | < 2 µs |
| `ui.build.avg` / `ui.gpu` | < 0.1 ms each |
| Phase 3 fly-through keys | no regression beyond noise |
| Autopilot R12, vsync, 30 s (human only, deferred) | `over_1_5_period` ≤ 0.5%, `cpu.p99` < 4 ms |
| Autopilot R24, vsync, 30 s (human only, deferred) | `over_1_5_period` ≤ 1%, reported with attribution |

---

## 12. Risks and decisions under watch

- **20 Hz feel.** Movement latency ≤ 50 ms plus interpolation, same as Minecraft. Look is per frame and clicks are per frame, which are the latency-sensitive parts. If walking feels mushy in play, the lever is client-side prediction of the next tick, not a different tick rate.
- **Sync remesh worst case.** 8 dirty chunks ≈ 1.8 ms on the frame thread. Acceptable at human edit rates; Phase 5 bulk edits use the budgeted fallback.
- **Modified store growth.** Unbounded in memory until Phase 5 saves; reported in F3 and stats.
- **Gamma-view support.** Requires `SURFACE_VIEW_FORMATS`; GL falls back to the outlined crosshair.
- **Frame-time proxy.** Acquire-to-acquire is not true present time; cross-check outliers with the Metal HUD or Instruments before "fixing" them.
- **No windowed runs by agents.** Windowed measurements are deferred to the human (§8.3).

---

## 13. Deviations from the research reports (resolved)

| Report said | Decided | Why |
|---|---|---|
| #2: a click becomes an `Edit` applied in the next sim tick | Press edges apply **in the frame**; repeats are tick-paced | Up to 50 ms (3 frames) of click latency would miss the "next frame" goal; validation keeps it server-shaped. |
| #3: draw the crosshair through a gamma view in its own pass, or outline it | The **whole UI pass** uses the gamma view | One extra pass either way; this also makes UI blending and sRGB authoring simple. |
| #3: projected icon atlas vs live icons | Live parallelograms (as #3 recommended) | No offscreen pass, crisp at every scale. |
| #3: optional drop shadow or panels for F3 | Per-line panels for F3, shadow only for the held-item name | Readable on any background without doubling glyph quads. |
| #1: sneak eye 1.54 or 1.27 with a 1.5 box | 1.54, box stays 1.8 | No "can stand up" check needed. |
| #2: below y = 0 "solid non-editable hit, or no target" | No target | Nothing is rendered there, so an outline would float on nothing. |
| #1: split moves > 16 blocks | No split; clamp to 64 per axis | The sweep is exact at any length; the clamp only bounds the scan. |
| #3: CSV column set | Adds `sim/edit/stream/ui` split and `ticks` | Attributes hitches to the new per-frame work. |

---

## 14. Implementation checklist (in order)

Each step leaves `cargo test` and `cargo clippy --all-targets -- -D warnings` green.

1. **Baselines.** Save Phase 3 screenshots (spawn, `phase1`, `--poses` set) and a release bench log to `$SCRATCH/phase4/<role>_baseline*`.
2. **World and blocks.** `block_if_loaded`, `highest_solid`, `Block::is_solid/is_targetable/is_replaceable/name`, with tests.
3. **Physics.** `sim/physics.rs` (`BlockSource`, `Aabb`, `clip_axis`, `move_box`, `box_free`, `sneak_back_off`, `region_loaded`, `in_water`, `eye_in_water`) with the collision tests.
4. **Player.** `sim/player.rs` constants and `Player::tick` (walk, water, fly, toggles, freeze, spawn) with the movement tests.
5. **Raycast.** `sim/raycast.rs` with tests.
6. **Sim and clock.** `sim/clock.rs`, `sim/mod.rs` (`Sim`, `TickInput`, `Command`, `Hotbar`, repeats, placement rules, `render_eye`, `teleport`, `set_scripted`), with tests.
7. **Streamer edits.** `Upsert` through `MeshSink`/`ChunkStore`/`RendererSink`; `apply_edit` with its scratch; `Column::modified` and the saved-column store; stats; with the streamer tests.
8. **Input and session.** Latches, wheel, `take_tick_input`; `session.rs` with `frame` and `command`; fake-world session tests.
9. **App wiring (no UI yet).** Replace `FlyController` in play with `Session`; mouse buttons and wheel; title shows mode/frozen. Verify headlessly only (agents never open the window).
10. **Outline.** `outline.wgsl`, pipeline, `WorldOverlay`, uniform test. Underwater fog (`fog.w`) in `shader.wgsl` and the renderer. Confirm `--screenshot` spawn is byte-identical to the baseline.
11. **Script runner (world only).** `script.rs` parser + `headless::run_script` with `shot` (world + outline); write the outline and edit scripts; read every PNG.
12. **UI.** `ui/font.rs` (author the glyphs; dump the atlas to a PNG in scratch and look at it), `ui/mod.rs`, `ui/hud.rs`, `ui_pass.rs`, `ui.wgsl`, gamma views on the surface and `OffscreenTarget`, F1/F3, hotbar keys/wheel. Add the UI scripts and check crisp scaling at 1 and 7.
13. **Frame timing.** `frame_log.rs`, F3 graph, timestamp ring, `--log-frame-times`, `--log-seconds`, `--frame-latency`, `autopilot.rs` + `--autopilot`; summary output.
14. **Bench.** The §9.4 keys. Run `--bench` and `--bench --render-distance 24` in release; save logs to `$SCRATCH/phase4/<role>_bench*.txt`.
15. **Hitch hunt (headless only).** Agents do **not** run the windowed autopilot: it opens a window over the user's desktop and the binary refuses. Attribute spikes from the headless `--bench` fly-through keys at R12/R24 and fix those; record the §8.4 windowed runs as deferred to the human. Save logs to `$SCRATCH/phase4/`.
16. **Docs.**
    - **AGENTS.md:** layout (new files and `scripts/`), commands (`--script`, `--autopilot`, `--log-frame-times`, `--log-seconds`, `--frame-latency`, `--ui-scale`), conventions (20 Hz tick and interpolation, sim is GPU-free, `block_if_loaded` = `None` is solid, edit path `set_block` → `apply_edit` (sync), modified-column store, `Upsert`, outline depth rules (no depth bias), UI gamma view and `UiQuad` layout, `fog.w` underwater), wgpu file list + `ui_pass.rs`.
    - **README:** feature line and the full controls table (§3.3), new flags.
    - **notes.md:** Phase 4 progress, decisions (§1), bench numbers (windowed frame-time numbers only once the human has run them), follow-ups, session log.
    - This doc: §15 "Implementation notes and deviations".
17. **Final pass.** `cargo fmt`, clippy, tests, final bench, all scripts run twice with byte-identical output, then hand off to the orchestrator.
    - Suggested commits: world/block predicates; physics; player; raycast; sim; streamer edits; session/input/app; outline + underwater; scripts; UI; frame timing + autopilot; bench; docs.
