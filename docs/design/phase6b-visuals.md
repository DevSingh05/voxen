# Phase 6b design: sun shadows, HDR + bloom, settings menu

Status: implemented (2026-10-15); deviations, tuned constants and measurements in §20. Owner: lead engineer. Numbers marked *estimate* are the design's. Measured `--release` numbers, tuned constants and deviations go in §20 once implemented.

Scope:
- **Sun shadows.** Cascaded shadow maps (High: 4 × 2048², Low: 2 × 1024², Off). Casters are drawn depth-only through the existing vertex pulling and either culling path. Cascades are fitted to spheres and snapped to texels in f64, so they don't shimmer. Shadows modulate only the *direct sun* share of sky light. Fancy leaves cast cutout shadows. Receivers are pixel-locked to the 1/16 texture grid.
- **HDR.** The world renders to `Rgba16Float`. A tonemap pass (Khronos PBR Neutral without its toe, highlight shoulder only) writes the sRGB surface. The sun and emissive faces exceed 1.0.
- **Bloom.** Jimenez dual-filter chain: 13-tap downsample with a Karis average on the first mip and a soft threshold, then a 3×3 tent upsample. Off/on plus a strength slider.
- **Settings menu.** A pause screen and a settings screen built on `UiBatch`, driven by mouse and keyboard. A versioned per-user settings file is loaded at start, with CLI flags overriding it. Script commands drive the menu headlessly.
- **Carried-over fixes.** Underwater ripples become a world-space procedural pattern with no period. LOD skirts are drawn only on edges that need them (the Phase 6a §20.3 lever). Fly-through `frame_cpu` must stay at the 6a level.
- Bench fields, gate scripts and documentation. This is the last phase of the current roadmap.

This builds on Phases 2-6a and keeps them in place:
- the 16-byte quad (no format change; `FLAG_EMISSIVE`, w1 bit 17, is finally read by the shader);
- the meshlet table and the in-order GPU cull. A cascade is one more `CullView` with its own `ViewCull`, as 6a §21.1 prepared;
- the direct path as the sorted, deterministic reference;
- the light curve (`light_mult`), night grade, fog, haze, LOD rings and fades;
- the gamma-view UI pass;
- persistence (no format change).

Everything below is decided. "Rejected" notes give the reason, so later work doesn't reopen a choice without new data.

---

## 1. Decisions at a glance

| Topic | Decision | Why |
|---|---|---|
| Shadow technique | Cascaded shadow maps: one depth-only render pass per cascade layer of a `Depth16Unorm` 2D array. | Reuses vertex pulling, both draw paths and the cull. Deterministic. Teardown-style voxel tracing doesn't scale to 2.7 M LOD quads. A single distorted map (OptiFine style) shimmers unless every receiver is distorted the same way, and it can't reuse the cull's box test. |
| What casts | **Only faces whose normal points away from the sun**, selected by the rasteriser (`cull_mode: Some(Face::Front)` in an orthographic light view) and coarsely by a light face mask in the cull. | Chunk meshes are closed surfaces (§3.1). Back-face casting stores a depth at least one block behind every lit surface, so sun-facing receivers can't get acne. Silhouette edges are shared by front and back faces, so there is no peter-panning. It also halves the caster geometry. |
| Bias | No hardware depth bias. Sun-facing receivers are offset by one texel along the normal. Back-facing receivers are offset 0.5 block toward the sun, which stays inside their own block. | The geometry itself provides the margin. Each offset closes the one residual case (§3.6). |
| Depth convention | 1 = nearest the sun, clear 0, compare `Greater`; comparison sampler `GreaterEqual` (lit iff `ref ≥ stored`). Casters nearer than the near plane are pancaked in the vertex shader. | Keeps the project's reversed-Z convention, so nobody copies a tutorial's `LessEqual`. Pancaking keeps the slab short, which makes Depth16 precise enough (≤ 0.033 block). |
| Cascades | Practical split (λ = 0.8, near 1) over the shadow distance D. Bounding spheres of radius `ceil(b·max(1, √(tan²h + tan²v)))`. The light basis is fixed to the sun path's axis. Centres are snapped to texels in **f64** world space. The sun direction is quantised to 0.25°. | No shimmer under camera translation or rotation, and no roll as the day goes by. Exact at ±1e6. A paused clock never moves the map, so screenshots stay deterministic. |
| Shadow distance D | High: `min(full-detail fog end, 512)`, which is 336 at R 12. Low: `min(full-detail fog end, 160)`. Shadow visibility fades to 1 between 0.85·D and D. LOD tiles cast in every cascade they intersect. | Covers full-detail terrain at R ≤ 17 (High). Beyond D, terrain keeps the N·L sun/shade side, so the fade is invisible. Mountains just outside R still shade the near ring at low sun. |
| Light split | `p = bright(sky)·sky_light·(1 − k + k·vis) + warm(bright(blk))·block_light`. `vis = wrap(N·L)·shadow`, with `k = SUN_SHARE·smoothstep(0.03, 0.15, sun.y)`, `SUN_SHARE` 0.4. Off ⇒ k = 0. | No mesher change. Caves (sky 0) are untouched, so there is no double darkening (round 1, §20.6: the shadow term is clamped so that indirect sky light below 15 is never darkened twice either). Lit sun-facing faces stay exactly at today's value. With shadows Off, terrain lighting is bit-identical to 6a. |
| Moon | No moon shadows: k = 0 at night, the shadow passes are skipped and the fragment lookups branch off (uniformly). | At a moonlit k ≈ 0.08 the effect is barely visible for the full cost. Nights get cheaper instead. |
| Filtering | Receivers are pixel-locked: the face-plane position is snapped to the 1/16 grid. Low uses one hardware 2×2 compare tap. High uses 4 taps at ±0.5 texel (a 3×3 tent). Cascade seams use a 10% dithered blend band. | Shadow edges step in whole texture pixels, anchored to the world (the pixel-art look). PCF only softens the step. |
| Caching | A cascade is re-rendered only when its light matrix bytes or the store's content version changed (§3.10). Headless tools always render. | It is free while standing still (round 1, §20.6: any mouse look, movement or edit re-renders, so budgets assume all cascades every frame). Edits bump the version, so an edit's shadow is in the next frame. |
| HDR target | `Rgba16Float` colour plus the existing `Depth32Float`. The world pass writes linear HDR. | Renderable, blendable and filterable with no feature. 10-bit mantissa, so the sky gradients don't band. |
| Tonemap | Khronos **PBR Neutral, shoulder only** (no toe), compression start 0.8, desaturation 0.15, exposure fixed at 1.0. | Identity for every channel max ≤ 0.8 (sRGB ≤ 231), so the noon scene is unchanged by construction. Hue-preserving roll-off for emitters and the sun. ACES and AgX shift or mute the hand-tuned palette, and auto-exposure would fight the ambient floor and break determinism. |
| Dither | Moves from `fs_sky` to the tonemap: ±0.5 LSB in encoded sRGB, IGN pattern, all pixels. | A float target makes the world-pass dither pointless. Dithering at quantisation is exact. |
| HDR sources | Emissive faces ×`EMISSIVE_GAIN` 3.0 (w1 bit 17, decoded per vertex). The sun body is additive at ×`SUN_GAIN` 8.0 (the 5a plan). The moon is ×1.5. | Only these exceed 1, so bloom picks out emitters and the sun and leaves daylight terrain crisp. |
| Bloom | Mip chain at half resolution and below, while the mip height is ≥ 8 (≤ 8 levels). 13-tap downsample. Karis average per box on mip 0 only. Soft threshold T = 1.0 with a quadratic knee K = 0.5, applied after the Karis average. 3×3 tent upsample added into the next larger mip (blend One/One). Format `Rg11b10Ufloat` if renderable, else `Rgba16Float`. | Jimenez 2014: no firefly flicker, cost nearly independent of resolution. A 2× ratio at every step keeps the 13-tap pattern alias-free. |
| Bloom composite | `c = hdr + bloom0 · (strength · BLOOM_MAX) / levels` in the tonemap pass. Off skips the chain and binds a 1×1 black texture. | Additive, because only the energy above the threshold blooms. Off costs nothing. |
| Pass order | culls (compute) → shadow cascades → world pass (HDR) → bloom down/up → tonemap (sRGB view) → UI (gamma view). | §5. |
| Menu | `ui/menu.rs` is a pure state machine with one layout shared by drawing and hit-testing. Esc opens Pause; Pause → Settings. While a menu is open the sim and the day clock freeze; streaming and rendering go on. | Minecraft behaviour. Testable without a GPU. Render-distance changes visibly fill in behind the menu. |
| Settings file | `key = value` text with `version = 1`, in the platform config dir (macOS `~/Library/Application Support/voxen/settings.txt`, Linux XDG, Windows `%APPDATA%`), written with `save::atomic`. **Only windowed play reads or writes it**; headless tools only with an explicit `--settings PATH`. | No new crate. Precedence is defaults < file < CLI, and CLI overrides are never persisted. Headless runs stay deterministic, and agents never write into the user's home. |
| Underwater ripples | A procedural world-space crest pattern on the 1/16 pixel grid (hashed value noise, 2 octaves plus a broad patch layer, drifting with the sim tick) replaces the tile-luma stamp in Snell's window. | No period, no seams, no texel blending, deterministic per tick. |
| LOD skirts | Skirt quads get their own meshlets per (quadrant, edge direction). A per-slot 16-bit "edge needs skirt" mask in `slot_info.x` bits 4-19 gates them on both paths. | A skirt is needed only where the neighbour isn't the same level's tile, which is about 10% of the LOD pass (6a §20.3). |
| Cave culling | Deferred (§17). | Its connectivity BFS is a project of its own. The shadow passes reuse whatever culling exists. |

---

## 2. Module layout

| File | Change |
|---|---|
| `src/shadow.rs` (new, pure) | `ShadowQuality`, `ShadowConfig`, `cascade_splits`, `cascade_radius`, `LightBasis`, `quantise_sun`, `Cascade` (snapped f64 fit → camera-relative f32 matrices, planes, texel size), `sun_share(k)`, `wrap`, the CPU mirror of the receiver offsets. Tests. |
| `src/shadow_pass.rs` (new, wgpu) | `ShadowMaps`: the depth array, per-layer views, comparison sampler, `Shadow` uniform, group 3 layout and bind group (plus the Off dummy), cascade `CullView`s and camera buffers, shadow pipelines (direct and meshlet), cache keys, `record()`. |
| `src/hdr.rs` (new, pure) | `neutral()` CPU mirror, `soft_threshold`, `karis_weight`, `bloom_levels(h)`, `mip_sizes`, constants (`EMISSIVE_GAIN`, `SUN_GAIN`, `MOON_GAIN`, `BLOOM_MAX`, thresholds). Tests. |
| `src/post.rs` (new, wgpu) | `Post`: HDR colour target, bloom texture and per-mip views, `Post` uniform, prefilter/downsample/upsample/tonemap pipelines, the 1×1 black fallback, `record()`. |
| `src/post.wgsl` (new) | `vs_fullscreen`, `fs_down_first` (13-tap + Karis + threshold + NaN/clamp guard), `fs_down`, `fs_up` (tent), `fs_tonemap` (composite, exposure, Neutral, sRGB dither). |
| `src/shader.wgsl` | Group 3 (`shadow_map`, `shadow_cmp`, `shadow`); a flat `face` varying (bits 0-2 face, bit 3 emissive); `sun_vis()`; `light_mult(sky, blk, vis)`; emissive gain; additive sun body; dither removed from `fs_sky`; `vs_shadow`, `vs_shadow_meshlet{,_fade,_cutout}`, `fs_shadow_cutout`; procedural `ripple()` in `fs_water`; a new `hdr` vec4 in `Camera`. |
| `src/cull.wgsl`, `src/gpu_cull.rs`, `src/meshlet.rs`, `src/frustum.rs` | `FaceCull::Light(mask)` (face mode 2, mask in `counts.z` bits 8-13); a skirt class with edge bits; the skirt mask test. CPU reference updated in step. |
| `src/renderer.rs` | Owns `ShadowMaps` and `Post`; world pipelines target `HDR_FORMAT` and take group 3; `render()` records culls → shadows → world → bloom → tonemap into a caller-given output view; `PassTimers` (4 timestamp pairs); `FrameInfo.shadow`. |
| `src/atmosphere.rs` | `light_mult(.., vis)` and `shade(..)` mirrors gain `vis`; `SUN_SHARE`, `sun_share(sun_y)`. |
| `src/settings.rs` | `GraphicsSettings` adds `shadows: ShadowQuality`, `bloom: bool`, `bloom_strength: f32`. |
| `src/user_settings.rs` (new, pure + file I/O) | `UserSettings`, `SettingKey`, `Changes`, `changes(old, new)`, parse/serialise/migrate, `Overrides`, `settings_path(env)`, `load`/`save` (`save::atomic`). Tests. |
| `src/ui/menu.rs` (new, pure) | `Menu`, `Screen`, `MenuEvent`, `Nav`, `MenuEffect`, `Widget`, `layout`, `handle`, `draw`. Tests. |
| `src/ui/hud.rs` | Hides the crosshair, hotbar and held name while a menu is open; F3 `shadow:` and `post:` lines. |
| `src/session.rs` | `paused: bool` (no ticks, clock held; streaming continues); `apply_settings(&UserSettings, Changes, sink)` for the GPU-free parts. |
| `src/app.rs` | Menu input routing, pointer, pause on Esc and focus loss, settings load/save, live apply (`Changes` dispatch), vsync reconfigure, timestamps for 4 pass groups. |
| `src/headless.rs` | Same pass chain; script menu/setting commands; `expect matches`; `--settings` for scripts. |
| `src/script.rs`, `src/cli.rs` | New commands and flags (§9). |
| `src/frame_log.rs` | CSV gains `shadow_gpu_ms,post_gpu_ms` (appended). |
| `src/lod/mesh.rs`, `src/lod/coverage.rs`, `src/chunk_store.rs`, `src/stream.rs` | Skirt ranges per (quadrant, edge), skirt masks in `slot_info.x` (§8). |
| `src/bench.rs` | §15. |
| `scripts/` | `shadow_noon.vxs`, `shadow_sunset.vxs`, `shadow_quality.vxs`, `shadow_cave.vxs`, `shadow_edit.vxs`, `bloom_night.vxs`, `menu.vxs`, `menu_persist_a.vxs`, `menu_persist_b.vxs`, `water_ripples.vxs`. |

Nothing is superseded wholesale, so no file is expected to be archived. If an experiment file is replaced (for example a tonemap alternative), it moves to `archive/` with a line in `archive/README.md`.

---

## 3. Sun shadows

### 3.1 Why back-face casting is exact here

A chunk's mesh is the boundary of its non-air content under `face_visible`:
- opaque faces show against every non-hiding neighbour;
- fancy leaves show against air and other leaves, and opaque blocks show their faces against leaves;
- the world floor and unloaded chunks emit nothing.

Water casts nothing. The solid surface under water is still closed, because opaque faces against water are drawn. Streaming meshes a column only when its neighbours are loaded, so the surface is closed wherever it is drawn. LOD tiles are closed by their cell side faces and skirts.

For a closed surface, the faces facing away from the sun (N·L < 0) form the "back" sheet. Along any light ray, the nearest back face to the sun lies behind (sunward-farther than) the first front face, and their silhouette edges coincide. So:
- a sun-facing receiver compares against a depth that is at least one block behind it, which means no acne;
- shadows start exactly at the silhouette edge, which means no peter-panning.

Thin cases:
- **A 1-block wall.** Its back face is one block behind its front face. That is still one block of margin.
- **Leaves.** Each leaf block's light-away faces are drawn, alpha-tested, which gives dappled shadows through the holes.

### 3.2 Light basis and sun quantisation (`shadow.rs`)

- The sun path is a rotation about the axis `a = Rx(SUN_TILT_DEG)·ẑ`, which is perpendicular to every sun direction (atmosphere §11.2).
- The light basis is:
  - `s` = unit vector toward the sun (light-space +z);
  - `u = a` (map up);
  - `r = u × s` (map right).

  `u` never changes, so the map never rolls during the day.
- **Quantisation:** `quantise_sun(celestial_angle) = round(angle / STEP) · STEP` with `STEP = 0.25°`. Shadows and N·L use this quantised direction; the sky body keeps the continuous one.
  - At a 20-minute day that is a step about every 0.83 s. Over a 20-block shadow at 45° a step moves the edge about 0.17 block.
  - A paused clock never steps.

### 3.3 Splits, spheres, snapping

`ShadowConfig::for_quality(q, full_fog_end)`:

| | cascades | resolution | D | PCF |
|---|---|---|---|---|
| Off | 0 | — | — | — |
| Low | 2 | 1024 | `min(full_fog_end, 160)` | 1 hardware tap |
| High (default) | 4 | 2048 | `min(full_fog_end, 512)` | 4 taps |

- **Splits:** `b_i = 0.8·D^(i/N) + 0.2·(1 + (D − 1)·i/N)` for i = 1..N, with near = 1. At R 12 (D = 336, High) that gives 20.4 / 48.4 / 113.2 / 336. Low at R 12 (D = 160) gives 26.2 / 160.
- **Sphere:** centre `C_i = eye + fwd·b_i`, radius `r_i = ceil(b_i·max(1, √(tan²h + tan²v)))`. Here `tan v = tan(fov/2)` and `tan h = aspect·tan v`. The sphere contains the slice's frustum corners and the eye. At 70° and 16:9 the factor is 1.43, giving r = 30 / 70 / 162 / 481 blocks. The texel sizes `2r/res` are then 0.029 / 0.068 / 0.158 / 0.47 blocks. Cascade 0 is finer than a texture pixel (1/16).
  - `r_i` depends only on D, fov and aspect, so camera rotation never changes texel size.
- **Snapping (f64):** `cx = C·r`, `cy = C·u` in world f64, then `cx' = floor(cx / t)·t` with `t = 2r_i/res`, and the same for `cy`. A fixed world point therefore projects to the same sub-texel phase whatever the camera does.
- **Slab** (along `s`, with z = p·s, larger = nearer the sun):
  - `z_far = C·s − r_i`. No receiver lies farther.
  - `z_near = min(z_top, C·s + r_i + SHADOW_REACH)`, with `SHADOW_REACH = 1024` blocks. `z_top` is the largest `p·s` at which the prism over the snapped square leaves y = 256: for each of the 4 square corners `q` on the plane through C, `z(q + t·s)` at `t = (256 − q.y)/s.y`, and the maximum of those.
  - Casters nearer than `z_near` are pancaked (§3.5).
  - The slab is at most `2r + 1024` ≤ 2,154 blocks (High, R ≤ 17). Depth16 resolution is then ≤ 0.033 block, far inside the one-block margin.
- **Matrices:** the light view-projection is built in f64 relative to `cam_block`, with origin `O = cx'·r + cy'·u + z_far·s − cam_block`. Then `x_ndc = (p − O)·r / r_i`, `y_ndc = (p − O)·u / r_i`, `z_ndc = ((p − O)·s) / (z_near − z_far)`. It is cast to f32 only after the subtraction. This is exact at ±1e6, the same rule as `Camera::relative_view_proj`.
- **Cull frustum** (`Frustum::from_planes`): the 4 side planes and the far plane `z_ndc ≥ 0`. The near plane is pass-all, because pancaked casters must still be drawn and nothing exists above y = 256 anyway.

### 3.4 `ViewCull` for a cascade

```rust
ViewCull {
    frustum: cascade.frustum,          // 5 real planes + pass-all
    cam_block, cam_frac,               // the camera's (integer-relative boxes)
    max_dist: f32::INFINITY,           // no fog cull
    faces: FaceCull::Light(light_face_mask(sun)),
}
/// Bit f set iff Face::ALL[f].normal() · sun < 0 (casts).
pub fn light_face_mask(sun: Vec3) -> u8
```

- `cull.wgsl` face mode 2: `counts.z = 2 | mask << 8`. For a meshlet with `face < 6` the test is `(mask >> face) & 1`. `FACE_ANY` meshlets (cutout) pass.
- `meshlet::meshlet_list` and `ViewCull::face_mask` mirror this; the existing exhaustive list test gains the light mode.
- Faces perpendicular to the sun (dot = 0) are not drawn: they have zero area in the light view.
- In the shadow passes, the fading list is drawn with the opaque shadow pipeline (no dither). A fade-in and a fade-out overlapping is harmless for a max-depth buffer.
- The LOD water list is not drawn: water casts nothing.

### 3.5 Shadow pipelines and passes (`shadow_pass.rs`, `shader.wgsl`)

- **Texture:** `Depth16Unorm`, `D2` with `cascades` layers, usage `RENDER_ATTACHMENT | TEXTURE_BINDING`. One view per layer for rendering, plus a `D2Array` view for sampling.
- **Pipelines** (layout: groups 0-2 as the world pass; group 0 is the cascade's `CullView` group with its own Camera-layout uniform):

  | pipeline | vertex | fragment | lists |
  |---|---|---|---|
  | `shadow` | `vs_shadow` (instance = slot) | none | direct opaque + fading |
  | `shadow_cutout` | `vs_shadow` | `fs_shadow_cutout` (sample alpha, discard < 0.5) | direct cutout |
  | `shadow_meshlet` / `_fade` / `_cutout` | `vs_shadow_meshlet*` | none / none / `fs_shadow_cutout` | GPU lists 0, 1, 2 |

  - State: `cull_mode: Some(Face::Front)` (keeps light-back-facing triangles), depth write on, `Greater`, `DepthBiasState::default()`, `Depth16Unorm`, no colour targets.
- **Vertex:** `vs_shadow*` call the shared decode through a new `quad_corner(qi, vi, slot, eps) -> Corner { rel, uv, face, layer }`, which `vertex()` also uses. The shots legitimately change in 6b, so the Phase 5b "keep `vs_main` inline" reason no longer applies; the naga test and `paths_match` still guard it.
  - Then `clip = view_proj · rel` and `clip.z = min(clip.z, clip.w)` (pancake; w = 1 in an orthographic view).
- **Cascade camera uniform** (the Camera struct, so `vertex()` is unchanged):
  - `view_proj` = the cascade matrix, `cam_block` and `eye_frac` = the camera's;
  - `lod.y = 0` (no perspective epsilon) and `lod.w = 0.5 · texel_i` (T-junction epsilon in blocks, so merged-quad cracks don't leak light lines);
  - the other fields are copied from the camera (unused).
- **Recording:** per cascade, one render pass with depth `Clear(0.0)` and `Store`, and no colour attachment.
  - Direct path: `collect_draws(&cascade_view, true, ..)` lists opaque + fading + cutout, unsorted. Depth-only output doesn't depend on order, and the sort costs CPU.
  - GPU path: the cascade's `CullView` is prepared and recorded in the same compute phase as the camera's, then 3 indirect draws.
- **Skipped entirely** when k = 0 (night, or Off), and per cascade when the cache key is unchanged (§3.10).

### 3.6 Receivers (`sun_vis` in `shader.wgsl`)

Group 3, used by every world pipeline (`max_bind_groups` 4 is exactly enough):

```wgsl
@group(3) @binding(0) var shadow_map: texture_depth_2d_array;
@group(3) @binding(1) var shadow_cmp: sampler_comparison;  // linear, ClampToEdge, compare GreaterEqual
@group(3) @binding(2) var<uniform> shadow: Shadow;

// Must match `ShadowUniform` in shadow_pass.rs (a test checks the field order).
struct Shadow {
    // Light view-projection per cascade, relative to cam_block.
    cascades: array<mat4x4<f32>, 4>,
    // xyz = unit direction toward the (quantised) sun, w = k (0: no sun term).
    sun: vec4<f32>,
    // World size of one texel per cascade (blocks).
    texel: vec4<f32>,
    // x = cascade count, y = 1 / resolution, z = fade start, w = fade end (blocks).
    params: vec4<f32>,
    // x = PCF taps (1 or 4), y = blend band (fraction of the cascade's half-size), zw = 0.
    filter: vec4<f32>,
};
```

`sun_vis(view, face, xy) -> f32`. This is a uniform branch: when `shadow.sun.w == 0` it returns 1 without sampling.
1. `ndl = dot(FACE_NORMAL[face], sun)` and `w = smoothstep(-0.2, 0.2, ndl)` (wrap).
   - At noon (the sun is tilted 20° toward +Z): +Y and +Z faces get 1, ±X faces 0.5, −Z and −Y faces 0.
2. **Pixel lock:** `p = view + eye_frac` (relative to the integer `cam_block`, so it is world-aligned). Then on the two in-plane axes of `face`, `p = (floor(p·16) + 0.5)/16`. The normal axis is kept.
3. **Offset:**
   - `ndl > 0`: `p += N · texel_k`, the normal offset for the edge texel at a wall base.
   - otherwise: `p += sun · 0.5`. This moves into the receiver's own solid block, which nothing else can occupy. So a back face is lit unless something sunward of its block occludes it (an overhang), and it never compares against itself.
4. **Cascade:** the first k whose light-space `|xy| ≤ 1 − band`. Inside the band of cascade k, `ign(xy) < t` picks k+1, where t grows linearly across the band. The pattern is fixed on screen, so the result is deterministic.
5. **Compare:** `textureSampleCompareLevel(shadow_map, shadow_cmp, uv, k, ref)`. This needs no derivatives, so it is legal in non-uniform flow. `uv = xy·(0.5, −0.5) + 0.5` and `ref = z`.
   - High averages 4 taps at `uv ± 0.5/res`.
   - A position beyond the cascade's `z_near` (pancaked region) clamps `ref` to 1, which reads as lit.
6. **Distance fade:** `shadow = mix(shadow, 1, smoothstep(fade_start, fade_end, length(view.xz)))`, with `fade_start = 0.85·D` and `fade_end = D`.
7. Return `w · shadow`.

Light: `light_mult(sky, blk, vis)` scales only the sky term. `lit(albedo, light, vis)` passes `vis` through, and the night grade is unchanged (k = 0 at night anyway). `fs_main`, `fs_fade`, `fs_cutout`, `fs_water` and the LOD water path all call `sun_vis` once.

### 3.7 The sun share k (`atmosphere::sun_share`)

`k = SUN_SHARE · smoothstep(0.03, 0.15, sun.y)` with `SUN_SHARE = 0.4`.
- At noon k = 0.4. A shadowed top face reads 0.6× its lit value in the perceptual sky term, before the brightness lift and linearisation.
- k fades to 0 between 8.6° and 1.7° of sun elevation. Sunsets still get long shadows.
- `shadows = off` ⇒ k = 0: terrain lighting is bit-identical to 6a (tested by the CPU mirror, §14.1; the shots differ from 6a only by the HDR changes of §4).

Faces that face away from the sun lose up to `k` of their sky term. At noon, −Z sides go from 0.8 to about 0.56 (shade × the curve) and ±X sides by half that. This is the intended "modern light" change. `SUN_SHARE` is the one tuning knob, recorded in §20.

### 3.8 LOD terrain

- LOD tiles are meshlets of the same table. Any cascade whose box they intersect draws their owned quadrants (the cull already checks the owner mask). Casters beyond R therefore shade the near ring at low sun.
- LOD receivers beyond D get `vis = wrap(N·L)` (shadow faded to 1). A mountain keeps its sun side and shade side, so the end of the shadow distance is invisible.
- Inside D (the level-1 fallback under the full-detail disc), LOD receivers get real shadows.

### 3.9 Underwater, water and fog

- Water surfaces receive (a tree's shadow on a pond). Water never casts, so the seabed stays lit.
- Underwater view: unchanged. The spherical fog dominates.
- Fogged pixels: the fog mixes toward `sky_base` after lighting, so shadowed terrain fades into the same sky colour.

### 3.10 Cache

- `CascadeKey = (matrix bytes [f32; 16], store_version: u64, quality)`.
- `ChunkStore::content_version` is bumped on every upsert, remove, LOD draw-state change and column draw-state change. It is separate from the buffer `generation`.
- A cascade is re-rendered (and, on the GPU path, re-culled) only when its key changed.
- In play: moving the camera changes cascade 0's key almost every frame (texel 0.03 block), and cascade 3's about every 7 frames at walking speed. Standing still, building, or in the menu, nothing is re-rendered.
- `VOXEN_SHADOW_CACHE=0` disables the cache (A/B). Headless `--screenshot`, `--script` and the bench's static cameras render every cascade every frame. The fly-throughs use the cache like play does, and report `fly*.shadow.cascades_per_frame`.

---

## 4. HDR, emitters and the tonemap

### 4.1 Targets (`post.rs`)

- `HDR_FORMAT = Rgba16Float`, size = the output, usage `RENDER_ATTACHMENT | TEXTURE_BINDING`. It is recreated in `Renderer::resize`.
- The world pass clears it to the horizon colour (the sky covers every empty pixel anyway) and keeps depth `Discard`. The tonemap reads it with `textureLoad` (exact pixel).
- **Output:** the tonemap renders to the caller's **sRGB view**: the surface's `world_format` in play, `headless::FORMAT` offscreen. The hardware OETF is exact; the dither is applied in encoded space inside the shader (§4.3). Nothing changes for the UI pass (the gamma view).

### 4.2 HDR sources (`shader.wgsl`, `hdr.rs`)

- **Emissive:** the vertex shader decodes `FLAG_EMISSIVE` into bit 3 of the flat `face` varying. The fragment then computes `c = lit(..) · select(1, EMISSIVE_GAIN, emissive)` **before fog**, so emitters fade into fog like any surface. `EMISSIVE_GAIN = 3.0`: glowstone's face peaks at about 2.7.
- **Sun:** in `fs_sky`, `c = c·(1 − sun.a) + sun.rgb·SUN_GAIN` with `SUN_GAIN = 8.0`. The halo and the glow stay in `sky_base`, below 1, so fogged terrain in front of the sun never blooms. Moon: `MOON_GAIN = 1.5`.
- **Camera uniform:** a new `hdr: vec4<f32>` holds x = emissive gain, y = sun gain, z = moon gain, w = the ripple drift (§7). That makes the uniform 320 → 336 B; the field-order test is updated.
- **The dither in `fs_sky` is removed.**

### 4.3 Tonemap (`post.wgsl` `fs_tonemap`; CPU mirror `hdr::neutral`)

```
c   = hdr + bloom0 · post.bloom          // bloom = strength · BLOOM_MAX / levels; 0 when off
c   = max(c, 0) · post.exposure          // exposure 1.0 (VOXEN_EXPOSURE overrides, debug only)
pk  = max(c.r, c.g, c.b)
if pk > S (0.8):
    d  = 1 − S
    np = 1 − d² / (pk + d − S)
    c *= np / pk
    g  = 1 − 1 / (DESAT (0.15) · (pk − np) + 1)
    c  = mix(c, vec3(np), g)
e   = srgb_oetf(c) + (ign(xy) − 0.5) / 255     // exact piecewise sRGB
out = srgb_eotf(clamp(e, 0, 1))                // the sRGB view re-encodes exactly
```

Properties, pinned by unit tests against the CPU mirror:
- the identity for `pk ≤ 0.8`;
- continuous and monotonic in `pk`;
- `np < 1` for every finite input, so whites never clip;
- hue preserved before the desaturation step.

Noon terrain lies in the identity range, so the 6a and 6b day shots differ only by the dither (≤ 1 level), except at:
- **the brightest sky pixels and snow** (blue channel 0.8-0.95 linear), which compress by ≤ 6 sRGB levels; this is measured and listed in §20;
- **the sun disc**, now brighter and blooming.

**Rejected:**
- ACES fitted: about 20% midtone darkening and hue shifts.
- AgX: mutes saturated grass and sand.
- Tony McMapface: needs a LUT asset.
- Reinhard: flat midtones.
- Auto exposure: would brighten caves twice (the ambient floor already does), wash out noon, and carry state across frames, which breaks determinism.

The brightness slider stays in `light_mult` (Minecraft's gamma lift before the clamp), and the night grade stays per fragment (it needs the sky/block split).

---

## 5. Bloom (`post.rs`, `post.wgsl`)

### 5.1 Chain

- **Format:** `Rg11b10Ufloat` when `Features::RG11B10UFLOAT_RENDERABLE` is available (requested in `device_descriptor` if the adapter has it), else `Rgba16Float`. The 5-bit blue mantissa is fine for a blurred glow, not for the scene.
- **Mips:** mip 0 is ⌈W/2⌉ × ⌈H/2⌉, and each further mip halves (rounding up) while its height stays ≥ 8, up to 8 levels: `hdr::bloom_levels(h)`. 720p gives 6 levels (360 … 11), 1080p gives 7 (540 … 8). One texture with mips, one view per mip (`base_mip_level`, `mip_level_count: Some(1)`).
- **Samplers:** linear, `ClampToEdge`.

### 5.2 Passes (fragment shaders, fullscreen triangle; render passes suit TBDR better than compute)

1. **`fs_down_first`** (HDR → mip 0).
   - Takes Jimenez's 13 bilinear taps as 5 overlapping 4-texel boxes, with weights 0.5 for the centre box and 0.125 for each corner box.
   - Each tap is first guarded: `c = select(vec3(0), min(c, vec3(64)), c == c)` (NaN and fp16 overflow).
   - Each box is Karis-averaged: per-tap weights `1/(1 + luma)`, normalised within the box.
   - Then the soft threshold: `br = max3(c)`, `q = clamp(br − T + K, 0, 2K)² / (4K)`, `c *= max(q, br − T) / max(br, 1e-4)`, with T = 1.0 and K = 0.5.
2. **`fs_down`** (mip i → i+1): the same 13 taps with the plain weights.
3. **`fs_up`** (mip i+1 → i, for i from levels−2 down to 0): a 3×3 tent (weights 1-2-1 / 16) at the source's texel spacing, added with blend `One/One` and `LoadOp::Load`. Mip i then holds its own downsample plus the blurred rest.
4. The tonemap samples mip 0 bilinearly at the pixel's UV.

Bloom off: the chain is not recorded, `post.bloom = 0`, and the bloom binding is the 1×1 black texture. The bloom texture is allocated lazily on the first frame with bloom on, and kept until a resize.

`BLOOM_MAX = 1.0` and the default strength is 0.5. Both are tuned on `bloom_night.vxs` (glowstone and lamp at midnight: a 2-3 block glow at 10 blocks) and recorded in §20.

### 5.3 Stability

- The Karis average stops single bright texels (sun glints on a merged-quad edge, distant emitter pixels) from dominating a 4×4 box. This removes firefly flicker under camera motion.
- Every step is exactly 2×, so the 13-tap pattern covers its footprint without gaps.
- No temporal component: the same input gives the same output.

---

## 6. Pass order and renderer API

```
encoder:
  ChunkStore::flush (uploads, slot tables, uniforms: camera, cascades, shadow, post)   [existing]
  compute: camera CullView (GPU path) + cascade CullViews (GPU path, re-rendered ones only)
  shadow passes: cascade 0..N (depth only; skipped at k = 0 or cached)
  world pass → HDR: opaque/meshlets → fade → cutout → LOD water → sky → water → outline
  bloom: down_first, down × (levels−1), up × (levels−1)       (if on)
  tonemap → output sRGB view
  UI pass → gamma view                                          [caller, unchanged]
```

```rust
pub struct PassTimers<'a> { pub set: &'a wgpu::QuerySet, pub base: u32 } // 8 queries: shadow, world, bloom, tonemap pairs

impl Renderer {
    pub fn new(device, queue, output_format: wgpu::TextureFormat, width, height, features: wgpu::Features) -> Self;
    pub fn render(&mut self, queue, encoder, output: &wgpu::TextureView, camera, overlay, timers: Option<PassTimers>) -> FrameInfo;
    pub fn render_with(.., cull_timestamps: Option<wgpu::ComputePassTimestampWrites>) -> FrameInfo; // bench
}
pub struct ShadowInfo { pub cascades: u8, pub rendered: u8, pub quads: [u64; 4] /* direct path */, pub cull_time: Duration }
// FrameInfo gains `shadow: ShadowInfo`, `bloom_levels: u8`.
```

- `set_environment` sees the new `GraphicsSettings`. A change of `shadows` (re)allocates `ShadowMaps` (Off keeps a 1×1×1 dummy array so the group 3 layout never changes); a change of `bloom` takes effect on the next frame.
- Shadow timestamps: the first cascade's begin and the last one's end. When no cascade renders, the value is 0.
- The app's `GpuTimer` uses 8 queries per slot. `frame_log` reports `gpu_ms` (world, unchanged meaning) plus the new `shadow_gpu_ms` and `post_gpu_ms` columns at the end of the CSV.

---

## 7. Underwater ripples (`fs_water`)

**Cause:** Snell's window used the luma of the periodic 16×16 water tile, so every block showed the same stamp.

**Fix:** replace it with a world-space procedural pattern on the texture-pixel grid.
- `pix = cam_block.xz·16 + vec2<i32>(floor((view.xz + eye_frac.xz)·16))`. This is exact: 1e6 × 16 < 2³¹.
- `hash(p: vec2<i32>) -> f32` = `pcg(u32(p.x)·0x8DA6B343 ^ u32(p.y)·0xD8163841)` / 2³².
- `vnoise(p, cell)` uses floor division (negative-safe) and bilinear interpolation of 4 lattice hashes. The fraction is taken from the integer pixel, so the pattern is constant inside each texture pixel (pixel art).
- With `t = camera.hdr.w`:
  - `n1 = vnoise(pix + (t, 0), 6)` and `n2 = vnoise(pix + (−t/2, t), 11)` give `crest = step(0.64, 0.6·n1 + 0.4·n2)`;
  - `patch = vnoise(pix, 96)`.
- `ripple = (0.85 + 0.30·crest) · (0.85 + 0.30·patch)`. It replaces `dot(color.rgb, LUMA)/WATER_BASE_LUMA` in both the window and the TIR term, at the same mean (≈ 1.0, matched by the CPU mirror test).
- **Drift:** `t = floor(water_tick / 4) mod 2²⁴`, so 5 px/s, or 0.31 block/s. Driven by the sim tick, so deterministic.

Above-water shading is unchanged.

CPU mirror `texture::ripple_noise` with tests:
- the crest map over a 64×64-block area has no 16-px period (the block-shift autocorrelation is below that of the old stamp);
- mean ≈ 1;
- negative coordinates are continuous across 0.

---

## 8. LOD skirts only where needed

- **Mesher (`lod/mesh.rs`):** a skirt quad is a quadrant-edge side face below the neighbour's height. Skirt quads leave the per-face ranges and go to 16 ranges: (quadrant q, outward direction d ∈ +X, −X, +Z, −Z). Each quadrant has 2 internal and 2 external edges, so 8 of the 16 ranges are always empty. Meshlets get `MeshletClass::Skirt = 3` with the edge `4q + d` in info bits 14-17.
- **Mask:** `slot_info.x` bits 4-19 hold `skirt_mask`, where bit `4q + d` means "draw".

  | edge | needs a skirt iff |
  |---|---|
  | internal (q → q′ of the same tile) | q is owned and q′ is not |
  | external | the same-level neighbour tile's adjacent quadrant is not owned |

  Same-level neighbours share min-corner samples on the shared edge, so they are watertight without skirts.
- `coverage.rs` computes the masks wherever ownership changes (the same events that rewrite the owner bits). `slot_info` writes are already batched.
- **Both paths:**
  - direct: `collect_draws` adds the masked skirt ranges to the slot's opaque (or fading) draws;
  - GPU: `cull.wgsl` tests the bit for class 3 and puts the meshlet in the opaque or fade list like class 0.
- **Shadows** draw the same masked skirts (cracks would leak light lines).
- **Test:** `skirts_cover_every_level_change`, a brute-force oracle over ownership patterns. A crack check repeats 6a's `lod_border.vxs` with `expect paths_match`.
- **Acceptance:** `cam.lod_horizon.gpu` −5% or better. If it is not met, the change moves to `archive/` (logged) and §20 records the measurement.

---

## 9. Settings model, menu, persistence

### 9.1 Types (`settings.rs`, `user_settings.rs`)

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShadowQuality { Off, Low, #[default] High }

pub struct GraphicsSettings {           // + three fields
    /* ao, fancy_leaves, brightness, ambient, greedy, lod_levels, draw_path, */
    pub shadows: ShadowQuality,
    pub bloom: bool,                    // default true
    pub bloom_strength: f32,            // 0..=1, default 0.5
}

pub struct UserSettings {
    pub gfx: GraphicsSettings,
    pub render_distance: u32,           // MIN_RADIUS..=MAX_RADIUS, default 12
    pub fov_deg: u32,                   // 30..=110, default 70
    pub ui_scale: Option<u32>,          // None = auto
    pub vsync: bool,                    // default true
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub enum SettingKey { RenderDistance, Lod, Ao, Leaves, Shadows, Bloom, BloomStrength,
                      Brightness, Fov, UiScale, Vsync, DrawPath }

/// What a change needs (hand-rolled bit set, no crate).
pub struct Changes(u16);
impl Changes {
    pub const UNIFORM: Self;    // brightness, bloom strength/on (next frame)
    pub const REMESH: Self;     // ao, leaves → Session::set_graphics (background remesh)
    pub const RADIUS: Self;     // render distance → set_radius + reserve_quads_with_lod + fog follow
    pub const LOD: Self;        // lod levels → reserve + set_graphics (the F4 path, factored out)
    pub const SURFACE: Self;    // vsync → present_mode + surface.configure
    pub const SHADOWS: Self;    // quality → ShadowMaps reallocation (via set_environment)
    pub const PROJECTION: Self; // fov → camera.fov_y
    pub const UI_SCALE: Self;   // relayout
    pub const DRAW_PATH: Self;  // gpu_cull::resolve + set_draw_path
}
pub fn changes(old: &UserSettings, new: &UserSettings) -> Changes;
```

`greedy` and `ambient` stay debug and CLI only. They are never persisted and never in the menu.

### 9.2 File

- **Path** (`settings_path(env: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf>`; pure, so it is tested with a fake env):
  1. `VOXEN_CONFIG_DIR/settings.txt`, if set;
  2. macOS: `$HOME/Library/Application Support/voxen/settings.txt`;
  3. Linux and BSD: `$XDG_CONFIG_HOME/voxen/settings.txt` if absolute, else `$HOME/.config/voxen/settings.txt`;
  4. Windows: `%APPDATA%\voxen\settings.txt`.

  Not next to the binary: `cargo clean` wipes `target/`, and installs are read-only.
- **Format** (hand-parsed, `#` comments, `key = value`, unknown keys warned and ignored, a bad value warns and falls back to its default; the game always starts):

  ```
  # voxen settings, written by voxen 0.1.0
  version = 1
  render_distance = 12
  lod_levels = 3
  ao = on
  leaves = fancy
  shadows = high
  bloom = on
  bloom_strength = 0.50
  brightness = 0.50
  fov = 70
  ui_scale = auto
  vsync = on
  draw_path = auto
  ```

- **Versions:** `migrate(v, &mut BTreeMap<String, String>)` applies the v → v+1 steps in order (none yet; the hook is tested with a synthetic v0). A file from a **newer** version loads best-effort and is **never written back**, so an older build can't downgrade it.
- **Precedence:** defaults < file < CLI flags. `Overrides` records the keys a CLI flag set. On save, an overridden key keeps the file's value unless the user changed it in the menu during the session. So `--render-distance 4` once never becomes permanent.
- **Who touches it:**
  - Windowed play loads it at start, and saves it on Resume (menu close), Quit and `exiting()`.
  - `--script`, `--screenshot`, `--bench` and tests **never** read or write it unless given `--settings PATH`. A script with `--settings` saves on `menu close` like play does (the persistence gate). `--no-settings` disables it in play.
  - Writes use `save::atomic::write_atomic_with(path, bytes, FailPoint::None, Durability::Ordered)` (tmp, rename, `.bak`), on the main thread. It is a few hundred bytes at menu close, so it doesn't affect frames.

### 9.3 Menu (`ui/menu.rs`, pure)

```rust
pub enum Screen { Closed, Pause, Settings }
pub enum Nav { Up, Down, Left, Right, Activate, Back }
pub enum MenuEvent { Nav(Nav, /*coarse*/ bool), Pointer(i32, i32) /* virtual px */, Press, Release, Wheel(i32) }
pub enum MenuEffect { Resume, Quit, Changed(SettingKey) /* live, cheap */, Commit(SettingKey) /* apply costly */ }
pub struct MenuLimits { pub max_ui_scale: u32, pub gpu_path: bool, pub quit_label: &'static str }

pub struct Menu { screen: Screen, focus: usize, drag: Option<usize> }
impl Menu {
    pub fn open(&mut self);                                   // → Pause, focus 0
    pub fn handle(&mut self, ev: MenuEvent, s: &mut UserSettings, lim: &MenuLimits) -> Vec<MenuEffect>;
    pub fn layout(&self, vw: i32, vh: i32) -> Vec<Item>;      // Item { rect: IRect, widget: Widget }
    pub fn draw(&self, s: &UserSettings, lim: &MenuLimits, vw: i32, vh: i32, batch: &mut UiBatch);
}
pub enum Widget { Button(Action), Toggle(SettingKey), Cycle(SettingKey), Slider(SettingKey) }
```

**Layout** (virtual px, centred, fits 320 × 240):
- **Pause:** title "Game Menu" at y 40; three 200 × 20 buttons at a 24 px pitch: Back to Game, Settings..., Save and Quit (or "Quit" without `--world`).
- **Settings:** title "Settings" at y 12; two columns of 150 × 20 (gap 10) and 6 rows from y 36 at a 24 px pitch; "Done" 200 × 20 at y 196.

  | left | right |
  |---|---|
  | Render Distance: 12 | LOD Distance: 3 levels |
  | Shadows: High | Bloom: On |
  | Bloom Strength: 50% | Brightness: 50% |
  | FOV: 70 | UI Scale: Auto |
  | Smooth Lighting (AO): On | Leaves: Fancy |
  | VSync: On | Draw Path: Auto |

- Labels must fit in 146 px; a test checks every label at its longest value with `font::text_width`.

**Drawing:** a full-screen black rect at alpha 128 dims the world. Buttons are a 1 px border (white when focused, `Rgba(0,0,0,160)` otherwise) around a fill of `Rgba(64,64,64,200)` (focused `Rgba(96,96,128,220)`), with centred text and a shadow. A slider is a track plus an 8 × 20 handle at the value position. Drawn after the HUD; the HUD skips the crosshair, hotbar and held name while a menu is open.

**Keys:**
- Up/Down move the focus through the layout's reading order and wrap.
- Left/Right go to the neighbouring column; on a slider or cycle they step it. Shift makes slider steps coarse (render distance ±4, percentages ±10).
- Enter/Space activate.
- Esc is Back: Settings → Pause → Resume.
- Arrow repeats are allowed while the menu is open.

**Mouse:**
- Moving the pointer focuses the widget under it.
- Press on a button activates it. Press on a slider starts a drag; the value follows x, and `Changed` updates the label live.
- On Release, sliders whose key is costly (render distance, LOD, UI scale) emit `Commit`. Cheap keys emit `Changed` on every step. Keyboard steps emit both.
- The wheel steps a focused slider.

**Slider ranges:**

| setting | range |
|---|---|
| render distance | 4..=64 in steps of 1 |
| LOD | 0..=4 |
| bloom strength, brightness | 0..=100% in steps of 5 |
| FOV | 30..=110 in steps of 1 |
| UI scale | Auto, 1..=`max_ui_scale` |

Draw Path cycles Auto/Direct/GPU. GPU is shown as "GPU (unsupported)" and resolves to Direct when `!lim.gpu_path`.

### 9.4 App integration (`app.rs`)

- **Esc while playing** (menu closed): `menu.open()`, ungrab the mouse, `session.paused = true`.
- **`Focused(false)`:** the same (pause on focus loss).
- **While the menu is open:**
  - keyboard, mouse buttons, wheel and `CursorMoved` go to `Menu::handle`, and nothing reaches `Input`;
  - the pointer is `(phys − 0) / ui_scale` (the UI origin is the top left);
  - F-keys keep working (F3 shows the frame graph behind the menu).
- **Effects:**
  - `Resume`: close the menu, `paused = false`, save settings, and **grab on the button's release** (a press-grab could become a block break).
  - `Quit`: save settings, then `event_loop.exit()`, which goes through the world-save `exiting()` path.
  - `Changed`/`Commit`: compute `changes(old, new)` and dispatch per §9.1. FOV and brightness are live; render distance, LOD and UI scale are applied on commit.
- **Click on an ungrabbed window with the menu closed:** grab, as today.
- **Vsync:** set `config.present_mode` to `AutoVsync` or `AutoNoVsync` and call `surface.configure` between frames (no `SurfaceTexture` is held there). `VOXEN_VSYNC=0` still forces it off.
- **F-keys** (F4, F8-F10) edit the same `UserSettings`, so they persist too.
- **Startup:** `UserSettings::default()`, then the file (play only), then the CLI. The CLI's existing `--render-distance`, `--lod`, `--no-ao`, `--fast-leaves`, `--brightness`, `--ui-scale` and `--draw-path` are recorded in `Overrides`, plus the new `--shadows`, `--bloom`, `--bloom-strength`, `--fov` and `--vsync`.
- **Session pause** (`session.rs`): while `paused`, `Session::frame` does not advance the `FixedClock` (alpha holds, no ticks: player, day and water animation freeze). It still updates the stream view and ticks the streamer, so radius changes fill in. `Command`s are not accepted. Multiplayer later turns this into "menu open, no local input", with the server's sim running (§16).

### 9.5 CLI (all rendering modes unless noted)

| flag | values |
|---|---|
| `--shadows` | `off\|low\|high` |
| `--bloom` | `on\|off` |
| `--bloom-strength` | 0..=1 |
| `--fov` | 30..=110 |
| `--vsync` | `on\|off` (play only) |
| `--settings PATH` | play and `--script` |
| `--no-settings` | play |

Headless defaults equal play defaults (High, bloom on), so the screenshots show the real look. The bench sets each variant explicitly.

### 9.6 Script commands (`script.rs`, `headless::run_script`)

| command | effect |
|---|---|
| `menu open` / `menu close` | Esc in play / Resume; close saves to `--settings` if given |
| `menu key up\|down\|left\|right\|enter\|esc [shift]` | one `Nav` event |
| `menu click X Y` | `Pointer` + `Press` + `Release` at virtual px |
| `menu drag X1 Y1 X2 Y2` | press at 1, pointer to 2, release |
| `setting KEY VALUE` | direct set (file key names and values), then `changes` dispatch like play |
| `expect menu closed\|pause\|settings` | |
| `expect setting KEY VALUE` | |
| `expect matches PATH [levels N] [pixels M]` | re-renders the current view and compares it with an earlier shot of this run (default 0/0); for invariants such as caves unchanged by shadows |

`shot` renders the menu when it is open. The headless renderer has no surface, so `vsync` is recorded and checked but does nothing.

---

## 10. Threading model and determinism

| Thread | New work |
|---|---|
| frame (main) | cascade fits (f64, µs), cascade `collect_draws` (direct path) or `CullView::prepare` (GPU), shadow/post recording, menu, settings file write at menu close |
| workers, `voxen-sync-mesh-*`, `voxen-io` | none (the LOD mesher emits skirt ranges) |

Determinism:
- **The shadow map** is a max over depths, so it doesn't depend on draw order: the direct and GPU paths give identical maps for identical lists.
- **The cascade fit** depends only on the camera pose, fov, aspect, R and the quantised sun. Headless time is paused at noon.
- **Bloom and the tonemap** are pure functions of the HDR image. The dither is a fixed screen pattern.
- **The ripple** depends on the world pixel and the sim tick.
- **Gates:** byte-identical repeated `--screenshot` and script shots on the direct path (with `until_stable`), including `VOXEN_WORKERS=1`, remain gates. `expect paths_match` gets shadows on in its scenes.

---

## 11. Rejected alternatives

- **Hardware depth bias / slope-scaled bias.** Back-face casting plus the two receiver offsets leaves nothing to bias. wgpu forbids bias on line topologies anyway (irrelevant here). Kept at 0.
- **Front-face casting with normal-offset bias** (the usual approach). Acne and peter-panning trade off; voxels give us a free one-block margin.
- **Depth32Float maps.** 2× memory and bandwidth for precision the pancaked slab doesn't need.
- **`unclipped_depth` (`DEPTH_CLIP_CONTROL`) for pancaking.** Not on every backend; the vertex clamp is equivalent for depth-only output.
- **Moon shadows.** Nearly invisible at k ≈ 0.08, at full cost.
- **Variance / moment shadow maps, PCSS.** Soft blurry edges fight the pixel-art look, and light bleeding shows on voxel geometry.
- **A single distorted shadow map.** Needs matching distortion everywhere and can't reuse the box cull or the stable snapping.
- **Rendering every cascade at half rate (stagger).** The key-based cache already skips unchanged cascades. Staggering would lag shadows by a frame while moving.
- **Compute-shader bloom.** Render passes are cheaper on Apple TBDR.
- **A fixed-size bloom mip 0 (Bevy's 512 cap).** At a non-2× first step the 13-tap pattern skips source texels (fireflies).
- **Settings via serde/toml or the `dirs` crate.** A dozen keys and three env vars don't justify the dependencies.
- **Saving settings on every change.** Disk writes during a slider drag; saving on close is enough.

---

## 12. Risks and decisions under watch

| Risk | Watch | Fallback |
|---|---|---|
| Shadow GPU cost (High) over budget | `cam.*.shadow_gpu`, `fly*.shadow_gpu` (§14.4) | default Low; High only at R ≤ 16; stagger the last cascade |
| Light leak at wall bases or chunk/LOD seams | `shadow_noon.vxs` close-ups | normal offset 1.5 texels; skirts in shadows already on |
| Acne on back faces in the wrap band | `shadow_sunset.vxs` | wrap band −0.1..0.1 |
| Noon look changes too much (−Z sides) | A/B shots, sides' sRGB | `SUN_SHARE` 0.3 |
| Tonemap darkens the sky or snow noticeably | `neutral` max delta on the noon keyframes; snowy pose | compression start 0.85 |
| Bloom too strong by day | `shadow_noon` vs `bloom_night` shots | threshold 1.5 |
| Shimmer of shadow edges while moving | a fly-through sequence of shots (`hold forward` + `shot` every 2 ticks) diffed for crawling edges | pixel lock on all cascades (already) |
| Cascade cache misses the edit | `shadow_edit.vxs` (edit, then `shot` in the same tick) | key on world epoch |
| Settings file breaks headless determinism | headless never reads it without `--settings` (test) | — |

---

## 13. Compatibility with later phases

- **Phase 5c water flow:** flowing water faces still have axis normals and are translucent (water casts nothing, receives through `fs_water`). The flow bits in w2 don't touch shadows.
- **SSR / refraction:** they read the HDR target. They will need the world depth stored (`StoreOp::Store` instead of `Discard`) and a copy of HDR before the water pass. The pass order leaves room for that between the world and bloom passes.
- **Mobs, items, players (moving casters):** another depth pipeline in the shadow passes, plus each entity's AABB invalidating the cascade cache (`content_version` per cascade box instead of global). Entities render into HDR with `lit()`.
- **Multiplayer:** settings are client-side. `Session::paused` becomes "menu open" (local input off) while the server keeps ticking. Shadows are view-dependent only.
- **More emitters (torches, lava):** set `FLAG_EMISSIVE` at mesh time; nothing else changes. A per-block gain would need w1 bits (18-29 are taken by water depth only on water quads, so solid emitters can use them later).
- **A second translucent block (glass):** casts nothing by default (translucent). Tinted shadows would need a colour shadow map; deferred.

---

## 14. Test plan

### 14.1 Unit tests (pure, `cargo test`)

`shadow.rs`:
- `splits_practical_scheme` (values for D = 336 and 160, monotonic, last = D);
- `sphere_contains_slice` (brute force: the 8 slice corners and the eye are inside for fov 30-110 and aspects 4:3-21:9);
- `light_basis_never_rolls` (u is constant over a day; r, u, s orthonormal);
- `quantise_sun_steps` (0.25° grid, idempotent, paused ⇒ constant);
- `snapping_is_texel_stable` (a fixed world point's texel phase is unchanged under sub-texel camera moves and under rotations; also at ±1e6);
- `slab_bounds` (every point of the prism with y ∈ [0, 256] has z_ndc ≥ 0 or is pancaked; the receiver sphere is inside [0, 1]; slab ≤ 2,154 blocks);
- `cascade_planes_match_matrix` (the CPU planes agree with the matrix on random points);
- `light_face_mask` (exhaustive against the normals);
- `sun_share_curve`;
- `receiver_offsets` (a back face's offset stays inside its own block; the normal offset is one texel).

`atmosphere`:
- `light_mult(.., vis = 1)` and `k = 0` equal the 6a function bit for bit (old body kept as the test oracle);
- sky 0 ⇒ independent of `vis` (caves);
- shadowed/lit ratio at noon = 0.6 in the perceptual sky term.

`hdr.rs`:
- `neutral_identity_below_start`, `neutral_monotonic_bounded`, `neutral_hue`;
- noon keyframe colours (sky horizon and zenith, snow albedo) max delta ≤ 6 sRGB levels (the value is recorded);
- `soft_threshold_continuous` (C¹ at the knee ends), `karis_weight`;
- `bloom_levels(720) = 6`, `bloom_levels(1080) = 7`, `bloom_levels(8) = 1`, all mips ≥ 8 px tall.

WGSL mirrors (parse the source, like the existing tests):
- `Camera` (336 B), `Shadow`, `Post` and `CullParams` field orders;
- `EMISSIVE_GAIN`, `SUN_GAIN`, `MOON_GAIN`, `SUN_SHARE`, the tonemap constants and the threshold equal the Rust constants;
- naga validation of `shader.wgsl` (new entry points) and `post.wgsl`.

Cull: `meshlet_list` with `FaceCull::Light` and the skirt class (exhaustive over face × mask × class); `FaceCull::Light` in `collect_draws` matches.

LOD: `skirts_cover_every_level_change` (oracle); skirt ranges partition the old skirt quads exactly (multiset equality with the 6a mesher output).

`texture::ripple_noise`: no 16-px period, mean ≈ 1, continuous across 0, deterministic.

`user_settings`: round trip; garbage lines; unknown keys; bad values → defaults; newer version loads and `save` refuses; migrate hook; precedence and the override mask; `settings_path` per OS with a fake env (including `VOXEN_CONFIG_DIR`); `changes()` table.

`ui/menu`:
- every rect fits 320 × 240 and none overlap;
- labels fit at their longest values;
- keyboard focus reaches every widget;
- slider clamps and steps;
- "Esc Esc" from Settings gives `Resume`;
- a click on each rect activates exactly that widget;
- a drag gives `Changed` while moving and `Commit` on release;
- UI scale clamps to `max_ui_scale`;
- the GPU draw path is unavailable when unsupported.

`script`: parser tests for every new command.

`session`: paused ⇒ no ticks and day time unchanged, while the streamer still schedules.

### 14.2 Visual checks (headless, release, read every PNG; direct path unless noted)

1. Noon `--poses` (spawn, coast, mountain, snowy, desert, forest, cave, underwater, far_pos, far_neg) with shadows high, low and off, against the 6a binary's shots.
   - Off plus bloom off: identical to 6a within the dither (±1 level) except the sky/snow shoulder.
   - High: tree shadows, cliff shadows, no acne, no leaks at wall bases, crisp stepped edges.
2. Sunset (18:00 − 30 min) mountain and forest: long shadows, cascade seams invisible, LOD mountains shading the near ring.
3. Shimmer: the same view at camera offsets of 0.01, 0.1 and 0.5 block and rotations of 0.5° and 5°. A shadow edge's world position doesn't move (diff only where the view moved).
4. far_pos and far_neg (±1e6) with shadows: identical character to spawn.
5. Midnight: glowstone and lamp builds with bloom on and off. The sun at noon looking up: the disc blooms and the sky doesn't wash out.
6. Underwater looking up at the surface: no repeating per-block stamp. Compare with 6a.
7. GPU path (`--draw-path gpu`) for 1, 2 and 5: within `paths_match` tolerance.
8. The menu at 1280 × 720 and 1920 × 1080: Pause, Settings, focused widgets, a slider drag mid-value.

### 14.3 Gate scripts (`scripts/`, run from the scratchpad)

| script | does |
|---|---|
| `shadow_noon.vxs` | builds a pillar, a wall, an overhang and a tree on flat ground; shots at noon (high, low, off); a close-up at the wall base; `expect paths_match` |
| `shadow_sunset.vxs` | the same build at 17:40; long shadows across chunk borders and the LOD ring; `paths_match` |
| `shadow_quality.vxs` | `setting shadows` off → low → high on one view, shot each |
| `shadow_cave.vxs` | cave room lit by glowstone: shot with shadows off, `setting shadows high`, then `expect matches <off shot>` (0 pixels, sky light 0 ⇒ unchanged) |
| `shadow_edit.vxs` | places a block above flat ground and shoots in the same tick; `expect matches` against a shot of the same scene built with `fill` before streaming (the shadow is there in the next frame) |
| `bloom_night.vxs` | glowstone and lamp at midnight with bloom on, off and strength 100% |
| `menu.vxs` | `menu open` (shot), `menu key down`, `enter` (Settings, shot), right × 3 on Shadows, `expect setting shadows low`, `menu drag` on Render Distance, `expect setting render_distance N`, `menu key esc` ×2, `expect menu closed` |
| `menu_persist_a.vxs` / `_b.vxs` | run with `--settings <scratch>/settings.txt`: a sets values through the menu and closes it; b (a second process) does `expect setting ...` for each |
| `water_ripples.vxs` | underwater at the coast looking up, two ticks apart |

All 34 existing gates must pass. Their shots legitimately change (HDR dither, shadows, bloom). Each is compared with the 6a binary's shot, and every difference is explained in §20 (shadows, sun bloom, the sky shoulder, ripples).

### 14.4 Bench acceptance (release, M5 Pro, 1080p, R 12, LOD 3; A/B against the 6a binary in the same session)

| key | target |
|---|---|
| `cam.{spawn,horizon,down,forest,lod_horizon}.shadow_gpu` (High, hot) | ≤ 1.0 ms *estimate 0.4-0.9* |
| same, Low | ≤ 0.35 ms |
| `cam.*.bloom_gpu` | ≤ 0.15 ms |
| `cam.*.tonemap_gpu` | ≤ 0.10 ms |
| `cam.*.gpu` (world pass) with shadows vs 6a | ≤ 1.15× (receiver lookups) |
| `cam.*.total_gpu` (High + bloom) | ≤ 2.2× 6a's `cam.*.gpu` |
| `cam.night_spawn.shadow_gpu` | 0 (skipped) |
| `fly{50,200,600}.frame_cpu` p99 / avg | within the 6a same-session noise (±0.3 ms p99, avg ≤ +0.15 ms) |
| `fly*.total_gpu` avg (paced) | ≤ 8 ms (half the 60 Hz budget) |
| `fly*.shadow.cascades_per_frame` | reported (cache efficiency) |
| `r24.*` shadow and post | reported; High at R 24 ≤ 1.5 ms hot |
| `mem.shadow_bytes` / `mem.post_bytes` | 32 MiB (High) / ≤ 30 MiB at 1080p |
| `cam.lod_horizon.gpu` with skirt masks | ≤ 0.95× 6a |

If High misses its shadow target, the default becomes Low and High stays a choice. That decision and its numbers go in §20.

---

## 15. Bench additions (`bench.rs`; `key: value` and `BENCH_JSON`)

- **Per camera** (existing set plus `night_spawn` and `noon_up` (looking at the sun)), on both paths:
  - `cam.X.shadow_gpu`, `cam.X.shadow_gpu.c{0..3}` (timestamp pairs per cascade in the bench only);
  - `cam.X.shadow_quads.c{k}` (direct lists), `cam.X.shadow_cull_ms` (CPU, direct), `cam.X.shadow_meshlets_visible.c{k}` (GPU);
  - `cam.X.bloom_gpu`, `cam.X.tonemap_gpu`, `cam.X.total_gpu`.
- **Quality sweep at `spawn` and `lod_horizon`:**
  - `cam.X.shadows_{off,low,high}.{shadow_gpu,gpu,total_gpu}`;
  - `cam.X.bloom_off.total_gpu`.
- **Fly-throughs:**
  - `fly*.{shadow_gpu,post_gpu,total_gpu}` avg/p99;
  - `fly*.shadow.cascades_per_frame` avg;
  - `fly*.shadow.prepare_ms` (CPU: fits and cull prep).
- **Memory:** `mem.shadow_bytes`, `mem.post_bytes`.
- **LOD:** `lod.skirt_quads`, `lod.skirt_quads_drawn` (at `lod_horizon`).
- **Header:** `features: rg11b10_renderable=… shadow_format=Depth16Unorm hdr=Rgba16Float`.

---

## 16. Implementation checklist (in order; tests with each step; `cargo test`, clippy `-D warnings`, fmt clean at every step)

1. **Settings model:**
   - `ShadowQuality` and the three new `GraphicsSettings` fields;
   - `user_settings.rs` (types, `changes`, parse, serialise, migrate, path, overrides) with tests;
   - CLI flags and script `setting` / `expect setting` (no render effect yet).
2. **HDR:**
   - `hdr.rs` and `post.rs`/`post.wgsl` (tonemap only, bloom off);
   - world pipelines on `HDR_FORMAT`;
   - the dither moved out of `fs_sky`;
   - `Renderer::render` takes the output view; app, headless and bench updated.

   Visual check 1 (Off-equivalent): the noon poses against 6a must be ±1 level outside the shoulder.
3. **Emitters and the sun:**
   - the `face` varying with the emissive bit, `EMISSIVE_GAIN`, `SUN_GAIN`/`MOON_GAIN`, `Camera.hdr`;
   - the bloom chain (`Rg11b10Ufloat` feature request) and its toggle and strength.

   `bloom_night.vxs`; tune `BLOOM_MAX`, the strength and the gains.
4. **Timers:** `PassTimers` (8 queries) in app, bench and frame_log. Bench `cam.*.bloom_gpu/tonemap_gpu/total_gpu`.
5. **Shadow maths:** `shadow.rs` pure with all §14.1 tests.
6. **Shadow maps on the direct path:**
   - `shadow_pass.rs`, group 3 with the Off dummy, `vs_shadow`/`fs_shadow_cutout`;
   - `quad_corner` factored out of `vertex()`;
   - `FaceCull::Light` in `frustum.rs` and `collect_draws`;
   - receivers (`sun_vis`, `light_mult(.., vis)`), `sun_share`.

   Gates `shadow_noon`, `shadow_cave`, `shadow_quality`; visual checks 1-4. Tune `SUN_SHARE`, the wrap band and the offsets.
7. **GPU path cascades:** cull face mode 2 and its CPU mirror, cascade `CullView`s, meshlet shadow pipelines. `paths_match` with shadows; visual check 7.
8. **Cache:** `content_version`, `CascadeKey`, `VOXEN_SHADOW_CACHE`. `shadow_edit.vxs`. Shadow bench keys; quality defaults decided by §14.4.
9. **Ripples:** `fs_water`, `Camera.hdr.w` drift, the CPU mirror and tests. `water_ripples.vxs`; visual check 6.
10. **Menu and persistence in play:**
    - `ui/menu.rs` with tests;
    - HUD hiding and the F3 lines;
    - `Session::paused`;
    - app input routing, `Changes` dispatch (radius and LOD paths factored out of the key handlers), vsync reconfigure, settings load and save;
    - script `menu` commands and `expect menu`, `expect matches`, `--settings` for scripts.

    Gates `menu.vxs` and `menu_persist_a/b.vxs`; visual check 8.
11. **LOD skirt masks** (§8): mesher ranges, coverage masks, both paths, oracle test. Bench A/B: keep it if `cam.lod_horizon.gpu` ≤ 0.95×, else archive it with the numbers.
12. **Full run:**
    - all gate scripts (34 old + 10 new), every shot inspected and compared with 6a;
    - the bench A/B vs 6a at R 12 and R 24, with quality sweeps;
    - determinism (5 runs of spawn/mountain, `VOXEN_WORKERS=1`).

    Fill §20.
13. **Docs:**
    - AGENTS.md (§17);
    - README: controls (Esc menu, the menu, settings file location, new flags);
    - notes.md: decisions, roadmap complete through Phase 6, a bench section, the session log, a "what next" list;
    - the Phase 2 doc's quad table (w1 bit 17 now read by the shader).

    Windowed checks (vsync toggle, focus-loss pause, mouse grab on Resume, frame timing with shadows) are **deferred to Dev**: agents never open the window.

---

## 17. AGENTS.md updates (step 13)

- **Layout table:** `src/shadow.rs`, `src/shadow_pass.rs`, `src/hdr.rs`, `src/post.rs`, `src/post.wgsl`, `src/user_settings.rs`, `src/ui/menu.rs`, this doc. The wgpu file list gains `shadow_pass.rs` and `post.rs`.
- **Commands:**
  - the new flags;
  - the menu (Esc), the settings file and its paths, and the rule that headless never reads it without `--settings`;
  - the new script commands;
  - the bench key groups;
  - the frame-log CSV columns.
- **Pass order** (replaces the current line): culls → shadow cascades (depth only) → world pass into `Rgba16Float` (opaque → fade → cutout → LOD water → sky → water → outline) → bloom down/up → tonemap to the sRGB view → UI on the gamma view.
- **HDR conventions:**
  - world shaders output linear HDR and never encode sRGB;
  - only emissive faces (×3), the sun (×8) and the moon (×1.5) exceed 1;
  - the tonemap is Neutral, shoulder only, start 0.8, with a fixed exposure of 1;
  - the dither lives only in the tonemap;
  - brightness and the night grade stay in `lit()`.
- **Shadow conventions:**
  - back faces cast (`cull_mode Front`), with no depth bias;
  - 1 = nearest the sun, clear 0, `Greater`; the sampler `GreaterEqual`;
  - `Depth16Unorm`, with casters pancaked in the vertex shader;
  - cascades are fitted and snapped in f64 relative to `cam_block`; the light basis is fixed to the sun path axis; the sun is quantised to 0.25°;
  - receiver offsets: the normal by one texel, back faces 0.5 block sunward;
  - the light split touches only the sky term; k = 0 at night and when Off (terrain lighting bit-identical to 6a);
  - pixel lock at 1/16;
  - the cache is keyed on the matrix and `ChunkStore::content_version`;
  - water never casts.
- **Bind groups:** world pipelines use 0 (view), 1 (geometry), 2 (textures) and 3 (shadow). Group 3 is always bound (Off = dummy).
- **Camera uniform 336 B** (`hdr` vec4).
- **Settings:** `UserSettings` precedence and the override mask; agents never write the real settings path.

---

## 18. Resolved differences from the research reports

- **Report 1 (shadows):**
  - adopted: back-face casting, the light split without a mesher change, the reversed-Z convention, Depth16, sphere-fit cascades with f64 snapping, a fixed light basis, sun quantisation, pixel lock, PCF 1/4 taps, LOD as casters, and caching;
  - changed:
    - casting is selected by the rasteriser (`cull_mode Front`) and only coarsely by the cull, so `FACE_ANY` cutout meshlets cast correctly too;
    - back-facing receivers use a 0.5-block sunward offset instead of skipping the lookup (`vis = 0`), so a face in the wrap band under an overhang is still shadowed;
    - k = 0.4 (report 0.30-0.35), faded in at 1.7-8.6° (report: off below about 6°), keeping long sunset shadows;
    - no moon shadows;
    - the near plane is clamped to `C·s + r + 1024` with vertex pancaking instead of the full world top, which bounds Depth16 error at low sun;
    - D at High is `min(full fog end, 512)` instead of a fixed 384.
- **Report 2 (HDR):**
  - adopted: `Rgba16Float`, Neutral without the toe, exposure 1, emissive and sun gains, the 13-tap/Karis/soft-threshold chain, `Rg11b10Ufloat` for bloom, tent upsample, brightness and night grade kept in `lit()`;
  - changed:
    - compression start 0.8 instead of 0.76 (without the toe, 0.8 is the curve's natural knee, and more of the sky stays exact);
    - the tonemap writes the sRGB view with an exact OETF/EOTF round trip for the dither, so it doesn't depend on gamma-view support;
    - the bloom mip 0 is half resolution with levels while ≥ 8 px instead of a 512-px cap (keeps every step 2×, no fireflies).
- **Report 3 (menu, settings, ripples):**
  - adopted: the pure menu state machine with a shared layout, Esc and focus-loss pause, grab on release, sim freeze with streaming on, the `Changes` dispatch, commit-on-release for costly sliders, hand-rolled config paths, `key = value` v1 with migration and no downgrade, CLI override masks, headless never touching the file, script menu commands;
  - changed:
    - ripples are fully procedural on the pixel grid (crest plus patch layers) instead of only modulating the tile stamp, which would have kept the per-block fine pattern;
    - `--settings` also enables persistence gates for scripts.

---

## 19. Requirement trace

| Req | Where |
|---|---|
| 1 shadows: cascades, culling, stability, LOD, sun/moon, light split, cutout, filtering, bias, toggle, determinism | §3, §10, §14 |
| 2 HDR + tonemap, exposure, UI after, emitters and sun > 1 | §4, §6 |
| 3 bloom: dual filter, Karis, threshold, toggle | §5 |
| 4 settings menu, options, persistence, CLI override, script command | §9 |
| 5 ripples, LOD cost, fly frame_cpu | §7, §8, §14.4 |
| 6 performance measurements and budgets | §14.4, §15 |
| 7 no regressions | §10, §14.2-14.3 |
| 8 docs and gate scripts | §14.3, §16 step 13, §17 |

---

## 20. Implementation notes and deviations

Implemented 2026-10-15. Logs in the session scratchpad `phase6b/impl/bench/` (`final2_6b_r12.txt`, `final2_6b_r24.txt`, `final2_6a_r12.txt`, `final_6a_r24.txt`: the 6a binary in the same session), gate shots in `phase6b/impl/gates_final/`.

### 20.1 Final constants

| constant | design | final | why |
|---|---|---|---|
| `SUN_SHARE` | 0.4 | 0.4 | shadows read clearly at noon without darkening the −Z sides too much (0.6× of the perceptual sky term, ≈ 0.59× linear after the brightness lift) |
| wrap band, offsets | ±0.2; 1 texel / 0.5 block | same | no acne or leaks in `shadow_noon` close-ups (wall base, pillar, overhang) |
| `EMISSIVE_GAIN` | 3.0 | **2.0** | at 3 the whole glowstone face rolled off to near-white and its pixel pattern washed out; at 2 its darker texels stay in the identity range and the brightest reach ≈ 1.9 |
| `SUN_GAIN` | 8.0 | **1.6** (4.0 before round 1) | 8 bloomed the noon sky into a large white blot (`bloom_noon_sun`); 4 still blew the disc's rings into a white square at sunrise (§20.6) |
| `BLOOM_MAX` | 1.0 | **14.0** (10.0 before round 1) | 1.0 was invisible: `strength · BLOOM_MAX / levels` with levels 5-7 left ~0.1; 14 keeps the night glow with the raised knee |
| bloom threshold / knee | T 1.0, K 0.5 | **T 1.2, K 0.2** (round 1) | nothing at or below 1 blooms: the knee from 0.5 let the noon sky in (§20.6) |
| sky soft limit | none | **`sky_limit`** above 0.85, toward 1 (round 1) | the sunset glow went above 1 and bloomed into a dome |
| bloom format | `Rg11b10Ufloat` if renderable | **`Rgba16Float`** (round 2) | the chain became one compute pass (§20.7) and `Rg11b10Ufloat` has no storage binding; the compute chain costs less GPU time than the fragment one did anyway (`bloom_gpu` 0.08-0.11 ms vs 0.21-0.42) |
| bloom levels | while ≥ 8 px, ≤ 8 | **≤ 5** | each level costs two render passes of frame-thread time (see 20.3); 5 levels still give a glow of about a block at 10 blocks |
| last upsample | `fs_up` into mip 0 | **in the tonemap** (4 bilinear taps half a mip-1 texel apart) | one pass fewer |
| tonemap knee `TONEMAP_START` | 0.8 | **0.85** (the §12 fallback) | at 0.8 the noon sky's blue and sunlit snow moved by up to 10 sRGB levels; at 0.85 ≤ 5 (unit test) and the poses with shadows and bloom off differ from 6a by ≤ 3 levels (spawn, desert), ≤ 5 (mountain), ≤ 7 (snowy, its brightest snow pixels); caves ≤ 1 |
| ripple | `step(0.64, 0.6 n1 + 0.4 n2)`, cells 6/11 | **contour lines**: the nearer pixel of each 0.5 crossing between 4-neighbours with slope ≥ `RIPPLE_MIN_SLOPE` 0.008 (round 1; first `|m − 0.5| < 0.04`, which filled flat areas into blobs), cells 7/13, crest +0.35, `RIPPLE_CREST_MEAN` 0.10 | the threshold version drew blotches; contour lines read as caustic ripples (`water_ripples_a/b`), still without a period |

### 20.2 Deviations

- **Cascade z-far snapped to 8 blocks** (`shadow::Z_STEP`) and the **cache key is the world-space snapped fit** (texel indices, z-far, z-near bits, radius, sun step, resolution) plus the draw path and `ChunkStore::content_version`, not the matrix bytes: the camera-relative matrix changes whenever the eye crosses a block boundary, while the map's contents depend only on the world-space fit.
- **Scripts use the cascade cache** like play (screenshots and the bench's static cameras render every cascade): `shadow_edit.vxs` then actually tests invalidation (an edit; a small move that re-renders only cascades 0-1 and leaves 2-3 cached, then `expect matches` back at the pose: 0 pixels differ).
- **No `quad_corner` refactor**: the casters call the existing `vertex()` through the cascade's own camera uniform (its matrix; `lod.y = 0`, `lod.w` = half a texel of T-junction epsilon) and pancake the result.
- **WGSL reserved words**: the `Shadow` uniform's last field is `pcf` (`filter` is reserved), the ripple's broad layer `broad` (`patch` is reserved).
- **One compute pass** records the camera's cull and every re-rendered cascade's cull.
- **Release builds turn off wgpu's indirect-call validation** (`renderer::instance_flags`): it injects a compute pass per `draw_indexed_indirect` (16 per frame on the GPU path with shadows) and was sampled at ~8% of the frame thread; the arguments come from our own cull shader (fixed index count, instance counts bounded by the list stride). `WGPU_VALIDATION_INDIRECT_CALL=1` re-enables it.
- **Shadow atlas tried and archived**: all cascades as tiles of one `Depth16` atlas rendered in one pass with viewports (and a depth-0 tile clear for partial re-renders) saved ~0.3 ms of paced frame-thread time, but cost 5-10% GPU throughput (world pass 0.21 → 0.28 ms at spawn, and slower post timings; neither the tap ALU nor the atlas shape explained it). GPU time is the binding side in the paced fly-throughs, so the per-layer array stays (archive/README.md).
- **Bench**: the shadow group is timed as a whole (first cascade's begin, last one's end); per-cascade timestamps (`shadow_gpu.c{k}`) and `shadow_meshlets_visible.c{k}` are not reported. A pass group that doesn't run gets an empty timed pass (≈ 0.005 ms) so every timestamp pair is always written.
- **Menu**: Up/Down move in reading order and Left/Right always step the focused value (the design also had Left/Right move between columns); W/A/S/D work like the arrows. Labels: "Smooth Lighting: On" and "Draw Path: GPU (n/a)" (the design's longer labels exceed 146 px). Pause on focus loss only when the mouse was grabbed (a window that was never played doesn't pop a menu). The F-keys and `-`/`=` edit the same `UserSettings`, so they persist; `expect matches` compares with any PNG path (an earlier shot of the run).
- **`ShadowConfig` distance** is clamped to at least 32 blocks (tiny render distances).
- **LOD skirt masks (§8) not implemented**: deferred with cave culling (the remaining LOD levers); `cam.lod_horizon.gpu` is 0.72 ms vs 6a 0.69 ms (same session).

### 20.3 Measurements (release, Apple M5 Pro, 1920×1080, R 12, LOD 3, same session as the 6a binary)

Hot static cameras (latency mode), High shadows + bloom, direct path. **Caveat (round 1, §20.6):** the per-pass intervals overlap on Apple's tile-based GPU and `total_gpu` was then their sum, which overcounted (it exceeded the frame's wall time); the bloom/tonemap verdicts below rest on those intervals. `total_gpu` is now the frame's GPU span; compare passes by throughput deltas.

| camera | world `gpu` (6a) | `shadow_gpu` | `bloom_gpu` | `tonemap_gpu` | `total_gpu` |
|---|---|---|---|---|---|
| spawn | 0.221 (0.149) | 0.267 | 0.246 | 0.256 | 0.99 |
| horizon | 0.208 (0.171) | 0.261 | 0.248 | 0.253 | 0.97 |
| down | 0.549 (0.356) | 0.422 | 0.422 | 0.404 | 1.80 |
| cave | 0.162 (0.090) | 0.267 | 0.210 | 0.231 | 0.87 |
| forest | 0.313 (0.211) | 0.487 | 0.305 | 0.310 | 1.41 |
| lod_horizon | 0.721 (0.687) | 0.601 (GPU path 0.449) | 0.316 | 0.327 | 1.97 |
| night_spawn | 0.267 (0.256) | 0.007 (skipped) | 0.297 | 0.307 | 0.88 |
| noon_up | 0.136 | 0.378 | 0.213 | 0.233 | 0.96 |

Quality sweep (`total_gpu`): spawn off/low/high 0.50/0.82/1.00 ms (shadow pass 0.006/0.18/0.28), bloom off 0.66; lod_horizon 1.22/1.51/1.97 (shadow 0.005/0.20/0.60), bloom off 1.60. Memory: shadows 32 MiB (High), 4 MiB (Low); HDR target + bloom chain 18.5 MiB at 1080p.

Against §14.4:
- `shadow_gpu` High ≤ 1.0 ms: met everywhere (max 0.60, R 24 `lod_horizon` 1.26 ≤ 1.5). Low ≤ 0.35: met (0.18-0.20). **High stays the default.**
- `bloom_gpu` ≤ 0.15 and `tonemap_gpu` ≤ 0.10: **missed** (0.21-0.42 and 0.23-0.40; round 2: the compute chain meets the bloom target at 0.08-0.11, §20.7). Both read the full 1080p `Rgba16Float` target (16.6 MB): they are bandwidth-bound; the targets assumed compute-light passes. Levers: `Rg11b10Ufloat` HDR (rejected for sky banding), a quarter-resolution first bloom step (rejected for fireflies), merging the tonemap into the last bloom pass on hardware with programmable blending.
- world `gpu` ≤ 1.15× 6a: **missed at near cameras** (spawn 1.48×, down 1.54×, cave 1.8×, forest 1.48×; lod_horizon 1.05×): the receivers' 4-tap PCF lookups, cascade selection and the HDR target's double write bandwidth. Absolute cost +0.07-0.19 ms hot.
- `total_gpu` ≤ 2.2× 6a: **missed** in ratio (spawn 6.6×) because the post passes are a fixed ~0.5 ms at 1080p, but absolute totals are 0.9-2.0 ms hot.
- night `shadow_gpu` = 0: met (empty timed pass 0.007).
- Fly-throughs (paced 60 Hz, GPU path, shadow cache on): `total_gpu` avg 6.4 / 7.7 / 9.1 ms (fly50/200/600; target ≤ 8: fly600 misses), of which world 2.8-3.9, shadows 1.0-1.6, post 2.6-3.6 (paced clocks inflate the hot figures 5-10×). `shadow.cascades_per_frame` 4.0: while flying the cache never hits (the camera moves every cascade and streaming bumps the global content version every frame); standing still or building it is ~0. 0 hole frames.
- **`frame_cpu` missed**: avg 1.50 / 1.78 / 1.76 ms vs 6a 0.85 / 1.12 / 1.36 (+0.4-0.65 ms), p99 2.3 / 3.1 / 4.1 vs 1.6 / 2.1 / 2.3. The cost is render-pass encoding in wgpu (sampled: `encode_render_pass` and per-pass begin/end), not our CPU code (`shadow.prepare_ms` 0.01 ms on the GPU path): 4 shadow passes, 5 bloom down + 3 up passes, the tonemap. First measurements were +1.1-1.4 ms; merging the culls into one compute pass, capping bloom at 5 levels, folding the last upsample into the tonemap and dropping indirect validation brought it here. Levers: layered (multiview) shadow rendering, a one-dispatch compute bloom chain, updating cascades 2-3 every 2nd-4th frame (per-cascade content versions would not help: at 50 b/s the eye moves 0.83 blocks a frame, more than cascade 3's 0.47-block texel, so its key changes every frame anyway; §20.6), skipping bloom when nothing exceeds the threshold (needs a GPU-side signal).
- R 24: spawn total 0.94 ms; `lod_horizon` world 1.44, shadow 1.26, total 3.49 ms; fly `frame_cpu` 1.82 / 2.15 / 2.28 vs 6a 1.17 / 1.60 / 1.88.
- Static `cpu_record` 0.22-0.32 ms (6a 0.04-0.09): the same per-pass cost.

### 20.4 Visual checks

- Noon poses (`--shadows off --bloom off` vs the 6a binary): terrain within ±1 level (dither) except the shoulder pixels listed in 20.1; caves 0 pixels beyond 1.
- With shadows: tree, wall, pillar and overhang shadows crisp and stepped on the 1/16 grid, attached at the base, no acne (`shadow_noon_*`); long sunset shadows across chunks with no visible cascade seam (`shadow_sunset_*`); ±1e6 poses look like spawn; leaves cast dappled shadows only where holes line up (a 3-layer canopy is nearly solid).
- GPU path vs direct with shadows: 0 pixels > 2 levels (forest 17:30) and `expect paths_match` passes in every gate.
- Determinism: spawn and mountain 5 runs + `VOXEN_WORKERS=1`, byte-identical; script shots identical across runs.
- Bloom: emitters glow at night (`bloom_night_on/full`), off is crisp, the noon sun blooms without washing out the sky. Night shots equal 6a except the emitters (×2 gain) and the dither.
- Underwater ripples: contour lines without a per-block stamp (`water_ripples_a/b`, `water_noon_up`).
- Menu: pause and settings screens at 1280×720 (`menu_*`); persistence across processes (`menu_persist_a/b`).
- All 34 Phase 4-6a gates plus the 10 new ones pass (44). Their shots changed for the reasons above (shadows, HDR shoulder, dither moved to the tonemap, emitter gain, ripples).

### 20.5 Deferred to Dev (windowed)

Vsync toggle (surface reconfigure), pause on focus loss, grab on the Resume click's release, and frame timing with shadows (`--autopilot --log-frame-times`, now with `shadow_gpu_ms`/`post_gpu_ms`).

### 20.6 Review round 1 fixes (2026-10-15)

- **Indirect sky light darkened twice** (a room lit through a shaft, sky 7-14, rendered ~35% darker than shadows Off). The sky term is now `mix(min(b, 1 − k), b, vis)` with `b = bright(sky)` (shader `sky_term`, `atmosphere::sky_term`): a shadow takes open sky (b = 1) down to `1 − k` as before but never darkens below that, and levels already at or below it (sky ≤ 12 at noon) are untouched. The reviewer's shaft room: mean sRGB 46.0 (Off) vs 45.7 (High), was 30.2. Tree shadows on sky-13/14 ground now have the same darkness as open-ground shadows.
- **Receivers skip the lookups exactly** where `vis` can't matter (`needs_sun`: `bright(sky) ≤ 1 − k`; caves, roofs): cave world pass 0.156 → 0.099 ms (6a 0.09), throughput 0.527 → 0.458 ms; output unchanged.
- **Shadows faded by horizontal distance but the last cascade covers view depth**: looking down from high up they stopped at a hard line. They now also fade across the last cascade's outer blend band.
- **Bloom**: knee moved to start at 1 (T 1.2, K 0.2), `BLOOM_MAX` 14, `SUN_GAIN` 1.6, and the sky (`sky_base`, so fog and reflections too) passes through a hue-preserving soft limit toward 1 (`sky_limit`, `hdr::sky_limit`; tests pin both). The noon spawn view is now identical with bloom on and off (was 40% of pixels > 6 levels apart); the sunrise sun keeps its rings with a soft glow and the horizon stays crisp; the night glowstone glow is unchanged. The lamp (texels below 1 at ×2) no longer glows.
- **Bloom strength 0 skips the chain** (`GraphicsSettings::bloom_on`).
- **Direct path caster draws**: one draw per chunk from its first to last light-facing range (`chunk_store::face_runs`; the faces between face the sun and are culled by `cull_mode: Front`). The figures first recorded here (fly600_direct `frame_cpu` avg 1.40 → 1.21 ms, p99 2.70 → 1.78 ms) **did not reproduce**: the round-2 gate measured avg 3.14 / p99 5.51 ms on the same build (6a: 1.20 / 2.71), and so did the round-2 fixer (2.90 / 5.48). Single 10 s runs vary by ±0.3-0.5 ms between sessions on this machine (CPU clock states under 60 Hz pacing), so the round-1 pair was probably two unlike sessions. Only same-session, alternating A/B runs are quoted from round 2 on (§20.7).
- **Bench**: `total_gpu` is the frame's GPU span (first begin to last end), not the sum of overlapping pass intervals (fly600_direct 9.3 → 6.2 ms avg for the same work); `mem.total_bytes` includes the shadow maps and the post targets; new cameras `cam.sunset_spawn` (17:40, both paths; c3 casters 420k vs 161k at noon, shadow 0.42 ms, total 0.82 ms) and `cam.lod_horizon_sunset`, and `cam.spawn_native` at 2560×1440 (throughput 0.76 ms vs 0.57 at 1080p).
- **Ripples**: one-pixel contour lines everywhere (no filled patches; unit test).
- **Menu**: a costly slider's dragged value stays in the menu (`Menu::shown`) until release (or a key ending the drag, Esc included) and is then committed into the applied settings, so mouse drags of Render Distance/LOD apply (with the quad reserve) and UI Scale no longer relayouts under the pointer while dragging. Darker slider handles with a light edge keep the label readable. Windows shorter than 240 virtual px get a compact settings layout (fits down to 152).
- **Settings file**: a file with problems (unreadable, bad values, unknown keys) is first copied to `settings.txt.corrupt-<time>`, so saves never lose the original.
- **Not fixed**: the thin lit line inside some low-sun (06:00) tree shadows. It is not a T-junction crack (a 2-texel caster epsilon left it unchanged); the grazing-sun streaks under fancy leaves are the cutout holes stretched along the light. Open.

### 20.7 Review round 2 fixes (2026-10-15)

Logs in the session scratchpad `phase6b/fix2/` (`fixer_ab_{6b,6a}_{1,2}.txt`: alternating same-session fly runs, 10 s; `fixer_static.txt`, `fixer_lod.txt`; `fixer_sample*.txt`: `sample` profiles of the frame thread).

- **Frame-thread cost (req 5).** A profile of the fly-throughs put the 6b overhead in wgpu's `encode_commands` at `finish()`: per render pass a new Metal command buffer and render encoder (`renderCommandEncoderWithDescriptor`, ~50 µs each), not in our code. Bloom off saved ~0.4 ms, shadows off ~0.25 ms (GPU path). Fixes:
  - **Bloom is one compute pass** (`post::BloomChain::Compute`): first/down/up steps as dispatches into `Rgba16Float` storage mips; the up steps write a separate chain `U_i = D_i + tent(U_{i+1})` (a dispatch can't read the subresource it writes), and the tonemap's last upsample reads `U_1`. Eight render passes → one compute pass. The fragment chain is kept for devices without compute shaders (same textures and helpers; `VOXEN_BLOOM_FRAGMENT=1` forces it; output byte-identical to the compute chain). GPU: `bloom_gpu` 0.08-0.11 ms (was 0.21-0.42; the §14.4 target ≤ 0.15 is now met).
  - **Far cascades staggered in play** (`shadow::STAGGER_FROM` = 2, `ShadowMaps::plan`): while cascades 2 and 3 change every frame, they re-render on alternate frames; the off frame reads the map rendered the frame before through that map's own matrix, rebuilt from its key relative to the current camera block (`Cascade::of_key`; exact). Only while the square moved ≤ 5% of its half-size (`can_stand_in`; the visible receivers lie ≥ 20% inside), never two frames running, never on another sun step. Edits and streaming reach cascades 2-3 a frame late. Screenshots and scripts never stagger (deterministic). Forcing stand-ins in a moving script changed ≤ 66 pixels (max 10 levels) against fresh maps. `shadow.cascades_per_frame` 4 → 3 while flying (`shadow.staggered_per_frame` 1).
  - **Caster culls narrowed to the receiver footprint** (`shadow::receiver_span`): receivers beyond D are never shadowed, so each cascade's cull planes (not its map) shrink to the light-space interval that receivers within D + 2 blocks (any height) project onto, snapped outward to 16 blocks and part of the key. For the last cascade (sphere ≈ 1.43 D) about half the caster area at noon. Unit tests: no receiver within D is culled; the planes are never wider than the map.
  - **Direct path: one walk for all cascades** (`ChunkStore::collect_casters`): `shadow.prepare_ms` 0.54 → 0.31 ms.
  - Result (avg / p99 ms, two alternating runs each; before = the gate's numbers):

    | run | 6b round 2 | 6a | 6b before |
    |---|---|---|---|
    | fly50 `frame_cpu` | 1.10 / 1.88 | 0.80 / 1.46 | 1.51 / 2.36 |
    | fly200 | 1.36 / 2.72 | 1.04 / 1.99 | 1.77 / 3.35 |
    | fly600 | 1.49 / 3.10 | 1.20 / 2.28 | 1.83 / 3.54 |
    | fly600_gpu | 1.40 / 2.74 | 1.32 / 2.75 | 1.84 / 3.49 |
    | fly600_direct | 2.31 / 4.46 | 1.62 / 3.55 | 3.14 / 5.51 |

    **Still above 6a** by ~0.3 ms on the default fly runs (the gap halved from ~0.7) and by 0.7 ms on the direct fallback; fly600_gpu is within noise. What is left is the per-pass encoder cost of 3 shadow passes, the bloom compute pass and the tonemap, plus on the direct path the caster draw calls (~2-3 thousand `draw_indexed` per frame) and their walk. Remaining levers: the tonemap and UI in one pass (the tonemap would write the gamma view, encoding sRGB itself; play only), cascades 0-1 in one pass (an atlas cost GPU time, see 20.2), a lighter resident list for the walks. Shadow GPU while flying 1.1-1.7 → 0.6-0.9 ms (paced), `total_gpu` 4.1-5.5 ms; 0 hole frames.
  - Static cameras (hot, High + bloom, direct): spawn world 0.23, shadow 0.23, bloom 0.09, tonemap 0.32, `total_gpu` 0.58 ms (throughput 0.56; bloom off 0.47); down 0.56 / 0.34 / 0.09 / 0.49 / 0.95; cave 0.12 / 0.24 / 0.09 / 0.23 / 0.48; forest 0.33 / 0.35 / 0.08 / 0.38 / 0.74; `lod_horizon` 0.76 / 0.56 / 0.11 / 0.42 / 1.37; sunset spawn total 0.85. `tonemap_gpu` (an interval overlapping the bloom pass's tail on this TBDR GPU) still misses ≤ 0.10.
- **Emitters bloom on every side (req 3).** Emissive faces skipped neither face shade (×0.6 on ±X) nor AO, so with `EMISSIVE_GAIN` 2 and threshold 1.2 a glowstone's ±X faces never bloomed. Emissive faces now take shade 1 and no AO in the vertex shader (an emitter's own light doesn't depend on its orientation or neighbours). One glowstone at midnight, bloom on vs off: −X face 241.6k channels > 3 levels (was 56.7k), +Z 239.7k (was 195k), top 159k; the reviewer's cave view: 322k channels, max 240 (was 145, max 9).
- **Sunflecks under canopies (req 1).** The round-1 sky term `mix(min(b, 1 − k), b, vis)` left every receiver with sky ≤ 12 unchanged, lit or not, and canopy floors sit at sky 6-13. Now a fragment the shadow map says is lit gets `max(b, min(b, 1 − k) + k·gap(sky))` with `gap = smoothstep(3, 10, sky)` (`SUN_GAP_LO/HI`): the direct sun adds its share on top of the flood fill's level where it actually arrives (sunflecks, a sun patch through a window or down a shaft), while shadowed fragments keep `min(b, 1 − k)` (still no double darkening, the round-1 fix) and faded-out fragments (beyond D, no cascade) keep `b`, so nothing changes at the shadow distance. `needs_sun` is exact at sky ≤ 3 (caves keep skipping the lookups). `sun_vis` returns (visibility, fade). Unit tests: k = 0 is still Phase 6a bit for bit, shadowed levels never drop below the flood fill, more sun never darkens, canopy sunflecks are ≥ 0.15 brighter than their shade at sky 6-13. The reviewer's leaf-roof scene now shows the leaf slab's actual shadow (offset toward the sun, speckled by the cutout leaves) instead of only the sky-light dip under it. Thick canopies (3 layers) still let little through, as they should.
- **Slider handles cut labels.** Where a handle crosses the label it is drawn as two stubs above and below the label's box (`menu::handle_pieces`, unit test over every handle position).
- **Docs**: AGENTS.md's HDR conventions had pre-round-1 constants (sun ×4, threshold 1 / knee 0.5, `BLOOM_MAX` 10); now `SUN_GAIN` 1.6, `BLOOM_THRESHOLD` 1.2, `BLOOM_KNEE` 0.2, `BLOOM_MAX` 14, the compute chain, the new sky term, the footprint cull and the stagger.
- **Not changed**: LOD skirt masks (§8) and cave culling stay deferred (`lod_horizon` world 0.76 ms vs 6a 0.69); the bloom/tonemap/world-pass GPU ratio targets of §14.4 other than `bloom_gpu` remain missed as recorded in 20.3 (absolute totals 0.5-1.4 ms hot).

