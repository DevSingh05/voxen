// Block shader. Vertex pulling: there are no vertex buffers. Each 16-byte quad
// in the `quads` pool expands to 4 vertices; see docs/design/phase2-chunks.md
// §7 for the bit layout (mirrored by `Quad::pack` in mesh.rs). Lighting, the
// sky and the day/night cycle: docs/design/phase5a-lighting.md §10. Sun
// shadows and HDR: docs/design/phase6b-visuals.md §3-4. Every output here is
// linear HDR (an `Rgba16Float` target); only emissive faces, the sun and the
// moon exceed 1. The tonemap (post.wgsl) encodes and dithers.

// Must match `CameraUniform` in renderer.rs (a test checks the field order).
struct Camera {
    // Camera-relative: the eye sits at `eye_frac` inside block `cam_block`.
    view_proj: mat4x4<f32>,
    // Its inverse (the infinite reversed projection is invertible); the sky
    // uses it to turn a pixel into a view ray.
    inv_view_proj: mat4x4<f32>,
    // Integer block the eye is in. Chunk origins are made relative to it with
    // integer math, so precision doesn't degrade far from the world origin.
    cam_block: vec4<i32>,
    // xyz = eye position inside `cam_block`, in [0, 1).
    eye_frac: vec4<f32>,
    // Linear RGB sky colours at the horizon and the zenith.
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    // x = fog start, y = fog end (blocks), z = 1/(end - start),
    // w = 1 underwater: spherical distance instead of horizontal.
    fog: vec4<f32>,
    // xyz = unit sun direction, w = star brightness (0 by day, 0.5 at night).
    sun_dir: vec4<f32>,
    // rgb = sky-light multiplier at this time (perceptual), w = minimum
    // ambient (perceptual).
    sky_light: vec4<f32>,
    // rgb = block-light tint scale, w = brightness ("gamma") in [0, 1].
    block_light: vec4<f32>,
    // rgb = sunset glow colour × strength (linear), w = its HG anisotropy.
    glow: vec4<f32>,
    // x = night factor (0 while the sun is up, 1 below elevation -0.10:
    // the moonlight grade), y = pixel angle (2·tan(fov/2)/height),
    // z = sky rotation (radians), w = 1 if sky bodies are drawn (0 underwater).
    misc: vec4<f32>,
    // rgb = the sky seen through the water surface from below (Snell's
    // window, linear), w = the texture layer of this frame's water.
    water: vec4<f32>,
    // x = distance where distant water turns opaque (the full-detail fog
    // start, so LOD water keeps the Phase 5b look), y = T-junction epsilon
    // in pixels (× misc.y, the pixel angle: perspective), z = haze scale
    // (blocks, 0 = no haze; `atmosphere::haze`), w = T-junction epsilon in
    // blocks (constant: an orthographic view's).
    lod: vec4<f32>,
    // x = emissive gain, y = sun gain, z = moon gain (`hdr.rs`), w = the
    // underwater ripple drift (pixels, from the sim tick).
    hdr: vec4<f32>,
};

// Must match `ShadowUniform` in shadow_pass.rs (a test checks the order).
struct Shadow {
    // Light view-projection per cascade, relative to cam_block.
    cascades: array<mat4x4<f32>, 4>,
    // xyz = unit direction toward the (quantised) sun, w = k, the sun's
    // share of the sky term (0: no shadow lookups at all).
    sun: vec4<f32>,
    // World size of one texel per cascade (blocks).
    texel: vec4<f32>,
    // x = cascade count, y = 1 / resolution, z = fade start, w = fade end
    // (blocks, horizontal).
    params: vec4<f32>,
    // x = PCF taps (1 or 4), y = blend band (share of the half-size), zw = 0.
    pcf: vec4<f32>,
};

// Group 0 is the view (`gpu_cull::CullView`): its camera and the GPU
// path's visible meshlet lists (`meshlet::DrawList` order). Group 1 is the
// geometry every view shares (`ChunkStore`), group 2 the block textures.
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> visible_opaque: array<u32>;
@group(0) @binding(2) var<storage, read> visible_fade: array<u32>;
@group(0) @binding(3) var<storage, read> visible_cutout: array<u32>;
@group(0) @binding(4) var<storage, read> visible_water: array<u32>;
@group(1) @binding(0) var<storage, read> quads: array<vec4<u32>>;
// Per chunk slot: xyz = chunk origin in blocks (LOD tiles: y = -level),
// w = first quad in `quads`.
@group(1) @binding(1) var<storage, read> chunks: array<vec4<i32>>;
// Per slot: x = drawn quadrants (owner mask), y = 4 fade codes, quadrant q
// in bits 8q..8q+7 (`stream::fade_code`; chunks use byte 0).
@group(1) @binding(2) var<storage, read> slot_info: array<vec2<u32>>;
// The meshlet table (cull.wgsl), read by `vs_meshlet*` only.
@group(1) @binding(3) var<storage, read> meshlets: array<Meshlet>;
@group(2) @binding(0) var block_textures: texture_2d_array<f32>;
@group(2) @binding(1) var block_sampler: sampler;
// Group 3 (world pipelines only; the shadow passes render into these maps):
// the cascades' depth array (1 = nearest the sun), a comparison sampler
// (`GreaterEqual`: lit iff the receiver's depth ≥ the stored one) and the
// fit. Bound always; with shadows off it is a 1×1 dummy and `sun.w` is 0.
@group(3) @binding(0) var shadow_map: texture_depth_2d_array;
@group(3) @binding(1) var shadow_cmp: sampler_comparison;
@group(3) @binding(2) var<uniform> shadow: Shadow;

// `Face::corners()` for faces +X -X +Y -Y +Z -Z, each BL, BR, TR, TL.
// A unit test in mesh.rs mirrors this decode on the CPU.
const CORNERS = array<vec3<f32>, 24>(
    vec3(1., 0., 1.), vec3(1., 0., 0.), vec3(1., 1., 0.), vec3(1., 1., 1.),
    vec3(0., 0., 0.), vec3(0., 0., 1.), vec3(0., 1., 1.), vec3(0., 1., 0.),
    vec3(0., 1., 1.), vec3(1., 1., 1.), vec3(1., 1., 0.), vec3(0., 1., 0.),
    vec3(0., 0., 0.), vec3(1., 0., 0.), vec3(1., 0., 1.), vec3(0., 0., 1.),
    vec3(0., 0., 1.), vec3(1., 0., 1.), vec3(1., 1., 1.), vec3(0., 1., 1.),
    vec3(1., 0., 0.), vec3(0., 0., 0.), vec3(0., 1., 0.), vec3(1., 1., 0.),
);
// Texture coordinates per corner; v points down the texture.
const UVS = array<vec2<f32>, 4>(vec2(0., 1.), vec2(1., 1.), vec2(1., 0.), vec2(0., 0.));
// Minecraft's AO steps (1, 0.8, 0.6, 0.4) act on gamma-space colour;
// linearised so they read the same on our linear albedo: (0.4 + 0.2 ao)^2.2
// for ao 0..=3 (a table: no pow per vertex; a test checks the values).
const AO_LINEAR = array<f32, 4>(0.13320851, 0.32503696, 0.6120656, 1.0);
// Fixed per-face brightness (`Face::shade`), Minecraft-style.
const SHADE = array<f32, 6>(0.6, 0.6, 1.0, 0.5, 0.8, 0.8);
// Texture layers of the sky bodies (`Tex::Sun`, `Tex::Moon`; a test checks).
const SUN_LAYER: i32 = 16;
const MOON_LAYER: i32 = 17;
// `Tex::Water`: water quads take this frame's layer instead (`water.w`).
const WATER_TEX: u32 = 5;
// The sun path's tilt toward +Z (`atmosphere::SUN_TILT_DEG`), as sin/cos.
const TILT_SIN: f32 = 0.34202014;
const TILT_COS: f32 = 0.93969262;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    // Eye → vertex, in blocks; drives fog.
    @location(2) view: vec3<f32>,
    // x = sky level, y = block level (0..15, fractional), z = AO factor ×
    // the face's fixed shade (one varying for both).
    @location(3) light: vec3<f32>,
    // The cross-fade code of this quad's slot and quadrant (0 = none).
    @location(4) @interpolate(flat) fade: u32,
    // Bits 0-2: the face (`Face` order), bit 3: emissive (word 1 bit 17).
    @location(5) @interpolate(flat) face: u32,
};

// The water pass's vertex output: the shared one plus the corner's water
// depth (interpolated: the shore gradient) and whether it is a top face.
struct WaterOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    @location(2) view: vec3<f32>,
    @location(3) light: vec3<f32>,
    @location(4) depth: f32,
    @location(5) @interpolate(flat) top: u32,
    @location(6) @interpolate(flat) fade: u32,
    @location(7) @interpolate(flat) face: u32,
};

// Opaque and cutout terrain: corner `vi & 3` of quad `vi >> 2` of chunk (or
// LOD tile) slot `slot`, pushed out by the T-junction epsilon.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> VertexOut {
    return vertex(u32(chunks[slot].w) + (vi >> 2u), vi & 3u, slot, true);
}

// Must match `GpuMeshlet` in meshlet.rs and cull.wgsl (a test checks).
struct Meshlet {
    slot: u32,
    first: u32,
    info: u32,
    pad0: u32,
    lo: u32,
    hi: u32,
    pad1: u32,
    pad2: u32,
};

// The GPU-driven path: one instance per visible meshlet of a list, 768
// indices (quads 0..128 of the shared index pattern); quads past the
// meshlet's count collapse to a point. `m` is a meshlet table index.
fn meshlet_vertex(m: u32, vi: u32) -> VertexOut {
    let ml = meshlets[m];
    let q = vi >> 2u;
    if q > extractBits(ml.info, 0u, 7u) {
        var out: VertexOut;
        out.clip = vec4(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    return vertex(ml.first + q, vi & 3u, ml.slot, true);
}

@vertex
fn vs_meshlet(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return meshlet_vertex(visible_opaque[inst], vi);
}

@vertex
fn vs_meshlet_fade(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return meshlet_vertex(visible_fade[inst], vi);
}

@vertex
fn vs_meshlet_cutout(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return meshlet_vertex(visible_cutout[inst], vi);
}

// LOD water meshlets (drawn opaque, with the water shading).
@vertex
fn vs_meshlet_water(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> WaterOut {
    let ml = meshlets[visible_water[inst]];
    let q = vi >> 2u;
    if q > extractBits(ml.info, 0u, 7u) {
        var out: WaterOut;
        out.clip = vec4(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    return water_vertex(ml.first + q, vi & 3u, ml.slot, true);
}

// Water: the shared vertex, the animated layer, and the corner's depth
// (quad word 1 bits 18 + 3k, mirrored by `Quad::pack`; a test checks).
// Chunk water isn't merged and gets no epsilon (a doubly blended sliver
// would show); LOD water is merged, so it gets the epsilon (it is drawn
// opaque).
@vertex
fn vs_water(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> WaterOut {
    return water_vertex(u32(chunks[slot].w) + (vi >> 2u), vi & 3u, slot, chunks[slot].y < 0);
}

fn water_vertex(qi: u32, vi: u32, slot: u32, expand: bool) -> WaterOut {
    let v = vertex(qi, vi, slot, expand);
    let q = quads[qi];
    let corner = (vi + extractBits(q.x, 28u, 1u)) & 3u;
    var out: WaterOut;
    out.clip = v.clip;
    out.uv = v.uv;
    out.layer = select(v.layer, u32(camera.water.w), v.layer == WATER_TEX);
    out.view = v.view;
    out.light = v.light;
    out.depth = f32(extractBits(q.y, 18u + 3u * corner, 3u));
    out.fade = v.fade;
    out.face = v.face;
    out.top = select(0u, 1u, extractBits(q.x, 25u, 3u) == 2u);
    return out;
}

// Signs of (u, v) toward each corner (BL, BR, TR, TL): the T-junction push.
const CORNER_SIGN = array<vec2<f32>, 4>(vec2(-1., -1.), vec2(1., -1.), vec2(1., 1.), vec2(-1., 1.));

// Expands corner `vi` (0..3, before the flip rotation) of quad `qi` drawn
// with slot `slot`. One decode for chunk quads and LOD tile quads: a slot
// with origin.y < 0 is a LOD tile of level L = -origin.y, whose cells are
// 2^L blocks wide horizontally (positions and texture coordinates scale;
// y and the lowered water top stay in blocks). Quad word 0 bits 29-31 hold
// y bits 5-7 (LOD tiles reach y 255). Mirrored by `decode_corner_f` in
// mesh.rs and the LOD decode test.
//
// `expand`: merged quads leave vertices on other quads' long edges
// (T-junctions), which rasterise with sub-pixel cracks showing the sky; the
// corner moves outward along the quad's u and v axes by `camera.lod.y`
// pixels at its distance (1/64 px: invisible, but over the rasteriser's
// snapping). The texture coordinates move with it, staying world-anchored.
fn vertex(qi: u32, vi: u32, slot: u32, expand: bool) -> VertexOut {
    let c = chunks[slot];
    let level = u32(max(-c.y, 0));
    let s = f32(1u << level);
    let q = quads[qi];

    let p = vec3<u32>(
        extractBits(q.x, 0u, 5u),
        extractBits(q.x, 5u, 5u) | (extractBits(q.x, 29u, 3u) << 5u),
        extractBits(q.x, 10u, 5u),
    );
    let w = f32(extractBits(q.x, 15u, 5u) + 1u);
    let h = f32(extractBits(q.x, 20u, 5u) + 1u);
    let face = extractBits(q.x, 25u, 3u);
    let flip = extractBits(q.x, 28u, 1u);
    // Rotating the corner order keeps CCW winding but moves the diagonal.
    let corner = (vi + flip) & 3u;

    // Extent of the (possibly merged) quad's box: u axis gets w, v axis gets h.
    let size = select(select(vec3(w, h, 1.), vec3(w, 1., h), face < 4u), vec3(1., h, w), face < 2u);
    let unit = CORNERS[face * 4u + corner];
    var local = (vec3<f32>(p) + unit * size) * vec3(s, 1.0, s);
    // Water surface (flag bit 16): drop the quad's top corners by 2/16.
    let lowered = extractBits(q.y, 16u, 1u);
    local.y -= f32(lowered) * (2.0 / 16.0) * unit.y;
    let origin = vec3<i32>(c.x, max(c.y, 0), c.z);
    var rel = vec3<f32>(origin - camera.cam_block.xyz) + local;
    // Block-wrapped texture: the u/v world axes of this face, scaled (the
    // sampler repeats; continuous uv keeps mip selection seamless).
    let uv_scale = vec2(s, select(1.0, s, face == 2u || face == 3u));
    var uv = UVS[corner] * vec2(w, h) * uv_scale;
    if expand {
        let du = CORNERS[face * 4u + 1u] - CORNERS[face * 4u];
        let dv = CORNERS[face * 4u + 3u] - CORNERS[face * 4u];
        let sg = CORNER_SIGN[corner];
        // Pixels at the corner's distance (perspective), plus a constant
        // in blocks (`lod.w`: an orthographic view's share).
        let eps = camera.lod.y * camera.misc.y * max(length(rel - camera.eye_frac.xyz), 1.0) + camera.lod.w;
        rel += (du * sg.x + dv * sg.y) * eps;
        // The texture moves with the corner (u grows along du, v against
        // dv; one texture repeat per block), so it stays anchored to the
        // world and only coverage grows: no texel shifts against the
        // unexpanded image.
        uv += vec2(sg.x, -sg.y) * eps;
    }

    var out: VertexOut;
    out.clip = camera.view_proj * vec4<f32>(rel, 1.0);
    out.view = rel - camera.eye_frac.xyz;
    out.uv = uv;
    out.layer = extractBits(q.y, 0u, 16u);
    // Per corner: 2-bit AO, and light as integer level (word 3) plus two
    // fraction bits (word 2), i.e. the 4-sample smooth-light sum / 4.
    let ao = extractBits(q.z, corner * 2u, 2u);
    let sky = extractBits(q.w, corner * 8u + 4u, 4u) * 4u + extractBits(q.z, 8u + corner * 4u, 2u);
    let blk = extractBits(q.w, corner * 8u, 4u) * 4u + extractBits(q.z, 10u + corner * 4u, 2u);
    // An emitter's own light doesn't depend on which way its face points
    // or on its neighbours: emissive faces skip the face shade and AO, so
    // every side reaches the same HDR level and blooms alike (±X at 0.6
    // stayed under the bloom threshold).
    let emissive = extractBits(q.y, 17u, 1u);
    let shade = select(AO_LINEAR[ao] * SHADE[face], 1.0, emissive != 0u);
    out.light = vec3(f32(sky) / 4.0, f32(blk) / 4.0, shade);
    // LOD tiles: quadrant (x ≥ 16, z ≥ 16 cells); chunks: byte 0.
    let quadrant = select(0u, u32(p.x >= 16u) | (u32(p.z >= 16u) << 1u), level > 0u);
    out.fade = extractBits(slot_info[slot].y, 8u * quadrant, 8u);
    out.face = face | (emissive << 3u);
    return out;
}

// Shadow casters (docs/design/phase6b-visuals.md §3.5): the shared vertex
// through a cascade's camera uniform (its light matrix; `lod.y` = 0 and
// `lod.w` = half a texel of T-junction epsilon), with casters nearer the
// sun than the near plane pancaked onto it (w = 1 in an orthographic view;
// the slab stays short, so Depth16 is precise enough). Back faces only: the
// pipelines cull front faces.
fn pancake(v: VertexOut) -> VertexOut {
    var out = v;
    out.clip.z = min(out.clip.z, out.clip.w);
    return out;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> VertexOut {
    return pancake(vertex(u32(chunks[slot].w) + (vi >> 2u), vi & 3u, slot, true));
}

@vertex
fn vs_shadow_meshlet(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return pancake(meshlet_vertex(visible_opaque[inst], vi));
}

@vertex
fn vs_shadow_meshlet_fade(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return pancake(meshlet_vertex(visible_fade[inst], vi));
}

@vertex
fn vs_shadow_meshlet_cutout(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VertexOut {
    return pancake(meshlet_vertex(visible_cutout[inst], vi));
}

// Fancy leaves cast cutout shadows: dappled light through the holes.
@fragment
fn fs_shadow_cutout(in: VertexOut) {
    let a = textureSample(block_textures, block_sampler, in.uv, in.layer).a;
    if a < 0.5 {
        discard;
    }
}

const FACE_NORMAL = array<vec3<f32>, 6>(
    vec3(1., 0., 0.), vec3(-1., 0., 0.), vec3(0., 1., 0.),
    vec3(0., -1., 0.), vec3(0., 0., 1.), vec3(0., 0., -1.),
);

// One tap of cascade `k` at `uv`.
fn cascade_tap(k: u32, uv: vec2<f32>, dref: f32) -> f32 {
    return textureSampleCompareLevel(shadow_map, shadow_cmp, uv, k, dref);
}

// One cascade's comparison at `p` (relative to cam_block): 1 = lit.
fn shadow_tap(k: u32, p: vec3<f32>) -> f32 {
    let lc = shadow.cascades[k] * vec4(p, 1.0);
    let uv = lc.xy * vec2(0.5, -0.5) + 0.5;
    // Beyond the near plane (pancaked casters live there): reads as lit
    // unless something was pancaked on top.
    let dref = min(lc.z, 1.0);
    if shadow.pcf.x < 2.0 {
        return cascade_tap(k, uv, dref);
    }
    // 4 bilinear taps half a texel apart: a 3×3 tent.
    let d = 0.5 * shadow.params.y;
    var s = cascade_tap(k, uv + vec2(-d, -d), dref);
    s += cascade_tap(k, uv + vec2(d, -d), dref);
    s += cascade_tap(k, uv + vec2(-d, d), dref);
    s += cascade_tap(k, uv + vec2(d, d), dref);
    return s * 0.25;
}

// How much direct sun reaches a fragment (docs/design/phase6b-visuals.md
// §3.6): x = the N·L wrap times the shadow lookup, y = how far the shadow
// has faded out (1: no shadow information, beyond the shadow distance or
// every cascade). `view` is eye → fragment, `face` the face bits, `xy` the
// pixel (the cascade blend dither). Mirrored by `shadow::wrap` and
// `shadow::receiver_offset`.
fn sun_vis(view: vec3<f32>, face: u32, xy: vec2<f32>) -> vec2<f32> {
    if shadow.sun.w <= 0.0 {
        return vec2(1.0);
    }
    let n = FACE_NORMAL[face & 7u];
    let sun = shadow.sun.xyz;
    let ndl = dot(n, sun);
    let w = smoothstep(-0.2, 0.2, ndl);
    if w <= 0.0 {
        return vec2(0.0, 1.0);
    }
    var fade = smoothstep(shadow.params.z, shadow.params.w, length(view.xz));
    if fade >= 1.0 {
        return vec2(w, 1.0);
    }
    // Pixel lock: the in-plane axes snap to the 1/16 texture grid, so
    // shadow edges step in whole texture pixels anchored to the world.
    let p0 = view + camera.eye_frac.xyz;
    let p = mix((floor(p0 * 16.0) + 0.5) / 16.0, p0, abs(n));
    // The first cascade holding the point; in the outer band of one, a
    // fixed screen dither hands a growing share to the next (seam blend).
    let count = u32(shadow.params.x);
    let band = shadow.pcf.y;
    var k = count;
    var m = 1.0;
    for (var c = 0u; c < count; c++) {
        let lc = shadow.cascades[c] * vec4(p, 1.0);
        m = max(abs(lc.x), abs(lc.y));
        if m <= 1.0 - band {
            k = c;
            break;
        }
        if m <= 1.0 && (c + 1u == count || ign(xy) >= (m - (1.0 - band)) / band) {
            k = c;
            break;
        }
    }
    if k == count {
        return vec2(w, 1.0);
    }
    if k + 1u == count {
        // The last cascade covers view depth, not the horizontal fade
        // distance: looking down from high up, ground inside the fade start
        // can lie beyond it. Fade out across its outer band as well, so
        // shadows never stop at a hard line.
        fade = max(fade, smoothstep(1.0 - band, 1.0, m));
    }
    // Sun-facing: one texel along the normal (the wall-base edge texel).
    // Facing away (the wrap band): half a block toward the sun, into its
    // own block, so it never compares against itself.
    let off = select(sun * 0.5, n * shadow.texel[k], ndl > 0.0);
    let s = shadow_tap(k, p + off);
    return vec2(w * mix(s, 1.0, fade), fade);
}

// Minecraft's light-level curve.
fn bright(l: f32) -> f32 {
    let f = l / 15.0;
    return f / (4.0 - 3.0 * f);
}

// Sky levels over which direct sun through gaps (a canopy, a window, a
// cave mouth) fades in; see `sky_term`. Mirrored by `atmosphere.rs`.
const SUN_GAP_LO: f32 = 3.0;
const SUN_GAP_HI: f32 = 10.0;

// The perceptual sky term for sky level `sky` and the sun `sun` (`sun_vis`:
// x = visibility, y = shadow fade). A full shadow takes the sun's share k
// off open sky (1 → 1 − k) but never darkens below what the sky-light flood
// fill already gave: that light is indirect and the fill accounted for its
// occlusion (caves, overhangs, skylit rooms: no double darkening). Where the
// shadow map says the sun does arrive, it adds its share on top of that
// level (more of it the more open the spot, `SUN_GAP_*`), so sunflecks
// under a canopy and sun patches through a window show; without shadow
// information (y = 1) a lit fragment keeps the flood fill's level. So the
// sun only matters where sky > SUN_GAP_LO or b > 1 − k (see `needs_sun`).
// Mirrored by `atmosphere::sky_term`.
fn sky_term(sky: f32, sun: vec2<f32>) -> f32 {
    let b = bright(sky);
    let k = shadow.sun.w;
    let shade = min(b, 1.0 - k);
    let lit = mix(max(b, shade + k * smoothstep(SUN_GAP_LO, SUN_GAP_HI, sky)), b, sun.y);
    return mix(shade, lit, sun.x);
}

// Whether `sun_vis` can change the light at sky level `sky`; skipping it
// otherwise is exact (no cascade search or PCF in caves or under roofs).
fn needs_sun(sky: f32) -> bool {
    return shadow.sun.w > 0.0 && (sky > SUN_GAP_LO || bright(sky) > 1.0 - shadow.sun.w);
}

// Block light's warm tint.
fn warm(b: f32) -> vec3<f32> {
    return vec3(b, b * ((b * 0.6 + 0.4) * 0.6 + 0.4), b * (b * b * 0.6 + 0.4));
}

// Rec. 709 luma weights, for the ambient floor.
const LUMA = vec3(0.2126, 0.7152, 0.0722);

// Linear light multiplier for sky level `sky` and block level `blk`, per
// fragment (a per-vertex curve washed gradients out). Minecraft's order, in
// perceptual space: sky scaled by the time of day plus warm block light,
// clamped, the brightness slider after the sum; then the ambient floor and
// linearisation. `sun` is the direct sun reaching the fragment (`sun_vis`).
// With k = 0 (night, shadows off) this is the Phase 6a function exactly.
fn light_mult(sky: f32, blk: f32, sun: vec2<f32>) -> vec3<f32> {
    var p = sky_term(sky, sun) * camera.sky_light.rgb + warm(bright(blk)) * camera.block_light.rgb;
    p = clamp(p, vec3(0.0), vec3(1.0));
    let g = camera.block_light.w;
    let q = (1.0 - p) * (1.0 - p);
    p = mix(p, 1.0 - q * q, g); // 1 − (1 − p)⁴: Minecraft's brightness lift
    // The floor lifts luminance with grey (a per-channel max turned the warm
    // edge of block light magenta), and the slider scales it (×0.75 at 0,
    // ×1 at the default 0.5, ×1.25 at 1), so brightness lifts unlit caves.
    let floor = camera.sky_light.w * (0.75 + 0.5 * g);
    p = min(p + max(floor - dot(p, LUMA), 0.0), vec3(1.0));
    return pow(p, vec3(2.2));
}

// Scotopic (rod) weights of linear sRGB: rods barely see red and yellow.
const SCOT = vec3(0.033, 0.766, 0.202);
// Moonlight's hue, luma 1 (the blue moved out of the night sky light).
const MOON_TINT = vec3(0.97, 0.99, 1.10);
// How far moonlit surfaces move toward the graded colour at full night.
const NIGHT_K: f32 = 0.6;
// Bright yellows lose against whites (sand stops reading as snow).
const NIGHT_CONTRAST: f32 = 0.3;
// How much of the albedo's own hue the graded colour keeps (sand stays
// beige instead of turning into grey concrete).
const NIGHT_HUE: f32 = 0.3;

// The night grade (Purkinje shift): the sky-lit share of a surface's light
// keeps its luminance but takes the scotopic brightness of its albedo and a
// near-neutral moon tint. Block light stays photopic. Mirrored by
// `atmosphere::night_grade`.
fn night_grade(albedo: vec3<f32>, c: vec3<f32>, sky: f32, blk: f32) -> vec3<f32> {
    let ps = dot(bright(sky) * camera.sky_light.rgb, LUMA);
    let pb = dot(warm(bright(blk)) * camera.block_light.rgb, LUMA);
    let s = ps / max(ps + pb, 1e-4);
    let a = dot(albedo, SCOT);
    let lum = dot(c, LUMA) / max(dot(albedo, LUMA), 1e-4) * a * pow(a / 0.5, NIGHT_CONTRAST);
    let hue = albedo / max(dot(albedo, LUMA), 1e-4);
    return mix(c, lum * mix(MOON_TINT, hue, NIGHT_HUE), camera.misc.x * s * NIGHT_K);
}

// Albedo × light × AO × face shade (`light` is the vertex light varying),
// graded at night. The branch is uniform, and by day it skips the grade
// entirely, so day frames are bit-identical to Phase 5a.
fn lit(albedo: vec3<f32>, light: vec3<f32>, sun: vec2<f32>) -> vec3<f32> {
    var c = albedo * light_mult(light.x, light.y, sun) * light.z;
    if camera.misc.x > 0.0 {
        c = night_grade(albedo, c, light.x, light.y);
    }
    return c;
}

// Sky gradient along `dir`: horizon to zenith; below the horizon stays at the
// horizon colour. Mirrored by `atmosphere::sky_color`. The curve 1 - (1 - y)²
// rises quickly but with a finite slope (2) at the horizon; `sqrt` had an
// infinite one there, which showed as a bright crease line.
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let s = 1.0 - clamp(dir.y, 0.0, 1.0);
    let t = 1.0 - s * s;
    return mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t);
}

// Henyey-Greenstein phase, normalised to 1 toward the sun.
fn hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(1.0 + g2 - 2.0 * g * cos_t, 1.5) * (1.0 - g) / (1.0 + g);
}

// Sunlight scattered around the sun at every elevation: a tight bright
// core and a wide faint skirt, by angle from the sun.
const HALO = vec3(1.0, 0.9, 0.7);

// The gradient plus the sunset glow, strongest near the sun and the horizon,
// and the sun's halo. Fog uses it too, so fog turns orange toward a setting
// sun and terrain fogged in front of the sun matches the halo behind it.
fn sky_base(dir: vec3<f32>) -> vec3<f32> {
    var c = sky(dir);
    let s = camera.sun_dir.xyz;
    let ct = dot(dir, s);
    let band = pow(1.0 - clamp(dir.y, 0.0, 1.0), 3.0);
    c += camera.glow.rgb * band * (hg(ct, camera.glow.w) + 0.25 * hg(ct, 0.3));
    // Off underwater and once the sun has set (`misc.w` = sky bodies on).
    let up = camera.misc.w * smoothstep(-0.05, 0.05, s.y);
    if up > 0.0 && ct > 0.5 {
        // ≈ the angle to the sun (ct can round above 1: no NaN).
        let a = sqrt(max(2.0 * (1.0 - ct), 0.0));
        c += HALO * up * (0.3 * exp(-a / 0.05) + 0.06 * exp(-a / 0.25));
    }
    return sky_limit(c);
}

// Where the sky's soft limit starts (`hdr::SKY_LIMIT_START`; a test checks).
const SKY_LIMIT_START: f32 = 0.85;

// The sky (and so the fog) stays below 1, where bloom starts: a
// hue-preserving roll-off above SKY_LIMIT_START toward (never reaching) 1,
// PBR Neutral's peak curve. The sunset glow near the sun went far above 1
// and bloomed into a dome with a visible edge and haze over the horizon;
// only the sun and moon bodies (painted over this) and emitters bloom.
// Mirrored by `hdr::sky_limit`.
fn sky_limit(c: vec3<f32>) -> vec3<f32> {
    let pk = max(c.r, max(c.g, c.b));
    if pk <= SKY_LIMIT_START {
        return c;
    }
    let d = 1.0 - SKY_LIMIT_START;
    return c * ((1.0 - d * d / (pk + d - SKY_LIMIT_START)) / pk);
}

// Strongest aerial-perspective haze (`atmosphere::HAZE_MAX`; a test checks).
const HAZE_MAX: f32 = 0.5;

// Cylindrical distance fog toward the sky colour along the same ray, so a
// fully fogged block is exactly the sky behind it. Horizontal distance
// matches how chunks are loaded (columns), see `atmosphere::fog_range`.
// Underwater (`fog.w = 1`) the fog is spherical, short and exponential
// (scale fog.y / 4 = 6 blocks: 0.49 at 4 blocks, 0.98 at 24), toward the
// water colour the renderer puts in both sky colours.
//
// With LOD the fog ends 8× farther, so a gentle exponential haze (aerial
// perspective, `atmosphere::haze`) starts at the full-detail fog start
// (`lod.x`) with scale `lod.z` (0 = off): distant ranges fade into the sky
// instead of meeting it at full contrast. Nearer pixels are unchanged.
fn apply_fog(c: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    let under = camera.fog.w > 0.5;
    let d = select(length(view.xz), length(view), under);
    var f = select(smoothstep(camera.fog.x, camera.fog.y, d), 1.0 - exp(-d * 4.0 / camera.fog.y), under);
    if camera.lod.z > 0.0 {
        f = max(f, HAZE_MAX * (1.0 - exp(-max(d - camera.lod.x, 0.0) / camera.lod.z)));
    }
    // Most fragments are nearer than the fog start: skip the sky colour (a
    // coherent branch, by distance).
    if f <= 0.0 {
        return c;
    }
    return mix(c, sky_base(normalize(view)), f);
}

// The cross-fade dither (`stream::fade_code`): fade-in codes 1..=127 keep
// a pixel while its noise is below code/128, fade-out codes 129..=255 once
// it is at least (code - 128)/128, so a fade-in and a fade-out of the same
// age keep complementary pixels. A test mirrors this on the CPU.
fn faded_out(code: u32, xy: vec2<f32>) -> bool {
    if code == 0u {
        return false;
    }
    let n = ign(xy);
    if code < 128u {
        return n >= f32(code) / 128.0;
    }
    return n < f32(code - 128u) / 128.0;
}

// Lit surface colour in HDR: the light, the sun's visibility, and the
// emissive gain (before fog, so emitters fade into it like any surface).
fn surface(albedo: vec3<f32>, in: VertexOut) -> vec3<f32> {
    var vis = vec2(1.0);
    if needs_sun(in.light.x) {
        vis = sun_vis(in.view, in.face, in.clip.xy);
    }
    let gain = select(1.0, camera.hdr.x, (in.face & 8u) != 0u);
    return lit(albedo, in.light, vis) * gain;
}

// Opaque pass. Never `discard` here: on tile-based GPUs it disables hidden
// surface removal for the whole draw.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    return vec4<f32>(apply_fog(surface(color.rgb, in), in.view), 1.0);
}

// Cross-fading opaque ranges (their own pipeline, so `fs_main` never
// discards).
@fragment
fn fs_fade(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    if faded_out(in.fade, in.clip.xy) {
        discard;
    }
    return vec4<f32>(apply_fog(surface(color.rgb, in), in.view), 1.0);
}

// Cutout pass (fancy leaves): alpha-tested, depth-written, after the opaque
// pass. The sample comes before the discard (uniform control flow).
@fragment
fn fs_cutout(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    if color.a < 0.5 || faded_out(in.fade, in.clip.xy) {
        discard;
    }
    return vec4<f32>(apply_fog(surface(color.rgb, in), in.view), 1.0);
}

// A hash of an integer pixel to [0, 1) (PCG; wrapping arithmetic).
fn hash2i(p: vec2<i32>) -> f32 {
    return f32(pcg((bitcast<u32>(p.x) * 0x8DA6B343u) ^ (bitcast<u32>(p.y) * 0xD8163841u))) / 4294967296.0;
}

// Floor division (negative-safe; WGSL integer division truncates).
fn fdiv(a: vec2<i32>, b: i32) -> vec2<i32> {
    return (a - select(vec2(0), vec2(b - 1), a < vec2(0))) / b;
}

// Value noise on a lattice of `cell` pixels: smooth bilinear blend of 4
// hashes, with the fraction taken from the integer pixel, so it is constant
// inside each texture pixel (pixel art). Mirrored by `texture::vnoise`.
fn vnoise(p: vec2<i32>, cell: i32) -> f32 {
    let c = fdiv(p, cell);
    var f = vec2<f32>(p - c * cell) / f32(cell);
    f = f * f * (3.0 - 2.0 * f);
    let a = hash2i(c);
    let b = hash2i(c + vec2(1, 0));
    let d = hash2i(c + vec2(0, 1));
    let e = hash2i(c + vec2(1, 1));
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

// Ripple constants (`texture::RIPPLE_*`; a test checks): crest lattice
// cells, the flattest crossing that draws a crest, crest brightness and the share of crest pixels
// (so the mean brightness is 1).
const RIPPLE_CELL_A: i32 = 7;
const RIPPLE_CELL_B: i32 = 13;
const RIPPLE_MIN_SLOPE: f32 = 0.008;
const NEIGH4 = array<vec2<i32>, 4>(vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1));
const RIPPLE_CREST: f32 = 0.35;
const RIPPLE_CREST_MEAN: f32 = 0.1;

// Underwater surface ripples seen from below (docs/design/phase6b-visuals.md
// §7): thin caustic-like lines along the 0.5 contour of two drifting value
// noise octaves on the 1/16 pixel grid, times a broad patch layer. World
// space, so no period (the old per-block tile stamp repeated every block).
// Mirrored by `texture::ripple_noise`.
// The two drifting crest octaves at texture pixel `pix`.
fn ripple_m(pix: vec2<i32>, t: i32) -> f32 {
    return 0.6 * vnoise(pix + vec2(t, 0), RIPPLE_CELL_A) + 0.4 * vnoise(pix + vec2(-t / 2, t), RIPPLE_CELL_B);
}

fn ripple(view: vec3<f32>) -> f32 {
    let pix = camera.cam_block.xz * 16 + vec2<i32>(floor((view.xz + camera.eye_frac.xz) * 16.0));
    let t = i32(camera.hdr.w);
    // A crest is the pixel on the nearer side of the 0.5 contour wherever it
    // crosses between 4-neighbours: one pixel wide everywhere (a band in
    // the noise value filled flat areas into blobs).
    let c = ripple_m(pix, t) - 0.5;
    var crest = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let d = ripple_m(pix + NEIGH4[i], t) - 0.5;
        if (c <= 0.0) != (d <= 0.0) && abs(c) <= abs(d) && abs(c - d) >= RIPPLE_MIN_SLOPE {
            crest = 1.0;
        }
    }
    let broad = vnoise(pix, 96);
    return (1.0 - RIPPLE_CREST * RIPPLE_CREST_MEAN + RIPPLE_CREST * crest) * (0.85 + 0.30 * broad);
}

// How much block light the water scatters (linear, at level 15).
const WATER_GLOW: f32 = 0.45;

// Translucent pass (water), after the sky with depth writes off.
//
// Opacity and tint come from the water's depth below the surface (baked per
// corner, `vs_water`): the shore is clear and lighter, deep water opaque.
// Light goes through `lit()` like terrain (sky and block light, night
// grade).
//
// Distant water turns opaque before the fog starts: at a grazing view the
// seabed behind it is much farther away and already fogged toward the sky,
// and the unfogged surface blended over it drew a flat lavender band along
// the horizon at sunset. Not underwater (`fog.w`), where the fog is short.
//
// From below (eye under water, back of a top face): Snell's window. Inside
// the critical angle (48.6° from straight up) the sky shows through, with
// the ripples; outside it the surface mirrors the deep water (total
// internal reflection).
@fragment
fn fs_water(in: WaterOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    if faded_out(in.fade, in.clip.xy) {
        discard;
    }
    if camera.fog.w > 0.5 && !front && in.top == 1u {
        let c_up = normalize(in.view).y;
        let window = smoothstep(0.64, 0.69, c_up);
        let rp = ripple(in.view);
        // The mirrored water (the fog colour) keeps half the ripple
        // pattern, so the surface still reads as a ceiling.
        let tir = camera.sky_horizon.rgb * mix(1.0, rp, 0.5);
        let rgb = mix(tir, camera.water.rgb * rp, window);
        return vec4<f32>(apply_fog(rgb, in.view), mix(1.0, 0.6, window));
    }
    let k = 1.0 - exp(-in.depth / 2.5);
    var alpha = mix(0.50, 0.88, k);
    let tint = mix(vec3(1.02, 1.10, 1.04), vec3(1.0), k);
    var vis = vec2(1.0);
    if needs_sun(in.light.x) {
        vis = sun_vis(in.view, in.face, in.clip.xy);
    }
    var c = lit(color.rgb * tint, in.light, vis);
    // Block light scattered in the water: added warm, not multiplied by
    // the blue albedo (which turned a glowstone's pool pale blue).
    let glow = pow(warm(bright(in.light.y)) * camera.block_light.rgb, vec3(2.2));
    c += glow * WATER_GLOW * in.light.z;
    if front && in.top == 1u {
        // Sky reflection on the surface (Schlick, water's F0 = 0.02),
        // scaled by the sky light reaching it so roofed water doesn't
        // mirror the sky. Toward the horizon the sea takes the sky's
        // colour (sunset included) and meets it without a seam.
        let vn = normalize(in.view);
        let m = 1.0 - clamp(-vn.y, 0.0, 1.0);
        let m2 = m * m;
        let fresnel = 0.02 + 0.98 * m2 * m2 * m;
        let r = fresnel * smoothstep(8.0, 15.0, in.light.x);
        c = mix(c, sky_base(vec3(vn.x, -vn.y, vn.z)), r);
        alpha = mix(alpha, 1.0, r);
    }
    let far = smoothstep(0.5 * camera.lod.x, camera.lod.x, length(in.view.xz)) * (1.0 - camera.fog.w);
    return vec4<f32>(apply_fog(c, in.view), mix(alpha, 1.0, far));
}

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

// Fullscreen triangle at depth 0 (= infinitely far under reversed-Z), drawn
// after the opaque pass with `GreaterEqual`, so it only fills empty pixels.
@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    let ndc = uv * 2.0 - 1.0;
    var out: SkyOut;
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

// PCG integer hash (wrapping u32 arithmetic).
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// A square pixel-art body (sun or moon) of half-size `size` (tangent units)
// centred on direction `s`, kept upright against the horizon (a basis tied
// to the tilted sun path turned it ~25° at sunrise). `px` is a pixel's size
// in tangent units. Texels are sampled "sharp bilinear": flat inside, a
// one-pixel blend across texel edges, so the edge doesn't crawl as the sky
// turns. Returns premultiplied colour (linear) and coverage.
fn body(dir: vec3<f32>, s: vec3<f32>, size: f32, layer: i32, px: f32) -> vec4<f32> {
    let d = dot(dir, s);
    if d <= 0.0 {
        return vec4(0.0);
    }
    // The path's tilt keeps the body off the zenith, so s.xz is never 0.
    let u = normalize(vec3(-s.z, 0.0, s.x));
    let v = cross(u, s);
    let p = vec2(dot(dir, u), dot(dir, v)) / d;
    if max(abs(p.x), abs(p.y)) >= size + px {
        return vec4(0.0);
    }
    // Texel coordinates with centres at integers; flip v so the tile's top
    // row is up.
    let tc = (vec2(p.x, -p.y) / size * 0.5 + 0.5) * 16.0 - 0.5;
    let texel_px = (size / 8.0) / px;
    let base = floor(tc);
    let f = clamp((tc - base - 0.5) * texel_px + 0.5, vec2(0.0), vec2(1.0));
    let i0 = vec2<i32>(base);
    var acc = vec4(0.0);
    for (var k = 0; k < 4; k++) {
        let o = vec2(k & 1, k >> 1u);
        let t = i0 + o;
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        if w > 0.0 && all(t >= vec2(0)) && all(t <= vec2(15)) {
            let c = textureLoad(block_textures, t, layer, 0);
            acc += vec4(c.rgb * c.a, c.a) * w;
        }
    }
    return acc;
}

// Into the sun path's frame: undo the tilt, then the day's rotation. Linear,
// so it also turns screen-space derivatives of a direction.
fn sky_frame(dir: vec3<f32>) -> vec3<f32> {
    let t = vec3(dir.x, TILT_COS * dir.y + TILT_SIN * dir.z, -TILT_SIN * dir.y + TILT_COS * dir.z);
    let a = -camera.misc.z;
    return vec3(cos(a) * t.x - sin(a) * t.y, sin(a) * t.x + cos(a) * t.y, t.z);
}

// The direction of point `uv` (in [-1, 1]²) on cube face `face`.
fn cube_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let sgn = select(-1.0, 1.0, (face & 1u) == 0u);
    switch face >> 1u {
        case 0u: {
            return vec3(sgn, uv.x, uv.y);
        }
        case 1u: {
            return vec3(uv.x, sgn, uv.y);
        }
        default: {
            return vec3(uv.x, uv.y, sgn);
        }
    }
}

// Stable stars: the sky direction, turned with the sky, is mapped onto a cube
// of 192×192 cells per face; 3% of cells hold a star with a hashed position,
// size and tint. Each star is a point of fixed energy (∝ its area) spread
// over the pixel grid by a box of at least 2 pixels, integrated exactly per
// pixel: the summed and the peak brightness don't depend on where the star
// falls between pixel centres, so stars neither pulse as the sky turns nor
// shimmer when the camera moves. `dx`/`dy` are the view ray's screen-space
// derivatives (one pixel). The pixel's cell and its 8 neighbours are
// checked, so a star's footprint may cross into the next cell.
fn stars(dir: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>) -> vec3<f32> {
    let b = camera.sun_dir.w * smoothstep(0.0, 0.1, dir.y);
    if b <= 0.0 {
        return vec3(0.0);
    }
    let sd = sky_frame(dir);
    let sx = sky_frame(dx);
    let sy = sky_frame(dy);
    let lx = dot(sx, sx);
    let ly = dot(sy, sy);
    // Radians per pixel.
    let pix = sqrt(0.5 * (lx + ly));
    let m = abs(sd);
    var face: u32;
    var uv: vec2<f32>;
    if m.x >= m.y && m.x >= m.z {
        face = select(1u, 0u, sd.x > 0.0);
        uv = sd.yz / m.x;
    } else if m.y >= m.z {
        face = select(3u, 2u, sd.y > 0.0);
        uv = sd.xz / m.y;
    } else {
        face = select(5u, 4u, sd.z > 0.0);
        uv = sd.xy / m.z;
    }
    let cells = 192.0;
    let g = (uv * 0.5 + 0.5) * cells;
    let home = vec2<i32>(clamp(floor(g), vec2(0.0), vec2(cells - 1.0)));
    var acc = vec3(0.0);
    for (var k = 0; k < 9; k++) {
        let cell = home + vec2(k % 3 - 1, k / 3 - 1);
        if any(cell < vec2(0)) || any(cell >= vec2(i32(cells))) {
            continue;
        }
        let cu = vec2<u32>(cell);
        let h = pcg(face * 0x9E3779B9u ^ pcg(cu.x * 0x85EBCA6Bu ^ pcg(cu.y + 0x27D4EB2Fu)));
        if h % 1000u >= 30u {
            continue;
        }
        let h2 = pcg(h);
        let centre = vec2(f32(h2 & 255u), f32((h2 >> 8u) & 255u)) / 255.0 * 0.5 + 0.25;
        let star = normalize(cube_dir(face, (vec2<f32>(cell) + centre) / cells * 2.0 - 1.0));
        // Offset from this pixel's centre to the star, in pixels.
        let off = star - sd;
        let o = vec2(dot(off, sx) / lx, dot(off, sy) / ly);
        // Angular radius, in pixels.
        let r = (0.15 + 0.1 * f32((h2 >> 16u) & 255u) / 255.0) * 2.0 / cells / pix;
        let w = max(2.0, 2.0 * r);
        // Overlap of the pixel with the star's w × w box, per axis.
        let cover = clamp(vec2(0.5 * w + 0.5) - abs(o), vec2(0.0), vec2(1.0));
        // Energy 0.6r²: faint points; spread over 4-9 pixels they still
        // read brighter than the old single-pixel stars.
        let e = 0.6 * r * r * cover.x * cover.y / (w * w);
        let tint_pick = (h2 >> 24u) % 10u;
        var tint = vec3(1.0);
        if tint_pick == 0u {
            tint = vec3(1.0, 0.85, 0.65);
        } else if tint_pick == 1u {
            tint = vec3(0.7, 0.8, 1.0);
        }
        acc += tint * e;
    }
    return acc * b;
}

// Interleaved gradient noise: a stable screen-space dither.
fn ign(xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    // A point on the near plane (depth 1 under reversed-Z) along this pixel.
    let p = camera.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(p.xyz / p.w - camera.eye_frac.xyz);
    // Derivatives first, in uniform control flow: one pixel along x and y.
    let ddx = dpdx(dir);
    let ddy = dpdy(dir);
    var c = sky_base(dir);
    if camera.misc.w > 0.5 {
        c += stars(dir, ddx, ddy);
        let s = camera.sun_dir.xyz;
        let px = camera.misc.y;
        // Bodies sink into the horizon colour as they set. Painted over the
        // sky (coverage) with their colour × the HDR gain: the sun is far
        // above 1 and blooms; the tonemap keeps its disc from clipping.
        let sun = body(dir, s, 0.1, SUN_LAYER, px) * smoothstep(-0.02, 0.02, s.y);
        c = c * (1.0 - sun.a) + sun.rgb * camera.hdr.y;
        let moon = body(dir, -s, 0.07, MOON_LAYER, px) * smoothstep(-0.02, 0.02, -s.y);
        c = c * (1.0 - moon.a) + moon.rgb * camera.hdr.z;
    }
    // No dither here: the HDR target doesn't band; the tonemap dithers at
    // the 8-bit quantisation.
    return vec4<f32>(c, 1.0);
}
