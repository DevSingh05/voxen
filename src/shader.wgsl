// Block shader. Vertex pulling: there are no vertex buffers. Each 16-byte quad
// in the `quads` pool expands to 4 vertices; see docs/design/phase2-chunks.md
// §7 for the bit layout (mirrored by `Quad::pack` in mesh.rs). Lighting, the
// sky and the day/night cycle: docs/design/phase5a-lighting.md §10.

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
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> quads: array<vec4<u32>>;
// Per chunk slot: xyz = chunk origin in blocks, w = first quad in `quads`.
@group(0) @binding(2) var<storage, read> chunks: array<vec4<i32>>;
@group(1) @binding(0) var block_textures: texture_2d_array<f32>;
@group(1) @binding(1) var block_sampler: sampler;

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
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> VertexOut {
    let c = chunks[slot];
    let q = quads[u32(c.w) + (vi >> 2u)];

    let p = vec3<u32>(extractBits(q.x, 0u, 5u), extractBits(q.x, 5u, 5u), extractBits(q.x, 10u, 5u));
    let w = f32(extractBits(q.x, 15u, 5u) + 1u);
    let h = f32(extractBits(q.x, 20u, 5u) + 1u);
    let face = extractBits(q.x, 25u, 3u);
    let flip = extractBits(q.x, 28u, 1u);
    // Rotating the corner order keeps CCW winding but moves the diagonal.
    let corner = ((vi & 3u) + flip) & 3u;

    // Extent of the (possibly merged) quad's box: u axis gets w, v axis gets h.
    let size = select(select(vec3(w, h, 1.), vec3(w, 1., h), face < 4u), vec3(1., h, w), face < 2u);
    let unit = CORNERS[face * 4u + corner];
    var local = vec3<f32>(p) + unit * size;
    // Water surface (flag bit 16): drop the quad's top corners by 2/16.
    // Mirrored by `decode_corner_f` in mesh.rs.
    let lowered = extractBits(q.y, 16u, 1u);
    local.y -= f32(lowered) * (2.0 / 16.0) * unit.y;
    let rel = vec3<f32>(c.xyz - camera.cam_block.xyz) + local;

    var out: VertexOut;
    out.clip = camera.view_proj * vec4<f32>(rel, 1.0);
    out.view = rel - camera.eye_frac.xyz;
    out.uv = UVS[corner] * vec2(w, h); // the sampler repeats
    out.layer = extractBits(q.y, 0u, 16u);
    // Per corner: 2-bit AO, and light as integer level (word 3) plus two
    // fraction bits (word 2), i.e. the 4-sample smooth-light sum / 4.
    let ao = extractBits(q.z, corner * 2u, 2u);
    let sky = extractBits(q.w, corner * 8u + 4u, 4u) * 4u + extractBits(q.z, 8u + corner * 4u, 2u);
    let blk = extractBits(q.w, corner * 8u, 4u) * 4u + extractBits(q.z, 10u + corner * 4u, 2u);
    // Minecraft's AO steps (1, 0.8, 0.6, 0.4) act on gamma-space colour;
    // linearised here so they read the same on our linear albedo.
    let ao_f = pow(0.4 + 0.2 * f32(ao), 2.2);
    out.light = vec3(f32(sky) / 4.0, f32(blk) / 4.0, ao_f * SHADE[face]);
    return out;
}

// Water: the shared vertex, the animated layer, and the corner's depth
// (quad word 1 bits 18 + 3k, mirrored by `Quad::pack`; a test checks).
@vertex
fn vs_water(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> WaterOut {
    let v = vertex(vi, slot);
    let q = quads[u32(chunks[slot].w) + (vi >> 2u)];
    let corner = ((vi & 3u) + extractBits(q.x, 28u, 1u)) & 3u;
    var out: WaterOut;
    out.clip = v.clip;
    out.uv = v.uv;
    out.layer = select(v.layer, u32(camera.water.w), v.layer == WATER_TEX);
    out.view = v.view;
    out.light = v.light;
    out.depth = f32(extractBits(q.y, 18u + 3u * corner, 3u));
    out.top = select(0u, 1u, extractBits(q.x, 25u, 3u) == 2u);
    return out;
}

// Expands corner `vi & 3` of quad `vi >> 2` of chunk slot `slot`: the
// water pass's copy of `vs_main`'s body. `vs_main` keeps its own inline
// copy: calling this from it changed ~70 terrain pixels by 1-2 levels on
// Metal (different instruction scheduling), and day frames must stay
// bit-identical. A test keeps the two bodies equal.
fn vertex(vi: u32, slot: u32) -> VertexOut {
    let c = chunks[slot];
    let q = quads[u32(c.w) + (vi >> 2u)];

    let p = vec3<u32>(extractBits(q.x, 0u, 5u), extractBits(q.x, 5u, 5u), extractBits(q.x, 10u, 5u));
    let w = f32(extractBits(q.x, 15u, 5u) + 1u);
    let h = f32(extractBits(q.x, 20u, 5u) + 1u);
    let face = extractBits(q.x, 25u, 3u);
    let flip = extractBits(q.x, 28u, 1u);
    // Rotating the corner order keeps CCW winding but moves the diagonal.
    let corner = ((vi & 3u) + flip) & 3u;

    // Extent of the (possibly merged) quad's box: u axis gets w, v axis gets h.
    let size = select(select(vec3(w, h, 1.), vec3(w, 1., h), face < 4u), vec3(1., h, w), face < 2u);
    let unit = CORNERS[face * 4u + corner];
    var local = vec3<f32>(p) + unit * size;
    // Water surface (flag bit 16): drop the quad's top corners by 2/16.
    // Mirrored by `decode_corner_f` in mesh.rs.
    let lowered = extractBits(q.y, 16u, 1u);
    local.y -= f32(lowered) * (2.0 / 16.0) * unit.y;
    let rel = vec3<f32>(c.xyz - camera.cam_block.xyz) + local;

    var out: VertexOut;
    out.clip = camera.view_proj * vec4<f32>(rel, 1.0);
    out.view = rel - camera.eye_frac.xyz;
    out.uv = UVS[corner] * vec2(w, h); // the sampler repeats
    out.layer = extractBits(q.y, 0u, 16u);
    // Per corner: 2-bit AO, and light as integer level (word 3) plus two
    // fraction bits (word 2), i.e. the 4-sample smooth-light sum / 4.
    let ao = extractBits(q.z, corner * 2u, 2u);
    let sky = extractBits(q.w, corner * 8u + 4u, 4u) * 4u + extractBits(q.z, 8u + corner * 4u, 2u);
    let blk = extractBits(q.w, corner * 8u, 4u) * 4u + extractBits(q.z, 10u + corner * 4u, 2u);
    // Minecraft's AO steps (1, 0.8, 0.6, 0.4) act on gamma-space colour;
    // linearised here so they read the same on our linear albedo.
    let ao_f = pow(0.4 + 0.2 * f32(ao), 2.2);
    out.light = vec3(f32(sky) / 4.0, f32(blk) / 4.0, ao_f * SHADE[face]);
    return out;
}

// Minecraft's light-level curve.
fn bright(l: f32) -> f32 {
    let f = l / 15.0;
    return f / (4.0 - 3.0 * f);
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
// linearisation for the sRGB target. Mirrored by `atmosphere::light_mult`.
fn light_mult(sky: f32, blk: f32) -> vec3<f32> {
    var p = bright(sky) * camera.sky_light.rgb + warm(bright(blk)) * camera.block_light.rgb;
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
fn lit(albedo: vec3<f32>, light: vec3<f32>) -> vec3<f32> {
    var c = albedo * light_mult(light.x, light.y) * light.z;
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
        let a = sqrt(2.0 * (1.0 - ct)); // ≈ the angle to the sun
        c += HALO * up * (0.3 * exp(-a / 0.05) + 0.06 * exp(-a / 0.25));
    }
    return c;
}

// Cylindrical distance fog toward the sky colour along the same ray, so a
// fully fogged block is exactly the sky behind it. Horizontal distance
// matches how chunks are loaded (columns), see `atmosphere::fog_range`.
// Underwater (`fog.w = 1`) the fog is spherical, short and exponential
// (scale fog.y / 4 = 6 blocks: 0.49 at 4 blocks, 0.98 at 24), toward the
// water colour the renderer puts in both sky colours.
fn apply_fog(c: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    let under = camera.fog.w > 0.5;
    let d = select(length(view.xz), length(view), under);
    let f = select(smoothstep(camera.fog.x, camera.fog.y, d), 1.0 - exp(-d * 4.0 / camera.fog.y), under);
    // Most fragments are nearer than the fog start: skip the sky colour (a
    // coherent branch, by distance).
    if f <= 0.0 {
        return c;
    }
    return mix(c, sky_base(normalize(view)), f);
}

// Opaque pass. Never `discard` here: on tile-based GPUs it disables hidden
// surface removal for the whole draw.
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    return vec4<f32>(apply_fog(lit(color.rgb, in.light), in.view), 1.0);
}

// Cutout pass (fancy leaves): alpha-tested, depth-written, after the opaque
// pass. The sample comes before the discard (uniform control flow).
@fragment
fn fs_cutout(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    if color.a < 0.5 {
        discard;
    }
    return vec4<f32>(apply_fog(lit(color.rgb, in.light), in.view), 1.0);
}

// Luma of the water tile's base colour (`texture::WATER_BASE`, linear;
// a test checks): the ripple pattern's brightness in Snell's window.
const WATER_BASE_LUMA: f32 = 0.1372;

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
    if camera.fog.w > 0.5 && !front && in.top == 1u {
        let c_up = normalize(in.view).y;
        let window = smoothstep(0.64, 0.69, c_up);
        let ripple = dot(color.rgb, LUMA) / WATER_BASE_LUMA;
        // The mirrored water (the fog colour) keeps half the ripple
        // pattern, so the surface still reads as a ceiling.
        let tir = camera.sky_horizon.rgb * mix(1.0, ripple, 0.5);
        let rgb = mix(tir, camera.water.rgb * ripple, window);
        return vec4<f32>(apply_fog(rgb, in.view), mix(1.0, 0.6, window));
    }
    let k = 1.0 - exp(-in.depth / 2.5);
    var alpha = mix(0.50, 0.88, k);
    let tint = mix(vec3(1.02, 1.10, 1.04), vec3(1.0), k);
    var c = lit(color.rgb * tint, in.light);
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
    let far = smoothstep(0.5 * camera.fog.x, camera.fog.x, length(in.view.xz)) * (1.0 - camera.fog.w);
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
        // sky (an added sun washed its rim into one white square); Phase 6
        // HDR can make the sun additive and brighter than 1.
        let sun = body(dir, s, 0.1, SUN_LAYER, px) * smoothstep(-0.02, 0.02, s.y);
        c = c * (1.0 - sun.a) + sun.rgb;
        let moon = body(dir, -s, 0.07, MOON_LAYER, px) * smoothstep(-0.02, 0.02, -s.y);
        c = c * (1.0 - moon.a) + moon.rgb;
    }
    // ±0.5 of an 8-bit step in the output (sRGB) space: no banding in the
    // dark night gradient (until the Phase 6 HDR target).
    let d = (ign(in.clip.xy) - 0.5) / 255.0;
    c = pow(max(pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)) + d, vec3(0.0)), vec3(2.2));
    return vec4<f32>(c, 1.0);
}
