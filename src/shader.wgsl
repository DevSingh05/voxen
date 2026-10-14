// Block shader. Vertex pulling: there are no vertex buffers. Each 16-byte quad
// in the `quads` pool expands to 4 vertices; see docs/design/phase2-chunks.md
// §7 for the bit layout (mirrored by `Quad::pack` in mesh.rs).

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

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) layer: u32,
    @location(2) shade: f32,
    // Eye → vertex, in blocks; drives fog.
    @location(3) view: vec3<f32>,
};

// Brightness for a 2-bit AO value (3 = unoccluded). Placeholder curve until
// Phase 5; it must stay 1.0 at 3 so unlit output matches Phase 1.
fn ao_factor(ao: u32) -> f32 {
    return 0.4 + 0.2 * f32(ao);
}

// Brightness for a 4-bit light level. Placeholder until Phase 5.
fn light_factor(level: u32) -> f32 {
    return f32(level) / 15.0;
}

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
    let ao = extractBits(q.z, corner * 2u, 2u);
    let sky = extractBits(q.w, corner * 8u + 4u, 4u);
    out.shade = SHADE[face] * ao_factor(ao) * light_factor(sky);
    return out;
}

// Sky colour along `dir`: horizon to zenith; below the horizon stays at the
// horizon colour. Mirrored by `atmosphere::sky_color`. The curve 1 - (1 - y)²
// rises quickly but with a finite slope (2) at the horizon; `sqrt` had an
// infinite one there, which showed as a bright crease line.
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let s = 1.0 - clamp(dir.y, 0.0, 1.0);
    let t = 1.0 - s * s;
    return mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t);
}

// Cylindrical distance fog toward the sky colour along the same ray, so a
// fully fogged block is exactly the sky behind it. Horizontal distance
// matches how chunks are loaded (columns), see `atmosphere::fog_range`.
// Underwater (`fog.w = 1`) the fog is spherical and short, toward the water
// colour the renderer puts in both sky colours.
fn apply_fog(c: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    let d = select(length(view.xz), length(view), camera.fog.w > 0.5);
    let f = smoothstep(camera.fog.x, camera.fog.y, d);
    return mix(c, sky(normalize(view)), f);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    return vec4<f32>(apply_fog(color.rgb * in.shade, in.view), 1.0);
}

// Translucent pass (water): same vertex stage, texture alpha kept for
// blending. Drawn after the sky with depth writes off.
@fragment
fn fs_water(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    return vec4<f32>(apply_fog(color.rgb * in.shade, in.view), color.a);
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

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    // A point on the near plane (depth 1 under reversed-Z) along this pixel.
    let p = camera.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(p.xyz / p.w - camera.eye_frac.xyz);
    return vec4<f32>(sky(dir), 1.0);
}
