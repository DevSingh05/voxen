// Block shader. Vertex pulling: there are no vertex buffers. Each 16-byte quad
// in the `quads` pool expands to 4 vertices; see docs/design/phase2-chunks.md
// §7 for the bit layout (mirrored by `Quad::pack` in mesh.rs).

struct Camera {
    view_proj: mat4x4<f32>,
    // Integer block the eye is in. Chunk origins are made relative to it with
    // integer math, so precision doesn't degrade far from the world origin.
    cam_block: vec4<i32>,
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
    let local = vec3<f32>(p) + CORNERS[face * 4u + corner] * size;
    let rel = vec3<f32>(c.xyz - camera.cam_block.xyz) + local;

    var out: VertexOut;
    out.clip = camera.view_proj * vec4<f32>(rel, 1.0);
    out.uv = UVS[corner] * vec2(w, h); // the sampler repeats
    out.layer = extractBits(q.y, 0u, 16u);
    let ao = extractBits(q.z, corner * 2u, 2u);
    let sky = extractBits(q.w, corner * 8u + 4u, 4u);
    out.shade = SHADE[face] * ao_factor(ao) * light_factor(sky);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(block_textures, block_sampler, in.uv, in.layer);
    return vec4<f32>(color.rgb * in.shade, 1.0);
}
