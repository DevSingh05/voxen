// Selection outline: the 12 edges of the targeted block as screen-space
// quads (6 vertices each, 72 in all, from `vertex_index`; no buffers).
// See docs/design/phase4-player.md §6.
//
// No depth bias (wgpu forbids it on line topologies, and these are
// triangles anyway): edges are pulled toward the eye by 1/256 of their
// distance (Minecraft's view-space shrink), so they pass `GreaterEqual`
// against the block's own faces while back edges stay hidden.

// Must match `struct Camera` in shader.wgsl (a test compares the two).
struct Camera {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_block: vec4<i32>,
    eye_frac: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    fog: vec4<f32>,
    sun_dir: vec4<f32>,
    sky_light: vec4<f32>,
    block_light: vec4<f32>,
    glow: vec4<f32>,
    misc: vec4<f32>,
    water: vec4<f32>,
    lod: vec4<f32>,
    hdr: vec4<f32>,
};

// Must match `OutlineUniform` in renderer.rs (a test checks the fields).
struct Outline {
    // xyz = target block − cam_block, w = 1 when drawn.
    block: vec4<i32>,
    // x = inflate (blocks), y = width (px), zw = viewport size (px).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> outline: Outline;

const VIEW_SHRINK: f32 = 1.0 - 1.0 / 256.0;
// Just beyond the 0.05 near plane: segments are clipped to it in clip space
// (`clip.w` is the view depth), so an edge passing beside the head never
// projects through the eye into a screen-crossing streak.
const W_MIN: f32 = 0.051;

// Corner i of the box has offsets (i & 1, (i >> 1) & 1, (i >> 2) & 1).
const EDGES = array<vec2<u32>, 12>(
    vec2(0u, 1u), vec2(2u, 3u), vec2(4u, 5u), vec2(6u, 7u), // along x
    vec2(0u, 2u), vec2(1u, 3u), vec2(4u, 6u), vec2(5u, 7u), // along y
    vec2(0u, 4u), vec2(1u, 5u), vec2(2u, 6u), vec2(3u, 7u), // along z
);
// Per quad vertex: (end 0 = a / 1 = b, side −1 / +1).
const ENDS = array<vec2<f32>, 6>(
    vec2(0., -1.), vec2(1., -1.), vec2(1., 1.),
    vec2(0., -1.), vec2(1., 1.), vec2(0., 1.),
);

fn corner(i: u32) -> vec3<f32> {
    let bits = vec3<f32>(f32(i & 1u), f32((i >> 1u) & 1u), f32((i >> 2u) & 1u));
    let inflate = outline.params.x;
    let q = vec3<f32>(outline.block.xyz) + mix(vec3(-inflate), vec3(1.0 + inflate), bits);
    // Shrink toward the eye (positions are relative to cam_block).
    let eye = camera.eye_frac.xyz;
    return eye + (q - eye) * VIEW_SHRINK;
}

@vertex
fn vs_outline(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let e = EDGES[vi / 6u];
    let k = ENDS[vi % 6u];
    var a = camera.view_proj * vec4<f32>(corner(e.x), 1.0);
    var b = camera.view_proj * vec4<f32>(corner(e.y), 1.0);
    if a.w < W_MIN && b.w < W_MIN {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0); // behind the eye: degenerate
    }
    if a.w < W_MIN {
        a = mix(a, b, (W_MIN - a.w) / (b.w - a.w));
    } else if b.w < W_MIN {
        b = mix(b, a, (W_MIN - b.w) / (a.w - b.w));
    }
    let vp = outline.params.zw;
    let sa = a.xy / a.w * 0.5 * vp;
    let sb = b.xy / b.w * 0.5 * vp;
    let d = sb - sa;
    let len = length(d);
    let dir = select(vec2<f32>(1.0, 0.0), d / len, len > 1e-4);
    let perp = vec2<f32>(-dir.y, dir.x);
    let half_w = 0.5 * outline.params.y;
    let at_b = k.x > 0.5;
    let c = select(a, b, at_b);
    // Extend past each end by half the width: square joints at corners.
    let along = select(-1.0, 1.0, at_b);
    let off = k.y * half_w * perp + along * half_w * dir;
    return c + vec4<f32>(off / (0.5 * vp) * c.w, 0.0, 0.0);
}

// Black at alpha 0.4 blended in gamma space (Minecraft's look) darkens to
// 0.6 of the sRGB value; the world pass blends in linear space, where that
// is 0.6^2.2 ≈ 0.33, so alpha 0.67 here.
@fragment
fn fs_outline() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 0.67);
}
