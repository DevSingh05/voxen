// UI pass: vertex-pulled quads from a storage buffer (6 vertices each), drawn
// after the world through a non-sRGB (gamma) view of the same target, so UI
// colours are plain sRGB bytes that blend like any 2D toolkit and the
// crosshair inverts encoded values. See docs/design/phase4-player.md §7.

struct Ui {
    // (width, height, 1 / width, 1 / height) in physical pixels.
    screen: vec4<f32>,
    // x = 1 when the target is an sRGB view (no gamma view available):
    // UI colours are linearised here instead.
    flags: vec4<f32>,
};

// Must match `UiQuad` in ui/mod.rs (a test parses the fields). Stride 48.
struct UiQuad {
    origin: vec2<f32>,
    axis_u: vec2<f32>,
    axis_v: vec2<f32>,
    uv_min: vec2<f32>,
    uv_size: vec2<f32>,
    color: u32,
    mode: u32,
};

@group(0) @binding(0) var<uniform> ui: Ui;
@group(0) @binding(1) var<storage, read> quads: array<UiQuad>;
@group(0) @binding(2) var font: texture_2d<f32>;
@group(0) @binding(3) var blocks: texture_2d_array<f32>;
@group(0) @binding(4) var block_sampler: sampler;

const CORNER_INDEX = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
const CORNERS = array<vec2<f32>, 4>(vec2(0., 0.), vec2(1., 0.), vec2(1., 1.), vec2(0., 1.));

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) mode: u32,
};

@vertex
fn vs_ui(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VertexOut {
    let q = quads[ii];
    let c = CORNERS[CORNER_INDEX[vi]];
    let p = q.origin + c.x * q.axis_u + c.y * q.axis_v;
    var out: VertexOut;
    out.clip = vec4<f32>(p.x * 2.0 * ui.screen.z - 1.0, 1.0 - p.y * 2.0 * ui.screen.w, 0.0, 1.0);
    out.uv = q.uv_min + c * q.uv_size;
    out.color = unpack4x8unorm(q.color);
    out.mode = q.mode;
    return out;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, c <= vec3(0.04045));
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3(0.0031308));
}

@fragment
fn fs_ui(in: VertexOut) -> @location(0) vec4<f32> {
    let kind = in.mode & 3u;
    var out: vec4<f32>;
    if kind == 2u {
        // Block texture (icons): the sampler returns linear colour; shade it
        // (color.rgb is the face shade) and encode for the gamma view.
        let layer = (in.mode >> 8u) & 255u;
        let t = textureSampleLevel(blocks, block_sampler, in.uv / 16.0, layer, 0.0);
        let lin = t.rgb * in.color.rgb;
        out = vec4<f32>(select(to_srgb(lin), lin, ui.flags.x > 0.5), t.a * in.color.a);
        return out;
    }
    out = in.color;
    if kind == 1u {
        // Integer scale and positions put every pixel centre on one texel.
        let a = textureLoad(font, vec2<i32>(floor(in.uv)), 0).r;
        out.a *= a;
    }
    if ui.flags.x > 0.5 {
        out = vec4<f32>(to_linear(out.rgb), out.a);
    }
    return out;
}
