// Post-processing (docs/design/phase6b-visuals.md §4-5): the bloom chain
// (Jimenez 2014 dual filter: 13-tap downsample with a Karis average on the
// first mip and a soft threshold, 3×3 tent upsample) and the tonemap from
// the HDR target to the sRGB output. The chain runs as one compute pass of
// dispatches (`cs_*`; every render pass costs frame-thread time) or, without
// compute shaders, as fullscreen-triangle fragment passes (`fs_*`): the same
// maths through the same helpers. Constants are mirrored by `hdr.rs` (a
// test checks).

// Must match `PostUniform` in post.rs (a test checks the field order).
struct Post {
    // x = exposure, y = bloom composite weight (strength · BLOOM_MAX /
    // levels; 0 = off), z = 1 if mip 1 exists (the last upsample happens
    // here), w = 0.
    params: vec4<f32>,
};

// Bloom steps: the source (HDR target or a bloom mip) and its sampler, the
// up steps' base (D_i, read texel-exact) and, for compute, the target.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(6) var base: texture_2d<f32>;
@group(0) @binding(7) var dst: texture_storage_2d<rgba16float, write>;

// Tonemap: the HDR target (exact texels), bloom D_0 and the last upsample's
// source U_1 (bilinear) and the parameters (its own binding numbers: one
// module, two layouts).
@group(0) @binding(2) var hdr: texture_2d<f32>;
@group(0) @binding(3) var bloom: texture_2d<f32>;
@group(0) @binding(4) var bloom_sampler: sampler;
@group(0) @binding(5) var<uniform> post: Post;
@group(0) @binding(8) var bloom_up: texture_2d<f32>;

const TONEMAP_START: f32 = 0.85;
const TONEMAP_DESAT: f32 = 0.15;
const BLOOM_THRESHOLD: f32 = 1.2;
const BLOOM_KNEE: f32 = 0.2;
const BLOOM_CLAMP: f32 = 64.0;
const LUMA = vec3(0.2126, 0.7152, 0.0722);

struct FullOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// A triangle covering the screen; uv (0, 0) at the top left.
@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FullOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: FullOut;
    out.clip = vec4<f32>(uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

// One bilinear tap, guarded: NaN → 0, fp16 overflow clamped.
fn tap(uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(src, src_sampler, uv, 0.0).rgb;
    return select(vec3(0.0), min(c, vec3(BLOOM_CLAMP)), c == c);
}

// Karis average of a 4-tap box: bright texels weigh less (no fireflies).
fn karis(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let wa = 1.0 / (1.0 + dot(a, LUMA));
    let wb = 1.0 / (1.0 + dot(b, LUMA));
    let wc = 1.0 / (1.0 + dot(c, LUMA));
    let wd = 1.0 / (1.0 + dot(d, LUMA));
    return (a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd);
}

// The 13 taps around `uv` at the source's texel spacing, as 5 overlapping
// 4-texel boxes: centre (weight 0.5) and 4 corners (0.125 each).
fn down13(uv: vec2<f32>, first: bool) -> vec3<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    let a = tap(uv + t * vec2(-2.0, -2.0));
    let b = tap(uv + t * vec2(0.0, -2.0));
    let c = tap(uv + t * vec2(2.0, -2.0));
    let d = tap(uv + t * vec2(-2.0, 0.0));
    let e = tap(uv);
    let f = tap(uv + t * vec2(2.0, 0.0));
    let g = tap(uv + t * vec2(-2.0, 2.0));
    let h = tap(uv + t * vec2(0.0, 2.0));
    let i = tap(uv + t * vec2(2.0, 2.0));
    let j = tap(uv + t * vec2(-1.0, -1.0));
    let k = tap(uv + t * vec2(1.0, -1.0));
    let l = tap(uv + t * vec2(-1.0, 1.0));
    let m = tap(uv + t * vec2(1.0, 1.0));
    if first {
        return karis(j, k, l, m) * 0.5
            + (karis(a, b, d, e) + karis(b, c, e, f) + karis(d, e, g, h) + karis(e, f, h, i)) * 0.125;
    }
    return (j + k + l + m) * 0.125
        + (a + c + g + i) * 0.03125
        + (b + d + f + h) * 0.0625
        + e * 0.125;
}

// HDR → bloom D_0: Karis-averaged 13 taps, then the soft threshold on the
// brightest channel (quadratic knee): only energy above ~1 blooms.
fn first(uv: vec2<f32>) -> vec3<f32> {
    let c = down13(uv, true);
    let br = max(c.r, max(c.g, c.b));
    var q = clamp(br - BLOOM_THRESHOLD + BLOOM_KNEE, 0.0, 2.0 * BLOOM_KNEE);
    q = q * q / (4.0 * BLOOM_KNEE);
    return c * max(q, br - BLOOM_THRESHOLD) / max(br, 1e-4);
}

// U_{i+1} (or D_last) → U_i: a 3×3 tent (1-2-1 / 16) at the source's texel
// spacing, added onto D_i (texel `px`).
fn up(uv: vec2<f32>, px: vec2<i32>) -> vec3<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    var c = tap(uv) * 4.0;
    c += (tap(uv + vec2(-t.x, 0.0)) + tap(uv + vec2(t.x, 0.0)) + tap(uv + vec2(0.0, -t.y)) + tap(uv + vec2(0.0, t.y))) * 2.0;
    c += tap(uv + vec2(-t.x, -t.y)) + tap(uv + vec2(t.x, -t.y)) + tap(uv + vec2(-t.x, t.y)) + tap(uv + vec2(t.x, t.y));
    return textureLoad(base, px, 0).rgb + c / 16.0;
}

@fragment
fn fs_first(in: FullOut) -> @location(0) vec4<f32> {
    return vec4(first(in.uv), 1.0);
}

@fragment
fn fs_down(in: FullOut) -> @location(0) vec4<f32> {
    return vec4(down13(in.uv, false), 1.0);
}

@fragment
fn fs_up(in: FullOut) -> @location(0) vec4<f32> {
    return vec4(up(in.uv, vec2<i32>(in.clip.xy)), 1.0);
}

// Compute steps: one invocation per target texel, the uv of its centre
// (what the fullscreen triangle interpolates).
fn texel_uv(id: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(id) + 0.5) / vec2<f32>(textureDimensions(dst));
}

@compute @workgroup_size(8, 8)
fn cs_first(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    textureStore(dst, id.xy, vec4(first(texel_uv(id.xy)), 1.0));
}

@compute @workgroup_size(8, 8)
fn cs_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    textureStore(dst, id.xy, vec4(down13(texel_uv(id.xy), false), 1.0));
}

@compute @workgroup_size(8, 8)
fn cs_up(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    textureStore(dst, id.xy, vec4(up(texel_uv(id.xy), vec2<i32>(id.xy)), 1.0));
}

// Khronos PBR Neutral, highlight shoulder only (no toe): the identity for
// max(c) ≤ 0.85, a hue-preserving roll-off above, a little desaturation
// toward white. Mirrored by `hdr::neutral`.
fn neutral(c0: vec3<f32>) -> vec3<f32> {
    var c = c0;
    let pk = max(c.r, max(c.g, c.b));
    if pk <= TONEMAP_START {
        return c;
    }
    let d = 1.0 - TONEMAP_START;
    let np = 1.0 - d * d / (pk + d - TONEMAP_START);
    c *= np / pk;
    let g = 1.0 - 1.0 / (TONEMAP_DESAT * (pk - np) + 1.0);
    return mix(c, vec3(np), g);
}

fn srgb_oetf(x: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3(0.0031308));
}

fn srgb_eotf(x: vec3<f32>) -> vec3<f32> {
    return select(pow((x + 0.055) / 1.055, vec3(2.4)), x / 12.92, x <= vec3(0.04045));
}

// Interleaved gradient noise (the same pattern as shader.wgsl).
fn ign(xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

// HDR (+ bloom) → the sRGB output view: exposure, the tonemap, then ±0.5 of
// an 8-bit step of dither in encoded sRGB (no banding in dark gradients);
// decoded again because the sRGB view re-encodes exactly.
@fragment
fn fs_tonemap(in: FullOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.clip.xy);
    var c = textureLoad(hdr, px, 0).rgb;
    if post.params.y > 0.0 {
        var b = textureSampleLevel(bloom, bloom_sampler, in.uv, 0.0).rgb;
        if post.params.z > 0.5 {
            // The last upsample (U_1 → 0) folded in: 4 bilinear taps half
            // a U_1 texel apart (a 3×3 tent, like `up`, in 4 fetches at
            // full resolution).
            let h = 0.5 / vec2<f32>(textureDimensions(bloom_up));
            var u = textureSampleLevel(bloom_up, bloom_sampler, in.uv + vec2(-h.x, -h.y), 0.0).rgb;
            u += textureSampleLevel(bloom_up, bloom_sampler, in.uv + vec2(h.x, -h.y), 0.0).rgb;
            u += textureSampleLevel(bloom_up, bloom_sampler, in.uv + vec2(-h.x, h.y), 0.0).rgb;
            u += textureSampleLevel(bloom_up, bloom_sampler, in.uv + vec2(h.x, h.y), 0.0).rgb;
            b += u * 0.25;
        }
        c += b * post.params.y;
    }
    // NaN (a degenerate fragment) → black, never propagated.
    c = select(vec3(0.0), c, c == c);
    c = neutral(max(c, vec3(0.0)) * post.params.x);
    let e = srgb_oetf(c) + (ign(in.clip.xy) - 0.5) / 255.0;
    return vec4(srgb_eotf(clamp(e, vec3(0.0), vec3(1.0))), 1.0);
}
