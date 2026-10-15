// GPU-driven chunk culling (Phase 6a, docs/design/phase6a-performance.md §6).
//
// Every resident opaque face range, cutout range and LOD quadrant range
// (opaque faces and water) is split into meshlets of up to 128 quads with a
// tight box. Three dispatches turn them into four *in-order* lists of
// visible meshlets (`meshlet::DrawList`: opaque, cross-fading, cutout, LOD
// water), with no atomics (so the draw order, and therefore depth ties, is
// deterministic for a given layout):
//   cull_local:   per meshlet, the visibility test and its list (mirrored
//                 on the CPU by `meshlet::meshlet_list`), then a workgroup
//                 scan of the 4 one-hot counts;
//   cull_scan:    one workgroup scans the per-group sums and writes the
//                 instance count of each list's indirect draw;
//   cull_scatter: each visible meshlet writes its index into its list.
// Each list is then one `draw_indexed_indirect` (768 indices per instance;
// `vs_meshlet*` in shader.wgsl).

// Must match `GpuMeshlet` in meshlet.rs (a test checks the field order).
struct Meshlet {
    slot: u32,
    // First quad in the pool.
    first: u32,
    // bits 0-6 count - 1, 7-9 face (6 = any), 10-11 quadrant, 12-13 class
    // (0 opaque, 1 cutout, 2 LOD water), 31 free entry.
    info: u32,
    pad0: u32,
    // x | y << 9 | z << 18; x and z in cells (blocks × 2^level), y in blocks.
    lo: u32,
    hi: u32,
    pad1: u32,
    pad2: u32,
};

// Must match `CullParams` in gpu_cull.rs (a test checks the field order).
struct CullParams {
    // Left, right, bottom, top, near, far (`frustum::Frustum`; the camera's
    // far plane is the pass-all plane: reversed infinite Z).
    planes: array<vec4<f32>, 6>,
    cam_block: vec4<i32>,
    // xyz = the eye inside `cam_block`, w = draw distance (0 = none): boxes
    // wholly farther (horizontally) are past the fog end, sky-coloured.
    cam_frac: vec4<f32>,
    // x = meshlet entries to test, y = workgroups of `cull_local`,
    // z = face test (bits 0-7: 0 = toward the eye, 1 = off, 2 = the fixed
    // mask in bits 8-13: a shadow cascade's light-away faces), w = list
    // stride.
    counts: vec4<u32>,
};

struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

const LISTS: u32 = 4u;
// No list: not drawn.
const NONE: u32 = 4u;

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage, read> chunks: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read> slot_info: array<vec2<u32>>;
// Per meshlet: list << 28 | its list's visible meshlets before it in its
// workgroup (list NONE: not drawn).
@group(0) @binding(4) var<storage, read_write> local_offsets: array<u32>;
// Per workgroup: its visible count per list, then (after cull_scan) its
// base per list.
@group(0) @binding(5) var<storage, read_write> sums: array<vec4<u32>>;
// List k occupies entries k·stride .. k·stride + its count.
@group(0) @binding(6) var<storage, read_write> visible: array<u32>;
@group(0) @binding(7) var<storage, read_write> args: array<DrawArgs, 4>;

const WG: u32 = 256u;
var<workgroup> scan: array<vec4<u32>, 256>;

fn unpack9(v: u32) -> vec3<f32> {
    return vec3<f32>(f32(v & 511u), f32((v >> 9u) & 511u), f32((v >> 18u) & 511u));
}

fn meshlet_list(i: u32) -> u32 {
    let m = meshlets[i];
    if (m.info & 0x80000000u) != 0u {
        return NONE;
    }
    let quadrant = (m.info >> 10u) & 3u;
    let face = (m.info >> 7u) & 7u;
    let cls = (m.info >> 12u) & 3u;
    let info = slot_info[m.slot];
    // Owned by this tile (chunks: every quadrant bit while shown).
    if ((info.x >> quadrant) & 1u) == 0u {
        return NONE;
    }
    let c = chunks[m.slot];
    let level = u32(max(-c.y, 0));
    let s = f32(1u << level);
    let scale = vec3(s, 1.0, s);
    // Integer subtraction first: exact at any distance from the origin.
    let origin = vec3<f32>(vec3<i32>(c.x, max(c.y, 0), c.z) - params.cam_block.xyz);
    let bmin = origin + unpack9(m.lo) * scale;
    let bmax = origin + unpack9(m.hi) * scale;
    let e = params.cam_frac.xz;
    let d = max(max(bmin.xz - e, e - bmax.xz), vec2(0.0));
    let dist = params.cam_frac.w;
    if dist > 0.0 && dot(d, d) > dist * dist {
        return NONE;
    }
    for (var p = 0u; p < 6u; p++) {
        let pl = params.planes[p];
        let v = select(bmin, bmax, pl.xyz >= vec3(0.0));
        if dot(pl.xyz, v) + pl.w < 0.0 {
            return NONE;
        }
    }
    // Face direction: +a faces only when the eye is past the box minimum on
    // that axis, -a faces when it is before the maximum.
    let mode = params.counts.z & 255u;
    if face < 6u && mode == 2u && ((params.counts.z >> (8u + face)) & 1u) == 0u {
        return NONE;
    }
    if face < 6u && mode == 0u {
        let axis = face >> 1u;
        let eye = params.cam_frac[axis];
        if (face & 1u) == 0u && !(eye > bmin[axis]) {
            return NONE;
        }
        if (face & 1u) == 1u && !(eye < bmax[axis]) {
            return NONE;
        }
    }
    if cls == 0u {
        // A cross-fading quadrant dithers in the fade pipeline.
        return select(0u, 1u, ((info.y >> (8u * quadrant)) & 255u) != 0u);
    }
    return cls + 1u;
}

fn one_hot(list: u32) -> vec4<u32> {
    return select(vec4(0u), vec4(1u), vec4(list) == vec4(0u, 1u, 2u, 3u));
}

// Hillis-Steele inclusive scan of `scan` (all 256 entries).
fn scan_workgroup(lid: u32) {
    for (var off = 1u; off < WG; off <<= 1u) {
        var add = vec4(0u);
        if lid >= off {
            add = scan[lid - off];
        }
        workgroupBarrier();
        scan[lid] += add;
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn cull_local(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    var list = NONE;
    if i < params.counts.x {
        list = meshlet_list(i);
    }
    let mine = one_hot(list);
    scan[lid.x] = mine;
    workgroupBarrier();
    scan_workgroup(lid.x);
    if i < params.counts.x {
        // Exclusive offset within its list (0 when not drawn).
        let before = scan[lid.x] - mine;
        var off = 0u;
        if list < LISTS {
            off = before[list];
        }
        local_offsets[i] = (list << 28u) | off;
    }
    if lid.x == WG - 1u {
        sums[wid.x] = scan[WG - 1u];
    }
}

// One workgroup: exclusive scan of the group sums, in tiles of 256.
@compute @workgroup_size(256)
fn cull_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let groups = params.counts.y;
    var carry = vec4(0u);
    for (var base = 0u; base < groups; base += WG) {
        let g = base + lid.x;
        var v = vec4(0u);
        if g < groups {
            v = sums[g];
        }
        scan[lid.x] = v;
        workgroupBarrier();
        scan_workgroup(lid.x);
        if g < groups {
            sums[g] = carry + scan[lid.x] - v;
        }
        let total = scan[WG - 1u];
        workgroupBarrier();
        carry += total;
    }
    if lid.x < LISTS {
        args[lid.x].instance_count = carry[lid.x];
    }
}

@compute @workgroup_size(256)
fn cull_scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = gid.x;
    if i >= params.counts.x {
        return;
    }
    let l = local_offsets[i];
    let list = l >> 28u;
    if list < LISTS {
        visible[list * params.counts.w + sums[wid.x][list] + (l & 0x0FFFFFFFu)] = i;
    }
}
