//! Meshlets: blocks of up to [`MESHLET_QUADS`] quads of one range (one
//! opaque face direction, the cutout leaves, or a LOD quadrant's water) with
//! a tight box, the unit of GPU-driven culling (Phase 6a,
//! `docs/design/phase6a-performance.md` §6). Pure: built by the mesher on
//! workers, packed into the 32-byte GPU layout by `ChunkStore`, and tested
//! against a CPU reference of the cull shader ([`meshlet_list`]).

use std::ops::Range;

use glam::{IVec3, Vec3};

use crate::frustum::ViewCull;
use crate::mesh::Quad;

/// Quads per meshlet: one draw instance of 128 × 6 = 768 indices.
pub const MESHLET_QUADS: u32 = 128;
/// Indices per meshlet instance in the indirect draw.
pub const MESHLET_INDICES: u32 = MESHLET_QUADS * 6;

/// `MeshletLocal::face` of a meshlet with mixed face directions (cutout
/// leaves, water): no face-direction test.
pub const FACE_ANY: u8 = 6;

/// What a meshlet's quads are, which decides its draw list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MeshletClass {
    /// Opaque terrain (chunks and LOD tiles).
    Opaque = 0,
    /// Fancy leaves (alpha-tested).
    Cutout = 1,
    /// A LOD tile's water: drawn opaque (it lies beyond the full-detail fog
    /// start, where water is opaque), with the water shading.
    LodWater = 2,
}

/// The cull pass's output lists, one indirect draw each, in this order
/// (`cull.wgsl` writes `args[list]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DrawList {
    /// Opaque meshlets not cross-fading: the discard-free opaque pipeline.
    Opaque = 0,
    /// Opaque meshlets of a cross-fading slot or quadrant (dithered).
    Fade = 1,
    Cutout = 2,
    LodWater = 3,
}

/// Number of [`DrawList`]s.
pub const DRAW_LISTS: usize = 4;

/// A meshlet in mesh-local terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshletLocal {
    /// First quad, relative to the mesh.
    pub first: u32,
    /// 1..=128 quads.
    pub count: u8,
    /// `Face` index of every quad in it, or [`FACE_ANY`].
    pub face: u8,
    /// LOD tile quadrant (0 for chunks).
    pub quadrant: u8,
    pub class: MeshletClass,
    /// Box in quad-local units (x and z in cells, y in blocks), `hi`
    /// exclusive. Ignores the lowered water top (conservative).
    pub lo: [u16; 3],
    pub hi: [u16; 3],
}

/// One range of a mesh to cut into meshlets.
#[derive(Clone, Debug)]
pub struct MeshletRange {
    pub quads: Range<u32>,
    pub face: u8,
    pub quadrant: u8,
    pub class: MeshletClass,
}

/// The box `[lo, hi)` a quad covers, in its position units.
pub fn quad_box(q: Quad) -> ([u32; 3], [u32; 3]) {
    let w0 = q.0[0];
    let bits = |s: u32, n: u32| (w0 >> s) & ((1 << n) - 1);
    let p = [bits(0, 5), bits(5, 5) | bits(29, 3) << 5, bits(10, 5)];
    let (w, h) = (bits(15, 5) + 1, bits(20, 5) + 1);
    let size = match bits(25, 3) {
        0 | 1 => [1, h, w],
        2 | 3 => [w, 1, h],
        _ => [w, h, 1],
    };
    (p, [p[0] + size[0], p[1] + size[1], p[2] + size[2]])
}

/// Splits each range into meshlets of at most [`MESHLET_QUADS`] quads, in
/// order, with tight boxes.
pub fn build_meshlets(quads: &[Quad], ranges: &[MeshletRange]) -> Vec<MeshletLocal> {
    let mut out = Vec::new();
    for r in ranges {
        let mut first = r.quads.start;
        while first < r.quads.end {
            let end = (first + MESHLET_QUADS).min(r.quads.end);
            let (mut lo, mut hi) = ([u32::MAX; 3], [0u32; 3]);
            for q in &quads[first as usize..end as usize] {
                let (a, b) = quad_box(*q);
                for k in 0..3 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
            out.push(MeshletLocal {
                first,
                count: (end - first) as u8,
                face: r.face,
                quadrant: r.quadrant,
                class: r.class,
                lo: lo.map(|v| v as u16),
                hi: hi.map(|v| v as u16),
            });
            first = end;
        }
    }
    out
}

/// GPU layout (`struct Meshlet` in cull.wgsl and shader.wgsl), 32 bytes.
pub type GpuMeshlet = [u32; 8];

/// Word 2 bit 31: an unused entry the cull pass skips.
pub const FREE_BIT: u32 = 1 << 31;
/// A free entry.
pub const FREE: GpuMeshlet = [0, 0, FREE_BIT, 0, 0, 0, 0, 0];

fn pack9(v: [u16; 3]) -> u32 {
    debug_assert!(v.iter().all(|&c| c < 512));
    v[0] as u32 | (v[1] as u32) << 9 | (v[2] as u32) << 18
}

/// Packs meshlet `m` of the mesh in `slot` whose quads start at pool quad
/// `base`. Word 2: bits 0-6 count − 1, 7-9 face, 10-11 quadrant, 12-13
/// class, 31 free.
pub fn pack(slot: u32, base: u32, m: &MeshletLocal) -> GpuMeshlet {
    debug_assert!((1..=MESHLET_QUADS as u8).contains(&m.count));
    [
        slot,
        base + m.first,
        (m.count as u32 - 1)
            | (m.face as u32) << 7
            | (m.quadrant as u32) << 10
            | (m.class as u32) << 12,
        0,
        pack9(m.lo),
        pack9(m.hi),
        0,
        0,
    ]
}

/// What the cull shader knows about a slot: `chunks[slot]` (origin, with
/// LOD tiles at y = −level) and the `slot_info` owner mask and fade bytes.
#[derive(Clone, Copy, Debug)]
pub struct SlotView {
    pub origin: IVec3,
    pub owner: u32,
    pub fades: u32,
}

/// CPU reference of `cull_local`'s per-meshlet test (the shader mirrors it;
/// tests compare it with the direct path): the list a meshlet is drawn in,
/// `None` if it is free, not owned, outside the view or facing away.
pub fn meshlet_list(e: &GpuMeshlet, slot: &SlotView, view: &ViewCull) -> Option<DrawList> {
    if e[2] & FREE_BIT != 0 {
        return None;
    }
    let quadrant = (e[2] >> 10) & 3;
    let face = (e[2] >> 7) & 7;
    let class = (e[2] >> 12) & 3;
    if (slot.owner >> quadrant) & 1 == 0 {
        return None;
    }
    let level = (-slot.origin.y).max(0) as u32;
    let s = (1u32 << level) as f32;
    let scale = Vec3::new(s, 1.0, s);
    let un9 = |w: u32| {
        Vec3::new(
            (w & 511) as f32,
            ((w >> 9) & 511) as f32,
            ((w >> 18) & 511) as f32,
        )
    };
    let origin = IVec3::new(slot.origin.x, slot.origin.y.max(0), slot.origin.z) - view.cam_block;
    let min = origin.as_vec3() + un9(e[4]) * scale;
    let max = origin.as_vec3() + un9(e[5]) * scale;
    if !view.box_visible(min, max) {
        return None;
    }
    if face < FACE_ANY as u32 && view.face_mask(min, max) >> face & 1 == 0 {
        return None;
    }
    let fading = (slot.fades >> (8 * quadrant)) & 0xFF != 0;
    Some(match class {
        0 if fading => DrawList::Fade,
        0 => DrawList::Opaque,
        1 => DrawList::Cutout,
        _ => DrawList::LodWater,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Face;
    use crate::frustum::{Frustum, visible_face_mask};
    use crate::mesh::QuadDesc;
    use glam::UVec3;

    fn quad(pos: UVec3, w: u32, h: u32, face: Face) -> Quad {
        Quad::pack(&QuadDesc {
            pos,
            w,
            h,
            face,
            flip: false,
            layer: 0,
            ao: [3; 4],
            sky: [60; 4],
            block: [0; 4],
            lowered: false,
            emissive: false,
            depth: [0; 4],
        })
    }

    #[test]
    fn meshlets_cover_ranges_and_contain_their_quads() {
        let mut quads = Vec::new();
        for i in 0..300u32 {
            let h = crate::noise::hash32(i, 1, 2);
            quads.push(quad(
                UVec3::new(h & 31, (h >> 5) & 255, (h >> 13) & 31),
                1 + (h >> 18) % 4,
                1 + (h >> 22) % 4,
                Face::from_index(if i < 200 { 2 } else { 4 }),
            ));
        }
        let r = |quads, face, quadrant| MeshletRange {
            quads,
            face,
            quadrant,
            class: MeshletClass::Opaque,
        };
        let ranges = [r(0..200, 2, 0), r(200..200, 3, 0), r(200..300, 4, 1)];
        let ms = build_meshlets(&quads, &ranges);
        assert_eq!(ms.len(), 3, "128 + 72, then 100");
        let mut covered = vec![0; 300];
        for m in &ms {
            assert!((1..=128).contains(&m.count));
            for i in m.first..m.first + m.count as u32 {
                covered[i as usize] += 1;
                assert_eq!(quads[i as usize].face().index() as u8, m.face);
                let (a, b) = quad_box(quads[i as usize]);
                for k in 0..3 {
                    assert!(m.lo[k] as u32 <= a[k] && b[k] <= m.hi[k] as u32);
                }
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
        assert_eq!(ms[2].quadrant, 1);
        let g = pack(7, 1000, &ms[1]);
        assert_eq!((g[0], g[1], g[2] & 127, (g[2] >> 7) & 7), (7, 1128, 71, 2));
        assert_eq!(size_of::<GpuMeshlet>(), 32);
    }

    /// The WGSL `struct Meshlet` is 8 words, in the order packed here.
    #[test]
    fn meshlet_layout_matches_wgsl() {
        for src in [include_str!("cull.wgsl"), include_str!("shader.wgsl")] {
            let start = src.find("struct Meshlet {").expect("struct Meshlet");
            let body = &src[start..start + src[start..].find("};").unwrap()];
            let fields: Vec<&str> = body
                .lines()
                .map(str::trim)
                .filter(|l| !l.starts_with("//") && l.contains(':'))
                .map(|l| l.split(':').next().unwrap().trim())
                .collect();
            assert_eq!(
                fields,
                ["slot", "first", "info", "pad0", "lo", "hi", "pad1", "pad2"]
            );
        }
    }

    /// The GPU test is the direct path's test on a tighter box: every
    /// visible meshlet's (chunk, face) range is one the direct path draws,
    /// and the meshlets drawn never hold more quads than the direct draws.
    #[test]
    fn meshlet_visible_is_within_collect_draws() {
        use crate::camera::Camera;
        use crate::chunk::CHUNK_SIZE;
        use crate::mesh::{MeshScratch, mesh_chunk};
        use crate::world::World;
        let mut w = World::new();
        for i in 0..3000u32 {
            let h = crate::noise::hash32(i, 9, 4);
            let p = glam::IVec3::new(
                (h & 127) as i32 - 64,
                (h >> 7 & 63) as i32,
                (h >> 13 & 127) as i32 - 64,
            );
            w.set_block_or_load(p, crate::block::Block::Stone);
        }
        let meshes: Vec<_> = w
            .sorted_positions()
            .into_iter()
            .filter_map(|p| w.mesh_input(p))
            .map(|i| mesh_chunk(&i, &mut MeshScratch::default()))
            .collect();
        let mut checked = 0;
        for k in 0..40u32 {
            let h = crate::noise::hash32(k, 1, 77);
            let cam = Camera::new(
                glam::DVec3::new(
                    (h & 63) as f64 - 32.0,
                    (h >> 6 & 63) as f64,
                    (h >> 12 & 63) as f64 - 32.0,
                ),
                (h >> 18) as f32,
                ((h >> 8 & 255) as f32 / 255.0 - 0.5) * 2.5,
            );
            let (vp, cam_block, cam_frac) = cam.relative_view_proj(16.0 / 9.0);
            let fr = Frustum::from_view_proj(vp);
            let view = ViewCull {
                frustum: fr,
                cam_block,
                cam_frac,
                max_dist: f32::INFINITY,
                faces: crate::frustum::FaceCull::Eye,
            };
            let (mut gpu_quads, mut direct_quads) = (0u64, 0u64);
            for m in &meshes {
                let o = m.pos.origin();
                let min = (o - cam_block).as_vec3();
                let max = min + Vec3::splat(CHUNK_SIZE as f32);
                let chunk_in = fr.intersects_aabb(min, max);
                let mask = visible_face_mask(cam_frac, min, max);
                for f in 0..6 {
                    if chunk_in && mask >> f & 1 == 1 {
                        direct_quads += (m.face_ranges[f + 1] - m.face_ranges[f]) as u64;
                    }
                }
                let slot = SlotView {
                    origin: o,
                    owner: 0xF,
                    fades: 0,
                };
                for ml in &m.meshlets {
                    let e = pack(0, 0, ml);
                    if let Some(list) = meshlet_list(&e, &slot, &view) {
                        assert_eq!(list, DrawList::Opaque);
                        assert!(chunk_in && mask >> ml.face & 1 == 1, "{:?} {ml:?}", m.pos);
                        gpu_quads += ml.count as u64;
                        checked += 1;
                    }
                }
            }
            assert!(gpu_quads <= direct_quads);
        }
        assert!(checked > 100, "{checked}");
    }

    /// The list follows the class and the quadrant's fade; mixed-face
    /// meshlets skip the face test, and an unowned quadrant is never drawn.
    #[test]
    fn meshlet_lists_follow_class_fade_and_owner() {
        let view = ViewCull {
            frustum: Frustum::from_planes([glam::Vec4::new(0.0, 0.0, 0.0, 1.0); 6]),
            cam_block: IVec3::ZERO,
            // Above the box: its -Y faces face away.
            cam_frac: Vec3::new(0.5, 100.0, 0.5),
            max_dist: f32::INFINITY,
            faces: crate::frustum::FaceCull::Eye,
        };
        let m = |face, quadrant, class| MeshletLocal {
            first: 0,
            count: 1,
            face,
            quadrant,
            class,
            lo: [0; 3],
            hi: [1; 3],
        };
        let slot = |owner, fades| SlotView {
            origin: IVec3::new(0, -1, 0),
            owner,
            fades,
        };
        let list = |ml: MeshletLocal, s: SlotView| meshlet_list(&pack(0, 0, &ml), &s, &view);
        use MeshletClass::*;
        assert_eq!(list(m(2, 1, Opaque), slot(0b10, 0)), Some(DrawList::Opaque));
        assert_eq!(list(m(2, 1, Opaque), slot(0b01, 0)), None, "not owned");
        assert_eq!(
            list(m(2, 1, Opaque), slot(0b10, 0x40 << 8)),
            Some(DrawList::Fade)
        );
        assert_eq!(
            list(m(2, 1, Opaque), slot(0b10, 0x40)),
            Some(DrawList::Opaque)
        );
        assert_eq!(list(m(3, 0, Opaque), slot(1, 0)), None, "faces away");
        assert_eq!(
            list(m(FACE_ANY, 0, Cutout), slot(1, 0)),
            Some(DrawList::Cutout)
        );
        assert_eq!(
            list(m(FACE_ANY, 3, LodWater), slot(0b1000, 0x80 << 24)),
            Some(DrawList::LodWater),
            "fading water dithers in its own pipeline"
        );
        let far = ViewCull {
            max_dist: 10.0,
            cam_frac: Vec3::new(50.0, 0.0, 0.0),
            ..view
        };
        assert_eq!(
            meshlet_list(&pack(0, 0, &m(2, 0, Opaque)), &slot(1, 0), &far),
            None,
            "past the draw distance"
        );
    }

    /// A shadow cascade's fixed light mask (Phase 6b, face mode 2):
    /// exhaustive over face × mask × class; mixed-face meshlets (cutout,
    /// water) always pass it, like the shader.
    #[test]
    fn light_face_mask_lists() {
        use MeshletClass::*;
        let slot = SlotView {
            origin: IVec3::new(0, 0, 0),
            owner: 0xF,
            fades: 0,
        };
        for mask in 0u8..64 {
            let view = ViewCull {
                frustum: Frustum::from_planes([glam::Vec4::new(0.0, 0.0, 0.0, 1.0); 6]),
                cam_block: IVec3::ZERO,
                cam_frac: Vec3::splat(0.5),
                max_dist: f32::INFINITY,
                faces: crate::frustum::FaceCull::Light(mask),
            };
            for face in 0..=FACE_ANY {
                for class in [Opaque, Cutout, LodWater] {
                    let ml = MeshletLocal {
                        first: 0,
                        count: 1,
                        face,
                        quadrant: 0,
                        class,
                        lo: [0; 3],
                        hi: [1; 3],
                    };
                    let got = meshlet_list(&pack(0, 0, &ml), &slot, &view);
                    let drawn = face == FACE_ANY || mask >> face & 1 == 1;
                    assert_eq!(got.is_some(), drawn, "mask {mask:#b} face {face} {class:?}");
                }
            }
        }
        // The GPU parameters encode the mask for the shader.
        let src = include_str!("cull.wgsl");
        assert!(src.contains("mode == 2u && ((params.counts.z >> (8u + face)) & 1u) == 0u"));
    }
}
