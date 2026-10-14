//! Chunk meshing: padded block snapshot → packed GPU quads.
//!
//! The mesher is a pure function of an owned [`MeshInput`], so Phase 3 can run
//! it on worker threads with no locks. Output is a list of 16-byte [`Quad`]s
//! that the vertex shader expands into 4 vertices each ("vertex pulling"); see
//! `docs/design/phase2-chunks.md` §7 for the bit layout.

use std::time::{Duration, Instant};

use glam::UVec3;

use crate::block::{Block, Face, RenderLayer};
use crate::chunk::{CHUNK_SIZE, ChunkPos};
use crate::parallel::par_map;
use crate::world::World;

/// Side of the padded snapshot: the chunk plus one neighbour layer each side.
pub const PADDED: usize = CHUNK_SIZE as usize + 2;
pub const PADDED_VOLUME: usize = PADDED * PADDED * PADDED;

/// Index into a padded snapshot (coordinates 0..34; the chunk is 1..=32).
/// Same axis order as chunk storage: X fastest, Y outermost.
pub const fn padded_index(x: usize, y: usize, z: usize) -> usize {
    x + z * PADDED + y * PADDED * PADDED
}

/// Owned, immutable snapshot of a chunk plus one voxel of every neighbour.
/// `Send`, so Phase 3 workers can mesh it with no access to the `World`.
pub struct MeshInput {
    pub pos: ChunkPos,
    /// [`World::epoch`] when the snapshot was taken.
    pub epoch: u64,
    pub blocks: Box<[Block; PADDED_VOLUME]>,
}

impl MeshInput {
    /// An all-air padded array, allocated directly on the heap.
    pub fn empty_blocks() -> Box<[Block; PADDED_VOLUME]> {
        vec![Block::Air; PADDED_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("length is PADDED_VOLUME")
    }
}

/// One block face (or, from Phase 6, a merged rectangle of faces), packed into
/// 16 bytes. The shader expands it to 4 vertices, so this is 4 B per vertex.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Quad(pub [u32; 4]);

/// Unpacked form of a [`Quad`]. `w`/`h` are the extent along the face's u/v
/// axes (X faces: u=Z, v=Y; Y faces: u=X, v=Z; Z faces: u=X, v=Y), which match
/// `Face::corners()` BL→BR and BL→TL.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct QuadDesc {
    /// Minimum block corner within the chunk (0..32 each).
    pub pos: UVec3,
    pub w: u32,
    pub h: u32,
    pub face: Face,
    /// Rotates the triangulation diagonal (Phase 5 AO anisotropy fix).
    pub flip: bool,
    pub layer: u32,
    /// 2-bit AO per corner in `Face::corners()` order; 3 = unoccluded.
    pub ao: [u8; 4],
    /// Per-corner light, `sky << 4 | block`.
    pub light: [u8; 4],
    /// Water surface: the shader lowers the quad's top edge by 2/16
    /// ([`FLAG_LOWERED_TOP`]).
    pub lowered: bool,
}

/// Quad word 1 bit 16: lower every `y = 1` corner of this quad by 2/16 of a
/// block. Set on all quads of a water block with no water above it, so the
/// surface sits below the shore and the side faces meet it. Bits 17-31 of
/// word 1 stay reserved.
pub const FLAG_LOWERED_TOP: u32 = 1 << 16;

/// AO value for a fully unoccluded corner.
pub const AO_NONE: u8 = 3;
/// Full skylight, no block light: the Phase 2 constant until Phase 5 lighting.
pub const LIGHT_FULL_SKY: u8 = 0xF0;

impl Quad {
    pub fn pack(d: &QuadDesc) -> Quad {
        debug_assert!(d.pos.max_element() < 32);
        debug_assert!((1..=32).contains(&d.w) && (1..=32).contains(&d.h));
        debug_assert!(d.layer < 1 << 16);
        debug_assert!(d.ao.iter().all(|&a| a < 4));
        let w0 = d.pos.x
            | d.pos.y << 5
            | d.pos.z << 10
            | (d.w - 1) << 15
            | (d.h - 1) << 20
            | (d.face as u32) << 25
            | (d.flip as u32) << 28;
        let w2 =
            d.ao.iter()
                .enumerate()
                .fold(0, |acc, (i, &a)| acc | (a as u32) << (2 * i));
        let w1 = d.layer | if d.lowered { FLAG_LOWERED_TOP } else { 0 };
        let w3 = u32::from_le_bytes(d.light);
        Quad([w0, w1, w2, w3])
    }

    #[allow(dead_code, reason = "decoder for tests and debugging")]
    pub fn unpack(self) -> QuadDesc {
        let [w0, w1, w2, w3] = self.0;
        let bits = |v: u32, shift: u32, n: u32| (v >> shift) & ((1 << n) - 1);
        QuadDesc {
            pos: UVec3::new(bits(w0, 0, 5), bits(w0, 5, 5), bits(w0, 10, 5)),
            w: bits(w0, 15, 5) + 1,
            h: bits(w0, 20, 5) + 1,
            face: Face::from_index(bits(w0, 25, 3) as usize),
            flip: bits(w0, 28, 1) != 0,
            layer: bits(w1, 0, 16),
            ao: std::array::from_fn(|i| bits(w2, 2 * i as u32, 2) as u8),
            light: w3.to_le_bytes(),
            lowered: w1 & FLAG_LOWERED_TOP != 0,
        }
    }

    #[allow(dead_code, reason = "decoder for tests and debugging")]
    pub fn face(self) -> Face {
        Face::from_index(((self.0[0] >> 25) & 7) as usize)
    }
}

/// Upper bound on quads per chunk; sizes the shared index buffer.
///
/// A chunk has 3 axes × 33 face planes × 32² cells, and under
/// [`face_visible`] each cell between two voxels emits at most one quad:
/// opaque|opaque none, opaque|non-opaque only the opaque face, water|water
/// none, water|air only the water face. A stone/water 3D checkerboard
/// surrounded by air reaches it (tested). A second translucent block type
/// (glass) could face water from both sides and must revisit this.
/// `ChunkStore::upsert` refuses larger meshes instead of drawing past the
/// index buffer.
pub const MAX_QUADS_PER_CHUNK: u32 = 3 * (CHUNK_SIZE as u32 + 1) * (CHUNK_SIZE * CHUNK_SIZE) as u32;

/// Index into [`ChunkMesh::face_ranges`] where the translucent quads start;
/// they end at `face_ranges[TRANSLUCENT + 1]`.
pub const TRANSLUCENT: usize = 6;

/// Index pattern for quad `q`: two CCW triangles over corners BL, BR, TR, TL.
pub const QUAD_INDEX_PATTERN: [u32; 6] = [0, 1, 2, 0, 2, 3];

/// Meshed geometry of one chunk, ready for upload.
#[derive(Clone, Debug)]
pub struct ChunkMesh {
    pub pos: ChunkPos,
    /// World epoch of the snapshot it was built from. `ChunkStore` drops a
    /// mesh older than what it already shows for that position.
    pub epoch: u64,
    /// Opaque quads sorted by face, so each face direction is a contiguous
    /// range, followed by all translucent quads (any direction).
    pub quads: Vec<Quad>,
    /// Opaque quads of face `f` are `quads[face_ranges[f]..face_ranges[f + 1]]`
    /// for f in 0..6; translucent quads are `face_ranges[6]..face_ranges[7]`.
    pub face_ranges: [u32; 8],
}

impl ChunkMesh {
    /// A mesh with no faces: uploading it removes the chunk's geometry.
    pub fn empty(pos: ChunkPos, epoch: u64) -> Self {
        Self {
            pos,
            epoch,
            quads: Vec::new(),
            face_ranges: [0; 8],
        }
    }

    pub fn translucent_quads(&self) -> u32 {
        self.face_ranges[TRANSLUCENT + 1] - self.face_ranges[TRANSLUCENT]
    }
}

/// Per-face output buffers reused between `mesh_chunk` calls to avoid
/// reallocating on every remesh.
#[derive(Default)]
pub struct MeshScratch {
    per_face: [Vec<Quad>; 6],
    translucent: Vec<Quad>,
}

/// Whether a face of `block` touching `neighbour` should be drawn. The single
/// place culling is decided.
///
/// Opaque blocks show a face against anything non-opaque (air, water).
/// Translucent blocks show one only against a *different* non-opaque block,
/// so the inside of a body of water has no faces and water never draws a
/// face against the seabed (the seabed's own face is drawn instead).
#[inline]
pub fn face_visible(block: Block, neighbour: Block) -> bool {
    match block.layer() {
        RenderLayer::Invisible => false,
        RenderLayer::Opaque => !neighbour.is_opaque(),
        RenderLayer::Translucent => neighbour != block && !neighbour.is_opaque(),
    }
}

/// Padded-array offset to the neighbour across each face.
const FACE_DELTA: [isize; 6] = {
    let mut d = [0isize; 6];
    let mut f = 0;
    while f < 6 {
        let [x, y, z] = Face::ALL[f].normal();
        d[f] = x as isize + z as isize * PADDED as isize + y as isize * (PADDED * PADDED) as isize;
        f += 1;
    }
    d
};

/// Builds a chunk's mesh with per-face hidden-surface culling (no merging).
/// Because the input is padded, faces on chunk borders are culled against the
/// real neighbouring blocks.
pub fn mesh_chunk(input: &MeshInput, scratch: &mut MeshScratch) -> ChunkMesh {
    for v in &mut scratch.per_face {
        v.clear();
    }
    scratch.translucent.clear();
    let up = FACE_DELTA[Face::PosY.index()];
    let blocks = &*input.blocks;
    let n = CHUNK_SIZE as u32;
    for y in 0..n {
        for z in 0..n {
            let row = padded_index(1, y as usize + 1, z as usize + 1);
            for x in 0..n {
                let i = row + x as usize;
                let b = blocks[i];
                if b == Block::Air {
                    continue;
                }
                let translucent = b.layer() == RenderLayer::Translucent;
                // Water with no water above is a surface: lower its top.
                let lowered = translucent && blocks[i.wrapping_add_signed(up)] != b;
                for face in Face::ALL {
                    let f = face.index();
                    let neighbour = blocks[i.wrapping_add_signed(FACE_DELTA[f])];
                    if !face_visible(b, neighbour) {
                        continue;
                    }
                    let Some(tex) = b.texture(face) else { continue };
                    let quad = Quad::pack(&QuadDesc {
                        pos: UVec3::new(x, y, z),
                        w: 1,
                        h: 1,
                        face,
                        flip: false,
                        layer: tex as u32,
                        ao: [AO_NONE; 4],
                        light: [LIGHT_FULL_SKY; 4],
                        lowered,
                    });
                    if translucent {
                        scratch.translucent.push(quad);
                    } else {
                        scratch.per_face[f].push(quad);
                    }
                }
            }
        }
    }

    let total = scratch.per_face.iter().map(Vec::len).sum::<usize>() + scratch.translucent.len();
    let mut quads = Vec::with_capacity(total);
    let mut face_ranges = [0u32; 8];
    for (f, v) in scratch.per_face.iter().enumerate() {
        quads.extend_from_slice(v);
        face_ranges[f + 1] = quads.len() as u32;
    }
    quads.extend_from_slice(&scratch.translucent);
    face_ranges[TRANSLUCENT + 1] = quads.len() as u32;
    ChunkMesh {
        pos: input.pos,
        epoch: input.epoch,
        quads,
        face_ranges,
    }
}

/// Timing and size totals from [`build_meshes`].
#[derive(Clone, Debug, Default)]
pub struct MeshStats {
    /// Wall-clock time for the whole parallel pass.
    pub wall: Duration,
    /// Per-chunk CPU time (snapshot + mesh) for every chunk that was meshed.
    pub chunk_times: Vec<Duration>,
    /// Chunks that produced at least one quad.
    pub meshed_chunks: usize,
    pub quads: u64,
    /// Of `quads`, those in the translucent (water) ranges.
    pub translucent_quads: u64,
}

/// Snapshots and meshes every chunk of `world` in parallel. Chunks that
/// produce no faces are omitted. Output order is deterministic.
pub fn build_meshes(world: &World) -> (Vec<ChunkMesh>, MeshStats) {
    let start = Instant::now();
    let positions = world.sorted_positions();
    let results = par_map(&positions, |&pos| {
        let t = Instant::now();
        let input = world.mesh_input(pos)?;
        let mesh = mesh_chunk(&input, &mut MeshScratch::default());
        Some((mesh, t.elapsed()))
    });
    let mut stats = MeshStats {
        wall: start.elapsed(),
        ..Default::default()
    };
    let mut meshes = Vec::new();
    for (mesh, time) in results.into_iter().flatten() {
        stats.chunk_times.push(time);
        if !mesh.quads.is_empty() {
            stats.quads += mesh.quads.len() as u64;
            stats.translucent_quads += mesh.translucent_quads() as u64;
            meshes.push(mesh);
        }
    }
    stats.meshed_chunks = meshes.len();
    (meshes, stats)
}

/// Remeshes one chunk from the world. The result may be empty (no faces);
/// either way it carries the current epoch, so uploading it also orders the
/// removal against late results from older snapshots.
pub fn remesh(world: &World, pos: ChunkPos, scratch: &mut MeshScratch) -> ChunkMesh {
    match world.mesh_input(pos) {
        Some(input) => mesh_chunk(&input, scratch),
        None => ChunkMesh::empty(pos, world.epoch()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Chunk;
    use crate::texture::Tex;
    use glam::IVec3;

    fn mesh_of(world: &World, pos: ChunkPos) -> ChunkMesh {
        let input = world.mesh_input(pos).expect("meshable");
        mesh_chunk(&input, &mut MeshScratch::default())
    }

    fn faces(mesh: &ChunkMesh, face: Face) -> usize {
        let f = face.index();
        (mesh.face_ranges[f + 1] - mesh.face_ranges[f]) as usize
    }

    #[test]
    fn quad_roundtrips_at_extremes() {
        for (pos, w, h, face, flip, layer) in [
            (UVec3::ZERO, 1, 1, Face::PosX, false, 0),
            (UVec3::splat(31), 32, 32, Face::NegZ, true, 0xFFFF),
            (UVec3::new(31, 0, 17), 7, 32, Face::PosY, true, 3),
        ] {
            let d = QuadDesc {
                pos,
                w,
                h,
                face,
                flip,
                layer,
                ao: [0, 1, 2, 3],
                light: [0x00, 0xF0, 0x0F, 0xFF],
                lowered: layer == 3,
            };
            assert_eq!(Quad::pack(&d).unpack(), d);
            assert_eq!(Quad::pack(&d).face(), face);
        }
        assert_eq!(size_of::<Quad>(), 16);
    }

    #[test]
    fn single_block_has_six_faces() {
        let mut w = World::new();
        w.set_block_or_load(IVec3::new(5, 5, 5), Block::Stone);
        let m = mesh_of(&w, ChunkPos::new(0, 0, 0));
        assert_eq!(m.quads.len(), 6);
        for face in Face::ALL {
            assert_eq!(faces(&m, face), 1);
        }
    }

    #[test]
    fn touching_blocks_hide_shared_faces() {
        let mut w = World::new();
        w.set_block_or_load(IVec3::new(5, 5, 5), Block::Stone);
        w.set_block_or_load(IVec3::new(6, 5, 5), Block::Stone);
        assert_eq!(mesh_of(&w, ChunkPos::new(0, 0, 0)).quads.len(), 10);
    }

    /// A block on a chunk's +side border is culled by the neighbour chunk's
    /// block, along every axis and on both sides of the origin.
    #[test]
    fn border_faces_are_culled_across_chunks() {
        for axis in 0..3 {
            for a in [ChunkPos::new(0, 1, 0), ChunkPos::new(-1, 1, -1)] {
                let mut step = IVec3::ZERO;
                step[axis] = 1;
                let b = a.offset(step);
                let mut inner = IVec3::splat(4);
                inner[axis] = 31;
                let pa = a.origin() + inner;
                let pb = pa + step;
                assert_eq!(ChunkPos::of_block(pb), b);
                let pos_face = Face::from_index(axis * 2);
                let neg_face = Face::from_index(axis * 2 + 1);

                let mut w = World::new();
                w.set_block_or_load(pa, Block::Stone);
                w.set_block_or_load(pb, Block::Stone);
                assert_eq!(
                    faces(&mesh_of(&w, a), pos_face),
                    0,
                    "axis {axis} chunk {a:?}"
                );
                assert_eq!(
                    faces(&mesh_of(&w, b), neg_face),
                    0,
                    "axis {axis} chunk {b:?}"
                );

                w.set_block_or_load(pb, Block::Air);
                assert_eq!(
                    faces(&mesh_of(&w, a), pos_face),
                    1,
                    "axis {axis} chunk {a:?}"
                );
            }
        }
    }

    #[test]
    fn world_floor_hides_bottom_faces() {
        let mut w = World::new();
        w.set_block_or_load(IVec3::new(3, 0, 3), Block::Stone);
        let m = mesh_of(&w, ChunkPos::new(0, 0, 0));
        assert_eq!(faces(&m, Face::NegY), 0);
        assert_eq!(m.quads.len(), 5);
    }

    #[test]
    fn face_ranges_match_quad_faces() {
        let mut w = World::new();
        for i in 0..40 {
            let h = crate::noise::hash32(i, 0, 77);
            let p = IVec3::new((h & 31) as i32, (h >> 5 & 31) as i32, (h >> 10 & 31) as i32);
            w.set_block_or_load(p, Block::Grass);
        }
        let m = mesh_of(&w, ChunkPos::new(0, 0, 0));
        assert_eq!(m.face_ranges[0], 0);
        assert_eq!(m.face_ranges[6] as usize, m.quads.len());
        assert_eq!(m.face_ranges[7] as usize, m.quads.len(), "no water");
        for f in 0..6 {
            assert!(m.face_ranges[f] <= m.face_ranges[f + 1]);
            for q in &m.quads[m.face_ranges[f] as usize..m.face_ranges[f + 1] as usize] {
                assert_eq!(q.face().index(), f);
            }
        }
    }

    /// A stone/water checkerboard surrounded by air emits one quad on every
    /// face-plane cell: the bound is tight.
    #[test]
    fn checkerboard_hits_max_quads() {
        let mut blocks = crate::chunk::dense_filled(Block::Water);
        for y in 0..32u32 {
            for z in 0..32u32 {
                for x in 0..32u32 {
                    if (x + y + z) % 2 == 0 {
                        blocks[crate::chunk::local_index(UVec3::new(x, y, z))] = Block::Stone;
                    }
                }
            }
        }
        let mut w = World::new();
        // Above the floor so bottom faces at y=0 aren't culled.
        w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::from_dense(blocks));
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!(m.quads.len() as u32, MAX_QUADS_PER_CHUNK);
    }

    /// Corner offsets on the unit cube, mirroring `CORNERS` in shader.wgsl.
    fn unit_corner(face: Face, corner: usize) -> UVec3 {
        glam::Vec3::from(face.corners()[corner]).as_uvec3()
    }

    /// The face's u (BL→BR) and v (BL→TL) axes, as documented on [`QuadDesc`].
    fn uv_axes(face: Face) -> (usize, usize) {
        match face {
            Face::PosX | Face::NegX => (2, 1),
            Face::PosY | Face::NegY => (0, 2),
            Face::PosZ | Face::NegZ => (0, 1),
        }
    }

    #[test]
    fn uv_axes_match_face_corners() {
        for face in Face::ALL {
            let c = face.corners().map(glam::Vec3::from);
            let (u, v) = uv_axes(face);
            let du = c[1] - c[0];
            let dv = c[3] - c[0];
            assert_eq!(du.abs()[u], 1.0, "{face:?} u");
            assert_eq!(du.abs().element_sum(), 1.0, "{face:?} u");
            assert_eq!(dv.abs()[v], 1.0, "{face:?} v");
            assert_eq!(dv.abs().element_sum(), 1.0, "{face:?} v");
        }
    }

    /// CPU mirror of the vertex shader's corner/size decode: `local = pos +
    /// corner * size3`, with size3 = (1,h,w) for X, (w,1,h) for Y, (w,h,1) for Z.
    fn decode_corner(q: Quad, vertex: u32) -> UVec3 {
        let d = q.unpack();
        let corner = ((vertex & 3) + d.flip as u32) & 3;
        let size = match d.face {
            Face::PosX | Face::NegX => UVec3::new(1, d.h, d.w),
            Face::PosY | Face::NegY => UVec3::new(d.w, 1, d.h),
            Face::PosZ | Face::NegZ => UVec3::new(d.w, d.h, 1),
        };
        d.pos + unit_corner(d.face, corner as usize) * size
    }

    /// CPU mirror of the shader's lowered-top decode:
    /// `local.y -= lowered * 2/16 * CORNERS[..].y`.
    fn decode_corner_f(q: Quad, vertex: u32) -> glam::Vec3 {
        let d = q.unpack();
        let corner = ((vertex & 3) + d.flip as u32) & 3;
        let unit = glam::Vec3::from(d.face.corners()[corner as usize]);
        let mut p = decode_corner(q, vertex).as_vec3();
        p.y -= d.lowered as u32 as f32 * (2.0 / 16.0) * unit.y;
        p
    }

    #[test]
    fn lowered_flag_moves_only_top_corners() {
        for face in Face::ALL {
            let q = Quad::pack(&QuadDesc {
                pos: UVec3::new(2, 3, 4),
                w: 1,
                h: 1,
                face,
                flip: false,
                layer: Tex::Water as u32,
                ao: [3; 4],
                light: [0xF0; 4],
                lowered: true,
            });
            for v in 0..4 {
                let raw = decode_corner(q, v).as_vec3();
                let low = decode_corner_f(q, v);
                if raw.y == 4.0 {
                    assert_eq!(low.y, 4.0 - 0.125, "{face:?}");
                } else {
                    assert_eq!(low, raw, "{face:?}");
                }
            }
        }
        // The shader decodes the same bit.
        let src = include_str!("shader.wgsl");
        assert!(src.contains("extractBits(q.y, 16u, 1u)"));
    }

    fn water_world(cells: &[(IVec3, Block)]) -> ChunkMesh {
        let mut w = World::new();
        for &(p, b) in cells {
            w.set_block_or_load(p, b);
        }
        mesh_of(&w, ChunkPos::new(0, 1, 0))
    }

    #[test]
    fn water_face_rules() {
        let o = IVec3::new(5, 40, 5);
        assert!(!face_visible(Block::Water, Block::Water));
        assert!(face_visible(Block::Water, Block::Air));
        assert!(!face_visible(Block::Water, Block::Stone));
        assert!(face_visible(Block::Stone, Block::Water));
        assert!(!face_visible(Block::Air, Block::Water));

        // A single water block in air: 6 translucent faces, all lowered.
        let m = water_world(&[(o, Block::Water)]);
        assert_eq!(m.face_ranges[6], 0);
        assert_eq!(m.translucent_quads(), 6);
        assert!(m.quads.iter().all(|q| q.unpack().lowered));

        // A 2-high water column on stone: the lower block's faces aren't
        // lowered, the upper ones are; no face between the two waters, and
        // the stone's top face is drawn (opaque range).
        let m = water_world(&[
            (o, Block::Stone),
            (o + IVec3::Y, Block::Water),
            (o + IVec3::Y * 2, Block::Water),
        ]);
        let water = &m.quads[m.face_ranges[6] as usize..];
        assert_eq!(water.len(), 4 + 5, "4 sides below, 4 sides + top above");
        for q in water {
            let d = q.unpack();
            assert_eq!(d.lowered, d.pos.y == 10, "{d:?}");
        }
        assert_eq!(m.face_ranges[6], 6, "stone: water doesn't hide its top");
    }

    #[test]
    fn shader_decode_reproduces_phase1_corners() {
        let pos = UVec3::new(3, 9, 30);
        for face in Face::ALL {
            let q = Quad::pack(&QuadDesc {
                pos,
                w: 1,
                h: 1,
                face,
                flip: false,
                layer: 0,
                ao: [3; 4],
                light: [0xF0; 4],
                lowered: false,
            });
            for v in 0..4 {
                let expected = glam::Vec3::from(face.corners()[v as usize]) + pos.as_vec3();
                assert_eq!(
                    decode_corner(q, v).as_vec3(),
                    expected,
                    "{face:?} corner {v}"
                );
            }
        }
    }

    /// The shader's `CORNERS` and `SHADE` tables are copies of `Face` data;
    /// parse them out of the WGSL source and compare.
    #[test]
    fn shader_tables_match_face_data() {
        let src = include_str!("shader.wgsl");
        let numbers = |name: &str| -> Vec<f32> {
            let start = src.find(&format!("const {name} =")).expect(name);
            let body = &src[start..];
            let body = &body[body.find('(').unwrap() + 1..body.find(");").unwrap()];
            body.split(|c: char| !(c.is_ascii_digit() || c == '.'))
                .filter(|t| !t.is_empty() && t.contains('.'))
                .map(|t| t.parse().unwrap())
                .collect()
        };
        let corners: Vec<f32> = Face::ALL
            .iter()
            .flat_map(|f| f.corners().into_iter().flatten())
            .collect();
        assert_eq!(numbers("CORNERS"), corners);
        let shade: Vec<f32> = Face::ALL.iter().map(|f| f.shade()).collect();
        assert_eq!(numbers("SHADE"), shade);
    }

    #[test]
    fn merged_quads_span_their_extent() {
        // A 4×2 +Y quad covers x 0..4, z 0..2 at the top of y=0.
        let q = Quad::pack(&QuadDesc {
            pos: UVec3::ZERO,
            w: 4,
            h: 2,
            face: Face::PosY,
            flip: false,
            layer: 0,
            ao: [3; 4],
            light: [0xF0; 4],
            lowered: false,
        });
        let corners: Vec<UVec3> = (0..4).map(|v| decode_corner(q, v)).collect();
        assert!(corners.contains(&UVec3::new(4, 1, 2)));
        assert!(corners.contains(&UVec3::new(0, 1, 0)));
        assert!(corners.iter().all(|c| c.y == 1));
    }
}
