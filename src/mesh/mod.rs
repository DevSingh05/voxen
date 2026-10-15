//! Chunk meshing: padded block + light snapshot → packed GPU quads.
//!
//! The mesher is a pure function of an owned [`MeshInput`], so it runs on
//! worker threads with no locks. Output is a list of 16-byte [`Quad`]s that
//! the vertex shader expands into 4 vertices each ("vertex pulling"); see
//! `docs/design/phase2-chunks.md` §7 for the bit layout.
//!
//! Phase 5a adds per-corner smooth light (Minecraft's 4-sample average) and
//! 0fps vertex ambient occlusion, with the quad diagonal flipped toward the
//! brighter corners, and a cutout range for fancy leaves
//! (`docs/design/phase5a-lighting.md` §8).
//!
//! Phase 6a meshes with row bitmasks and merges coplanar faces whose packed
//! attributes (texture, flags, per-corner AO, light and water depth) are
//! identical and uniform along the merge direction, so merged output shades
//! exactly like per-face output ([`greedy`],
//! `docs/design/phase6a-performance.md` §3).

pub mod greedy;
#[cfg(test)]
pub mod reference;

use std::time::{Duration, Instant};

use glam::UVec3;

use greedy::{FLAG_U, FLAG_V, Masks, SliceGrid, merge_slice, transpose32};

use crate::block::{Block, Face, RenderLayer};
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, ChunkPos};
use crate::light::MAX_LEVEL;
use crate::meshlet::{FACE_ANY, MeshletClass, MeshletLocal, MeshletRange, build_meshlets};
use crate::parallel::par_map;
use crate::settings::MeshOpts;
use crate::texture::Tex;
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
/// `Send`, so workers can mesh it with no access to the `World`.
pub struct MeshInput {
    pub pos: ChunkPos,
    /// [`World::epoch`] when the snapshot was taken.
    pub epoch: u64,
    pub blocks: Box<[Block; PADDED_VOLUME]>,
    /// Effective light per padded voxel, `sky << 4 | block` (opaque voxels:
    /// no sky, their emission as block light).
    pub light: Box<[u8; PADDED_VOLUME]>,
    pub opts: MeshOpts,
}

impl MeshInput {
    /// An all-air padded array, allocated directly on the heap.
    pub fn empty_blocks() -> Box<[Block; PADDED_VOLUME]> {
        vec![Block::Air; PADDED_VOLUME]
            .into_boxed_slice()
            .try_into()
            .expect("length is PADDED_VOLUME")
    }

    /// A full-sky padded light array, allocated directly on the heap.
    pub fn empty_light() -> Box<[u8; PADDED_VOLUME]> {
        vec![MAX_LEVEL << 4; PADDED_VOLUME]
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
    /// Moves the triangulation diagonal from corners 0-2 to 1-3, so it runs
    /// through the brighter pair (AO/light anisotropy fix).
    pub flip: bool,
    pub layer: u32,
    /// 2-bit AO per corner in `Face::corners()` order; 3 = unoccluded.
    pub ao: [u8; 4],
    /// Per-corner sky light in quarter levels (0..=60): the sum of the 4
    /// smooth-light samples, i.e. 4 × their average.
    pub sky: [u8; 4],
    /// Per-corner block light in quarter levels (0..=60).
    pub block: [u8; 4],
    /// Water surface: the shader lowers the quad's top edge by 2/16
    /// ([`FLAG_LOWERED_TOP`]).
    pub lowered: bool,
    /// A face of a light-emitting block ([`FLAG_EMISSIVE`]).
    pub emissive: bool,
    /// Water depth (blocks, 0..=7) at each corner, in `Face::corners()`
    /// order: the shoreline's alpha and tint (word 1 bits 18-29, 3 bits per
    /// corner). Water quads only; 0 elsewhere. See
    /// `docs/design/phase5b-persistence-water.md` §11.3.
    pub depth: [u8; 4],
}

/// Quad word 1 bit 16: lower every `y = 1` corner of this quad by 2/16 of a
/// block. Set on all quads of a water block with no water above it, so the
/// surface sits below the shore and the side faces meet it.
pub const FLAG_LOWERED_TOP: u32 = 1 << 16;
/// Quad word 1 bit 17: the face belongs to a light-emitting block. Its block
/// light already says "at least the emission" (so it is lit in the dark),
/// but a stone face beside glowstone decodes almost the same; Phase 6 bloom
/// needs this explicit marker to output emission above 1 into the HDR
/// target.
pub const FLAG_EMISSIVE: u32 = 1 << 17;
/// Word 1 bits 18 + 3k ..= 20 + 3k: corner k's water depth (0..=7). Bits
/// 30-31 stay reserved.
pub const DEPTH_SHIFT: u32 = 18;
/// Water depth is counted down to this (and capped by the snapshot).
pub const MAX_WATER_DEPTH: u8 = 7;

/// AO value for a fully unoccluded corner.
pub const AO_NONE: u8 = 3;
/// Full sky light in quarter levels (4 samples of 15).
pub const SKY_FULL: u8 = 4 * MAX_LEVEL;

impl Quad {
    /// Packs a quad. `pos.y` may reach 255 (LOD tiles: bits 5-7 go to word
    /// 0 bits 29-31); chunk quads stay below 32.
    pub fn pack(d: &QuadDesc) -> Quad {
        debug_assert!(d.pos.x < 32 && d.pos.z < 32 && d.pos.y < 256);
        debug_assert!((1..=32).contains(&d.w) && (1..=32).contains(&d.h));
        debug_assert!(d.layer < 1 << 16);
        debug_assert!(d.ao.iter().all(|&a| a < 4));
        debug_assert!(d.sky.iter().chain(&d.block).all(|&l| l <= SKY_FULL));
        debug_assert!(d.depth.iter().all(|&v| v <= MAX_WATER_DEPTH));
        let w0 = pack_w0(d.pos, d.w, d.h, d.face, d.flip);
        let mut w2 = 0;
        let mut w3 = 0;
        for k in 0..4 {
            let (s, b) = (d.sky[k] as u32, d.block[k] as u32);
            w2 |= (d.ao[k] as u32) << (2 * k);
            w2 |= (s & 3) << (8 + 4 * k) | (b & 3) << (10 + 4 * k);
            w3 |= ((s >> 2) << 4 | (b >> 2)) << (8 * k);
        }
        let mut w1 = d.layer
            | if d.lowered { FLAG_LOWERED_TOP } else { 0 }
            | if d.emissive { FLAG_EMISSIVE } else { 0 };
        for k in 0..4 {
            w1 |= (d.depth[k] as u32 & 7) << (DEPTH_SHIFT + 3 * k as u32);
        }
        Quad([w0, w1, w2, w3])
    }

    #[allow(dead_code, reason = "decoder for tests and debugging")]
    pub fn unpack(self) -> QuadDesc {
        let [w0, w1, w2, w3] = self.0;
        let bits = |v: u32, shift: u32, n: u32| (v >> shift) & ((1 << n) - 1);
        let level = |hi: u32, frac: u32| (bits(w3, hi, 4) * 4 + bits(w2, frac, 2)) as u8;
        QuadDesc {
            pos: UVec3::new(
                bits(w0, 0, 5),
                bits(w0, 5, 5) | bits(w0, 29, 3) << 5,
                bits(w0, 10, 5),
            ),
            w: bits(w0, 15, 5) + 1,
            h: bits(w0, 20, 5) + 1,
            face: Face::from_index(bits(w0, 25, 3) as usize),
            flip: bits(w0, 28, 1) != 0,
            layer: bits(w1, 0, 16),
            ao: std::array::from_fn(|i| bits(w2, 2 * i as u32, 2) as u8),
            sky: std::array::from_fn(|k| level(8 * k as u32 + 4, 8 + 4 * k as u32)),
            block: std::array::from_fn(|k| level(8 * k as u32, 10 + 4 * k as u32)),
            lowered: w1 & FLAG_LOWERED_TOP != 0,
            emissive: w1 & FLAG_EMISSIVE != 0,
            depth: std::array::from_fn(|k| bits(w1, DEPTH_SHIFT + 3 * k as u32, 3) as u8),
        }
    }

    #[allow(dead_code, reason = "decoder for tests and debugging")]
    pub fn face(self) -> Face {
        Face::from_index(((self.0[0] >> 25) & 7) as usize)
    }
}

/// Word 0 of a quad: position (y bits 5-7 in bits 29-31), extent, face,
/// flip. Words 1-3 are the attributes ([`attr_key`]).
#[inline]
pub fn pack_w0(pos: UVec3, w: u32, h: u32, face: Face, flip: bool) -> u32 {
    debug_assert!((1..=32).contains(&w) && (1..=32).contains(&h));
    (pos.x & 31)
        | (pos.y & 31) << 5
        | (pos.z & 31) << 10
        | (w - 1) << 15
        | (h - 1) << 20
        | (face as u32) << 25
        | (flip as u32) << 28
        | (pos.y >> 5) << 29
}

/// What two faces must share to merge: the packed words 1-3 of the unit
/// quad (texture layer, lowered/emissive flags, the 4 corners' water depth,
/// AO and light with fractions). Equal words ⇔ equal shading inputs; the
/// flip follows from them. With AO off every corner is [`AO_NONE`], so AO
/// never splits a merge.
#[inline]
pub fn attr_key(q: Quad) -> [u32; 3] {
    [q.0[1], q.0[2], q.0[3]]
}

/// Merge permissions of a unit face ([`greedy::FLAG_U`],
/// [`greedy::FLAG_V`]): every channel (AO, sky, block, depth) is constant
/// along u (c0 = c1, c3 = c2), and along v (c0 = c3, c1 = c2).
pub fn uniformity_flags(d: &QuadDesc) -> u8 {
    let chans = [d.ao, d.sky, d.block, d.depth];
    let u = chans.iter().all(|c| c[0] == c[1] && c[3] == c[2]);
    let v = chans.iter().all(|c| c[0] == c[3] && c[1] == c[2]);
    ((u as u8) * FLAG_U) | ((v as u8) * FLAG_V)
}

/// Mesher flag bits beside [`greedy::FLAG_U`]/[`greedy::FLAG_V`]: the
/// output list (0 opaque, 1 cutout, 2 translucent) and the unit face's flip.
const DEST_SHIFT: u8 = 2;
const DEST_CUTOUT: u8 = 1;
const DEST_TRANSLUCENT: u8 = 2;
const FLAG_FLIP: u8 = 1 << 4;

/// A quad with no light at any corner (sky = block = 0 at all four; word 3
/// holds the integer levels, word 2 bits 8-23 the fractions): the share of
/// such quads sizes cave/occlusion culling (`dark_share` in the bench).
#[inline]
pub fn is_dark(q: Quad) -> bool {
    q.0[3] == 0 && (q.0[2] >> 8) & 0xFFFF == 0
}

/// Upper bound on quads per chunk; sizes the shared index buffer.
///
/// Every voxel showing all 6 faces: reachable by a chunk of fancy leaves
/// (leaves show faces against leaves) and by a leaves/water checkerboard
/// (tested). It also covers future cutout or translucent blocks such as
/// glass. `ChunkStore::upsert` refuses larger meshes instead of drawing past
/// the index buffer.
pub const MAX_QUADS_PER_CHUNK: u32 = 6 * CHUNK_VOLUME as u32;

/// Index into [`ChunkMesh::face_ranges`] where the cutout (fancy leaves)
/// quads start; they end at `face_ranges[CUTOUT + 1]`.
pub const CUTOUT: usize = 6;
/// Index into [`ChunkMesh::face_ranges`] where the translucent quads start;
/// they end at `face_ranges[TRANSLUCENT + 1]`.
pub const TRANSLUCENT: usize = 7;

/// Index pattern for quad `q`: two CCW triangles over corners BL, BR, TR, TL
/// (diagonal 0-2; the shader rotates the corners by one when flipped).
pub const QUAD_INDEX_PATTERN: [u32; 6] = [0, 1, 2, 0, 2, 3];

/// Meshed geometry of one chunk, ready for upload.
#[derive(Clone, Debug)]
pub struct ChunkMesh {
    pub pos: ChunkPos,
    /// World epoch of the snapshot it was built from. `ChunkStore` drops a
    /// mesh older than what it already shows for that position.
    pub epoch: u64,
    /// Opaque quads sorted by face, so each face direction is a contiguous
    /// range, then all cutout quads, then all translucent quads.
    pub quads: Vec<Quad>,
    /// Opaque quads of face `f` are `quads[face_ranges[f]..face_ranges[f + 1]]`
    /// for f in 0..6; cutout quads are `face_ranges[6]..face_ranges[7]`,
    /// translucent ones `face_ranges[7]..face_ranges[8]`.
    pub face_ranges: [u32; 9],
    /// Visible faces before merging, per output (opaque, cutout,
    /// translucent): the merge ratio without a second mesh.
    pub unit_faces: [u32; 3],
    /// Opaque quads with no light at any corner ([`is_dark`]).
    pub dark_quads: u32,
    /// The opaque face ranges and the cutout range cut into meshlets
    /// (GPU-driven culling).
    pub meshlets: Vec<MeshletLocal>,
}

impl ChunkMesh {
    /// A mesh with no faces: uploading it removes the chunk's geometry.
    pub fn empty(pos: ChunkPos, epoch: u64) -> Self {
        Self {
            pos,
            epoch,
            quads: Vec::new(),
            face_ranges: [0; 9],
            unit_faces: [0; 3],
            dark_quads: 0,
            meshlets: Vec::new(),
        }
    }

    /// Opaque quads (all six face ranges).
    pub fn opaque_quads(&self) -> u32 {
        self.face_ranges[CUTOUT]
    }

    pub fn cutout_quads(&self) -> u32 {
        self.face_ranges[CUTOUT + 1] - self.face_ranges[CUTOUT]
    }

    pub fn translucent_quads(&self) -> u32 {
        self.face_ranges[TRANSLUCENT + 1] - self.face_ranges[TRANSLUCENT]
    }
}

/// Output buffers reused between `mesh_chunk` calls to avoid reallocating on
/// every remesh.
pub struct MeshScratch {
    per_face: [Vec<Quad>; 6],
    cutout: Vec<Quad>,
    translucent: Vec<Quad>,
    masks: Masks,
    /// Visible-face rows per face: `[f · 1024 + y · 32 + z]` holds x bits;
    /// ±X rows are transposed to `[f · 1024 + y · 32 + x]` holding z bits.
    vis: Box<[u32]>,
    grid: Box<SliceGrid>,
}

impl Default for MeshScratch {
    fn default() -> Self {
        Self {
            per_face: Default::default(),
            cutout: Vec::new(),
            translucent: Vec::new(),
            masks: Masks::default(),
            vis: vec![0; 6 * 1024].into_boxed_slice(),
            grid: Box::default(),
        }
    }
}

/// Whether a face of `block` touching `neighbour` should be drawn. The single
/// place culling is decided.
///
/// - Opaque blocks show a face against anything non-opaque (air, water,
///   fancy leaves); fast leaves hide them like an opaque block.
/// - Fancy (cutout) leaves show a face against any non-opaque neighbour,
///   other leaves included, so canopies look full through the holes; fast
///   leaves cull exactly like Phase 4's opaque leaves.
/// - Translucent blocks show a face only against a *different* non-hiding
///   block, so the inside of a body of water has no faces and water never
///   draws a face against the seabed (the seabed's own face is drawn).
#[inline]
pub fn face_visible(block: Block, neighbour: Block, opts: MeshOpts) -> bool {
    let hides = |n: Block| n.is_opaque() || (!opts.fancy_leaves && n == Block::Leaves);
    match block.layer() {
        RenderLayer::Invisible => false,
        RenderLayer::Opaque => !hides(neighbour),
        RenderLayer::Cutout => {
            if opts.fancy_leaves {
                !neighbour.is_opaque()
            } else {
                !hides(neighbour)
            }
        }
        RenderLayer::Translucent => neighbour != block && !hides(neighbour),
    }
}

/// Padded-array offset of a block-space delta.
const fn padded_delta(d: [i32; 3]) -> isize {
    d[0] as isize + d[2] as isize * PADDED as isize + d[1] as isize * (PADDED * PADDED) as isize
}

/// Padded-array offset to the neighbour across each face.
const FACE_DELTA: [isize; 6] = {
    let mut d = [0isize; 6];
    let mut f = 0;
    while f < 6 {
        d[f] = padded_delta(Face::ALL[f].normal());
        f += 1;
    }
    d
};

/// The face's u (BL→BR) and v (BL→TL) axes as unit block vectors.
pub(crate) const fn face_uv(f: Face) -> ([i32; 3], [i32; 3]) {
    let c = f.corners();
    let mut u = [0; 3];
    let mut v = [0; 3];
    let mut a = 0;
    while a < 3 {
        u[a] = (c[1][a] - c[0][a]) as i32;
        v[a] = (c[3][a] - c[0][a]) as i32;
        a += 1;
    }
    (u, v)
}

/// Signs of (u, v) toward corner k of `Face::corners()`: BL, BR, TR, TL.
pub(crate) const CORNER_SIGNS: [(i32, i32); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];

/// Per face and corner: padded deltas from the face's outer cell C to the
/// corner's side1 (along u), side2 (along v) and diagonal samples. Built
/// from `Face::corners()`; a test checks the four cells meet at the vertex.
const CORNER_DELTAS: [[[isize; 3]; 4]; 6] = {
    let mut out = [[[0isize; 3]; 4]; 6];
    let mut f = 0;
    while f < 6 {
        let (u, v) = face_uv(Face::ALL[f]);
        let (du, dv) = (padded_delta(u), padded_delta(v));
        let mut k = 0;
        while k < 4 {
            let (su, sv) = CORNER_SIGNS[k];
            let (a, b) = (su as isize * du, sv as isize * dv);
            out[f][k] = [a, b, a + b];
            k += 1;
        }
        f += 1;
    }
    out
};

/// Per block id: blocks light entirely (smooth light substitutes C for it).
const LIGHT_OPAQUE: [bool; 256] = {
    let mut t = [true; 256];
    let mut i = 0;
    while i < Block::ALL.len() {
        t[i] = Block::ALL[i].light_opacity() >= MAX_LEVEL;
        i += 1;
    }
    t
};

/// Per block id: occludes vertex AO.
const AO_OCCLUDER: [bool; 256] = {
    let mut t = [true; 256];
    let mut i = 0;
    while i < Block::ALL.len() {
        t[i] = Block::ALL[i].occludes_ao();
        i += 1;
    }
    t
};

/// 0fps vertex AO from the two side samples and the diagonal: 3 = open,
/// 0 = both sides blocked (an inner corner, whatever the diagonal).
#[inline]
pub fn vertex_ao(s1: bool, s2: bool, c: bool) -> u8 {
    if s1 && s2 {
        0
    } else {
        3 - (s1 as u8 + s2 as u8 + c as u8)
    }
}

/// Whether to flip the diagonal from corners 0-2 to 1-3: it should run
/// through the brighter pair so a single dark corner darkens one triangle,
/// not a streak across the quad. Key per corner: AO dominates, then the
/// brighter light channel. Ties don't flip.
#[inline]
pub fn flip_diagonal(ao: [u8; 4], sky: [u8; 4], block: [u8; 4]) -> bool {
    let k = |i: usize| 15 * ao[i] as u32 + sky[i].max(block[i]) as u32;
    k(0) + k(2) < k(1) + k(3)
}

/// Per-corner AO and smooth light of the face `f` of the block at padded
/// index `i`. Minecraft's smooth lighting: each corner averages the outer
/// cell C and the three cells sharing the vertex on the face's outer side
/// (sides along u and v, and the diagonal); a light-opaque sample is
/// replaced by C, and so is the diagonal when both sides are opaque (light
/// can't leak around a corner). Returns (ao, sky, block) in quarter levels.
#[inline]
fn corner_light(
    input: &MeshInput,
    i: usize,
    f: usize,
    with_ao: bool,
) -> ([u8; 4], [u8; 4], [u8; 4]) {
    let blocks = &*input.blocks;
    let light = &*input.light;
    let c = i.wrapping_add_signed(FACE_DELTA[f]);
    let lc = light[c];
    let mut ao = [AO_NONE; 4];
    let mut sky = [0u8; 4];
    let mut block = [0u8; 4];
    for k in 0..4 {
        let [d1, d2, dc] = CORNER_DELTAS[f][k];
        let (j1, j2, jc) = (
            c.wrapping_add_signed(d1),
            c.wrapping_add_signed(d2),
            c.wrapping_add_signed(dc),
        );
        let (b1, b2, bc) = (
            blocks[j1] as usize,
            blocks[j2] as usize,
            blocks[jc] as usize,
        );
        if with_ao {
            ao[k] = vertex_ao(AO_OCCLUDER[b1], AO_OCCLUDER[b2], AO_OCCLUDER[bc]);
        }
        let sample = |o: bool, j: usize| (!o).then(|| light[j]);
        (sky[k], block[k]) = smooth_corner(
            lc,
            sample(LIGHT_OPAQUE[b1], j1),
            sample(LIGHT_OPAQUE[b2], j2),
            sample(LIGHT_OPAQUE[bc], jc),
        );
    }
    (ao, sky, block)
}

/// Minecraft's smooth light at one corner from the outer cell C (`lc`) and
/// the three cells sharing the vertex (sides along u and v, diagonal), as
/// `sky << 4 | block` levels, `None` = light-opaque. An opaque sample takes
/// C's light, and so does the diagonal when both sides are opaque (light
/// can't leak around a corner). Returns the (sky, block) sums in quarter
/// levels. Shared by chunks and LOD tiles.
#[inline]
pub fn smooth_corner(lc: u8, s1: Option<u8>, s2: Option<u8>, d: Option<u8>) -> (u8, u8) {
    let l1 = s1.unwrap_or(lc);
    let l2 = s2.unwrap_or(lc);
    let ld = match (s1, s2, d) {
        (None, None, _) | (_, _, None) => lc,
        (_, _, Some(l)) => l,
    };
    (
        (lc >> 4) + (l1 >> 4) + (l2 >> 4) + (ld >> 4),
        (lc & 15) + (l1 & 15) + (l2 & 15) + (ld & 15),
    )
}

/// Water depth of padded cell `i`: consecutive water cells from it straight
/// down, itself included, capped at [`MAX_WATER_DEPTH`] and by the
/// snapshot (still water at the bottom padding layer counts as deep).
/// Non-water: 0.
#[inline]
fn water_depth(blocks: &[Block; PADDED_VOLUME], i: usize) -> u8 {
    let down = PADDED * PADDED;
    let mut j = i;
    let mut n = 0;
    while blocks[j] == Block::Water {
        n += 1;
        if n == MAX_WATER_DEPTH || j < down {
            return MAX_WATER_DEPTH;
        }
        j -= down;
    }
    n
}

/// Per corner of the top face of water cell `i`: the depth of the 4 cells
/// at its height sharing that corner's vertical edge, averaged (rounding
/// halves down, so a 1-deep shore reaches 0 at the sand). The same 4-cell
/// footprint as smooth light, so the shore fades across the last block.
#[inline]
fn corner_depths(blocks: &[Block; PADDED_VOLUME], i: usize) -> [u8; 4] {
    let f = Face::PosY.index();
    std::array::from_fn(|k| {
        let [d1, d2, dc] = CORNER_DELTAS[f][k];
        // CORNER_DELTAS start from the cell above; the same offsets apply
        // to the water cell's own layer.
        let sum: u32 = [0, d1, d2, dc]
            .iter()
            .map(|&d| water_depth(blocks, i.wrapping_add_signed(d)) as u32)
            .sum();
        ((sum + 1) / 4) as u8
    })
}

/// Chunk coordinates of grid cell (u, v) of slice `s` for face `f`: ±X
/// slices are x with u = z, v = y; ±Y are y with u = x, v = z; ±Z are z
/// with u = x, v = y (the quad's u/v axes, so w runs along u, h along v).
#[inline]
const fn slice_xyz(f: usize, s: usize, u: usize, v: usize) -> (usize, usize, usize) {
    match f {
        0 | 1 => (s, v, u),
        2 | 3 => (u, s, v),
        _ => (u, v, s),
    }
}

/// The unit quad of face `face` of the block at padded index `i`, with its
/// merge flags (uniformity, output list, flip), or `None` for a face with no
/// texture. The per-face part of meshing (Phase 5b's loop body).
#[inline]
fn unit_face(input: &MeshInput, i: usize, face: Face) -> Option<(Quad, u8)> {
    let blocks = &*input.blocks;
    let opts = input.opts;
    let b = blocks[i];
    let layer = b.layer();
    let water = layer == RenderLayer::Translucent;
    let cutout = layer == RenderLayer::Cutout && opts.fancy_leaves;
    let mut tex = b.texture(face)?;
    if cutout {
        tex = Tex::LeavesCutout;
    }
    // Water with no water above is a surface: lower its top.
    let up = FACE_DELTA[Face::PosY.index()];
    let lowered = water && blocks[i.wrapping_add_signed(up)] != b;
    let emission = b.emission();
    // No AO on liquids, nor when it's switched off: the flip then follows
    // the light alone.
    let (ao, sky, mut block) = corner_light(input, i, face.index(), !water && opts.ao);
    // Shore depth on the surface; other water faces read as deep, and
    // other blocks carry none.
    let depth = match (water, face) {
        (true, Face::PosY) => corner_depths(blocks, i),
        (true, _) => [MAX_WATER_DEPTH; 4],
        _ => [0; 4],
    };
    if emission > 0 {
        // An emitter's faces are at least as bright as it.
        for l in &mut block {
            *l = (*l).max(4 * emission);
        }
    }
    let d = QuadDesc {
        pos: UVec3::ZERO,
        w: 1,
        h: 1,
        face,
        flip: flip_diagonal(ao, sky, block),
        layer: tex as u32,
        ao,
        sky,
        block,
        lowered,
        emissive: emission > 0,
        depth,
    };
    let dest = if water {
        DEST_TRANSLUCENT
    } else if cutout {
        DEST_CUTOUT
    } else {
        0
    };
    // Water never merges in chunks: merged quads leave T-junctions, and the
    // epsilon that closes their cracks would blend water twice (dark
    // specks of seabed showed through). Water is ~2% of the quads.
    let merge = if water { 0 } else { uniformity_flags(&d) };
    let flags = merge | dest << DEST_SHIFT | if d.flip { FLAG_FLIP } else { 0 };
    Some((Quad::pack(&d), flags))
}

/// Builds a chunk's mesh: visible faces from row bitmasks (the
/// `face_visible` rule, see [`greedy::Masks::visible_row`]), smooth light
/// and AO per face, then greedy merging of identically shaded faces per
/// slice (`opts.greedy`; off, every face is its own quad, exactly the
/// Phase 5b output). Because the input is padded, faces and corners on
/// chunk borders read the real neighbouring blocks and light. Output order
/// is fixed: face, slice, then v and u of each quad's first cell.
pub fn mesh_chunk(input: &MeshInput, scratch: &mut MeshScratch) -> ChunkMesh {
    let MeshScratch {
        per_face,
        cutout,
        translucent,
        masks,
        vis,
        grid,
    } = scratch;
    for v in per_face.iter_mut() {
        v.clear();
    }
    cutout.clear();
    translucent.clear();
    let opts = input.opts;
    let n = CHUNK_SIZE as usize;
    masks.build(&input.blocks);
    for f in 0..6 {
        let rows = &mut vis[f * 1024..(f + 1) * 1024];
        for y in 0..n {
            for z in 0..n {
                rows[y * n + z] = masks.visible_row(opts.fancy_leaves, f, y, z);
            }
            if f < 2 {
                let a: &mut [u32; 32] = (&mut rows[y * n..y * n + n]).try_into().expect("32 rows");
                transpose32(a);
            }
        }
    }
    let mut unit_faces = [0u32; 3];
    for (f, face) in Face::ALL.into_iter().enumerate() {
        let rows = &vis[f * 1024..(f + 1) * 1024];
        for s in 0..n {
            let mut any = 0;
            for v in 0..n {
                let r = match f {
                    2 | 3 => rows[s * n + v],
                    _ => rows[v * n + s],
                };
                grid.rows[v] = r;
                any |= r;
            }
            if any == 0 {
                continue;
            }
            for v in 0..n {
                let mut bits = grid.rows[v];
                while bits != 0 {
                    let u = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let (x, y, z) = slice_xyz(f, s, u, v);
                    match unit_face(input, padded_index(x + 1, y + 1, z + 1), face) {
                        Some((q, flags)) => {
                            grid.keys[v][u] = attr_key(q);
                            grid.flags[v][u] = flags;
                            unit_faces[(flags >> DEST_SHIFT & 3) as usize] += 1;
                        }
                        None => grid.rows[v] &= !(1 << u),
                    }
                }
            }
            merge_slice(grid, n, opts.greedy, 0, 0, &mut |u, v, w, h, key, flags| {
                let (x, y, z) = slice_xyz(f, s, u as usize, v as usize);
                let flip = flags & FLAG_FLIP != 0;
                debug_assert!(!flip || (w == 1 && h == 1), "a flipped face never merges");
                let w0 = pack_w0(UVec3::new(x as u32, y as u32, z as u32), w, h, face, flip);
                let q = Quad([w0, key[0], key[1], key[2]]);
                match flags >> DEST_SHIFT & 3 {
                    DEST_TRANSLUCENT => translucent.push(q),
                    DEST_CUTOUT => cutout.push(q),
                    _ => per_face[f].push(q),
                }
            });
        }
    }

    let total = per_face.iter().map(Vec::len).sum::<usize>() + cutout.len() + translucent.len();
    let mut quads = Vec::with_capacity(total);
    let mut face_ranges = [0u32; 9];
    let mut dark_quads = 0;
    for (f, v) in per_face.iter().enumerate() {
        dark_quads += v.iter().filter(|q| is_dark(**q)).count() as u32;
        quads.extend_from_slice(v);
        face_ranges[f + 1] = quads.len() as u32;
    }
    quads.extend_from_slice(cutout);
    face_ranges[CUTOUT + 1] = quads.len() as u32;
    quads.extend_from_slice(translucent);
    face_ranges[TRANSLUCENT + 1] = quads.len() as u32;
    // The opaque face ranges, then the cutout leaves (mixed faces: no
    // face test). Water stays on the CPU's sorted, blended list.
    let ranges: [MeshletRange; 7] = std::array::from_fn(|f| MeshletRange {
        quads: face_ranges[f]..face_ranges[f + 1],
        face: if f < 6 { f as u8 } else { FACE_ANY },
        quadrant: 0,
        class: if f < 6 {
            MeshletClass::Opaque
        } else {
            MeshletClass::Cutout
        },
    });
    let meshlets = build_meshlets(&quads, &ranges);
    ChunkMesh {
        pos: input.pos,
        epoch: input.epoch,
        quads,
        face_ranges,
        unit_faces,
        dark_quads,
        meshlets,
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
    /// Of `quads`, those in the cutout (fancy leaves) ranges.
    pub cutout_quads: u64,
    /// Of `quads`, those in the translucent (water) ranges.
    pub translucent_quads: u64,
    /// Visible faces before merging, per output (opaque, cutout,
    /// translucent), and the quads of each output.
    pub unit_faces: [u64; 3],
    pub quads_by_output: [u64; 3],
    /// Opaque quads with no light at any corner.
    pub dark_quads: u64,
}

/// Snapshots and meshes every chunk of `world` in parallel. Chunks that
/// produce no faces are omitted. Output order is deterministic.
pub fn build_meshes(world: &World) -> (Vec<ChunkMesh>, MeshStats) {
    let start = Instant::now();
    let positions = world.sorted_positions();
    thread_local! {
        static SCRATCH: std::cell::RefCell<MeshScratch> = Default::default();
    }
    let results = par_map(&positions, |&pos| {
        let t = Instant::now();
        let input = world.mesh_input(pos)?;
        let mesh = SCRATCH.with_borrow_mut(|s| mesh_chunk(&input, s));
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
            stats.cutout_quads += mesh.cutout_quads() as u64;
            stats.translucent_quads += mesh.translucent_quads() as u64;
            let by = [
                mesh.opaque_quads(),
                mesh.cutout_quads(),
                mesh.translucent_quads(),
            ];
            for (k, n) in by.into_iter().enumerate() {
                stats.unit_faces[k] += mesh.unit_faces[k] as u64;
                stats.quads_by_output[k] += n as u64;
            }
            stats.dark_quads += mesh.dark_quads as u64;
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
    use glam::IVec3;
    use rustc_hash::FxHashMap;

    const FANCY: MeshOpts = MeshOpts {
        fancy_leaves: true,
        ao: true,
        greedy: true,
    };
    const FAST: MeshOpts = MeshOpts {
        fancy_leaves: false,
        ao: true,
        greedy: true,
    };

    /// The per-face (unmerged) mesh: the Phase 5b tests below check face
    /// rules, light and AO on unit faces; the greedy tests check that merging
    /// preserves them.
    fn mesh_of(world: &World, pos: ChunkPos) -> ChunkMesh {
        let mut input = world.mesh_input(pos).expect("meshable");
        input.opts.greedy = false;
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
                sky: [0, 60, 59, 1],
                block: [60, 0, 3, 57],
                lowered: layer == 3,
                emissive: flip,
                depth: [7, 0, 3, 5],
            };
            assert_eq!(Quad::pack(&d).unpack(), d);
            assert_eq!(Quad::pack(&d).face(), face);
        }
        assert_eq!(size_of::<Quad>(), 16);
        // Word 3 keeps the integer levels (sum / 4), word 2 the fractions.
        let q = Quad::pack(&QuadDesc {
            pos: UVec3::ZERO,
            w: 1,
            h: 1,
            face: Face::PosY,
            flip: false,
            layer: 0,
            ao: [3; 4],
            sky: [59, 60, 0, 0],
            block: [0, 7, 0, 0],
            lowered: false,
            emissive: false,
            depth: [0; 4],
        });
        assert_eq!(
            q.0[3] & 0xFFFF,
            0xF1E0,
            "corner 0: sky 14, corner 1: sky 15 block 1"
        );
        assert_eq!((q.0[2] >> 8) & 0xF, 3, "corner 0 sky fraction");
        assert_eq!((q.0[2] >> 14) & 3, 3, "corner 1 block fraction");
    }

    /// The attribute key separates any difference a greedy mesher must
    /// respect, and ignores position, size and flip.
    #[test]
    fn attr_key_distinguishes_light_fractions() {
        let base = QuadDesc {
            pos: UVec3::ZERO,
            w: 1,
            h: 1,
            face: Face::PosY,
            flip: false,
            layer: 4,
            ao: [3; 4],
            sky: [60; 4],
            block: [0; 4],
            lowered: false,
            emissive: false,
            depth: [0; 4],
        };
        let key = |d: &QuadDesc| attr_key(Quad::pack(d));
        let mut keys = vec![key(&base)];
        for change in 0..9 {
            let mut d = base;
            match change {
                0 => d.sky[2] = 59,
                1 => d.block[3] = 1,
                2 => d.ao[1] = 2,
                3 => d.layer = 5,
                4 => d.lowered = true,
                5 => d.depth[3] = 7,
                6 => d.depth[0] = 1,
                7 => d.emissive = true,
                _ => d.block[0] = 60,
            }
            keys.push(key(&d));
        }
        let mut uniq = keys.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), keys.len());
        let mut moved = base;
        moved.pos = UVec3::new(3, 4, 5);
        moved.w = 7;
        moved.h = 2;
        moved.flip = true;
        assert_eq!(key(&moved), keys[0], "position, size and flip don't matter");
    }

    /// Shore depth: a 1-deep strip of water on sand reaches 0 at the sand
    /// corners and 1 inside; the open sea is 7; a column taller than the
    /// snapshot reads 7; non-top water faces are 7; other blocks 0.
    #[test]
    fn water_depth_corners() {
        let mut w = World::new();
        // Sand floor at y 9 over x 0..12; water at y 10 over x 0..6, and
        // 8 deep (y 3..=10) over x 0..3.
        for x in 0..12 {
            for z in 0..6 {
                w.set_block_or_load(IVec3::new(x, 9, z), Block::Sand);
                if x < 6 {
                    w.set_block_or_load(IVec3::new(x, 10, z), Block::Water);
                }
                if x < 3 {
                    for y in 2..10 {
                        w.set_block_or_load(IVec3::new(x, y, z), Block::Water);
                    }
                }
            }
        }
        let m = mesh_of(&w, ChunkPos::new(0, 0, 0));
        let tops: Vec<QuadDesc> = m
            .quads
            .iter()
            .map(|q| q.unpack())
            .filter(|d| d.layer == Tex::Water as u32 && d.face == Face::PosY)
            .collect();
        let top = |x: u32, z: u32| *tops.iter().find(|d| d.pos == UVec3::new(x, 10, z)).unwrap();
        // PosY corners: BL (0,1,1), BR (1,1,1), TR (1,1,0), TL (0,1,0).
        assert_eq!(top(4, 2).depth, [1; 4], "inside the shallow strip");
        assert_eq!(top(5, 2).depth, [1, 0, 0, 1], "sand on the +x side");
        assert_eq!(top(1, 2).depth, [7; 4], "deep");
        // Between deep (x 2) and shallow (x 3): (7 + 7 + 1 + 1 + 1) / 4.
        assert_eq!(top(2, 2).depth, [7, 4, 4, 7]);
        for d in m.quads.iter().map(|q| q.unpack()) {
            if d.layer != Tex::Water as u32 {
                assert_eq!(d.depth, [0; 4], "{d:?}");
            } else if d.face != Face::PosY {
                assert_eq!(d.depth, [7; 4], "{d:?}");
            }
        }
        // Water reaching the snapshot's bottom padding is deep.
        let mut w = World::new();
        for y in 30..34 {
            w.set_block_or_load(IVec3::new(5, y, 5), Block::Water);
        }
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        let d = m
            .quads
            .iter()
            .map(|q| q.unpack())
            .find(|d| d.face == Face::PosY && d.layer == Tex::Water as u32)
            .unwrap();
        // The single column at the corner averages with 3 dry cells.
        assert_eq!(d.depth, [2; 4], "(7 + 0 + 0 + 0 + 1) / 4");
        assert_eq!(water_depth(&MeshInput::empty_blocks(), 0), 0);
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
        assert_eq!(m.face_ranges[7] as usize, m.quads.len(), "no leaves");
        assert_eq!(m.face_ranges[8] as usize, m.quads.len(), "no water");
        for f in 0..6 {
            assert!(m.face_ranges[f] <= m.face_ranges[f + 1]);
            for q in &m.quads[m.face_ranges[f] as usize..m.face_ranges[f + 1] as usize] {
                assert_eq!(q.face().index(), f);
            }
        }
    }

    /// A chunk full of fancy leaves (and a leaves/water checkerboard), in
    /// air, shows every face of every voxel: the bound is tight.
    #[test]
    fn full_leaves_and_checkerboard_hit_max_quads() {
        let mut w = World::new();
        // Above the floor so bottom faces at y=0 aren't culled.
        w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::uniform(Block::Leaves));
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!(m.quads.len() as u32, MAX_QUADS_PER_CHUNK);
        assert_eq!(m.cutout_quads(), MAX_QUADS_PER_CHUNK);
        let mut blocks = crate::chunk::dense_filled(Block::Water);
        for y in 0..32u32 {
            for z in 0..32u32 {
                for x in 0..32u32 {
                    if (x + y + z) % 2 == 0 {
                        blocks[crate::chunk::local_index(UVec3::new(x, y, z))] = Block::Leaves;
                    }
                }
            }
        }
        w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::from_dense(blocks));
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!(m.quads.len() as u32, MAX_QUADS_PER_CHUNK);
        // Fast leaves: as Phase 4's opaque leaves (one face per plane cell).
        w.set_mesh_opts(FAST);
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!(m.cutout_quads(), 0);
        assert_eq!(m.quads.len() as u32, 3 * 33 * 32 * 32);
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
                sky: [SKY_FULL; 4],
                block: [0; 4],
                lowered: true,
                emissive: false,
                depth: [0; 4],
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
        let src = include_str!("../shader.wgsl");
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
        for opts in [FANCY, FAST] {
            assert!(!face_visible(Block::Water, Block::Water, opts));
            assert!(face_visible(Block::Water, Block::Air, opts));
            assert!(!face_visible(Block::Water, Block::Stone, opts));
            assert!(face_visible(Block::Stone, Block::Water, opts));
            assert!(!face_visible(Block::Air, Block::Water, opts));
        }

        // A single water block in air: 6 translucent faces, all lowered.
        let m = water_world(&[(o, Block::Water)]);
        assert_eq!(m.face_ranges[7], 0);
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
        let water = &m.quads[m.face_ranges[7] as usize..];
        assert_eq!(water.len(), 4 + 5, "4 sides below, 4 sides + top above");
        for q in water {
            let d = q.unpack();
            assert_eq!(d.lowered, d.pos.y == 10, "{d:?}");
            assert_eq!(d.ao, [AO_NONE; 4], "no AO on liquids");
        }
        assert_eq!(m.face_ranges[6], 6, "stone: water doesn't hide its top");
    }

    /// The fancy/fast face rule table (Phase 5a §8.2).
    #[test]
    fn leaves_face_rules() {
        use Block::{Air, Leaves, Stone, Water};
        // (block, neighbour, fancy, fast)
        let table = [
            (Leaves, Leaves, true, false),
            (Leaves, Air, true, true),
            (Leaves, Stone, false, false),
            (Stone, Leaves, true, false),
            (Water, Leaves, true, false),
            (Leaves, Water, true, true),
        ];
        for (b, n, fancy, fast) in table {
            assert_eq!(face_visible(b, n, FANCY), fancy, "{b:?}|{n:?} fancy");
            assert_eq!(face_visible(b, n, FAST), fast, "{b:?}|{n:?} fast");
        }
        // Fancy leaves go to the cutout range with the cutout tile; fast
        // leaves to the opaque ranges with the opaque tile.
        let mut w = World::new();
        w.set_block_or_load(IVec3::new(5, 40, 5), Leaves);
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!((m.cutout_quads(), m.face_ranges[6]), (6, 0));
        assert!(
            m.quads
                .iter()
                .all(|q| q.unpack().layer == Tex::LeavesCutout as u32)
        );
        w.set_mesh_opts(FAST);
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!((m.cutout_quads(), m.face_ranges[6]), (0, 6));
        assert!(
            m.quads
                .iter()
                .all(|q| q.unpack().layer == Tex::Leaves as u32)
        );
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
                sky: [SKY_FULL; 4],
                block: [0; 4],
                lowered: false,
                emissive: false,
                depth: [0; 4],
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
        let src = include_str!("../shader.wgsl");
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

    /// The shader's linearised AO table is (0.4 + 0.2 ao)^2.2.
    #[test]
    fn ao_table_matches_the_curve() {
        let src = include_str!("../shader.wgsl");
        let start = src.find("const AO_LINEAR = array<f32, 4>(").unwrap() + 32;
        let body = &src[start..start + src[start..].find(')').unwrap()];
        let vals: Vec<f64> = body.split(',').map(|v| v.trim().parse().unwrap()).collect();
        for (ao, v) in vals.iter().enumerate() {
            let want = (0.4 + 0.2 * ao as f64).powf(2.2);
            assert!((v - want).abs() < 1e-7, "ao {ao}: {v} vs {want}");
        }
    }

    /// `vs_water` decodes the corner depth and the top flag like this
    /// mirror of the WGSL; it must agree with `Quad::pack`.
    #[test]
    fn vs_water_decode_matches_pack() {
        let src = include_str!("../shader.wgsl");
        assert_eq!(DEPTH_SHIFT, 18);
        assert!(src.contains("out.depth = f32(extractBits(q.y, 18u + 3u * corner, 3u));"));
        assert!(src.contains("out.top = select(0u, 1u, extractBits(q.x, 25u, 3u) == 2u);"));
        assert_eq!(Face::PosY.index(), 2);
        let d = QuadDesc {
            pos: UVec3::new(3, 4, 5),
            w: 1,
            h: 1,
            face: Face::PosY,
            flip: true,
            layer: Tex::Water as u32,
            ao: [3; 4],
            sky: [60; 4],
            block: [0; 4],
            lowered: true,
            emissive: false,
            depth: [0, 3, 7, 5],
        };
        let q = Quad::pack(&d);
        for vi in 0..4u32 {
            let corner = ((vi & 3) + ((q.0[0] >> 28) & 1)) & 3;
            let depth = (q.0[1] >> (18 + 3 * corner)) & 7;
            assert_eq!(depth as u8, d.depth[corner as usize]);
        }
        assert_eq!((q.0[0] >> 25) & 7, 2, "top");
        assert_eq!(q.0[1] & 0xFFFF, Tex::Water as u32, "layer bits untouched");
        assert_eq!(q.0[1] >> 30, 0, "bits 30-31 reserved");
    }

    #[test]
    fn vertex_ao_values() {
        assert_eq!(vertex_ao(false, false, false), 3);
        assert_eq!(vertex_ao(true, false, false), 2);
        assert_eq!(vertex_ao(false, false, true), 2);
        assert_eq!(vertex_ao(true, false, true), 1);
        assert_eq!(vertex_ao(true, true, false), 0);
        assert_eq!(vertex_ao(true, true, true), 0);
    }

    /// Block-space offset of a padded delta (each axis in −1..=1).
    fn delta_xyz(d: isize) -> IVec3 {
        for y in -1..=1 {
            for z in -1..=1 {
                for x in -1..=1 {
                    if padded_delta([x, y, z]) == d {
                        return IVec3::new(x, y, z);
                    }
                }
            }
        }
        panic!("not a unit delta: {d}");
    }

    /// The four smooth-light samples of each corner (C, side1, side2,
    /// diagonal) are distinct cells in the face's outer layer that all touch
    /// the corner's vertex.
    #[test]
    fn corner_deltas_match_face_corners() {
        for face in Face::ALL {
            let n = IVec3::from(face.normal());
            for (k, &[d1, d2, dc]) in CORNER_DELTAS[face.index()].iter().enumerate() {
                let vertex = glam::Vec3::from(face.corners()[k]);
                let cells = [IVec3::ZERO, delta_xyz(d1), delta_xyz(d2), delta_xyz(dc)];
                for (j, d) in cells.iter().enumerate() {
                    assert_eq!(d.dot(n), 0, "{face:?} {k}: in the outer layer");
                    let min = (n + *d).as_vec3();
                    let inside = (vertex.cmpge(min) & vertex.cmple(min + 1.0)).all();
                    assert!(inside, "{face:?} corner {k} sample {j}: {d}");
                }
                assert_eq!(delta_xyz(dc), delta_xyz(d1) + delta_xyz(d2));
                assert_ne!(d1, d2);
            }
        }
    }

    /// The quad of `face` of the block at world `p` (chunk (0, 1, 0)).
    fn quad_at(w: &World, p: IVec3, face: Face) -> QuadDesc {
        let pos = ChunkPos::of_block(p);
        let local = crate::chunk::local_of(p);
        mesh_of(w, pos)
            .quads
            .iter()
            .map(|q| q.unpack())
            .find(|d| d.pos == local && d.face == face)
            .expect("face shown")
    }

    /// An inner corner (an L of two blocks on top of a third) gives AO 0 on
    /// the shared vertex, whatever the diagonal holds.
    #[test]
    fn inner_corner_is_fully_occluded() {
        let mut w = World::new();
        let p = IVec3::new(5, 40, 5);
        for q in [p, p + IVec3::new(1, 1, 0), p + IVec3::new(0, 1, 1)] {
            w.set_block_or_load(q, Block::Stone);
        }
        let d = quad_at(&w, p, Face::PosY);
        // PosY corner 1 is (1, 1, 1): between the two blocks.
        assert_eq!(d.ao[1], 0);
        assert_eq!(d.ao[3], 3, "the far corner is open");
        assert_eq!((d.ao[0], d.ao[2]), (2, 2), "one side each");
    }

    /// One dark corner: the diagonal never runs through it, for every face
    /// and corner; a uniform quad doesn't flip.
    #[test]
    fn flip_keeps_the_dark_corner_off_the_diagonal() {
        let p = IVec3::new(8, 40, 8);
        for face in Face::ALL {
            for (k, deltas) in CORNER_DELTAS[face.index()].iter().enumerate() {
                let mut w = World::new();
                w.set_block_or_load(p, Block::Stone);
                let n = IVec3::from(face.normal());
                let occluder = p + n + delta_xyz(deltas[2]);
                w.set_block_or_load(occluder, Block::Stone);
                let d = quad_at(&w, p, face);
                let dark = (0..4).min_by_key(|&i| d.ao[i]).unwrap();
                assert_eq!(dark, k, "{face:?}");
                assert_eq!(d.ao[k], 2);
                // The shader's diagonal joins vertices 0 and 2, i.e. corners
                // `flip` and `flip + 2`.
                let diagonal = [d.flip as usize, (d.flip as usize + 2) & 3];
                assert!(!diagonal.contains(&k), "{face:?} corner {k}: {d:?}");
            }
            let mut w = World::new();
            w.set_block_or_load(p, Block::Stone);
            assert!(!quad_at(&w, p, face).flip, "uniform: no flip");
        }
        // Flipped vertex order still decodes to the face's corners.
        let q = Quad::pack(&QuadDesc {
            pos: UVec3::new(1, 2, 3),
            w: 1,
            h: 1,
            face: Face::PosZ,
            flip: true,
            layer: 0,
            ao: [0, 1, 2, 3],
            sky: [0, 20, 40, 60],
            block: [0; 4],
            lowered: false,
            emissive: false,
            depth: [0; 4],
        });
        for v in 0..4 {
            let corner = (v + 1) & 3;
            let expected = glam::Vec3::from(Face::PosZ.corners()[corner as usize])
                + glam::Vec3::new(1., 2., 3.);
            assert_eq!(decode_corner(q, v).as_vec3(), expected);
            assert_eq!(
                q.unpack().ao[corner as usize],
                corner as u8,
                "AO follows the corner"
            );
        }
    }

    /// Sets chunk `pos`'s light from a closure over local positions.
    fn light_chunk(w: &mut World, pos: ChunkPos, f: impl Fn(UVec3) -> (u8, u8)) {
        use crate::light::{ChunkLight, Nibbles};
        let mut l = ChunkLight {
            sky: Nibbles::Uniform(0),
            block: Nibbles::Uniform(0),
        };
        for y in 0..32 {
            for z in 0..32 {
                for x in 0..32 {
                    let p = UVec3::new(x, y, z);
                    let (s, b) = f(p);
                    let i = crate::chunk::local_index(p);
                    l.sky.set(i, s);
                    l.block.set(i, b);
                }
            }
        }
        w.set_light(pos, std::sync::Arc::new(l));
    }

    /// Smooth light: corner 0 of a top face averages C, side1, side2 and
    /// the diagonal; opaque samples are replaced by C (the diagonal too when
    /// both sides are opaque); dark air is averaged in; fractions survive.
    #[test]
    fn smooth_light_samples() {
        let p = IVec3::new(5, 37, 5); // local (5, 5, 5) of chunk (0, 1, 0)
        let pos = ChunkPos::new(0, 1, 0);
        // PosY corner 0 = (0, 1, 1): side1 −x, side2 +z (v points to −z).
        let (c, s1, s2, dg) = (
            UVec3::new(5, 6, 5),
            UVec3::new(4, 6, 5),
            UVec3::new(5, 6, 6),
            UVec3::new(4, 6, 6),
        );
        let case = |levels: [u8; 4], opaque: &[UVec3]| {
            let mut w = World::new();
            w.set_block_or_load(p, Block::Stone);
            for o in opaque {
                w.set_block_or_load(pos.origin() + o.as_ivec3(), Block::Stone);
            }
            light_chunk(&mut w, pos, |l| {
                let s = [c, s1, s2, dg]
                    .iter()
                    .position(|q| *q == l)
                    .map_or(15, |i| levels[i]);
                (s, 0)
            });
            quad_at(&w, p, Face::PosY).sky[0]
        };
        assert_eq!(case([15, 12, 10, 9], &[]), 46);
        assert_eq!(
            case([15, 12, 10, 9], &[s1]),
            15 + 15 + 10 + 9,
            "side1 opaque"
        );
        assert_eq!(
            case([15, 12, 10, 9], &[s1, s2]),
            60,
            "both sides: diagonal too"
        );
        assert_eq!(case([15, 0, 10, 9], &[]), 34, "dark air averages down");
        let d = {
            let mut w = World::new();
            w.set_block_or_load(p, Block::Stone);
            light_chunk(&mut w, pos, |l| (if l == dg { 14 } else { 15 }, 0));
            quad_at(&w, p, Face::PosY)
        };
        assert_eq!(d.sky[0], 59);
        let q = Quad::pack(&d);
        assert_eq!((q.0[3] >> 4) & 15, 14, "integer part");
        assert_eq!((q.0[2] >> 8) & 3, 3, "fraction");
    }

    /// Glowstone's faces are lit by its own emission even in darkness.
    #[test]
    fn emissive_faces_are_bright() {
        let mut w = World::new();
        let p = IVec3::new(5, 37, 5);
        w.set_block_or_load(p, Block::Glowstone);
        light_chunk(&mut w, ChunkPos::new(0, 1, 0), |_| (0, 0));
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert_eq!(m.quads.len(), 6);
        for q in &m.quads {
            let d = q.unpack();
            assert!(d.block.iter().all(|&b| b >= 60), "{d:?}");
            assert!(d.emissive, "marked for bloom");
            assert_ne!(
                attr_key(Quad::pack(&d)),
                attr_key(Quad::pack(&QuadDesc {
                    emissive: false,
                    depth: [0; 4],
                    ..d
                }))
            );
        }
        // A neighbour lit to the same level is not emissive.
        w.set_block_or_load(p + IVec3::X * 2, Block::Stone);
        light_chunk(&mut w, ChunkPos::new(0, 1, 0), |_| (0, 15));
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        let stone = m
            .quads
            .iter()
            .map(|q| q.unpack())
            .filter(|d| !d.emissive)
            .count();
        assert_eq!(stone, 6);
    }

    /// With AO off every corner is unoccluded and the diagonal follows the
    /// light alone: a quad whose AO and light gradients disagree flips by
    /// light (AO on: by AO).
    #[test]
    fn ao_off_meshes_without_ao() {
        // The worked example from review: AO [0,3,0,3], light [60,30,60,30].
        assert!(flip_diagonal([0, 3, 0, 3], [60, 30, 60, 30], [0; 4]));
        assert!(!flip_diagonal([3; 4], [60, 30, 60, 30], [0; 4]));
        let p = IVec3::new(8, 40, 8);
        let mut w = World::new();
        w.set_block_or_load(p, Block::Stone);
        w.set_block_or_load(p + IVec3::new(1, 1, 1), Block::Stone);
        let with_ao = quad_at(&w, p, Face::PosY);
        assert!(with_ao.ao.contains(&2));
        w.set_mesh_opts(MeshOpts { ao: false, ..FANCY });
        let without = quad_at(&w, p, Face::PosY);
        assert_eq!(without.ao, [AO_NONE; 4]);
        assert!(!without.flip, "uniform light: no flip");
    }

    /// A corner at a chunk's +x+z edge reads its samples from the three
    /// neighbouring chunks' padded light.
    #[test]
    fn border_corners_read_neighbour_light() {
        let mut w = World::new();
        let p = IVec3::new(31, 37, 31);
        w.set_block_or_load(p, Block::Stone);
        let chunks = [
            (ChunkPos::new(0, 1, 0), 8),
            (ChunkPos::new(1, 1, 0), 4),
            (ChunkPos::new(0, 1, 1), 2),
            (ChunkPos::new(1, 1, 1), 1),
        ];
        for (pos, sky) in chunks {
            if w.chunk(pos).is_none() {
                w.insert_chunk(pos, Chunk::uniform(Block::Air));
            }
            light_chunk(&mut w, pos, |_| (sky, 0));
        }
        // PosY corner 1 = (1, 1, 1): C in (0,1,0), side1 +x, side2 +z, diagonal +x+z.
        let d = quad_at(&w, p, Face::PosY);
        assert_eq!(d.sky[1], 8 + 4 + 2 + 1);
        assert_eq!(d.sky[3], 4 * 8, "corner (0,1,0) stays in the chunk");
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
            sky: [SKY_FULL; 4],
            block: [0; 4],
            lowered: false,
            emissive: false,
            depth: [0; 4],
        });
        let corners: Vec<UVec3> = (0..4).map(|v| decode_corner(q, v)).collect();
        assert!(corners.contains(&UVec3::new(4, 1, 2)));
        assert!(corners.contains(&UVec3::new(0, 1, 0)));
        assert!(corners.iter().all(|c| c.y == 1));
    }

    // ---- Phase 6a: greedy merging ----

    /// A lit world of `n × n` generated columns around seed `seed`'s spawn
    /// (forest, shore, hills: AO, light gradients, water and leaves).
    fn generated_region(seed: u64, n: i32) -> World {
        use crate::worldgen::{GenScratch, Generator, generate_column_with, spawn_column};
        let g = Generator::new(seed);
        let c = spawn_column(&g);
        let centre = crate::chunk::ColumnPos::of_block(c.x, c.y);
        let mut w = World::new();
        for dz in 0..n {
            for dx in 0..n {
                let col =
                    crate::chunk::ColumnPos(centre.0 + glam::IVec2::new(dx - n / 2, dz - n / 2));
                let gc = generate_column_with(&g, col, &mut GenScratch::default());
                for (cy, chunk) in gc.chunks.into_iter().enumerate() {
                    w.insert_chunk_arc(col.chunk(cy as i32), chunk);
                }
            }
        }
        crate::light::column::light_static(&mut w);
        w
    }

    /// Hand-made cases: an AO wall base, a stair, a shore gradient, an
    /// emitter at a chunk corner, leaves, a checkerboard, chunk borders.
    fn synthetic_world() -> World {
        let mut w = World::new();
        let o = IVec3::new(0, 32, 0);
        for x in -4..40 {
            for z in -4..40 {
                w.set_block_or_load(o + IVec3::new(x, 0, z), Block::Stone);
            }
        }
        // A wall: AO along its base on the floor.
        for y in 1..5 {
            for z in 2..20 {
                w.set_block_or_load(o + IVec3::new(10, y, z), Block::Stone);
            }
        }
        // A stair.
        for k in 0..6 {
            for z in 22..28 {
                for y in 1..=k + 1 {
                    w.set_block_or_load(o + IVec3::new(14 + k, y, z), Block::Dirt);
                }
            }
        }
        // A shore: water 1..4 deep against sand.
        for x in 20..36 {
            for z in 2..12 {
                let depth = (36 - x) / 4;
                for y in 1..=depth {
                    w.set_block_or_load(o + IVec3::new(x, y, z), Block::Water);
                }
                if depth == 0 {
                    w.set_block_or_load(o + IVec3::new(x, 1, z), Block::Sand);
                }
            }
        }
        // Glowstone at a chunk corner, lamp nearby, leaves, checkerboard.
        w.set_block_or_load(IVec3::new(31, 33, 31), Block::Glowstone);
        w.set_block_or_load(IVec3::new(4, 33, 30), Block::Lamp);
        for x in 2..7 {
            for y in 6..9 {
                for z in 30..35 {
                    w.set_block_or_load(o + IVec3::new(x, y, z), Block::Leaves);
                }
            }
        }
        for x in 24..30 {
            for z in 24..30 {
                if (x + z) % 2 == 0 {
                    w.set_block_or_load(o + IVec3::new(x, 1, z), Block::Snow);
                }
            }
        }
        crate::light::column::light_static(&mut w);
        w
    }

    const ALL_OPTS: [MeshOpts; 4] = [
        FANCY,
        FAST,
        MeshOpts { ao: false, ..FANCY },
        MeshOpts { ao: false, ..FAST },
    ];

    fn mesh_with(w: &World, pos: ChunkPos, opts: MeshOpts) -> Option<ChunkMesh> {
        let mut input = w.mesh_input(pos)?;
        input.opts = opts;
        Some(mesh_chunk(&input, &mut MeshScratch::default()))
    }

    /// Sorted quads of each range, for multiset comparison.
    fn ranges_sorted(m: &ChunkMesh) -> Vec<Vec<[u32; 4]>> {
        (0..8)
            .map(|r| {
                let a = m.face_ranges[r] as usize..m.face_ranges[r + 1] as usize;
                let mut v: Vec<[u32; 4]> = m.quads[a].iter().map(|q| q.0).collect();
                v.sort_unstable();
                v
            })
            .collect()
    }

    /// Greedy off is the Phase 5b mesher, quad for quad (as a multiset per
    /// range): the bitmask culling equals `face_visible` at scale.
    #[test]
    fn greedy_off_equals_reference() {
        let worlds = [
            generated_region(crate::worldgen::DEFAULT_SEED, 3),
            synthetic_world(),
        ];
        let mut chunks = 0;
        for w in &worlds {
            for pos in w.sorted_positions() {
                for opts in ALL_OPTS {
                    let opts = MeshOpts {
                        greedy: false,
                        ..opts
                    };
                    let Some(m) = mesh_with(w, pos, opts) else {
                        continue;
                    };
                    let mut input = w.mesh_input(pos).unwrap();
                    input.opts = opts;
                    let r = reference::mesh_chunk_reference(&input);
                    assert_eq!(m.face_ranges, r.face_ranges, "{pos:?} {opts:?}");
                    assert_eq!(ranges_sorted(&m), ranges_sorted(&r), "{pos:?} {opts:?}");
                    assert_eq!(m.unit_faces.iter().sum::<u32>() as usize, m.quads.len());
                    chunks += 1;
                }
            }
        }
        assert!(chunks > 100, "only {chunks} chunk meshes compared");
    }

    /// The (a, b) parameters of world point `x` on a quad: a along BL→BR,
    /// b along BL→TL, each in [0, 1] over the quad.
    fn quad_params(d: &QuadDesc, x: glam::Vec3) -> (f32, f32) {
        let size = match d.face {
            Face::PosX | Face::NegX => glam::Vec3::new(1.0, d.h as f32, d.w as f32),
            Face::PosY | Face::NegY => glam::Vec3::new(d.w as f32, 1.0, d.h as f32),
            Face::PosZ | Face::NegZ => glam::Vec3::new(d.w as f32, d.h as f32, 1.0),
        };
        let c = d
            .face
            .corners()
            .map(|k| d.pos.as_vec3() + glam::Vec3::from(k) * size);
        let (u, v) = (c[1] - c[0], c[3] - c[0]);
        (
            (x - c[0]).dot(u) / u.length_squared(),
            (x - c[0]).dot(v) / v.length_squared(),
        )
    }

    /// What the rasteriser interpolates at (a, b) from per-corner values
    /// `c` (BL, BR, TR, TL), with the quad's triangle split: diagonal BL-TR,
    /// or BR-TL when flipped.
    fn raster(c: [f32; 4], flip: bool, a: f32, b: f32) -> f32 {
        if !flip {
            if b <= a {
                c[0] + a * (c[1] - c[0]) + b * (c[2] - c[1])
            } else {
                c[0] + a * (c[2] - c[3]) + b * (c[3] - c[0])
            }
        } else if a + b <= 1.0 {
            c[0] + a * (c[1] - c[0]) + b * (c[3] - c[0])
        } else {
            c[2] + (1.0 - a) * (c[3] - c[2]) + (1.0 - b) * (c[1] - c[2])
        }
    }

    fn channels(d: &QuadDesc) -> [[f32; 4]; 4] {
        [d.ao, d.sky, d.block, d.depth].map(|c| c.map(|v| v as f32))
    }

    /// The u and v axes of a face as positive block steps (where `pos + j·U`
    /// is the j-th block of a merged quad).
    fn uv_steps(face: Face) -> (UVec3, UVec3) {
        match face {
            Face::PosX | Face::NegX => (UVec3::Z, UVec3::Y),
            Face::PosY | Face::NegY => (UVec3::X, UVec3::Z),
            Face::PosZ | Face::NegZ => (UVec3::X, UVec3::Y),
        }
    }

    /// Merged output is visually equivalent to unmerged output: merged
    /// quads partition the unit faces exactly (same range, no overlap, no
    /// gap), and at a 6×6 grid of points (corners included) of every block
    /// they cover, the interpolated AO, sky, block light and water depth of
    /// the merged quad equal the unit face's, with the same texture, flags
    /// and wrapped texture coordinate.
    #[test]
    fn merged_equals_unmerged_raster() {
        let mut worlds = vec![synthetic_world()];
        for seed in [crate::worldgen::DEFAULT_SEED, 1, 2] {
            worlds.push(generated_region(seed, 3));
        }
        let ps = [0.0, 0.125, 0.375, 0.625, 0.875, 1.0];
        let (mut merged_quads, mut unit_total) = (0usize, 0usize);
        for w in &worlds {
            for pos in w.sorted_positions() {
                for opts in ALL_OPTS {
                    let Some(m) = mesh_with(w, pos, opts) else {
                        continue;
                    };
                    let u = mesh_with(
                        w,
                        pos,
                        MeshOpts {
                            greedy: false,
                            ..opts
                        },
                    )
                    .unwrap();
                    assert_eq!(m.unit_faces, u.unit_faces);
                    for r in 0..8 {
                        let range = |m: &ChunkMesh| {
                            m.face_ranges[r] as usize..m.face_ranges[r + 1] as usize
                        };
                        let mut units: FxHashMap<(UVec3, u8), QuadDesc> = u.quads[range(&u)]
                            .iter()
                            .map(|q| {
                                let d = q.unpack();
                                ((d.pos, d.face as u8), d)
                            })
                            .collect();
                        unit_total += units.len();
                        for q in &m.quads[range(&m)] {
                            let md = q.unpack();
                            merged_quads += 1;
                            let (su, sv) = uv_steps(md.face);
                            for jv in 0..md.h {
                                for ju in 0..md.w {
                                    let p = md.pos + su * ju + sv * jv;
                                    let ud =
                                        units.remove(&(p, md.face as u8)).unwrap_or_else(|| {
                                            panic!("{pos:?} {r}: no unit face at {p} under {md:?}")
                                        });
                                    assert_eq!(
                                        (ud.layer, ud.lowered, ud.emissive),
                                        (md.layer, md.lowered, md.emissive)
                                    );
                                    let unit_c = ud.face.corners().map(glam::Vec3::from);
                                    let base = ud.pos.as_vec3() + unit_c[0];
                                    let (du, dv) = (unit_c[1] - unit_c[0], unit_c[3] - unit_c[0]);
                                    for &pu in &ps {
                                        for &pv in &ps {
                                            let x = base + du * pu + dv * pv;
                                            let (a, b) = quad_params(&md, x);
                                            for (cm, cu) in
                                                channels(&md).into_iter().zip(channels(&ud))
                                            {
                                                let vm = raster(cm, md.flip, a, b);
                                                let vu = raster(cu, ud.flip, pu, pv);
                                                assert!(
                                                    (vm - vu).abs() <= 1e-4,
                                                    "{pos:?} {opts:?}: {vm} vs {vu} at {x} in {md:?} / {ud:?}"
                                                );
                                            }
                                            // uv = (a·w, (1 − b)·h) wraps to the unit face's (pu, 1 − pv).
                                            let wrap = |t: f32| t - t.floor();
                                            let (um, vm) =
                                                (a * md.w as f32, (1.0 - b) * md.h as f32);
                                            let close = |p: f32, q: f32| {
                                                let d = (wrap(p) - wrap(q)).abs();
                                                d.min(1.0 - d) < 1e-4
                                            };
                                            assert!(
                                                close(um, pu) && close(vm, 1.0 - pv),
                                                "uv at {x}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        assert!(
                            units.is_empty(),
                            "{pos:?} {r}: faces not covered {:?}",
                            units.keys().take(3).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
        assert!(
            (unit_total as f64) / (merged_quads as f64) > 1.3,
            "merging did something: {unit_total} faces in {merged_quads} quads"
        );
    }

    /// A merged quad never flips (the uniformity rule makes k0 + k2 = k1 + k3).
    #[test]
    fn merged_flip_is_false() {
        let w = generated_region(crate::worldgen::DEFAULT_SEED, 3);
        let mut merged = 0;
        for pos in w.sorted_positions() {
            let Some(m) = mesh_with(&w, pos, FANCY) else {
                continue;
            };
            for d in m.quads.iter().map(|q| q.unpack()) {
                if d.w > 1 || d.h > 1 {
                    merged += 1;
                    assert!(!d.flip, "{d:?}");
                    assert!(!flip_diagonal(d.ao, d.sky, d.block));
                }
            }
        }
        assert!(merged > 1000);
    }

    /// Merging cuts the static terrain's quads substantially (the release
    /// bench measures the full 16×16 region: `mesh.merge_ratio`).
    #[test]
    fn merge_ratio_small_region() {
        let w = generated_region(crate::worldgen::DEFAULT_SEED, 4);
        let (mut faces, mut quads) = (0u64, 0u64);
        for pos in w.sorted_positions() {
            if let Some(m) = mesh_with(&w, pos, FANCY) {
                faces += m.unit_faces.iter().sum::<u32>() as u64;
                quads += m.quads.len() as u64;
            }
        }
        let ratio = faces as f64 / quads as f64;
        assert!(
            ratio >= 1.5,
            "merge ratio {ratio:.2} ({faces} faces, {quads} quads)"
        );
    }

    /// Word 0 bits 29-31 carry y bits 5-7 (LOD tiles); chunk quads never
    /// set them.
    #[test]
    fn quad_y_high_bits_roundtrip() {
        for y in [0u32, 31, 32, 63, 64, 200, 255] {
            let d = QuadDesc {
                pos: UVec3::new(31, y, 5),
                w: 3,
                h: 32,
                face: Face::NegZ,
                flip: false,
                layer: 9,
                ao: [3; 4],
                sky: [60; 4],
                block: [0; 4],
                lowered: false,
                emissive: false,
                depth: [0; 4],
            };
            let q = Quad::pack(&d);
            assert_eq!(q.unpack(), d);
            assert_eq!(q.0[0] >> 29, y >> 5);
        }
        let w = generated_region(crate::worldgen::DEFAULT_SEED, 2);
        for pos in w.sorted_positions() {
            if let Some(m) = mesh_with(&w, pos, FANCY) {
                assert!(m.quads.iter().all(|q| q.0[0] >> 29 == 0), "{pos:?}");
            }
        }
    }

    /// `dark_quads` counts opaque quads with no light at any corner.
    #[test]
    fn dark_quads_counts_unlit() {
        let mut w = World::new();
        let p = IVec3::new(5, 37, 5);
        w.set_block_or_load(p, Block::Stone);
        light_chunk(&mut w, ChunkPos::new(0, 1, 0), |_| (0, 0));
        assert_eq!(mesh_of(&w, ChunkPos::new(0, 1, 0)).dark_quads, 6);
        light_chunk(&mut w, ChunkPos::new(0, 1, 0), |_| (0, 1));
        assert_eq!(mesh_of(&w, ChunkPos::new(0, 1, 0)).dark_quads, 0);
        light_chunk(&mut w, ChunkPos::new(0, 1, 0), |l| {
            (if l.x > 5 { 15 } else { 0 }, 0)
        });
        let m = mesh_of(&w, ChunkPos::new(0, 1, 0));
        assert!(m.dark_quads < 6 && m.dark_quads > 0, "{}", m.dark_quads);
    }
}
