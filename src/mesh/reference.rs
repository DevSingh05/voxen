//! The Phase 5b per-face mesher, kept verbatim as a test oracle.
//!
//! The greedy mesher with merging off must produce the same quads as this
//! (as a multiset: the greedy mesher emits in slice order), which proves its
//! bitmask culling equals [`face_visible`] at scale; with merging on, every
//! point of every merged quad must shade like the unit face this produced
//! there (`docs/design/phase6a-performance.md` §14.1).

use glam::UVec3;

use super::{
    CUTOUT, ChunkMesh, FACE_DELTA, MAX_WATER_DEPTH, MeshInput, Quad, QuadDesc, TRANSLUCENT,
    corner_depths, corner_light, face_visible, flip_diagonal, padded_index,
};
use crate::block::{Block, Face, RenderLayer};
use crate::chunk::CHUNK_SIZE;
use crate::texture::Tex;

/// Builds a chunk's mesh with per-face hidden-surface culling (no merging),
/// smooth light and AO: the Phase 5b `mesh_chunk`.
pub fn mesh_chunk_reference(input: &MeshInput) -> ChunkMesh {
    let mut per_face: [Vec<Quad>; 6] = Default::default();
    let mut cutout_q = Vec::new();
    let mut translucent = Vec::new();
    let up = FACE_DELTA[Face::PosY.index()];
    let blocks = &*input.blocks;
    let opts = input.opts;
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
                let layer = b.layer();
                let water = layer == RenderLayer::Translucent;
                let cutout = layer == RenderLayer::Cutout && opts.fancy_leaves;
                // Water with no water above is a surface: lower its top.
                let lowered = water && blocks[i.wrapping_add_signed(up)] != b;
                let emission = b.emission();
                for face in Face::ALL {
                    let f = face.index();
                    let neighbour = blocks[i.wrapping_add_signed(FACE_DELTA[f])];
                    if !face_visible(b, neighbour, opts) {
                        continue;
                    }
                    let Some(mut tex) = b.texture(face) else {
                        continue;
                    };
                    if cutout {
                        tex = Tex::LeavesCutout;
                    }
                    let (ao, sky, mut block) = corner_light(input, i, f, !water && opts.ao);
                    let depth = match (water, face) {
                        (true, Face::PosY) => corner_depths(blocks, i),
                        (true, _) => [MAX_WATER_DEPTH; 4],
                        _ => [0; 4],
                    };
                    if emission > 0 {
                        for l in &mut block {
                            *l = (*l).max(4 * emission);
                        }
                    }
                    let quad = Quad::pack(&QuadDesc {
                        pos: UVec3::new(x, y, z),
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
                    });
                    if water {
                        translucent.push(quad);
                    } else if cutout {
                        cutout_q.push(quad);
                    } else {
                        per_face[f].push(quad);
                    }
                }
            }
        }
    }
    let mut quads = Vec::new();
    let mut face_ranges = [0u32; 9];
    for (f, v) in per_face.iter().enumerate() {
        quads.extend_from_slice(v);
        face_ranges[f + 1] = quads.len() as u32;
    }
    quads.extend_from_slice(&cutout_q);
    face_ranges[CUTOUT + 1] = quads.len() as u32;
    quads.extend_from_slice(&translucent);
    face_ranges[TRANSLUCENT + 1] = quads.len() as u32;
    ChunkMesh {
        face_ranges,
        quads,
        ..ChunkMesh::empty(input.pos, input.epoch)
    }
}
