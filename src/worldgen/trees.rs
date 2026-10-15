//! Oak trees, placed deterministically so trees crossing chunk and column
//! borders are always whole.
//!
//! One candidate per world-aligned 5×5 cell. Whether it grows, and its
//! shape, depend only on the seed and the trunk column's data, so every
//! chunk a tree overlaps places its own part of it with no shared state.
//! Leaves only fill air and logs only replace air or leaves, so the result
//! doesn't depend on the order trees are placed in.

use glam::{IVec2, IVec3};

use super::Generator;
use super::caves::cave_at;
use super::terrain::{ColumnData, ColumnInfo, SEA_LEVEL};
use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, local_index};
use crate::noise::{Layer, hash32};

/// Candidate cell size in blocks.
pub(crate) const CELL: i32 = 5;
/// Leaves reach this far from the trunk horizontally.
pub const REACH: i32 = 2;

/// One tree candidate: trunk position (block column) and its hashed traits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Candidate {
    pub trunk: IVec2,
    roll: u32,
    height: i32,
    corners: u32,
}

/// The candidate of 5×5 cell `cell`. Trunks sit at offsets 0..4 in their
/// cell, so neighbouring trunks are at least 2 blocks apart.
pub fn candidate(g: &Generator, cell: IVec2) -> Candidate {
    let h = hash32(cell.x as u32, cell.y as u32, g.seed(Layer::Trees));
    Candidate {
        trunk: cell * CELL + IVec2::new((h % 4) as i32, ((h >> 2) % 4) as i32),
        roll: (h >> 8) & 255,
        height: 4 + ((h >> 16) % 3) as i32,
        corners: h >> 20,
    }
}

/// Whether the candidate grows a tree on a trunk column described by `c`.
pub fn grows(g: &Generator, cand: &Candidate, c: &ColumnInfo) -> bool {
    // The voxel above the surface is never carved (cave ceilings are at most
    // the surface), so checking the ground block is enough.
    cand.roll < c.tree_prob as u32
        && c.h > SEA_LEVEL
        && c.slope <= 2
        && !cave_at(g, cand.trunk.x, c.h, cand.trunk.y, c)
}

/// [`grows`] without the cave test: the far-terrain LOD's tree rule (a cave
/// opening right under a trunk is invisible at that distance, and the test
/// needs 3D noise).
pub fn grows_on_surface(cand: &Candidate, c: &ColumnInfo) -> bool {
    cand.roll < c.tree_prob as u32 && c.h > SEA_LEVEL && c.slope <= 2
}

/// Every voxel of a tree whose trunk column has surface `h`, in placement
/// order: leaves (fill air only), then logs (replace air or leaves), then
/// the dirt under the trunk.
pub fn tree_voxels(cand: &Candidate, h: i32, out: &mut Vec<(IVec3, Block)>) {
    let b = h + 1;
    let top = b + cand.height - 1;
    let t = cand.trunk;
    // Lower crown: two 5×5 layers, each corner dropped if its bit is set.
    for (layer, y) in [top - 2, top - 1].into_iter().enumerate() {
        for dz in -REACH..=REACH {
            for dx in -REACH..=REACH {
                if dx == 0 && dz == 0 {
                    continue; // the trunk
                }
                if dx.abs() == REACH && dz.abs() == REACH {
                    let bit = (dx > 0) as u32 | ((dz > 0) as u32) << 1;
                    // Upper layer drops corners its own bits pick.
                    if cand.corners >> (bit + 4 * layer as u32) & 1 == 1 {
                        continue;
                    }
                }
                out.push((IVec3::new(t.x + dx, y, t.y + dz), Block::Leaves));
            }
        }
    }
    // Upper crown: plus shapes of radius 1.
    for y in [top, top + 1] {
        for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
            if y == top && (dx, dz) == (0, 0) {
                continue; // the trunk's top log
            }
            out.push((IVec3::new(t.x + dx, y, t.y + dz), Block::Leaves));
        }
    }
    for y in b..=top {
        out.push((IVec3::new(t.x, y, t.y), Block::Log));
    }
    out.push((IVec3::new(t.x, h, t.y), Block::Dirt));
}

/// Places every tree overlapping the chunk at `origin` into `blocks`, after
/// terrain, caves and water. `voxels` is reused scratch.
pub fn place_trees(
    g: &Generator,
    origin: IVec3,
    data: &ColumnData,
    blocks: &mut [Block; CHUNK_VOLUME],
    voxels: &mut Vec<(IVec3, Block)>,
) {
    let n = CHUNK_SIZE;
    let lo = IVec2::new(origin.x, origin.z) - IVec2::splat(REACH);
    let hi = IVec2::new(origin.x, origin.z) + IVec2::splat(n - 1 + REACH);
    voxels.clear();
    for cz in lo.y.div_euclid(CELL)..=hi.y.div_euclid(CELL) {
        for cx in lo.x.div_euclid(CELL)..=hi.x.div_euclid(CELL) {
            let cand = candidate(g, IVec2::new(cx, cz));
            let t = cand.trunk;
            if t.x < lo.x || t.x > hi.x || t.y < lo.y || t.y > hi.y {
                continue; // footprint misses this chunk
            }
            let c = data.at(t.x, t.y);
            // Below the chunk's bottom or entirely above its top?
            if c.h + cand.height + 1 < origin.y || c.h >= origin.y + n {
                continue;
            }
            if grows(g, &cand, c) {
                tree_voxels(&cand, c.h, voxels);
            }
        }
    }
    // Two passes make the result independent of tree order.
    let local = |p: IVec3| {
        let l = p - origin;
        (l.cmpge(IVec3::ZERO).all() && l.cmplt(IVec3::splat(n)).all())
            .then(|| local_index(l.as_uvec3()))
    };
    for &(p, b) in voxels.iter() {
        if b == Block::Leaves
            && let Some(i) = local(p)
            && blocks[i] == Block::Air
        {
            blocks[i] = b;
        }
    }
    for &(p, b) in voxels.iter() {
        let Some(i) = local(p) else { continue };
        match b {
            Block::Log if matches!(blocks[i], Block::Air | Block::Leaves) => blocks[i] = b,
            Block::Dirt => blocks[i] = b,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::terrain::{Biome, sample_column};
    use super::super::{DEFAULT_SEED, Generator, generate_column_with};
    use super::*;
    use crate::chunk::{ChunkPos, ColumnPos};
    use crate::world::World;

    /// Builds a world of `cols` (in the given order) with the real generator.
    fn world_of(g: &Generator, cols: &[ColumnPos]) -> World {
        let mut w = World::new();
        for &col in cols {
            let gc = generate_column_with(g, col, &mut Default::default());
            for (cy, ch) in gc.chunks.into_iter().enumerate() {
                w.insert_chunk_arc(col.chunk(cy as i32), ch);
            }
        }
        w
    }

    /// A forest-ish 3×3 block of columns.
    fn forest_cols(g: &Generator) -> Vec<ColumnPos> {
        let p = super::super::find_column(
            g,
            IVec2::ZERO,
            |c, _, _| c.biome == Biome::Forest && c.tree_prob > 100,
            4096,
        )
        .expect("a forest near spawn");
        let c = ColumnPos::of_block(p.x, p.y);
        let mut v = Vec::new();
        for dz in -1..=1 {
            for dx in -1..=1 {
                v.push(ColumnPos(c.0 + IVec2::new(dx, dz)));
            }
        }
        v
    }

    #[test]
    fn trees_crossing_borders_are_whole() {
        let g = Generator::new(DEFAULT_SEED);
        let cols = forest_cols(&g);
        let w = world_of(&g, &cols);
        let lo = cols[0].origin();
        let hi = cols[8].origin() + IVec2::splat(31);
        let (mut trees, mut crossing) = (0, 0);
        let mut voxels = Vec::new();
        for cz in lo.y.div_euclid(CELL)..=hi.y.div_euclid(CELL) {
            for cx in lo.x.div_euclid(CELL)..=hi.x.div_euclid(CELL) {
                let cand = candidate(&g, IVec2::new(cx, cz));
                let t = cand.trunk;
                let inside = |v: i32, a: i32, b: i32| v - REACH >= a && v + REACH <= b;
                if !inside(t.x, lo.x, hi.x) || !inside(t.y, lo.y, hi.y) {
                    continue;
                }
                let c = sample_column(&g, t.x, t.y);
                if !grows(&g, &cand, &c) {
                    continue;
                }
                trees += 1;
                if (t.x - REACH) >> 5 != (t.x + REACH) >> 5
                    || (t.y - REACH) >> 5 != (t.y + REACH) >> 5
                {
                    crossing += 1;
                }
                voxels.clear();
                tree_voxels(&cand, c.h, &mut voxels);
                for &(p, b) in &voxels {
                    let got = w.get_block(p);
                    match b {
                        Block::Log | Block::Dirt => assert_eq!(got, b, "{p} of tree {t}"),
                        // A leaf may be displaced only by another tree's log.
                        _ => assert!(matches!(got, Block::Leaves | Block::Log), "{p}: {got:?}"),
                    }
                }
            }
        }
        assert!(trees > 20, "only {trees} trees");
        assert!(crossing > 0, "no tree crosses a column border");
    }

    #[test]
    fn generation_is_order_independent() {
        let g = Generator::new(DEFAULT_SEED);
        let cols = forest_cols(&g);
        let a = world_of(&g, &cols);
        let mut rev = cols.clone();
        rev.reverse();
        let b = world_of(&g, &rev);
        for col in cols {
            for cy in 0..8 {
                let p: ChunkPos = col.chunk(cy);
                let (ca, cb) = (a.chunk(p).unwrap(), b.chunk(p).unwrap());
                assert_eq!(ca.uniform_block(), cb.uniform_block());
                assert_eq!(ca.as_dense().map(|d| &d[..]), cb.as_dense().map(|d| &d[..]));
            }
        }
    }

    #[test]
    fn no_trees_in_barren_biomes_on_snow_or_on_caves() {
        let g = Generator::new(DEFAULT_SEED);
        for i in 0..4000 {
            let cell = IVec2::new(i % 80 - 40, i / 80 - 25) * 7;
            let cand = candidate(&g, cell);
            let c = sample_column(&g, cand.trunk.x, cand.trunk.y);
            if grows(&g, &cand, &c) {
                assert!(
                    !matches!(c.biome, Biome::Desert | Biome::Ocean | Biome::Beach),
                    "{:?}",
                    c.biome
                );
                // Snowy grass at a forest edge keeps a few trees; snow doesn't.
                if c.biome == Biome::SnowyPeaks {
                    assert!(
                        c.h < crate::worldgen::terrain::SNOW_LINE,
                        "tree on snow at {}",
                        c.h
                    );
                }
                assert!(!cave_at(&g, cand.trunk.x, c.h, cand.trunk.y, &c));
            }
        }
    }
}
