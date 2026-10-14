//! 3D-noise caves: "cheese" caverns plus "spaghetti" tunnels.
//!
//! Both fields are evaluated on a world-aligned 4×4×4 lattice and
//! interpolated trilinearly by one function, [`cave_fields`], so the point
//! query [`cave_at`] (tree bases, poses) is bit-identical to chunk carving
//! and caves are seamless across chunk borders. Oceans and beaches keep a
//! rock roof, and caves fade out toward the surface. See
//! `docs/design/phase3-streaming.md` §7.6.

use glam::{IVec3, UVec3, Vec3};

use super::Generator;
use super::terrain::{ColumnData, ColumnInfo, SEA_LEVEL};
use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, local_index};
use crate::noise::{LatticePos2, LatticePos3, Layer, fbm3g, grad2, grad3};

/// The bottom layers stay solid: nothing is carved below this y.
pub const CAVE_MIN_Y: i32 = 6;
/// Lattice spacing in blocks (all three axes).
const STEP: i32 = 4;
/// Corners per chunk axis.
const N: usize = (CHUNK_SIZE / STEP) as usize + 1;

/// Cheese caverns open where the cheese field exceeds this (deep down).
const CHEESE_THRESHOLD: f32 = 0.58;
/// ...and this much more right below their ceiling, so they close up.
const CHEESE_RAMP: f32 = 0.4;

/// The two cave fields at one lattice corner: `[cheese, spaghetti]`.
/// Spaghetti is `a² + b²`; tunnels follow the curves where both zero
/// surfaces meet. Interpolating the sum rather than `a` and `b` saves a
/// channel (see the design's risks section).
fn corner(g: &Generator, x: i32, y: i32, z: i32) -> [f32; 2] {
    let p = LatticePos3::at(x, y, z);
    let cheese = fbm3g(p, 6, 5, 2, g.seed(Layer::Cheese));
    let a = grad3(p, 6, 6, g.seed(Layer::SpagA));
    let b = grad3(p, 6, 6, g.seed(Layer::SpagB));
    [cheese, a * a + b * b]
}

/// Trilinear interpolation of the 8 corners of a lattice cell (index bit 0 =
/// +x, bit 1 = +y, bit 2 = +z) at `t` in [0, 1)³. The only interpolation of
/// cave fields, so point queries and chunks agree exactly.
pub fn cave_fields(c: &[[f32; 2]; 8], t: Vec3) -> [f32; 2] {
    std::array::from_fn(|k| {
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let y0 = l(l(c[0][k], c[1][k], t.x), l(c[4][k], c[5][k], t.x), t.z);
        let y1 = l(l(c[2][k], c[3][k], t.x), l(c[6][k], c[7][k], t.x), t.z);
        l(y0, y1, t.y)
    })
}

/// Tunnel radius (in spaghetti-field units) for block column (x, z).
fn spag_radius(g: &Generator, x: i32, z: i32) -> f32 {
    0.07 + 0.04 * grad2(LatticePos2::at(x, z), 8, g.seed(Layer::SpagWidth))
}

/// Highest y each cave type may carve in a column: `(cheese, spaghetti)`.
/// Near water (shore at or below the beach line) both stay 8 below the
/// lowest neighbouring surface, leaving at least 7 blocks of rock between
/// any cave and any water. On land, tunnels may break the surface
/// (entrances) but caverns stay 10 blocks down.
pub fn ceilings(c: &ColumnInfo) -> (i32, i32) {
    if c.shore <= SEA_LEVEL + 2 {
        (c.shore - 8, c.shore - 8)
    } else {
        (c.h - 10, c.h)
    }
}

/// 0 well below `ceil`, rising to 1 at it.
fn ramp(y: i32, ceil: i32) -> f32 {
    ((y - (ceil - 8)) as f32 / 8.0).clamp(0.0, 1.0)
}

/// The carve rule for one voxel given its interpolated fields.
fn carves(y: i32, c: &ColumnInfo, fields: [f32; 2], r: f32) -> bool {
    if y < CAVE_MIN_Y {
        return false;
    }
    let (ceil_cheese, ceil_spag) = ceilings(c);
    let cheese =
        y <= ceil_cheese && fields[0] > CHEESE_THRESHOLD + CHEESE_RAMP * ramp(y, ceil_cheese);
    let spag = y <= ceil_spag && fields[1] < r * r * (1.0 - ramp(y, ceil_spag));
    cheese || spag
}

/// Whether the voxel at (x, y, z) is carved, for a column described by `c`.
/// Computes its lattice cell directly: slow, but exactly what
/// [`carve_chunk`] does.
pub fn cave_at(g: &Generator, x: i32, y: i32, z: i32, c: &ColumnInfo) -> bool {
    let (ceil_cheese, ceil_spag) = ceilings(c);
    if y < CAVE_MIN_Y || y > ceil_cheese.max(ceil_spag) {
        return false;
    }
    let base = IVec3::new(x, y, z) & IVec3::splat(!(STEP - 1));
    let corners = std::array::from_fn(|i| {
        let d = IVec3::new(i as i32 & 1, (i as i32 >> 1) & 1, (i as i32 >> 2) & 1) * STEP;
        corner(g, base.x + d.x, base.y + d.y, base.z + d.z)
    });
    let t = (IVec3::new(x, y, z) & IVec3::splat(STEP - 1)).as_vec3() / STEP as f32;
    carves(y, c, cave_fields(&corners, t), spag_radius(g, x, z))
}

/// Reused lattice storage.
#[derive(Default)]
pub struct CaveScratch {
    lattice: Vec<[f32; 2]>,
    radius: Vec<f32>,
}

/// Carves caves into a dense chunk whose (0,0,0) block is `origin`, before
/// water and trees are added. Returns the number of carved voxels.
pub fn carve_chunk(
    g: &Generator,
    origin: IVec3,
    data: &ColumnData,
    blocks: &mut [Block; CHUNK_VOLUME],
    s: &mut CaveScratch,
) -> u32 {
    // Highest voxel any column of this chunk may carve.
    let n = CHUNK_SIZE;
    let mut top = i32::MIN;
    for z in 0..n {
        for x in 0..n {
            let (a, b) = ceilings(data.at(origin.x + x, origin.z + z));
            top = top.max(a.max(b));
        }
    }
    let ly_max = (top - origin.y).min(n - 1);
    let ly_min = (CAVE_MIN_Y - origin.y).max(0);
    if ly_max < ly_min {
        return 0;
    }

    // Lattice layers 0..=ny cover voxels up to ly_max.
    let ny = (ly_max / STEP) as usize + 1;
    s.lattice.clear();
    for j in 0..=ny {
        for k in 0..N {
            for i in 0..N {
                s.lattice.push(corner(
                    g,
                    origin.x + STEP * i as i32,
                    origin.y + STEP * j as i32,
                    origin.z + STEP * k as i32,
                ));
            }
        }
    }
    s.radius.clear();
    for z in 0..n {
        for x in 0..n {
            s.radius.push(spag_radius(g, origin.x + x, origin.z + z));
        }
    }

    let at = |i: usize, j: usize, k: usize| s.lattice[i + k * N + j * N * N];
    let mut carved = 0;
    for z in 0..n {
        for x in 0..n {
            let col = data.at(origin.x + x, origin.z + z);
            let (a, b) = ceilings(col);
            let col_top = (a.max(b) - origin.y).min(ly_max);
            let r = s.radius[(x + z * n) as usize];
            let (ci, ck) = ((x / STEP) as usize, (z / STEP) as usize);
            for y in ly_min..=col_top {
                let cj = (y / STEP) as usize;
                let corners = std::array::from_fn(|q| {
                    at(ci + (q & 1), cj + ((q >> 1) & 1), ck + ((q >> 2) & 1))
                });
                let t = (IVec3::new(x, y, z) & IVec3::splat(STEP - 1)).as_vec3() / STEP as f32;
                if carves(origin.y + y, col, cave_fields(&corners, t), r) {
                    let i = local_index(UVec3::new(x as u32, y as u32, z as u32));
                    if blocks[i] != Block::Air {
                        blocks[i] = Block::Air;
                        carved += 1;
                    }
                }
            }
        }
    }
    carved
}

#[cfg(test)]
mod tests {
    use super::super::terrain::{Biome, column_block, sample_column};
    use super::super::{DEFAULT_SEED, Generator};
    use super::*;
    use crate::chunk::{ChunkPos, ColumnPos, dense_filled};

    fn carved_chunk(g: &Generator, pos: ChunkPos) -> Box<[Block; CHUNK_VOLUME]> {
        let col = ColumnPos::of_chunk(pos);
        let data = ColumnData::new(g, col);
        let o = pos.origin();
        let mut blocks = dense_filled(Block::Stone);
        let mut s = CaveScratch::default();
        carve_chunk(g, o, &data, &mut blocks, &mut s);
        // Keep only what's under the surface, as generation would.
        for z in 0..32 {
            for x in 0..32 {
                let c = data.at(o.x + x, o.z + z);
                for y in 0..32 {
                    if column_block(o.y + y, c) == Block::Air {
                        blocks[local_index(UVec3::new(x as u32, y as u32, z as u32))] = Block::Air;
                    }
                }
            }
        }
        blocks
    }

    /// `cave_at` equals the chunk carve on both sides of a chunk border.
    #[test]
    fn point_query_matches_chunks_across_borders() {
        let g = Generator::new(DEFAULT_SEED);
        // Find a pair of chunks with some carving at their shared x border.
        let a = ChunkPos::new(3, 1, -2);
        let b = a.offset(IVec3::X);
        let (ca, cb) = (carved_chunk(&g, a), carved_chunk(&g, b));
        for (pos, blocks, lx) in [(a, &ca, 31u32), (b, &cb, 0u32)] {
            for y in 0..32u32 {
                for z in 0..32u32 {
                    let w = pos.origin() + UVec3::new(lx, y, z).as_ivec3();
                    let c = sample_column(&g, w.x, w.z);
                    if w.y > c.h {
                        continue;
                    }
                    let carved = blocks[local_index(UVec3::new(lx, y, z))] == Block::Air;
                    assert_eq!(carved, cave_at(&g, w.x, w.y, w.z, &c), "{w}");
                }
            }
        }
    }

    /// Coverage: caves exist, but most of the underground stays rock.
    /// Also checks the roof and floor rules on every sampled voxel.
    #[test]
    fn cave_fraction_and_roofs() {
        let g = Generator::new(DEFAULT_SEED);
        let (mut air, mut under) = (0u64, 0u64);
        for i in 0..16 {
            let col = ColumnPos::new(i * 7 - 50, i * 13 - 90);
            let data = ColumnData::new(&g, col);
            for cy in 0..4 {
                let pos = col.chunk(cy);
                let blocks = carved_chunk(&g, pos);
                let o = pos.origin();
                for z in 0..32 {
                    for x in 0..32 {
                        let c = data.at(o.x + x, o.z + z);
                        for y in 0..32 {
                            let wy = o.y + y;
                            if wy > c.h {
                                continue;
                            }
                            under += 1;
                            let b = blocks[local_index(UVec3::new(x as u32, y as u32, z as u32))];
                            if b == Block::Air {
                                air += 1;
                                assert!(wy >= CAVE_MIN_Y, "carved below the floor");
                                if c.shore <= SEA_LEVEL + 2 {
                                    assert!(wy <= c.shore - 8, "breached near water");
                                }
                                if matches!(c.biome, Biome::Ocean | Biome::Beach) {
                                    assert!(wy <= c.h - 8, "ocean roof");
                                }
                            }
                        }
                    }
                }
            }
        }
        let frac = air as f64 / under as f64;
        assert!((0.02..=0.12).contains(&frac), "cave fraction {frac}");
    }
}
