//! Sampling a LOD tile from the world generator (pure, runs on workers).
//!
//! Sample (i, j) of a level-L tile is the block column at the *minimum
//! corner* of cell (i, j): `origin + (i, j) · 2^L`. Level L+1 samples are a
//! subset of level L's, so a coarse height always equals one of the finer
//! heights (and the full-detail height at that column). Heights are exact
//! at every level; levels 1-2 also get the exact (jittered) biome, slope
//! and the real tree candidates, levels ≥ 3 the unjittered climate, slope
//! from neighbouring samples and statistical canopies.
//!
//! Columns the player modified come from [`ColumnSummary`] overrides
//! instead (`docs/design/phase6a-performance.md` §7.7), so builds don't
//! vanish at LOD distance.

use std::sync::Arc;

use glam::IVec2;

use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, Chunk, ColumnPos, local_index};
use crate::noise::{Layer, hash32};
use crate::world::COLUMN_CHUNKS;
use crate::worldgen::Generator;
use crate::worldgen::terrain::{
    Climate, ColumnInfo, GRID, SEA_LEVEL, climate_at, climate_at_grid, column_block, column_info,
    height, local_fields,
};
use crate::worldgen::trees::{CELL, REACH, candidate, grows_on_surface, tree_voxels};

use super::{LodKey, TILE_CELLS};

/// Samples per side: cells −1..=32 (one ring of padding for side faces and
/// AO at the tile's edges).
pub const SIDE: usize = TILE_CELLS as usize + 2;

/// One block column of a LOD tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LodSample {
    /// Surface y (topmost ground block).
    pub h: u8,
    /// Blocks at depth 0..4 under the surface.
    pub soil: [Block; 4],
    /// The block below the soil, down to the floor: stone for generated
    /// terrain, a build's material for a modified column (so a glowstone
    /// tower's walls stay glowstone at LOD distance).
    pub body: Block,
    /// Leaves from y .0 to .1 inclusive.
    pub canopy: Option<(u8, u8)>,
    /// Logs from y .0 to .1 inclusive.
    pub trunk: Option<(u8, u8)>,
    /// Top water block (water fills h+1..=water_top), 0 = none.
    pub water_top: u8,
}

impl LodSample {
    /// The block at height `y` of this column.
    pub fn block(&self, y: i32) -> Block {
        let h = self.h as i32;
        if y <= h {
            let depth = h - y;
            return if depth < 4 {
                self.soil[depth as usize]
            } else {
                self.body
            };
        }
        if let Some((a, b)) = self.trunk
            && (a as i32..=b as i32).contains(&y)
        {
            return Block::Log;
        }
        if let Some((a, b)) = self.canopy
            && (a as i32..=b as i32).contains(&y)
        {
            return Block::Leaves;
        }
        if y <= self.water_top as i32 {
            return Block::Water;
        }
        Block::Air
    }

    /// Highest non-air y.
    pub fn top(&self) -> i32 {
        let mut t = self.h as i32;
        if let Some((_, b)) = self.trunk {
            t = t.max(b as i32);
        }
        if let Some((_, b)) = self.canopy {
            t = t.max(b as i32);
        }
        t.max(self.water_top as i32)
    }
}

/// A tile's samples, row-major over (i, j) in −1..=32 (index
/// `(i + 1) + (j + 1) · SIDE`).
#[derive(Clone, Debug)]
pub struct LodGrid {
    pub key: LodKey,
    pub samples: Vec<LodSample>,
}

impl LodGrid {
    /// Sample of cell (i, j), each in −1..=32.
    #[inline]
    pub fn at(&self, i: i32, j: i32) -> &LodSample {
        &self.samples[(i + 1) as usize + (j + 1) as usize * SIDE]
    }
}

/// How many blocks under a summary column's soil decide its body block.
pub const BODY_WINDOW: i32 = 32;

/// The surface of a modified column, per block column: what LOD draws in
/// place of generation for it. Built from the column's 8 chunks.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnSummary {
    pub h: Box<[u8; 1024]>,
    /// The top 4 blocks of the solid column, the top one first.
    pub soil: Box<[[Block; 4]; 1024]>,
    /// The most common solid block in the [`BODY_WINDOW`] blocks under the
    /// soil (ties: the higher one): a tower's material, stone for terrain.
    pub body: Box<[Block; 1024]>,
    pub water_top: Box<[u8; 1024]>,
}

impl ColumnSummary {
    /// Scans a column's chunks top-down per block column: the highest
    /// block that is neither air nor water, the 3 under it, the column's
    /// body block below them, and the top water block above it (0 = none).
    pub fn from_chunks(chunks: &[Arc<Chunk>; COLUMN_CHUNKS]) -> Self {
        let n = CHUNK_SIZE as usize;
        let mut s = Self {
            h: Box::new([0; 1024]),
            soil: Box::new([[Block::Stone; 4]; 1024]),
            body: Box::new([Block::Stone; 1024]),
            water_top: Box::new([0; 1024]),
        };
        let get = |x: usize, y: i32, z: usize| -> Block {
            if y < 0 {
                return Block::Stone; // the world floor
            }
            let c = &chunks[(y >> 5) as usize];
            c.get(glam::UVec3::new(x as u32, (y & 31) as u32, z as u32))
        };
        for z in 0..n {
            for x in 0..n {
                let i = x + z * n;
                let mut y = (COLUMN_CHUNKS as i32 * CHUNK_SIZE) - 1;
                // Skip whole air chunks quickly.
                while y >= 0 && chunks[(y >> 5) as usize].uniform_block() == Some(Block::Air) {
                    y = (y & !31) - 1;
                }
                let mut water_top = 0;
                while y >= 0 {
                    let b = get(x, y, z);
                    if b == Block::Water && water_top == 0 {
                        water_top = y;
                    }
                    if b != Block::Air && b != Block::Water {
                        break;
                    }
                    y -= 1;
                }
                let y = y.max(0);
                s.h[i] = y as u8;
                s.soil[i] = std::array::from_fn(|d| get(x, y - d as i32, z));
                // Majority vote over the window (caves and water skipped).
                let mut votes = [0u8; Block::COUNT];
                let mut best = (0u8, Block::Stone);
                for yy in (y - 4 - BODY_WINDOW + 1..=y - 4).rev() {
                    let b = get(x, yy, z);
                    if b == Block::Air || b == Block::Water {
                        continue;
                    }
                    let v = &mut votes[b as usize];
                    *v += 1;
                    if *v > best.0 {
                        best = (*v, b);
                    }
                }
                s.body[i] = best.1;
                s.water_top[i] = water_top as u8;
            }
        }
        let _ = local_index; // (index order documented by `Chunk::get`)
        s
    }

    /// The LOD sample of world column (x, z) in this summary's column.
    pub fn sample(&self, x: i32, z: i32) -> LodSample {
        let i = (x & 31) as usize + (z & 31) as usize * 32;
        LodSample {
            h: self.h[i],
            soil: self.soil[i],
            body: self.body[i],
            canopy: None,
            trunk: None,
            water_top: if self.water_top[i] > self.h[i] {
                self.water_top[i]
            } else {
                0
            },
        }
    }

    /// The sample of a LOD cell `cell` blocks wide whose minimum corner is
    /// world column (x, z) (the cell lies inside this summary's column).
    /// Normally the corner's column, like generated cells; but a build
    /// standing at least one cell width above it anywhere in the footprint
    /// wins (its highest column), so a thin pillar off the sample grid
    /// doesn't vanish at LOD distance. Natural terrain rarely rises a cell
    /// width within one cell, so unbuilt ground keeps the corner sample and
    /// matches the generated cells around it.
    pub fn sample_cell(&self, x: i32, z: i32, cell: i32) -> LodSample {
        let corner = self.sample(x, z);
        let mut best = (corner.h as i32 + cell - 1, None);
        for dz in 0..cell {
            for dx in 0..cell {
                let i = ((x + dx) & 31) as usize + ((z + dz) & 31) as usize * 32;
                if self.h[i] as i32 > best.0 {
                    best = (self.h[i] as i32, Some((x + dx, z + dz)));
                }
            }
        }
        best.1.map_or(corner, |(bx, bz)| self.sample(bx, bz))
    }

    /// Heap bytes (bench `lod.cpu_bytes`).
    pub const BYTES: usize = 7 * 1024;
}

/// Summaries of modified columns a tile's samples touch.
pub type Overrides = Arc<[(ColumnPos, Arc<ColumnSummary>)]>;

/// Climate grid samples over a rectangle, evaluated once (the climate is
/// the costly part of a height: 5 fBm fields with a warp).
struct ClimateCache {
    g0: IVec2,
    n: IVec2,
    cells: Vec<Climate>,
}

impl ClimateCache {
    /// Covers blocks `lo..=hi` (plus the grid point past them).
    fn new(g: &Generator, lo: IVec2, hi: IVec2) -> Self {
        let g0 = IVec2::new(lo.x & !(GRID - 1), lo.y & !(GRID - 1));
        let n = (IVec2::new(hi.x & !(GRID - 1), hi.y & !(GRID - 1)) - g0) / GRID + 2;
        let mut cells = Vec::with_capacity((n.x * n.y) as usize);
        for j in 0..n.y {
            for i in 0..n.x {
                cells.push(climate_at_grid(g, g0.x + i * GRID, g0.y + j * GRID));
            }
        }
        Self { g0, n, cells }
    }

    fn grid(&self, gx: i32, gz: i32) -> Climate {
        let i = (gx - self.g0.x) / GRID;
        let j = (gz - self.g0.y) / GRID;
        debug_assert!((0..self.n.x).contains(&i) && (0..self.n.y).contains(&j));
        self.cells[(i + j * self.n.x) as usize]
    }
}

/// Probability scale of the statistical canopies at levels ≥ 3, calibrated
/// against level 2's exact canopy fraction over forests (test
/// `canopy_cover_matches`): a sample's column is in a crown more often than
/// a trunk stands on it.
pub const CANOPY_K: u32 = 880;

fn soil_of(h: i32, info: &ColumnInfo) -> [Block; 4] {
    std::array::from_fn(|d| column_block(h - d as i32, info))
}

/// Samples tile `key` from the generator, with `overrides` for modified
/// columns. Pure.
pub fn sample_tile(
    g: &Generator,
    key: LodKey,
    overrides: &[(ColumnPos, Arc<ColumnSummary>)],
) -> LodGrid {
    let cell = key.cell();
    let o = key.origin();
    let pos = |i: i32, j: i32| o + IVec2::new(i, j) * cell;
    let mut samples = Vec::with_capacity(SIDE * SIDE);
    if key.level <= 2 {
        // Exact: the climate over the samples, their 1-block neighbours
        // (slope), the biome jitter (±3) and tree trunks within REACH.
        let lo = pos(-1, -1) - IVec2::splat(8);
        let hi = pos(TILE_CELLS, TILE_CELLS) + IVec2::splat(8);
        let cache = ClimateCache::new(g, lo, hi);
        let grid = |gx: i32, gz: i32| cache.grid(gx, gz);
        let h_at = |x: i32, z: i32| height(g, x, z, &climate_at(&grid, x, z));
        let info_at = |x: i32, z: i32| {
            let h = h_at(x, z);
            let nb = [
                h_at(x + 1, z),
                h_at(x - 1, z),
                h_at(x, z + 1),
                h_at(x, z - 1),
            ];
            let (cl, jh) = local_fields(&grid, g, x, z);
            column_info(h, nb, &cl, jh)
        };
        for j in -1..=TILE_CELLS {
            for i in -1..=TILE_CELLS {
                let p = pos(i, j);
                let info = info_at(p.x, p.y);
                samples.push(LodSample {
                    h: info.h as u8,
                    soil: soil_of(info.h, &info),
                    body: Block::Stone,
                    canopy: None,
                    trunk: None,
                    water_top: if info.h < SEA_LEVEL {
                        SEA_LEVEL as u8
                    } else {
                        0
                    },
                });
            }
        }
        // The real tree candidates whose crowns reach the samples.
        let (blo, bhi) = (
            pos(-1, -1) - IVec2::splat(REACH),
            pos(TILE_CELLS, TILE_CELLS) + IVec2::splat(REACH),
        );
        let mut voxels = Vec::new();
        for cz in blo.y.div_euclid(CELL)..=bhi.y.div_euclid(CELL) {
            for cx in blo.x.div_euclid(CELL)..=bhi.x.div_euclid(CELL) {
                let cand = candidate(g, IVec2::new(cx, cz));
                let t = cand.trunk;
                if t.x < blo.x || t.x > bhi.x || t.y < blo.y || t.y > bhi.y {
                    continue;
                }
                let info = info_at(t.x, t.y);
                if !grows_on_surface(&cand, &info) {
                    continue;
                }
                voxels.clear();
                tree_voxels(&cand, info.h, &mut voxels);
                for &(v, b) in &voxels {
                    let d = IVec2::new(v.x, v.z) - pos(-1, -1);
                    if d.x % cell != 0 || d.y % cell != 0 || d.x < 0 || d.y < 0 {
                        continue;
                    }
                    let (i, j) = ((d.x / cell) as usize, (d.y / cell) as usize);
                    if i >= SIDE || j >= SIDE {
                        continue;
                    }
                    let s = &mut samples[i + j * SIDE];
                    let y = v.y as u8;
                    let grow = |r: &mut Option<(u8, u8)>| {
                        *r = Some(r.map_or((y, y), |(a, b)| (a.min(y), b.max(y))));
                    };
                    match b {
                        Block::Leaves => grow(&mut s.canopy),
                        Block::Log => grow(&mut s.trunk),
                        _ => {}
                    }
                }
            }
        }
    } else {
        // Samples sit on climate grid points (cells of ≥ 8 blocks): exact
        // heights from one climate evaluation each; slope from the
        // neighbouring samples.
        let mut hs = Vec::with_capacity((SIDE + 2) * (SIDE + 2));
        let mut cls = Vec::with_capacity((SIDE + 2) * (SIDE + 2));
        for j in -2..=TILE_CELLS + 1 {
            for i in -2..=TILE_CELLS + 1 {
                let p = pos(i, j);
                let cl = climate_at_grid(g, p.x, p.y);
                hs.push(height(g, p.x, p.y, &cl));
                cls.push(cl);
            }
        }
        let w = SIDE + 2;
        for j in 0..SIDE {
            for i in 0..SIDE {
                let k = (i + 1) + (j + 1) * w;
                let h = hs[k];
                let nb = [hs[k + 1], hs[k - 1], hs[k + w], hs[k - w]];
                let p = pos(i as i32 - 1, j as i32 - 1);
                let jh = hash32(p.x as u32, p.y as u32, g.seed(Layer::Surface));
                let mut info = column_info(h, nb, &cls[k], jh);
                // Per block of horizontal distance, rounded up.
                info.slope = ((info.slope as i32 + cell - 1) / cell).min(255) as u8;
                let water_top = if h < SEA_LEVEL { SEA_LEVEL as u8 } else { 0 };
                let roll = hash32(
                    p.x as u32,
                    p.y as u32,
                    g.seed(Layer::Trees) ^ key.level as u32,
                );
                let tree = info.h > SEA_LEVEL
                    && info.slope <= 2
                    && roll % (256 * 1024) < info.tree_prob as u32 * CANOPY_K;
                samples.push(LodSample {
                    h: h as u8,
                    soil: soil_of(h, &info),
                    body: Block::Stone,
                    canopy: tree.then(|| ((h + 3) as u8, (h + 6) as u8)),
                    trunk: None,
                    water_top,
                });
            }
        }
    }
    // Canopies without a sampled trunk (every one at levels ≥ 3, most at
    // level 2) reach down to the ground: a crown 4-16 blocks wide floating
    // over a gap read as a glitch (sky between leaves and ground on hill
    // silhouettes), and in full detail the space under crowns is dark
    // trunks and shadow, not open grass.
    if key.level >= 2 {
        for s in &mut samples {
            if let (Some((a, b)), None) = (s.canopy, s.trunk)
                && a > s.h + 1
            {
                s.canopy = Some((s.h + 1, b));
            }
        }
    }
    // Modified columns: their summary replaces generation.
    if !overrides.is_empty() {
        for j in -1..=TILE_CELLS {
            for i in -1..=TILE_CELLS {
                let p = pos(i, j);
                let col = ColumnPos::of_block(p.x, p.y);
                if let Some((_, s)) = overrides.iter().find(|(c, _)| *c == col) {
                    samples[(i + 1) as usize + (j + 1) as usize * SIDE] =
                        s.sample_cell(p.x, p.y, cell);
                }
            }
        }
    }
    LodGrid { key, samples }
}

/// The columns whose samples tile `key` reads (cells −1..=32), for
/// override lookup.
pub fn sampled_columns(key: LodKey) -> impl Iterator<Item = ColumnPos> {
    let o = key.origin();
    let cell = key.cell();
    let lo = o - IVec2::splat(cell);
    let hi = o + IVec2::splat(cell * TILE_CELLS);
    let (c0, c1) = (
        ColumnPos::of_block(lo.x, lo.y),
        ColumnPos::of_block(hi.x, hi.y),
    );
    (c0.0.y..=c1.0.y).flat_map(move |z| (c0.0.x..=c1.0.x).map(move |x| ColumnPos::new(x, z)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worldgen::terrain::sample_column;
    use crate::worldgen::{DEFAULT_SEED, generate_column_with};

    /// Levels 1-2: every sample's height and surface blocks are the point
    /// sampler's; samples nest across levels.
    #[test]
    fn l1_l2_samples_equal_sample_column() {
        for seed in [DEFAULT_SEED, 1, 2] {
            let g = Generator::new(seed);
            for key in [
                LodKey::new(1, 0, 0),
                LodKey::new(1, -3, 5),
                LodKey::new(2, 2, -1),
                LodKey::new(2, -7, -7),
            ] {
                let grid = sample_tile(&g, key, &[]);
                for j in [-1, 0, 7, 16, 31, 32] {
                    for i in [-1, 0, 5, 15, 16, 32] {
                        let p = key.origin() + IVec2::new(i, j) * key.cell();
                        let c = sample_column(&g, p.x, p.y);
                        let s = grid.at(i, j);
                        assert_eq!(s.h as i32, c.h, "{key:?} {i},{j}");
                        assert_eq!(s.soil[0], column_block(c.h, &c));
                        assert_eq!(s.soil[3], column_block(c.h - 3, &c));
                    }
                }
            }
        }
    }

    #[test]
    fn heights_exact_and_nested_at_every_level() {
        let g = Generator::new(DEFAULT_SEED);
        for level in 1..=4u8 {
            let key = LodKey::new(level, 1, -2);
            let grid = sample_tile(&g, key, &[]);
            let fine = (level > 1).then(|| {
                let child = LodKey::containing(level - 1, key.origin().x, key.origin().y);
                (child, sample_tile(&g, child, &[]))
            });
            for (i, j) in [(0, 0), (3, 9), (15, 15), (31, 2)] {
                let p = key.origin() + IVec2::new(i, j) * key.cell();
                assert_eq!(grid.at(i, j).h as i32, sample_column(&g, p.x, p.y).h);
                if let Some((child, cg)) = &fine
                    && i < 16
                    && j < 16
                {
                    // Coarse sample (i, j) is the finer sample (2i, 2j).
                    assert_eq!(child.origin(), key.origin());
                    assert_eq!(grid.at(i, j).h, cg.at(2 * i, 2 * j).h);
                }
            }
        }
    }

    /// The trees sampled at level 1 are the generated trees: a sample with a
    /// canopy has leaves at those heights in the generated column.
    #[test]
    fn l1_canopies_are_real_trees() {
        let g = Generator::new(DEFAULT_SEED);
        let c = crate::worldgen::spawn_column(&g);
        let key = LodKey::containing(1, c.x, c.y);
        let grid = sample_tile(&g, key, &[]);
        let mut checked = 0;
        for j in 0..32 {
            for i in 0..32 {
                let s = grid.at(i, j);
                let Some((a, b)) = s.canopy else { continue };
                let p = key.origin() + IVec2::new(i, j) * 2;
                let col = ColumnPos::of_block(p.x, p.y);
                let gc = generate_column_with(&g, col, &mut Default::default());
                let get = |y: i32| {
                    gc.chunks[(y >> 5) as usize].get(glam::UVec3::new(
                        (p.x & 31) as u32,
                        (y & 31) as u32,
                        (p.y & 31) as u32,
                    ))
                };
                // Leaves or a log (crowns overlap) at the canopy's ends,
                // unless a cave under the trunk stopped that tree.
                if matches!(get(a as i32), Block::Leaves | Block::Log)
                    && matches!(get(b as i32), Block::Leaves | Block::Log)
                {
                    checked += 1;
                }
                if checked > 30 {
                    return;
                }
            }
        }
        assert!(checked > 10, "only {checked} canopies matched");
    }

    /// Levels ≥ 3 cover about as much ground with canopies as level 2's
    /// exact trees over the same forest tiles (±20%).
    #[test]
    fn canopy_cover_matches() {
        let g = Generator::new(DEFAULT_SEED);
        let forest =
            crate::worldgen::find_column(&g, IVec2::ZERO, |c, _, _| c.tree_prob > 100, 4000)
                .expect("a forest");
        let (mut exact, mut stat, mut n2, mut n3) = (0, 0, 0, 0);
        for dz in -1..=1 {
            for dx in -1..=1 {
                let k3 = LodKey::containing(3, forest.x + dx * 256, forest.y + dz * 256);
                let s3 = sample_tile(&g, k3, &[]);
                for k in 0..4 {
                    let LodKey { x, z, .. } = k3;
                    let k2 = LodKey::new(2, 2 * x + (k & 1), 2 * z + (k >> 1));
                    let s2 = sample_tile(&g, k2, &[]);
                    for j in 0..32 {
                        for i in 0..32 {
                            let s = s2.at(i, j);
                            if s.h as i32 > SEA_LEVEL {
                                n2 += 1;
                                exact += s.canopy.is_some() as u32;
                            }
                        }
                    }
                }
                for j in 0..32 {
                    for i in 0..32 {
                        let s = s3.at(i, j);
                        if s.h as i32 > SEA_LEVEL {
                            n3 += 1;
                            stat += s.canopy.is_some() as u32;
                        }
                    }
                }
            }
        }
        let (fe, fs) = (exact as f64 / n2 as f64, stat as f64 / n3 as f64);
        assert!(fe > 0.05, "exact canopy fraction {fe}");
        assert!(
            (fs / fe - 1.0).abs() <= 0.2,
            "statistical {fs:.3} vs exact {fe:.3}"
        );
    }

    #[test]
    fn summaries_override_and_describe_columns() {
        let g = Generator::new(DEFAULT_SEED);
        let col = ColumnPos::new(0, 0);
        let mut gc = generate_column_with(&g, col, &mut Default::default());
        // A stone tower at local (4, 4) up to y 200: column (4, 4) is the
        // level-1 sample of cell (2, 2).
        for y in 0..=200usize {
            let c = Arc::make_mut(&mut gc.chunks[y >> 5]);
            c.set(glam::UVec3::new(4, (y & 31) as u32, 4), Block::Stone);
        }
        let sum = Arc::new(ColumnSummary::from_chunks(&gc.chunks));
        assert_eq!(sum.h[4 + 4 * 32], 200);
        assert_eq!(sum.soil[4 + 4 * 32][0], Block::Stone);
        let plain = sample_column(&g, 10, 10);
        assert!(
            sum.h[10 + 10 * 32] as i32 >= plain.h,
            "trees may stand higher"
        );
        let key = LodKey::new(1, 0, 0);
        let before = sample_tile(&g, key, &[]);
        let grid = sample_tile(&g, key, &[(col, sum)]);
        assert_eq!(grid.at(2, 2).h, 200);
        assert_eq!(grid.at(2, 2).soil[0], Block::Stone);
        assert_eq!(grid.at(20, 2), before.at(20, 2), "other columns untouched");
        assert!(sampled_columns(key).any(|c| c == col));
        assert_eq!(
            sampled_columns(key).count(),
            16,
            "cells -1..=32 reach one column out"
        );
    }

    /// A build keeps its material below the top blocks (the body), and a
    /// 1×1 pillar off the sample grid still shows at every level: the
    /// cell's highest column wins when it stands a cell width above the
    /// corner. Plain terrain in the same column keeps the corner sample.
    #[test]
    fn summaries_keep_builds_material_and_thin_pillars() {
        let g = Generator::new(DEFAULT_SEED);
        let col = ColumnPos::new(0, 0);
        let mut gc = generate_column_with(&g, col, &mut Default::default());
        let ground = |x: usize, z: usize| {
            (0..256usize)
                .rev()
                .find(|&y| {
                    let b = gc.chunks[y >> 5].get(glam::UVec3::new(
                        x as u32,
                        (y & 31) as u32,
                        z as u32,
                    ));
                    b != Block::Air && b != Block::Water && b != Block::Leaves && b != Block::Log
                })
                .unwrap()
        };
        // A 1×1 glowstone tower at (3, 5): odd x, so no level-1 sample.
        let (tx, tz) = (3usize, 5usize);
        let g0 = ground(tx, tz);
        for y in g0 + 1..=g0 + 60 {
            Arc::make_mut(&mut gc.chunks[y >> 5]).set(
                glam::UVec3::new(tx as u32, (y & 31) as u32, tz as u32),
                Block::Glowstone,
            );
        }
        let sum = Arc::new(ColumnSummary::from_chunks(&gc.chunks));
        let i = tx + tz * 32;
        assert_eq!(sum.h[i] as usize, g0 + 60);
        assert_eq!(sum.soil[i], [Block::Glowstone; 4]);
        assert_eq!(sum.body[i], Block::Glowstone, "the tower's walls");
        let plain = 20 + 20 * 32;
        assert!(
            matches!(sum.body[plain], Block::Stone | Block::Dirt | Block::Sand),
            "{:?}",
            sum.body[plain]
        );
        for level in 1..=4u8 {
            let key = LodKey::containing(level, tx as i32, tz as i32);
            let cell = key.cell();
            let (ci, cj) = (tx as i32 / cell, tz as i32 / cell);
            let grid = sample_tile(&g, key, &[(col, sum.clone())]);
            let s = grid.at(ci, cj);
            assert_eq!(s.h as usize, g0 + 60, "level {level}: the pillar shows");
            assert_eq!(s.block(g0 as i32 + 10), Block::Glowstone);
            // A cell without builds keeps its corner sample.
            let before = sample_tile(&g, key, &[]);
            if level <= 2 {
                let (pi, pj) = (20 / cell, 20 / cell);
                assert_eq!(grid.at(pi, pj).h, before.at(pi, pj).h, "level {level}");
            }
        }
    }

    /// Canopies without a sampled trunk reach the ground at levels ≥ 2 (no
    /// leaf slab floating over the sky); level 1 keeps the real crowns.
    #[test]
    fn coarse_canopies_reach_the_ground() {
        let g = Generator::new(DEFAULT_SEED);
        let forest =
            crate::worldgen::find_column(&g, IVec2::ZERO, |c, _, _| c.tree_prob > 100, 4000)
                .expect("a forest");
        for level in 1..=4u8 {
            let grid = sample_tile(&g, LodKey::containing(level, forest.x, forest.y), &[]);
            let (mut canopies, mut floating) = (0, 0);
            for s in &grid.samples {
                if let (Some((a, _)), None) = (s.canopy, s.trunk) {
                    canopies += 1;
                    floating += (a > s.h + 1) as u32;
                }
            }
            assert!(canopies > 0, "level {level}");
            if level >= 2 {
                assert_eq!(floating, 0, "level {level}");
            } else {
                assert!(floating > 0, "level 1 keeps real crowns");
            }
        }
    }
}
