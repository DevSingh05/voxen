//! Climate fields, the heightmap, biomes and surface materials.
//!
//! Low-frequency climate fields (continentalness, erosion, weirdness,
//! temperature, humidity) are sampled on a world-aligned 4-block grid and
//! interpolated bilinearly by one function, [`Climate::lerp`], so the point
//! sampler ([`sample_column`]) and the per-column builder ([`ColumnData`])
//! produce bit-identical values. Height never reads the biome, so biome
//! borders can't make cliffs. See `docs/design/phase3-streaming.md` §7.3-7.5.

use glam::{IVec2, Vec2};

use super::Generator;
use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, ColumnPos};
use crate::noise::{LatticePos2, Layer, fbm2g, grad2, hash32, ridged2};

/// y of the top water block.
pub const SEA_LEVEL: i32 = 63;
pub const MIN_HEIGHT: i32 = 8;
/// Highest surface; plus a tree (8) it stays below the world top (256).
pub const MAX_HEIGHT: i32 = 232;
/// Above this, peaks are snow rather than snowy grass.
pub const SNOW_LINE: i32 = 150;

/// Spacing of the climate grid in blocks.
pub(crate) const GRID: i32 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Biome {
    Ocean,
    Beach,
    Plains,
    Forest,
    Desert,
    Mountains,
    SnowyPeaks,
}

impl Biome {
    /// Display name (F3).
    pub const fn name(self) -> &'static str {
        match self {
            Biome::Ocean => "Ocean",
            Biome::Beach => "Beach",
            Biome::Plains => "Plains",
            Biome::Forest => "Forest",
            Biome::Desert => "Desert",
            Biome::Mountains => "Mountains",
            Biome::SnowyPeaks => "Snowy Peaks",
        }
    }
}

/// Low-frequency fields at one point, each about [-1, 1].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Climate {
    /// Continentalness: ocean floor (low) to inland (high).
    pub c: f32,
    /// Erosion: rugged (low) to flat (high).
    pub e: f32,
    /// Weirdness, folded into peaks and valleys.
    pub w: f32,
    pub t: f32,
    pub hm: f32,
}

impl Climate {
    /// Bilinear interpolation of four grid samples. The only place climate is
    /// interpolated, so every caller gets bit-identical values.
    pub fn lerp(c00: Climate, c10: Climate, c01: Climate, c11: Climate, tx: f32, tz: f32) -> Self {
        let f = |a: f32, b: f32, c: f32, d: f32| {
            let top = a + (b - a) * tx;
            let bottom = c + (d - c) * tx;
            top + (bottom - top) * tz
        };
        Climate {
            c: f(c00.c, c10.c, c01.c, c11.c),
            e: f(c00.e, c10.e, c01.e, c11.e),
            w: f(c00.w, c10.w, c01.w, c11.w),
            t: f(c00.t, c10.t, c01.t, c11.t),
            hm: f(c00.hm, c10.hm, c01.hm, c11.hm),
        }
    }
}

/// fBm of gradient noise rarely leaves ±0.6; these gains spread each field
/// over the ranges the splines and biome thresholds expect.
const C_GAIN: f32 = 1.5;
const E_GAIN: f32 = 1.5;
const W_GAIN: f32 = 1.6;
const T_GAIN: f32 = 1.6;
const HM_GAIN: f32 = 1.6;

/// Climate at grid point (gx, gz), both multiples of [`GRID`].
pub fn climate_at_grid(g: &Generator, gx: i32, gz: i32) -> Climate {
    debug_assert!(gx % GRID == 0 && gz % GRID == 0);
    let p = LatticePos2::at(gx, gz);
    let warp_seed = g.seed(Layer::Warp);
    let warp = Vec2::new(
        fbm2g(p, 9, 3, warp_seed),
        fbm2g(p, 9, 3, warp_seed.wrapping_add(1)),
    ) * 96.0;
    let pw = p.offset(warp);
    Climate {
        c: fbm2g(pw, 11, 5, g.seed(Layer::Continent)) * C_GAIN,
        e: fbm2g(pw, 10, 4, g.seed(Layer::Erosion)) * E_GAIN,
        w: fbm2g(p, 9, 4, g.seed(Layer::Weird)) * W_GAIN,
        t: fbm2g(p, 11, 3, g.seed(Layer::Temperature)) * T_GAIN,
        hm: fbm2g(p, 11, 3, g.seed(Layer::Humidity)) * HM_GAIN,
    }
}

/// Climate at any block, from the 4 surrounding grid samples via `grid`.
pub(crate) fn climate_at(grid: &impl Fn(i32, i32) -> Climate, x: i32, z: i32) -> Climate {
    let (gx, gz) = (x & !(GRID - 1), z & !(GRID - 1));
    let tx = (x & (GRID - 1)) as f32 / GRID as f32;
    let tz = (z & (GRID - 1)) as f32 / GRID as f32;
    Climate::lerp(
        grid(gx, gz),
        grid(gx + GRID, gz),
        grid(gx, gz + GRID),
        grid(gx + GRID, gz + GRID),
        tx,
        tz,
    )
}

/// Piecewise-linear spline through `points` (sorted by x), clamped at both
/// ends.
pub fn spline(points: &[(f32, f32)], x: f32) -> f32 {
    let (x0, y0) = points[0];
    if x <= x0 {
        return y0;
    }
    for w in points.windows(2) {
        let ((a, ya), (b, yb)) = (w[0], w[1]);
        if x <= b {
            return ya + (yb - ya) * (x - a) / (b - a);
        }
    }
    points[points.len() - 1].1
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Continentalness → base height: ocean floor, coast, inland.
const C_SPLINE: [(f32, f32); 8] = [
    (-1.0, 30.0),
    (-0.45, 40.0),
    (-0.2, 56.0),
    (-0.12, 62.0),
    (-0.05, 66.0),
    (0.1, 71.0),
    (0.35, 84.0),
    (1.0, 110.0),
];
/// Erosion → relief multiplier: 1.0 rugged … 0.05 flat.
const E_SPLINE: [(f32, f32); 5] = [
    (-1.0, 1.0),
    (-0.4, 0.8),
    (0.0, 0.35),
    (0.4, 0.12),
    (1.0, 0.05),
];
/// Folded weirdness → peaks: valleys (-0.15) … peaks (1.0).
const PV_SPLINE: [(f32, f32); 5] = [
    (-1.0, -0.15),
    (-0.3, 0.0),
    (0.3, 0.3),
    (0.7, 0.7),
    (1.0, 1.0),
];

/// Surface height (y of the topmost solid block) from the climate at a point
/// plus the full-resolution hills and detail noise there.
pub(crate) fn height(g: &Generator, x: i32, z: i32, cl: &Climate) -> i32 {
    let p = LatticePos2::at(x, z);
    let hills = fbm2g(p, 7, 3, g.seed(Layer::Hills));
    let detail = grad2(p, 4, g.seed(Layer::Detail));
    let pv = 1.0 - (3.0 * cl.w.abs() - 2.0).abs();
    let base = spline(&C_SPLINE, cl.c);
    let relief = spline(&E_SPLINE, cl.e);
    let inland = smoothstep(-0.15, 0.25, cl.c);
    let peaks = spline(&PV_SPLINE, pv);
    // Ridges only where the climate makes mountains: crests and steep
    // flanks (stone faces) instead of smooth domes.
    let mountain = inland * relief * peaks.max(0.0);
    let ridges = if mountain > 0.0 {
        mountain * RIDGE_HEIGHT * ridged2(p, 6, 3, g.seed(Layer::Ridge))
    } else {
        0.0
    };
    let h = base + inland * (PEAK_HEIGHT * relief * peaks + 10.0 * hills) + ridges + 2.0 * detail;
    (h.round() as i32).clamp(MIN_HEIGHT, MAX_HEIGHT)
}

/// Blocks of relief at full erosion and peak climate...
const PEAK_HEIGHT: f32 = 115.0;
/// ...plus up to this much from the ridge noise.
const RIDGE_HEIGHT: f32 = 70.0;

/// Everything about one block column that generation needs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ColumnInfo {
    /// Surface y.
    pub h: i32,
    /// Minimum surface y over this column and its 4 neighbours. Caves keep a
    /// rock roof wherever this is at or below the beach line, so no cave air
    /// ever touches water, even in a neighbouring column.
    pub shore: i32,
    pub biome: Biome,
    /// Maximum |Δh| to the 4 neighbouring columns.
    pub slope: u8,
    /// Chance (of 256) that a tree candidate here grows a tree.
    pub tree_prob: u8,
    /// Scattered clay patches on shallow sea floors.
    pub clay: bool,
}

/// Per-block-position values that depend only on (x, z), not on neighbours:
/// the climate (for biome) is looked up at a jittered position so biome
/// borders dither instead of forming straight lines.
pub(crate) fn local_fields(
    grid: &impl Fn(i32, i32) -> Climate,
    g: &Generator,
    x: i32,
    z: i32,
) -> (Climate, u32) {
    let jh = hash32(x as u32, z as u32, g.seed(Layer::Surface));
    let jx = (jh % 7) as i32 - 3;
    let jz = ((jh >> 8) % 7) as i32 - 3;
    (climate_at(grid, x + jx, z + jz), jh)
}

/// Continentalness below which low land is coast (beach).
const BEACH_MAX_C: f32 = 0.0;

/// Temperature, lowered with altitude above y 90.
fn effective_temperature(h: i32, cl: &Climate) -> f32 {
    cl.t - (h - 90).max(0) as f32 / 120.0
}

/// Below this effective temperature land is snowy.
const SNOW_T: f32 = -0.45;
/// Half-width of the per-block dither of [`SNOW_T`]. The 3-block position
/// jitter alone left a straight, 2-block-wide snow edge against forest at
/// the same altitude; ±0.1 spreads it over about ±12 blocks of altitude on
/// a slope (1/120 per block) and further across the temperature field.
const SNOW_T_DITHER: f32 = 0.1;

fn biome_of(h: i32, cl: &Climate, jh: u32) -> Biome {
    let t_eff = effective_temperature(h, cl);
    let snow_jitter = ((jh >> 16) % 7) as i32 - 3;
    // A second, independent byte from the same hash (multiplicative remix).
    let u = (jh.wrapping_mul(0x9E37_79B9) >> 24) as f32 / 255.0;
    let snow_t = SNOW_T + SNOW_T_DITHER * (2.0 * u - 1.0);
    if h < SEA_LEVEL {
        Biome::Ocean
    } else if h <= SEA_LEVEL + 2 && cl.c < BEACH_MAX_C {
        // Only on coasts: low inland basins stay grassland.
        Biome::Beach
    } else if h >= SNOW_LINE + snow_jitter || t_eff < snow_t {
        Biome::SnowyPeaks
    } else if h >= 120 {
        Biome::Mountains
    } else if t_eff > 0.35 && cl.hm < -0.1 {
        Biome::Desert
    } else if cl.hm > 0.15 {
        Biome::Forest
    } else {
        Biome::Plains
    }
}

fn tree_prob(biome: Biome, h: i32, cl: &Climate) -> u8 {
    let lowland = |hm| 8.0 + (130.0 - 8.0) * smoothstep(0.05, 0.25, hm);
    match biome {
        Biome::Plains | Biome::Forest => lowland(cl.hm).round() as u8,
        Biome::Mountains => 20,
        // Snowy grass keeps some of the neighbouring woodland's trees, thinning
        // out with the cold, so forest fades into snow instead of stopping.
        Biome::SnowyPeaks if h < SNOW_LINE => {
            let warmth = smoothstep(
                SNOW_T - 0.25,
                SNOW_T + SNOW_T_DITHER,
                effective_temperature(h, cl),
            );
            (lowland(cl.hm) * 0.6 * warmth).round() as u8
        }
        _ => 0,
    }
}

/// Builds the info of column (x, z) from its height, the 4 neighbour heights
/// (order: +x, -x, +z, -z) and its jittered climate.
pub(crate) fn column_info(h: i32, nb: [i32; 4], cl: &Climate, jh: u32) -> ColumnInfo {
    let slope = nb
        .iter()
        .map(|&n| (n - h).unsigned_abs())
        .max()
        .unwrap_or(0);
    let slope = slope.min(255) as u8;
    let biome = biome_of(h, cl, jh);
    ColumnInfo {
        h,
        shore: nb.iter().copied().fold(h, i32::min),
        biome,
        slope,
        tree_prob: tree_prob(biome, h, cl),
        clay: (jh >> 24).is_multiple_of(23),
    }
}

/// The point version of [`ColumnData`]: everything about block column (x, z).
/// Bit-identical to the column builder (tested). Slow (no caching); used by
/// spawn search, poses and tests.
pub fn sample_column(g: &Generator, x: i32, z: i32) -> ColumnInfo {
    let grid = |gx: i32, gz: i32| climate_at_grid(g, gx, gz);
    let h_at = |x: i32, z: i32| height(g, x, z, &climate_at(&grid, x, z));
    let h = h_at(x, z);
    let nb = [
        h_at(x + 1, z),
        h_at(x - 1, z),
        h_at(x, z + 1),
        h_at(x, z - 1),
    ];
    let (cl, jh) = local_fields(&grid, g, x, z);
    column_info(h, nb, &cl, jh)
}

/// Blocks of margin around a 32×32 column: trees whose trunks stand up to 2
/// blocks outside are placed identically by both columns, and their slope
/// and shore need one more ring of heights.
pub const MARGIN: i32 = 3;
/// Side of [`ColumnData`]'s arrays.
pub const DIM: usize = CHUNK_SIZE as usize + 2 * MARGIN as usize;

/// Grid samples cached per column: the data spans `MARGIN` blocks around the
/// column and biome lookups jitter by up to 3 more, so the grid covers
/// [origin - 8, origin + 40] in steps of 4.
const GRID_LO: i32 = -8;
const GRID_N: usize = 13;

/// Pure per-column 2D data for a 32×32 column plus a [`MARGIN`]-block ring.
pub struct ColumnData {
    /// World x/z of local (0, 0) = column origin − MARGIN.
    pub origin: IVec2,
    info: Box<[ColumnInfo]>,
    /// Lowest surface over the inner 32×32.
    pub min_h: i32,
    /// Highest surface over the whole array (tree crowns from the margin).
    pub max_h_margin: i32,
}

impl ColumnData {
    pub fn new(g: &Generator, col: ColumnPos) -> Self {
        let o = col.origin();
        // Climate grid cache.
        let g0 = o + IVec2::splat(GRID_LO);
        let mut cache = [Climate::default(); GRID_N * GRID_N];
        for j in 0..GRID_N {
            for i in 0..GRID_N {
                cache[i + j * GRID_N] =
                    climate_at_grid(g, g0.x + GRID * i as i32, g0.y + GRID * j as i32);
            }
        }
        let grid = |gx: i32, gz: i32| {
            let i = ((gx - g0.x) / GRID) as usize;
            let j = ((gz - g0.y) / GRID) as usize;
            cache[i + j * GRID_N]
        };

        let origin = o - IVec2::splat(MARGIN);
        let mut heights = vec![0i32; DIM * DIM];
        for lz in 0..DIM {
            for lx in 0..DIM {
                let (x, z) = (origin.x + lx as i32, origin.y + lz as i32);
                heights[lx + lz * DIM] = height(g, x, z, &climate_at(&grid, x, z));
            }
        }
        let h_at = |lx: usize, lz: usize| heights[lx + lz * DIM];

        let mut info = Vec::with_capacity(DIM * DIM);
        for lz in 0..DIM {
            for lx in 0..DIM {
                let (x, z) = (origin.x + lx as i32, origin.y + lz as i32);
                let h = h_at(lx, lz);
                // The outer ring lacks a neighbour; it reuses its own height
                // there. Nothing reads its slope or shore (trunks are at most
                // 2 blocks out; caves use only the inner 32×32).
                let nb = [
                    if lx + 1 < DIM { h_at(lx + 1, lz) } else { h },
                    if lx > 0 { h_at(lx - 1, lz) } else { h },
                    if lz + 1 < DIM { h_at(lx, lz + 1) } else { h },
                    if lz > 0 { h_at(lx, lz - 1) } else { h },
                ];
                let (cl, jh) = local_fields(&grid, g, x, z);
                info.push(column_info(h, nb, &cl, jh));
            }
        }

        let m = MARGIN as usize;
        let inner = (m..m + CHUNK_SIZE as usize)
            .flat_map(|lz| (m..m + CHUNK_SIZE as usize).map(move |lx| (lx, lz)));
        let min_h = inner.map(|(lx, lz)| h_at(lx, lz)).min().unwrap_or(0);
        Self {
            origin,
            info: info.into_boxed_slice(),
            min_h,
            max_h_margin: heights.iter().copied().max().unwrap_or(0),
        }
    }

    /// Info of world column (x, z), which must lie within the margin.
    pub fn at(&self, x: i32, z: i32) -> &ColumnInfo {
        let (lx, lz) = (x - self.origin.x, z - self.origin.y);
        debug_assert!((0..DIM as i32).contains(&lx) && (0..DIM as i32).contains(&lz));
        &self.info[lx as usize + lz as usize * DIM]
    }
}

/// The terrain block at height `y` in a column (before caves, water and
/// trees): the biome's surface layers over stone, air above the surface.
pub fn column_block(y: i32, c: &ColumnInfo) -> Block {
    let h = c.h;
    if y > h {
        return Block::Air;
    }
    let depth = h - y; // 0 at the surface
    if depth > 3 {
        return Block::Stone;
    }
    let top = depth == 0;
    match c.biome {
        Biome::Plains | Biome::Forest => {
            if top {
                Block::Grass
            } else {
                Block::Dirt
            }
        }
        Biome::Desert | Biome::Beach => Block::Sand,
        Biome::Ocean => {
            if c.clay && h >= SEA_LEVEL - 10 {
                Block::Clay
            } else if h >= SEA_LEVEL - 6 {
                Block::Sand
            } else {
                Block::Gravel
            }
        }
        Biome::Mountains => {
            // Rock shows on anything steeper than a 1-block step.
            if c.slope >= 2 {
                Block::Stone
            } else if top {
                Block::Grass
            } else {
                Block::Dirt
            }
        }
        Biome::SnowyPeaks => {
            if c.slope >= 3 {
                Block::Stone
            } else if h >= SNOW_LINE {
                // Two layers, so 1-block terrace sides show snow too.
                if depth <= 1 {
                    Block::Snow
                } else {
                    Block::Stone
                }
            } else if top {
                Block::SnowyGrass
            } else {
                Block::Dirt
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_() -> Generator {
        Generator::new(super::super::DEFAULT_SEED)
    }

    #[test]
    fn spline_clamps_and_interpolates() {
        let pts = [(-1.0, 10.0), (0.0, 20.0), (1.0, 0.0)];
        assert_eq!(spline(&pts, -5.0), 10.0);
        assert_eq!(spline(&pts, 5.0), 0.0);
        assert_eq!(spline(&pts, -1.0), 10.0);
        assert_eq!(spline(&pts, 0.0), 20.0);
        assert_eq!(spline(&pts, -0.5), 15.0);
        assert_eq!(spline(&pts, 0.25), 15.0);
        // Monotone segments stay within their endpoints.
        for spl in [&C_SPLINE[..], &E_SPLINE[..], &PV_SPLINE[..]] {
            for w in spl.windows(2) {
                for k in 0..=10 {
                    let x = w[0].0 + (w[1].0 - w[0].0) * k as f32 / 10.0;
                    let y = spline(spl, x);
                    let (lo, hi) = (w[0].1.min(w[1].1), w[0].1.max(w[1].1));
                    assert!(y >= lo - 1e-4 && y <= hi + 1e-4);
                }
            }
        }
    }

    #[test]
    fn heights_are_bounded_with_oceans_and_mountains() {
        let g = gen_();
        let (mut ocean, mut n, mut tall) = (0, 0, 0);
        for i in -32..32 {
            for j in -32..32 {
                let (x, z) = (i * 125, j * 125);
                let c = sample_column(&g, x, z);
                assert!((MIN_HEIGHT..=MAX_HEIGHT).contains(&c.h));
                n += 1;
                ocean += (c.h < SEA_LEVEL) as u32;
                tall += (c.h > 150) as u32;
            }
        }
        let frac = ocean as f32 / n as f32;
        assert!((0.15..=0.6).contains(&frac), "ocean fraction {frac}");
        assert!(tall > 0, "no peak above 150 within 4k blocks");
    }

    /// Neighbouring columns never differ by more than 12 blocks, near the
    /// origin and at ±1e6 alike (no stair-stepping from float precision).
    #[test]
    fn adjacent_heights_are_continuous() {
        let g = gen_();
        for base in [IVec2::ZERO, IVec2::new(1_000_000, -1_000_000)] {
            for k in 0..12 {
                let col = ColumnPos::of_block(base.x + k * 397, base.y + k * 211);
                let d = ColumnData::new(&g, col);
                for lz in 1..DIM - 1 {
                    for lx in 1..DIM - 1 {
                        let i = lx + lz * DIM;
                        assert!(d.info[i].slope <= 12, "slope {} at {base}", d.info[i].slope);
                    }
                }
            }
        }
    }

    /// The point sampler and the column builder agree bit for bit on every
    /// entry with full neighbours, including negative columns.
    #[test]
    fn point_sampler_matches_column_data() {
        let g = gen_();
        for col in [
            ColumnPos::new(0, 0),
            ColumnPos::new(-3, 5),
            ColumnPos::new(-40, -17),
        ] {
            let d = ColumnData::new(&g, col);
            for lz in 1..DIM - 1 {
                for lx in 1..DIM - 1 {
                    let (x, z) = (d.origin.x + lx as i32, d.origin.y + lz as i32);
                    assert_eq!(*d.at(x, z), sample_column(&g, x, z), "{x},{z}");
                }
            }
        }
    }

    /// Height is a function of climate and position only: changing the
    /// biome jitter (which only affects biome lookup) never changes it.
    #[test]
    fn height_ignores_biome() {
        let g = gen_();
        let grid = |gx: i32, gz: i32| climate_at_grid(&g, gx, gz);
        for i in 0..200 {
            let (x, z) = (i * 37 - 3000, i * 53 - 4000);
            let h = height(&g, x, z, &climate_at(&grid, x, z));
            let c = sample_column(&g, x, z);
            assert_eq!(c.h, h);
            // Biomes from shifted (jittered) climate can differ; heights can't.
            let (cl2, jh) = local_fields(&grid, &g, x + 1, z);
            let other = column_info(h, [h; 4], &cl2, jh);
            assert_eq!(other.h, c.h);
        }
    }

    #[test]
    fn surface_stack_has_no_holes() {
        for biome in [
            Biome::Ocean,
            Biome::Beach,
            Biome::Plains,
            Biome::Forest,
            Biome::Desert,
            Biome::Mountains,
            Biome::SnowyPeaks,
        ] {
            for h in [20, 60, 70, 130, 160] {
                let c = ColumnInfo {
                    h,
                    shore: h,
                    biome,
                    slope: 1,
                    tree_prob: 0,
                    clay: false,
                };
                for y in 0..=h {
                    assert_ne!(column_block(y, &c), Block::Air);
                }
                assert_eq!(column_block(h + 1, &c), Block::Air);
                assert_eq!(column_block(h - 10, &c), Block::Stone);
            }
        }
    }
}
