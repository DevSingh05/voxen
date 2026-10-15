//! Far-terrain level of detail (Phase 6a, `docs/design/phase6a-performance.md`
//! §7): rings of heightmap tiles beyond the full-detail disc, sampled from
//! the deterministic world generation on the workers.
//!
//! A level-L tile is 32×32 *cells* of 2^L × 2^L blocks horizontally and one
//! block vertically, drawn from one slot (y 0..256). Level 1 covers a disc
//! of `r` tiles around the camera (including under the full-detail disc,
//! as a fallback); each level L ≥ 2 an annulus from `r/2 − 2` to `r` tiles,
//! so every level has about the same tile count and cells about 4 px wide
//! at its inner edge. Quadrant q of a level-L tile is exactly the footprint
//! of one level-(L−1) tile (one column at L1), which is how ownership is
//! decided ([`coverage`]).

pub mod coverage;
pub mod mesh;
pub mod rings;
pub mod sample;

use glam::IVec2;

use crate::chunk::{CHUNK_SIZE, ColumnPos};

/// Most LOD levels (`--lod` accepts 0..=MAX_LEVELS).
pub const MAX_LEVELS: u8 = 4;
/// Levels drawn by default: the horizon is ≥ 4× the full-detail fog end.
pub const DEFAULT_LEVELS: u8 = 3;
/// Cells per tile side; a quadrant is half of it.
pub const TILE_CELLS: i32 = 32;
pub const QUADRANT_CELLS: i32 = TILE_CELLS / 2;
/// Smallest ring radius in tiles.
pub const MIN_RING_TILES: i32 = 12;

/// One LOD tile: `level` 1..=MAX_LEVELS, tile coordinates `(x, z)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct LodKey {
    pub level: u8,
    pub x: i32,
    pub z: i32,
}

/// What a tile's quadrant covers: one column (level 1) or one tile of the
/// level below.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Footprint {
    Column(ColumnPos),
    Tile(LodKey),
}

impl LodKey {
    pub const fn new(level: u8, x: i32, z: i32) -> Self {
        Self { level, x, z }
    }

    /// Blocks per cell side.
    pub const fn cell(self) -> i32 {
        1 << self.level
    }

    /// Blocks per tile side.
    pub const fn size(self) -> i32 {
        TILE_CELLS << self.level
    }

    /// World block (x, z) of the tile's minimum corner.
    pub fn origin(self) -> IVec2 {
        IVec2::new(self.x, self.z) * self.size()
    }

    /// The level-`level` tile containing block column (x, z).
    pub fn containing(level: u8, x: i32, z: i32) -> Self {
        let s = 5 + level as u32;
        Self::new(level, x >> s, z >> s)
    }

    /// The tile of the next coarser level containing this one.
    pub fn parent(self) -> Self {
        Self::new(self.level + 1, self.x >> 1, self.z >> 1)
    }

    /// Quadrant `q`'s footprint: (x = q & 1, z = q >> 1).
    pub fn footprint(self, q: u8) -> Footprint {
        let (dx, dz) = ((q & 1) as i32, (q >> 1) as i32);
        if self.level == 1 {
            Footprint::Column(ColumnPos::new(2 * self.x + dx, 2 * self.z + dz))
        } else {
            Footprint::Tile(Self::new(self.level - 1, 2 * self.x + dx, 2 * self.z + dz))
        }
    }
}

impl Footprint {
    /// Block (x, z) of its minimum corner and its side in blocks.
    pub fn square(self) -> (IVec2, i32) {
        match self {
            Footprint::Column(c) => (c.origin(), CHUNK_SIZE),
            Footprint::Tile(t) => (t.origin(), t.size()),
        }
    }
}

/// Ring radius in tiles for full-detail radius `r_chunks`: max(12, R/2 + 3),
/// so level 1 covers the full-detail disc with ≥ 192 blocks to spare.
pub fn ring_tiles(r_chunks: u32) -> i32 {
    MIN_RING_TILES.max(r_chunks as i32 / 2 + 3)
}

/// Whether a level-`level` tile at squared tile offset `d2` from the
/// camera's tile at that level is wanted.
pub fn wanted(level: u8, d2: i32, r: i32) -> bool {
    let inner = r / 2 - 2;
    d2 <= r * r && (level == 1 || d2 >= inner * inner)
}

/// Whether a resident tile is kept (hysteresis around [`wanted`]).
pub fn keep(level: u8, d2: i32, r: i32) -> bool {
    let inner = (r / 2 - 4).max(0);
    d2 <= (r + 2) * (r + 2) && (level == 1 || d2 >= inner * inner)
}

/// Where the fog ends with `levels` LOD levels: the last level's ring minus
/// 1.5 tiles (the eye can be anywhere in its camera tile, like
/// `atmosphere::fog_range`'s 1.5 columns). No LOD: the full-detail end.
pub fn lod_fog_end(r_chunks: u32, levels: u8) -> f32 {
    if levels == 0 {
        return crate::atmosphere::fog_range(r_chunks).1;
    }
    (ring_tiles(r_chunks) as f32 - 1.5) * (TILE_CELLS << levels) as f32
}

/// The tile offsets with `dx² + dz² ≤ (r + 2)²`, nearest first (ties by
/// z, x): the scan order of every level.
pub fn ring_offsets(r: i32) -> Vec<IVec2> {
    let k = r + 2;
    let mut v: Vec<IVec2> = (-k..=k)
        .flat_map(|z| (-k..=k).map(move |x| IVec2::new(x, z)))
        .filter(|d| d.length_squared() <= k * k)
        .collect();
    v.sort_by_key(|d| (d.length_squared(), d.y, d.x));
    v
}

/// Horizontal distance from the eye (block x, z) to the nearest point of
/// the square at `min` with side `size`.
pub fn square_distance(eye: glam::Vec2, min: IVec2, size: i32) -> f32 {
    let lo = min.as_vec2();
    let hi = lo + glam::Vec2::splat(size as f32);
    (eye.clamp(lo, hi) - eye).length()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_nest() {
        let k = LodKey::containing(1, -1, 70);
        assert_eq!(k, LodKey::new(1, -1, 1));
        assert_eq!(k.origin(), IVec2::new(-64, 64));
        assert_eq!(k.parent(), LodKey::new(2, -1, 0));
        assert_eq!(k.parent().footprint(3), Footprint::Tile(k));
        for q in 0..4 {
            let Footprint::Column(c) = k.footprint(q) else {
                panic!()
            };
            let (o, s) = Footprint::Column(c).square();
            assert_eq!(s, 32);
            assert_eq!(LodKey::containing(1, o.x, o.y), k);
        }
        for level in 1..=MAX_LEVELS {
            let t = LodKey::containing(level, 1000, -3000);
            assert_eq!(t.size(), 32 << level);
            let (o, s) = Footprint::Tile(t).square();
            assert!(o.x <= 1000 && 1000 < o.x + s && o.y <= -3000 && -3000 < o.y + s);
        }
    }

    #[test]
    fn rings_and_hysteresis() {
        assert_eq!(ring_tiles(12), 12);
        assert_eq!(ring_tiles(24), 15);
        assert_eq!(ring_tiles(64), 35);
        for r in [12, 15, 35] {
            for d2 in 0..(r + 3) * (r + 3) {
                for level in 1..=MAX_LEVELS {
                    if wanted(level, d2, r) {
                        assert!(keep(level, d2, r), "kept while wanted");
                    }
                }
            }
            assert!(wanted(1, 0, r) && !wanted(2, 0, r));
        }
        // Level 1 covers the full-detail disc with room to spare.
        for r_chunks in [4u32, 12, 24, 32, 64] {
            assert!(64 * ring_tiles(r_chunks) >= 32 * r_chunks as i32 + 192);
        }
    }

    /// At least 4× the full-detail fog end with the default levels.
    #[test]
    fn fog_end_at_least_4x() {
        for r in crate::stream::MIN_RADIUS..=crate::stream::MAX_RADIUS {
            let full = crate::atmosphere::fog_range(r).1;
            assert!(lod_fog_end(r, DEFAULT_LEVELS) >= 4.0 * full, "R {r}");
            assert_eq!(lod_fog_end(r, 0), full);
        }
        assert_eq!(lod_fog_end(12, 3), 2688.0);
    }

    /// Every block column whose nearest point is within the LOD fog end is
    /// covered by the full-detail disc or a wanted tile of some level, for
    /// eyes anywhere in the camera's coarsest tile: the `fog_range` argument
    /// applied per level.
    #[test]
    fn rings_cover_fog() {
        fn covered(
            t: LodKey,
            eye: glam::Vec2,
            fog: f32,
            cams: &[LodKey; 5],
            eye_col: ColumnPos,
            rc: i32,
            r: i32,
        ) -> bool {
            if square_distance(eye, t.origin(), t.size()) >= fog {
                return true;
            }
            let c = cams[t.level as usize];
            let d = IVec2::new(t.x - c.x, t.z - c.z);
            if wanted(t.level, d.length_squared(), r) {
                return true;
            }
            (0..4).all(|q| match t.footprint(q) {
                Footprint::Tile(child) => covered(child, eye, fog, cams, eye_col, rc, r),
                Footprint::Column(col) => {
                    square_distance(eye, col.origin(), 32) >= fog
                        || (col.0 - eye_col.0).length_squared() <= rc * rc
                }
            })
        }
        for rc in [4u32, 12, 24, 32, 64] {
            let r = ring_tiles(rc);
            for levels in 1..=MAX_LEVELS {
                let fog = lod_fog_end(rc, levels);
                let top = LodKey::new(levels, 3, -2);
                let s = top.size();
                let o = top.origin();
                let mut eyes = Vec::new();
                for fx in [0.0, 0.01, 0.25, 0.5, 0.75, 0.999] {
                    for fz in [0.0, 0.01, 0.5, 0.999] {
                        eyes.push(o.as_vec2() + glam::Vec2::new(fx, fz) * s as f32);
                    }
                }
                // The test has teeth: 3 tiles more fog shows a hole.
                {
                    let eye = o.as_vec2() + glam::Vec2::splat(s as f32 / 2.0);
                    let b = eye.floor().as_ivec2();
                    let cams: [LodKey; 5] =
                        std::array::from_fn(|l| LodKey::containing(l.max(1) as u8, b.x, b.y));
                    let k = r + 6;
                    let more = fog + 3.0 * s as f32;
                    let all = (-k..=k).all(|z| {
                        (-k..=k).all(|x| {
                            let t = LodKey::new(levels, top.x + x, top.z + z);
                            covered(
                                t,
                                eye,
                                more,
                                &cams,
                                ColumnPos::of_block(b.x, b.y),
                                rc as i32,
                                r,
                            )
                        })
                    });
                    assert!(!all, "R {rc} levels {levels}: vacuous");
                }
                for eye in eyes {
                    let b = eye.floor().as_ivec2();
                    let cams: [LodKey; 5] =
                        std::array::from_fn(|l| LodKey::containing(l.max(1) as u8, b.x, b.y));
                    let eye_col = ColumnPos::of_block(b.x, b.y);
                    let k = r + 3;
                    for z in -k..=k {
                        for x in -k..=k {
                            let t = LodKey::new(levels, top.x + x, top.z + z);
                            assert!(
                                covered(t, eye, fog, &cams, eye_col, rc as i32, r),
                                "R {rc} levels {levels} eye {eye} tile {t:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
