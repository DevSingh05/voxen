//! The heightmap mesher for LOD tiles (pure, runs on workers;
//! `docs/design/phase6a-performance.md` §7.3).
//!
//! A tile's cell (i, j) is a column of runs resolved from its sample:
//! stone, the surface layers, a trunk, a canopy, water. Faces between runs
//! and toward the 4 neighbouring columns are decided by the same
//! [`face_visible`] rule as chunks (leaves always fast: cutout holes would
//! shimmer at ≥ 2 blocks per cell), except that LOD water is drawn opaque
//! (it lies beyond the full-detail fog start, where water is opaque), so
//! faces of solid cells behind water are dropped ([`lod_face_visible`]).
//! Per-corner AO and smooth light use the chunk mesher's [`vertex_ao`] and
//! [`smooth_corner`] over a synthetic light field (sky 15 in open air,
//! water −1 per block below the surface, leaves 14, air under a canopy 13;
//! block light only on the faces of emitting blocks, see [`corner_light`]). Faces then merge with the
//! shared greedy merge, never across a quadrant line, so each quadrant's
//! quads are separate ranges the renderer can draw or skip.
//!
//! **Skirts:** on every quadrant edge (cell lines 0, 16, 32), the column
//! across the edge counts as air for the side faces of non-water cells, down
//! to `min(h_a, h_b) − skirt_drop(L)`: whatever is drawn beside the
//! quadrant (a finer level, full detail), no crack opens between them.

use std::ops::Range;

use glam::{IVec3, UVec3};

use super::sample::{LodGrid, LodSample};
use super::{LodKey, QUADRANT_CELLS, TILE_CELLS};
use crate::block::{Block, Face, RenderLayer};
use crate::light::MAX_LEVEL;
use crate::mesh::greedy::{SliceGrid, merge_slice};
use crate::mesh::{
    AO_NONE, CORNER_SIGNS, MAX_WATER_DEPTH, Quad, QuadDesc, attr_key, face_uv, face_visible,
    flip_diagonal, pack_w0, smooth_corner, uniformity_flags, vertex_ao,
};
use crate::meshlet::{FACE_ANY, MeshletClass, MeshletLocal, MeshletRange, build_meshlets};
use crate::settings::MeshOpts;
use crate::worldgen::terrain::SEA_LEVEL;

/// Index of the water class in [`LodMesh::ranges`] (after the 6 opaque
/// face directions).
pub const WATER_CLASS: usize = 6;
/// Range buckets: 7 classes × 4 quadrants.
pub const BUCKETS: usize = 28;

/// Levels up to this one get vertex AO.
pub const LOD_AO_MAX_LEVEL: u8 = 1;

/// How far below the lower of two edge cells a skirt reaches: covers the
/// height variation inside a cell (tested by `skirt_depth_covers_terrain`).
pub const fn skirt_drop(level: u8) -> i32 {
    4 * (1 << level) + 4
}

/// A meshed LOD tile.
#[derive(Clone, Debug)]
pub struct LodMesh {
    pub key: LodKey,
    /// Which request this answers (newer replaces older).
    pub ticket: u64,
    pub quads: Vec<Quad>,
    /// Quads of class c (face 0..6, water 6) and quadrant q are
    /// `ranges[4c + q]..ranges[4c + q + 1]`.
    pub ranges: [u32; BUCKETS + 1],
    /// Per quadrant: the box of its quads (x, z in cells, y in blocks;
    /// `hi` exclusive), `None` if it has none.
    pub boxes: [Option<([u16; 3], [u16; 3])>; 4],
    /// Visible faces before merging (merge ratio).
    pub unit_faces: u32,
    /// The (face, quadrant) opaque and water ranges cut into meshlets.
    pub meshlets: Vec<MeshletLocal>,
}

impl LodMesh {
    #[cfg_attr(not(test), allow(dead_code, reason = "tests and debugging"))]
    pub fn range(&self, class: usize, q: usize) -> Range<u32> {
        self.ranges[4 * class + q]..self.ranges[4 * class + q + 1]
    }
}

/// The cell lookup a face's corners read: the tile's samples, with every
/// column on one side of a quadrant edge replaced by air (skirts).
struct View<'a> {
    grid: &'a LodGrid,
}

impl View<'_> {
    fn sample(&self, i: i32, j: i32) -> &LodSample {
        self.grid
            .at(i.clamp(-1, TILE_CELLS), j.clamp(-1, TILE_CELLS))
    }

    fn block(&self, p: IVec3) -> Block {
        if p.y < 0 {
            return Block::Stone;
        }
        if p.y >= 256 {
            return Block::Air;
        }
        self.sample(p.x, p.z).block(p.y)
    }

    /// Synthetic sky light (`sky << 4`) of a non-opaque cell.
    fn light(&self, p: IVec3) -> u8 {
        let s = self.sample(p.x, p.z);
        let l = match s.block(p.y) {
            Block::Water => (MAX_LEVEL as i32 - (SEA_LEVEL + 1 - p.y)).max(0) as u8,
            Block::Leaves => 14,
            Block::Air => {
                if s.canopy.is_some_and(|(a, _)| p.y < a as i32) {
                    13
                } else {
                    MAX_LEVEL
                }
            }
            _ => 0,
        };
        l << 4
    }
}

/// [`face_visible`] for LOD cells: also hides solid faces behind water
/// (the seabed under the sea: ~20% of level 1-2 quads), which the opaque
/// LOD water always covers.
pub fn lod_face_visible(b: Block, n: Block, opts: MeshOpts) -> bool {
    face_visible(b, n, opts) && !(n == Block::Water && b != Block::Water)
}

fn light_opaque(b: Block) -> bool {
    b.light_opacity() >= MAX_LEVEL
}

/// Per-corner (ao, sky, block) of `face` of the cell at `p`, like the chunk
/// mesher's `corner_light` over the [`View`].
fn corner_light(v: &View, p: IVec3, face: Face, with_ao: bool) -> ([u8; 4], [u8; 4], [u8; 4]) {
    let c = p + IVec3::from(face.normal());
    let lc = v.light(c);
    let (u, w) = face_uv(face);
    let (u, w) = (IVec3::from(u), IVec3::from(w));
    let mut ao = [AO_NONE; 4];
    let mut sky = [0u8; 4];
    for k in 0..4 {
        let (su, sv) = CORNER_SIGNS[k];
        let (a, b) = (c + u * su, c + w * sv);
        let d = a + w * sv;
        let (ba, bb, bd) = (v.block(a), v.block(b), v.block(d));
        if with_ao {
            ao[k] = vertex_ao(ba.occludes_ao(), bb.occludes_ao(), bd.occludes_ao());
        }
        let sample = |blk: Block, q: IVec3| (!light_opaque(blk)).then(|| v.light(q));
        (sky[k], _) = smooth_corner(lc, sample(ba, a), sample(bb, b), sample(bd, d));
    }
    (ao, sky, [0; 4])
}

/// A run of one block type in a cell's column, `y0..=y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    y0: i32,
    y1: i32,
    b: Block,
}

/// The non-air runs of a column, bottom up.
fn runs_of(s: &LodSample, out: &mut Vec<Run>) {
    out.clear();
    let h = s.h as i32;
    let lo = (h - 4).max(0);
    if lo > 0 {
        out.push(Run {
            y0: 0,
            y1: lo - 1,
            b: s.body,
        });
    }
    for y in lo..=s.top() {
        let b = s.block(y);
        if b == Block::Air {
            continue;
        }
        match out.last_mut() {
            Some(r) if r.b == b && r.y1 == y - 1 => r.y1 = y,
            _ => out.push(Run { y0: y, y1: y, b }),
        }
    }
}

/// The highest y such that `0..=y` is all light-opaque blocks in these
/// runs (−1 if none).
fn solid_base(runs: &[Run]) -> i32 {
    let mut top = -1;
    for r in runs {
        if r.y0 != top + 1 || !r.b.is_opaque() {
            break;
        }
        top = r.y1;
    }
    top
}

/// One visible unit face before merging.
#[derive(Clone, Copy)]
struct Unit {
    /// Sort key: face, slice, band (sides), v, u.
    face: u8,
    slice: u16,
    v: u8,
    u: u8,
    key: [u32; 3],
    flags: u8,
}

/// Flag bits beside the merge flags: water class, flip.
const F_WATER: u8 = 1 << 2;
const F_FLIP: u8 = 1 << 3;

/// Reused buffers.
#[derive(Default)]
pub struct LodScratch {
    runs: Vec<Vec<Run>>,
    units: Vec<Unit>,
    buckets: Vec<Vec<Quad>>,
    grid: Box<SliceGrid>,
}

/// Meshes a sampled tile. Deterministic: output depends only on the grid
/// and options.
pub fn mesh_tile(grid: &LodGrid, opts: MeshOpts, ticket: u64, scratch: &mut LodScratch) -> LodMesh {
    let n = TILE_CELLS;
    let side = (n + 2) as usize;
    let LodScratch {
        runs,
        units,
        buckets,
        grid: sg,
    } = scratch;
    runs.resize_with(side * side, Vec::new);
    for j in -1..=n {
        for i in -1..=n {
            runs_of(
                grid.at(i, j),
                &mut runs[(i + 1) as usize + (j + 1) as usize * side],
            );
        }
    }
    let runs_at = |i: i32, j: i32| &runs[(i + 1) as usize + (j + 1) as usize * side];
    let view = View { grid };
    let level = grid.key.level;
    // AO only where cells are small (level 1, next to full detail): at 4+
    // blocks per cell a one-cell AO gradient is no real shadow, and it
    // keeps cliff faces from merging.
    let ao = opts.ao && level <= LOD_AO_MAX_LEVEL;
    let fast = MeshOpts {
        fancy_leaves: false,
        ..opts
    };
    units.clear();

    // The unit face's key and flags.
    let unit_of = |b: Block,
                   face: Face,
                   attrs: ([u8; 4], [u8; 4], [u8; 4]),
                   lowered: bool,
                   depth: [u8; 4]| {
        let tex = b.texture(face)?;
        let water = b.layer() == RenderLayer::Translucent;
        let (ao, sky, mut block) = attrs;
        // An emitter's faces are at least as bright as it, and marked
        // emissive, as in full detail (a lit build keeps its glow at
        // LOD distance). The light it casts on its surroundings isn't
        // modelled.
        let emission = b.emission();
        if emission > 0 {
            block = block.map(|l| l.max(4 * emission));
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
        let flags = uniformity_flags(&d)
            | if water { F_WATER } else { 0 }
            | if d.flip { F_FLIP } else { 0 };
        Some((attr_key(Quad::pack(&d)), flags))
    };
    let water_depth = |s: &LodSample| -> u32 {
        if s.water_top > 0 {
            (s.water_top as i32 - s.h as i32).clamp(0, MAX_WATER_DEPTH as i32) as u32
        } else {
            0
        }
    };

    for j in 0..n {
        for i in 0..n {
            let s = grid.at(i, j);
            let own = runs_at(i, j);
            // Top and bottom faces at run boundaries.
            for (k, r) in own.iter().enumerate() {
                let above = match own.get(k + 1) {
                    Some(nr) if nr.y0 == r.y1 + 1 => nr.b,
                    _ => Block::Air,
                };
                let water = r.b == Block::Water;
                let lowered = water && above != Block::Water;
                if r.y1 < 255 && lod_face_visible(r.b, above, fast) {
                    let p = IVec3::new(i, r.y1, j);
                    let attrs = corner_light(&view, p, Face::PosY, !water && ao);
                    let depth = if water {
                        std::array::from_fn(|c| {
                            let (u, w) = face_uv(Face::PosY);
                            let (su, sv) = CORNER_SIGNS[c];
                            let (a, b) = ((u[0] * su, u[2] * su), (w[0] * sv, w[2] * sv));
                            let cells = [(0, 0), a, b, (a.0 + b.0, a.1 + b.1)];
                            let sum: u32 = cells
                                .iter()
                                .map(|&(dx, dz)| water_depth(view.sample(i + dx, j + dz)))
                                .sum();
                            ((sum + 1) / 4) as u8
                        })
                    } else {
                        [0; 4]
                    };
                    if let Some((key, flags)) = unit_of(r.b, Face::PosY, attrs, lowered, depth) {
                        units.push(Unit {
                            face: 2,
                            slice: r.y1 as u16,
                            v: j as u8,
                            u: i as u8,
                            key,
                            flags,
                        });
                    }
                }
                let below = match k.checked_sub(1).map(|b| own[b]) {
                    Some(pr) if pr.y1 == r.y0 - 1 => pr.b,
                    _ => Block::Air,
                };
                if r.y0 > 0 && lod_face_visible(r.b, below, fast) {
                    let p = IVec3::new(i, r.y0, j);
                    let attrs = corner_light(&view, p, Face::NegY, !water && ao);
                    let depth = if water { [MAX_WATER_DEPTH; 4] } else { [0; 4] };
                    let low = water && s.block(r.y0 + 1) != Block::Water && r.y0 == r.y1;
                    if let Some((key, flags)) = unit_of(r.b, Face::NegY, attrs, low, depth) {
                        units.push(Unit {
                            face: 3,
                            slice: r.y0 as u16,
                            v: j as u8,
                            u: i as u8,
                            key,
                            flags,
                        });
                    }
                }
            }
            // Side faces toward the 4 neighbours.
            for face in [Face::PosX, Face::NegX, Face::PosZ, Face::NegZ] {
                let nrm = IVec3::from(face.normal());
                let (ni, nj) = (i + nrm.x, j + nrm.z);
                let along = if nrm.x != 0 { i } else { j };
                let edge = if nrm.x + nrm.z > 0 {
                    (along + 1) % QUADRANT_CELLS == 0
                } else {
                    along % QUADRANT_CELLS == 0
                };
                let ns = grid.at(ni, nj);
                let skirt_bottom = (s.h.min(ns.h) as i32 - skirt_drop(level)).max(0);
                let nruns = runs_at(ni, nj);
                let (fi, slice, u) = match face {
                    Face::PosX | Face::NegX => (face.index() as u8, i, j),
                    _ => (face.index() as u8, j, i),
                };
                // Below the neighbour's solid base nothing shows (except a
                // skirt); skip it without per-block lookups.
                let solid_to = solid_base(nruns);
                let first = if edge {
                    skirt_bottom.min(solid_to + 1)
                } else {
                    solid_to + 1
                };
                for r in own {
                    let water = r.b == Block::Water;
                    for y in r.y0.max(first)..=r.y1 {
                        let nb = nruns
                            .iter()
                            .find(|nr| (nr.y0..=nr.y1).contains(&y))
                            .map_or(Block::Air, |nr| nr.b);
                        let skirt = edge && !water && y >= skirt_bottom;
                        if !skirt && !lod_face_visible(r.b, nb, fast) {
                            continue;
                        }
                        let lowered = water && s.block(y + 1) != Block::Water;
                        let attrs = if skirt {
                            // The far side is air: no AO, open sky (water
                            // light under a sea).
                            let l = if s.water_top > 0 && y <= s.water_top as i32 {
                                (MAX_LEVEL as i32 - (SEA_LEVEL + 1 - y)).max(0) as u8 * 4
                            } else {
                                4 * MAX_LEVEL
                            };
                            ([AO_NONE; 4], [l; 4], [0; 4])
                        } else {
                            corner_light(&view, IVec3::new(i, y, j), face, !water && ao)
                        };
                        let depth = if water { [MAX_WATER_DEPTH; 4] } else { [0; 4] };
                        if let Some((key, flags)) = unit_of(r.b, face, attrs, lowered, depth) {
                            units.push(Unit {
                                face: fi,
                                slice: (slice as u16) << 3 | (y >> 5) as u16,
                                v: (y & 31) as u8,
                                u: u as u8,
                                key,
                                flags,
                            });
                        }
                    }
                }
            }
        }
    }

    // Merge per (face, slice), in a fixed order.
    units.sort_unstable_by_key(|u| (u.face, u.slice, u.v, u.u));
    buckets.resize_with(BUCKETS, Vec::new);
    for b in buckets.iter_mut() {
        b.clear();
    }
    let unit_faces = units.len() as u32;
    let quadrant_line = 1u32 << QUADRANT_CELLS;
    let mut start = 0;
    while start < units.len() {
        let (face, slice) = (units[start].face, units[start].slice);
        let mut end = start;
        sg.rows = [0; 32];
        while end < units.len() && units[end].face == face && units[end].slice == slice {
            let un = &units[end];
            sg.rows[un.v as usize] |= 1 << un.u;
            sg.keys[un.v as usize][un.u as usize] = un.key;
            sg.flags[un.v as usize][un.u as usize] = un.flags;
            end += 1;
        }
        let fc = Face::from_index(face as usize);
        let vertical = face == 2 || face == 3;
        let cut_v = if vertical { quadrant_line } else { 0 };
        merge_slice(
            sg,
            32,
            opts.greedy,
            quadrant_line,
            cut_v,
            &mut |u, v, w, h, key, flags| {
                let (x, y, z) = match face {
                    0 | 1 => ((slice >> 3) as u32, ((slice & 7) as u32) << 5 | v, u),
                    2 | 3 => (u, slice as u32, v),
                    _ => (u, ((slice & 7) as u32) << 5 | v, (slice >> 3) as u32),
                };
                let flip = flags & F_FLIP != 0;
                let q = Quad([
                    pack_w0(UVec3::new(x, y, z), w, h, fc, flip),
                    key[0],
                    key[1],
                    key[2],
                ]);
                let quadrant = (x >= QUADRANT_CELLS as u32) as usize
                    | ((z >= QUADRANT_CELLS as u32) as usize) << 1;
                let class = if flags & F_WATER != 0 {
                    WATER_CLASS
                } else {
                    face as usize
                };
                buckets[4 * class + quadrant].push(q);
            },
        );
        start = end;
    }
    let total: usize = buckets.iter().map(Vec::len).sum();
    let mut quads = Vec::with_capacity(total);
    let mut ranges = [0u32; BUCKETS + 1];
    let mut boxes: [Option<([u16; 3], [u16; 3])>; 4] = [None; 4];
    for (b, v) in buckets.iter().enumerate() {
        quads.extend_from_slice(v);
        ranges[b + 1] = quads.len() as u32;
        let q = b % 4;
        for quad in v {
            let (lo, hi) = crate::meshlet::quad_box(*quad);
            let (lo, hi) = (lo.map(|c| c as u16), hi.map(|c| c as u16));
            boxes[q] = Some(match boxes[q] {
                None => (lo, hi),
                Some((a, bb)) => (
                    std::array::from_fn(|k| a[k].min(lo[k])),
                    std::array::from_fn(|k| bb[k].max(hi[k])),
                ),
            });
        }
    }
    // Opaque (face, quadrant) ranges, then each quadrant's water (drawn
    // opaque: see `MeshletClass::LodWater`).
    let mranges: Vec<MeshletRange> = (0..BUCKETS)
        .map(|b| {
            let water = b / 4 == WATER_CLASS;
            MeshletRange {
                quads: ranges[b]..ranges[b + 1],
                face: if water { FACE_ANY } else { (b / 4) as u8 },
                quadrant: (b % 4) as u8,
                class: if water {
                    MeshletClass::LodWater
                } else {
                    MeshletClass::Opaque
                },
            }
        })
        .collect();
    let meshlets = build_meshlets(&quads, &mranges);
    LodMesh {
        key: grid.key,
        ticket,
        quads,
        ranges,
        boxes,
        unit_faces,
        meshlets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod::sample::sample_tile;
    use crate::texture::Tex;
    use crate::worldgen::DEFAULT_SEED;
    use crate::worldgen::Generator;

    fn tile(level: u8, x: i32, z: i32) -> (LodGrid, LodMesh) {
        let g = Generator::new(DEFAULT_SEED);
        let c = crate::worldgen::spawn_column(&g);
        let k0 = LodKey::containing(level, c.x, c.y);
        let key = LodKey::new(level, k0.x + x, k0.z + z);
        let grid = sample_tile(&g, key, &[]);
        let m = mesh_tile(&grid, MeshOpts::default(), 1, &mut LodScratch::default());
        (grid, m)
    }

    #[test]
    fn ranges_partition_and_quadrants_hold() {
        for level in 1..=4 {
            let (_, m) = tile(level, 1, 0);
            assert_eq!(m.ranges[0], 0);
            assert_eq!(m.ranges[BUCKETS] as usize, m.quads.len());
            assert!(
                m.quads.len() > 100,
                "level {level}: {} quads",
                m.quads.len()
            );
            for c in 0..7 {
                for q in 0..4 {
                    for quad in &m.quads[m.range(c, q).start as usize..m.range(c, q).end as usize] {
                        let d = quad.unpack();
                        let (lo, hi) = crate::meshlet::quad_box(*quad);
                        // Never across a quadrant line.
                        for axis in [0, 2] {
                            let side = |v: u32| (v >= 16) as usize;
                            assert_eq!(side(lo[axis]), side(hi[axis] - 1), "{d:?}");
                        }
                        assert_eq!(side_q(lo), q, "{d:?}");
                        if c < 6 {
                            assert_eq!(d.face.index(), c);
                            assert_ne!(d.layer, Tex::Water as u32);
                        } else {
                            assert_eq!(d.layer, Tex::Water as u32);
                        }
                    }
                }
            }
            let merged = m.unit_faces as f64 / m.quads.len() as f64;
            assert!(merged > 1.5, "level {level}: merge ratio {merged:.2}");
        }
        fn side_q(lo: [u32; 3]) -> usize {
            (lo[0] >= 16) as usize | ((lo[2] >= 16) as usize) << 1
        }
    }

    /// Skirts: every non-water cell on a quadrant edge has side faces down
    /// to `min(h_a, h_b) − drop` toward the edge.
    #[test]
    fn skirts_on_every_quadrant_edge() {
        let (grid, m) = tile(2, 0, 1);
        let covered = |i: u32, j: u32, y: u32, face: Face| {
            m.quads.iter().any(|q| {
                let d = q.unpack();
                if d.face != face {
                    return false;
                }
                let (lo, hi) = crate::meshlet::quad_box(*q);
                (lo[0]..hi[0]).contains(&i)
                    && (lo[2]..hi[2]).contains(&j)
                    && (lo[1]..hi[1]).contains(&y)
            })
        };
        let mut checked = 0;
        for j in 0..32 {
            for (i, face) in [
                (0, Face::NegX),
                (15, Face::PosX),
                (16, Face::NegX),
                (31, Face::PosX),
            ] {
                let s = grid.at(i, j);
                let n = grid.at(i + face.normal()[0], j);
                if s.water_top > 0 {
                    continue;
                }
                let bottom = (s.h.min(n.h) as i32 - skirt_drop(2)).max(0);
                for y in [bottom, s.h as i32] {
                    assert!(
                        covered(i as u32, j as u32, y as u32, face),
                        "cell {i},{j} y {y} {face:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 50);
    }

    #[test]
    fn mesh_is_deterministic() {
        let (grid, m) = tile(1, -1, 2);
        let m2 = mesh_tile(&grid, MeshOpts::default(), 1, &mut LodScratch::default());
        assert_eq!(m.quads, m2.quads);
        assert_eq!(m.ranges, m2.ranges);
    }

    /// The synthetic light: water 14 at the surface and 1 less per block,
    /// leaves 14, air under a canopy 13, open air 15.
    #[test]
    fn lod_light_rules() {
        let s = LodSample {
            h: 40,
            soil: [Block::Sand; 4],
            body: Block::Stone,
            canopy: None,
            trunk: None,
            water_top: SEA_LEVEL as u8,
        };
        let t = LodSample {
            h: 70,
            soil: [Block::Grass, Block::Dirt, Block::Dirt, Block::Dirt],
            body: Block::Stone,
            canopy: Some((74, 77)),
            trunk: Some((71, 75)),
            water_top: 0,
        };
        let grid = LodGrid {
            key: LodKey::new(1, 0, 0),
            samples: (0..34 * 34)
                .map(|k| if k % 2 == 0 { s } else { t })
                .collect(),
        };
        let v = View { grid: &grid };
        assert_eq!(v.light(IVec3::new(-1, 63, -1)) >> 4, 14);
        assert_eq!(v.light(IVec3::new(-1, 60, -1)) >> 4, 11);
        assert_eq!(v.light(IVec3::new(-1, 64, -1)) >> 4, 15);
        assert_eq!(v.light(IVec3::new(0, 72, -1)) >> 4, 0, "log");
        assert_eq!(v.light(IVec3::new(0, 76, -1)) >> 4, 14, "leaves");
        assert_eq!(v.light(IVec3::new(0, 71, -1)), 0, "trunk is opaque");
        assert_eq!(v.light(IVec3::new(0, 100, -1)) >> 4, 15);
    }

    /// Brute force over random grids: with merging off, the mesher's unit
    /// faces are exactly the faces `lod_face_visible` shows between the
    /// cells' blocks (fast leaves, nothing behind water), plus the skirts
    /// toward quadrant edges.
    #[test]
    fn mesh_tile_faces_use_face_visible() {
        use rustc_hash::FxHashSet;
        let blocks = [Block::Grass, Block::Stone, Block::Sand, Block::Snow];
        for seed in 0..6u32 {
            let h = |k: u32| crate::noise::hash32(seed, k, 31);
            let samples: Vec<LodSample> = (0..34 * 34u32)
                .map(|k| {
                    let r = h(k);
                    let ht = 20 + (r % 8) as u8;
                    let water = r >> 8 & 3 == 0;
                    LodSample {
                        h: ht,
                        soil: [
                            blocks[(r >> 12) as usize % 4],
                            Block::Dirt,
                            Block::Dirt,
                            Block::Dirt,
                        ],
                        body: Block::Stone,
                        canopy: (r >> 16 & 7 == 0 && !water).then_some((ht + 2, ht + 4)),
                        trunk: (r >> 16 & 7 == 0 && !water).then_some((ht + 1, ht + 2)),
                        water_top: if water { 30 } else { 0 },
                    }
                })
                .collect();
            let grid = LodGrid {
                key: LodKey::new(1, seed as i32, 0),
                samples,
            };
            let opts = MeshOpts {
                greedy: false,
                ..MeshOpts::default()
            };
            let m = mesh_tile(&grid, opts, 1, &mut LodScratch::default());
            let got: FxHashSet<(UVec3, u8)> = m
                .quads
                .iter()
                .map(|q| {
                    let d = q.unpack();
                    assert_eq!((d.w, d.h), (1, 1));
                    (d.pos, d.face as u8)
                })
                .collect();
            assert_eq!(got.len(), m.quads.len(), "no duplicate faces");
            let fast = MeshOpts {
                fancy_leaves: false,
                ..opts
            };
            let mut want = FxHashSet::default();
            for j in 0..32 {
                for i in 0..32 {
                    let s = grid.at(i, j);
                    for y in 0..40 {
                        let b = s.block(y);
                        for face in Face::ALL {
                            let n = IVec3::from(face.normal());
                            let nb = if y + n.y < 0 {
                                Block::Stone
                            } else {
                                grid.at(i + n.x, j + n.z).block(y + n.y)
                            };
                            let mut vis = lod_face_visible(b, nb, fast);
                            if n.y == 0 && b != Block::Water && b != Block::Air {
                                let along = if n.x != 0 { i } else { j };
                                let edge = if n.x + n.z > 0 {
                                    (along + 1) % 16 == 0
                                } else {
                                    along % 16 == 0
                                };
                                let ns = grid.at(i + n.x, j + n.z);
                                let bottom = (s.h.min(ns.h) as i32 - skirt_drop(1)).max(0);
                                vis |= edge && y >= bottom;
                            }
                            if vis && b.texture(face).is_some() {
                                want.insert((UVec3::new(i as u32, y as u32, j as u32), face as u8));
                            }
                        }
                    }
                }
            }
            let missing: Vec<_> = want.difference(&got).take(5).collect();
            let extra: Vec<_> = got.difference(&want).take(5).collect();
            assert!(
                missing.is_empty() && extra.is_empty(),
                "seed {seed}: missing {missing:?} extra {extra:?}"
            );
        }
    }

    /// The skirts reach below the real terrain beside every quadrant edge:
    /// for every block column within one block of an edge line, its full
    /// detail height is at or above the skirt bottom of the two cells
    /// beside it (so no gap opens toward a finer neighbour).
    #[test]
    fn skirt_depth_covers_terrain() {
        use crate::worldgen::terrain::sample_column;
        let mut worst = i32::MIN;
        for seed in [DEFAULT_SEED, 1, 2] {
            let g = Generator::new(seed);
            for (name, pose) in crate::worldgen::named_poses(&g) {
                if !matches!(name, "mountain" | "snowy" | "coast") {
                    continue;
                }
                for level in 1..=4u8 {
                    let key = LodKey::containing(level, pose.pos.x as i32, pose.pos.z as i32);
                    let grid = sample_tile(&g, key, &[]);
                    let cell = key.cell();
                    for line in [0, 16, 32] {
                        for c in 0..32 {
                            for axis in 0..2 {
                                // Cells a (before the line) and b (after).
                                let (a, b) = if axis == 0 {
                                    (grid.at(line - 1, c), grid.at(line, c))
                                } else {
                                    (grid.at(c, line - 1), grid.at(c, line))
                                };
                                let bottom = a.h.min(b.h) as i32 - skirt_drop(level);
                                for k in 0..cell {
                                    for off in [-1, 0] {
                                        let along = key.origin() + glam::IVec2::splat(c * cell + k);
                                        let across =
                                            key.origin() + glam::IVec2::splat(line * cell + off);
                                        let (x, z) = if axis == 0 {
                                            (across.x, along.y)
                                        } else {
                                            (along.x, across.y)
                                        };
                                        let h = sample_column(&g, x, z).h;
                                        worst = worst.max(bottom - h);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("skirt margin: worst {worst} (≤ 0 needed)");
        assert!(
            worst <= 0,
            "skirts end {worst} blocks above the terrain somewhere"
        );
    }

    /// A glowstone build (a summary's body) keeps its glow at LOD distance:
    /// its faces carry its emission as block light and the emissive flag;
    /// the ground's don't.
    #[test]
    fn emitter_faces_are_lit_and_emissive() {
        let ground = LodSample {
            h: 40,
            soil: [Block::Grass, Block::Dirt, Block::Dirt, Block::Dirt],
            body: Block::Stone,
            canopy: None,
            trunk: None,
            water_top: 0,
        };
        let tower = LodSample {
            h: 90,
            soil: [Block::Glowstone; 4],
            body: Block::Glowstone,
            ..ground
        };
        let grid = LodGrid {
            key: LodKey::new(1, 0, 0),
            samples: (0..34 * 34)
                .map(|k| if k == 5 + 5 * 34 { tower } else { ground })
                .collect(),
        };
        let m = mesh_tile(&grid, MeshOpts::default(), 1, &mut LodScratch::default());
        let (mut glow, mut plain) = (0, 0);
        for q in &m.quads {
            let d = q.unpack();
            if d.layer == Tex::Glowstone as u32 {
                assert!(d.emissive && d.block.iter().all(|&b| b == 60), "{d:?}");
                glow += 1;
            } else {
                assert!(!d.emissive && d.block == [0; 4], "{d:?}");
                plain += 1;
            }
        }
        assert!(glow >= 5 && plain > 0, "{glow} {plain}");
    }

    /// Quad composition of LOD tiles (measurement; run with --ignored
    /// --nocapture).
    #[test]
    #[ignore]
    fn lod_quad_breakdown() {
        let g = Generator::new(DEFAULT_SEED);
        let c = crate::worldgen::spawn_column(&g);
        for level in 1..=4u8 {
            let mut by_face = [0usize; 7];
            let mut unit = 0;
            let mut skirt_units = 0usize;
            let mut sizes = [0usize; 4];
            for dx in -2..=2 {
                let k0 = LodKey::containing(level, c.x, c.y);
                let key = LodKey::new(level, k0.x + dx + 6, k0.z + 3);
                let grid = sample_tile(&g, key, &[]);
                let m = mesh_tile(&grid, MeshOpts::default(), 1, &mut LodScratch::default());
                unit += m.unit_faces as usize;
                for (cl, n) in by_face.iter_mut().enumerate() {
                    for q in 0..4 {
                        *n += m.range(cl, q).len();
                    }
                }
                for q in &m.quads {
                    let d = q.unpack();
                    let a = (d.w * d.h) as usize;
                    sizes[match a {
                        1 => 0,
                        2..=4 => 1,
                        5..=16 => 2,
                        _ => 3,
                    }] += 1;
                }
                // Unit side faces on quadrant edges below the neighbour's top.
                for j in 0..32 {
                    for (i, n) in [(0, -1), (15, 16), (16, 15), (31, 32)] {
                        let (a, b) = (grid.at(i, j), grid.at(n, j));
                        let bottom = (a.h.min(b.h) as i32 - skirt_drop(level)).max(0);
                        skirt_units += (b.h as i32 - bottom)
                            .max(0)
                            .min(a.h as i32 - bottom + 1)
                            .max(0) as usize;
                    }
                }
            }
            let total: usize = by_face.iter().sum();
            eprintln!(
                "L{level}: {} quads/tile, units {} (ratio {:.2}), +X {} -X {} +Y {} -Y {} +Z {} -Z {} water {}, sizes 1:{} 2-4:{} 5-16:{} >16:{}, skirt units ~{} (x-edges only)",
                total / 5,
                unit / 5,
                unit as f64 / total as f64,
                by_face[0] / 5,
                by_face[1] / 5,
                by_face[2] / 5,
                by_face[3] / 5,
                by_face[4] / 5,
                by_face[5] / 5,
                by_face[6] / 5,
                sizes[0] / 5,
                sizes[1] / 5,
                sizes[2] / 5,
                sizes[3] / 5,
                skirt_units / 5
            );
        }
    }
}
