//! Deterministic, infinite world generation.
//!
//! Everything is a pure function of the `u64` world seed and a column
//! position, so columns generate on any worker thread in any order and the
//! same world comes out every time (`docs/design/phase3-streaming.md` §7).
//! A column is generated as a whole (all [`COLUMN_CHUNKS`] chunks) from one
//! [`ColumnData`] of 2D fields.
//!
//! Per chunk: terrain fill, then caves, then water, then trees. Chunks above
//! everything are uniform air without touching a voxel.

pub mod caves;
pub mod terrain;
pub mod trees;

use std::sync::Arc;

use glam::{DVec3, IVec2, IVec3, UVec3};

use crate::block::Block;
use crate::camera::CamPose;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk, ColumnPos, dense_filled, local_index};
use crate::lod::LodKey;
use crate::lod::sample::{LodGrid, Overrides};
use crate::noise::{Layer, layer_seed};
use crate::parallel::par_map;
use crate::world::{COLUMN_CHUNKS, World};
use caves::{CAVE_MIN_Y, CaveScratch, carve_chunk, cave_at};
use terrain::{Biome, ColumnData, ColumnInfo, SEA_LEVEL, SNOW_LINE, column_block, sample_column};
use trees::place_trees;

pub const DEFAULT_SEED: u64 = 0x5EED_0003;

/// Version of the terrain this generator produces from a seed. Saved worlds
/// store only edited columns and regenerate the rest, so a world saved by
/// one version is refused by another: its unmodified columns would come
/// out different and leave seams against the stored ones. **Bump it with
/// every change to generated blocks**; `generator_version_is_pinned`
/// fails until you do (and records the new hash).
pub const GENERATOR_VERSION: u32 = 1;

/// A world generator: the world seed and the per-layer seeds derived from it.
/// Cheap to share (`Arc`) across workers.
pub struct Generator {
    layers: [u32; 16],
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        let mut layers = [0; 16];
        for l in Layer::ALL {
            layers[l as usize] = layer_seed(seed, l);
        }
        Self { layers }
    }

    /// The `hash32` seed of one noise layer.
    pub fn seed(&self, l: Layer) -> u32 {
        self.layers[l as usize]
    }
}

/// Reused per-worker buffers for generation.
#[derive(Default)]
pub struct GenScratch {
    caves: CaveScratch,
    voxels: Vec<(IVec3, Block)>,
}

/// A generated column: its chunks from y 0 up.
pub struct GeneratedColumn {
    pub chunks: [Arc<Chunk>; COLUMN_CHUNKS],
}

/// Something that turns a column position into chunks. The streamer only
/// knows this trait, so tests can inject cheap fake worlds.
pub trait ColumnSource: Send + Sync {
    fn generate_column(&self, col: ColumnPos, s: &mut GenScratch) -> GeneratedColumn;

    /// Whether [`Self::lod_grid`] samples far-terrain tiles (fakes don't,
    /// which turns LOD off for them).
    fn has_lod(&self) -> bool {
        false
    }

    /// Samples a far-terrain LOD tile, with summaries replacing modified
    /// columns; `None` without an LOD sampler.
    fn lod_grid(&self, key: LodKey, overrides: &Overrides) -> Option<LodGrid> {
        let _ = (key, overrides);
        None
    }
}

impl ColumnSource for Generator {
    fn generate_column(&self, col: ColumnPos, s: &mut GenScratch) -> GeneratedColumn {
        generate_column_with(self, col, s)
    }

    fn has_lod(&self) -> bool {
        true
    }

    fn lod_grid(&self, key: LodKey, overrides: &Overrides) -> Option<LodGrid> {
        Some(crate::lod::sample::sample_tile(self, key, overrides))
    }
}

/// Generates all chunks of one column.
pub fn generate_column_with(g: &Generator, col: ColumnPos, s: &mut GenScratch) -> GeneratedColumn {
    let data = ColumnData::new(g, col);
    let chunks = std::array::from_fn(|cy| Arc::new(generate_chunk(g, col, cy as i32, &data, s)));
    GeneratedColumn { chunks }
}

/// One chunk of a column, with the early-outs for chunks that are all air.
fn generate_chunk(
    g: &Generator,
    col: ColumnPos,
    cy: i32,
    data: &ColumnData,
    s: &mut GenScratch,
) -> Chunk {
    let y0 = cy * CHUNK_SIZE;
    let y1 = y0 + CHUNK_SIZE - 1;
    // Above every surface, tree crown (≤ 8 above its surface) and the sea.
    if y0 > (data.max_h_margin + 8).max(SEA_LEVEL) {
        return Chunk::uniform(Block::Air);
    }
    // Below every surface's soil and below any cave.
    if y1 < data.min_h - 4 && y1 < CAVE_MIN_Y {
        return Chunk::uniform(Block::Stone);
    }
    generate_chunk_dense(g, col, cy, data, s)
}

/// The full per-voxel path: terrain, caves, water, trees.
fn generate_chunk_dense(
    g: &Generator,
    col: ColumnPos,
    cy: i32,
    data: &ColumnData,
    s: &mut GenScratch,
) -> Chunk {
    let o = col.origin();
    let origin = IVec3::new(o.x, cy * CHUNK_SIZE, o.y);
    let n = CHUNK_SIZE;
    let mut blocks = dense_filled(Block::Air);
    for z in 0..n {
        for x in 0..n {
            let c = data.at(origin.x + x, origin.z + z);
            for y in 0..n {
                let b = column_block(origin.y + y, c);
                if b != Block::Air {
                    blocks[local_index(UVec3::new(x as u32, y as u32, z as u32))] = b;
                }
            }
        }
    }
    carve_chunk(g, origin, data, &mut blocks, &mut s.caves);
    fill_water(origin, data, &mut blocks);
    place_trees(g, origin, data, &mut blocks, &mut s.voxels);
    Chunk::from_dense(blocks)
}

/// Water fills `h < y ≤ SEA_LEVEL`. Cave air is always at or below a
/// column's surface, so it is never flooded (a flood fill wouldn't be a pure
/// per-chunk function).
fn fill_water(origin: IVec3, data: &ColumnData, blocks: &mut [Block; CHUNK_VOLUME]) {
    let n = CHUNK_SIZE;
    if origin.y > SEA_LEVEL {
        return;
    }
    for z in 0..n {
        for x in 0..n {
            let h = data.at(origin.x + x, origin.z + z).h;
            let lo = (h + 1 - origin.y).max(0);
            let hi = (SEA_LEVEL - origin.y).min(n - 1);
            for y in lo..=hi {
                blocks[local_index(UVec3::new(x as u32, y as u32, z as u32))] = Block::Water;
            }
        }
    }
}

/// Spiral search, in steps of `step` blocks out to `max_r`, for the first
/// block column around `origin` satisfying `pred(info, x, z)`. Pure and
/// deterministic: rings are walked in a fixed order.
pub fn find_column_step(
    g: &Generator,
    origin: IVec2,
    step: i32,
    pred: impl Fn(&ColumnInfo, i32, i32) -> bool,
    max_r: i32,
) -> Option<IVec2> {
    let test = |p: IVec2| pred(&sample_column(g, p.x, p.y), p.x, p.y).then_some(p);
    if let Some(p) = test(origin) {
        return Some(p);
    }
    for ring in 1..=max_r / step {
        let r = ring * step;
        for i in -ring..ring {
            let d = i * step;
            // Top, right, bottom and left edges, each excluding its end corner.
            for off in [
                IVec2::new(d, -r),
                IVec2::new(r, d),
                IVec2::new(-d, r),
                IVec2::new(-r, -d),
            ] {
                if let Some(p) = test(origin + off) {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// [`find_column_step`] with the 8-block step used for spawn.
pub fn find_column(
    g: &Generator,
    origin: IVec2,
    pred: impl Fn(&ColumnInfo, i32, i32) -> bool,
    max_r: i32,
) -> Option<IVec2> {
    find_column_step(g, origin, 8, pred, max_r)
}

/// Whether a tree trunk stands within `r` blocks (Chebyshev) of (x, z).
fn tree_near(g: &Generator, p: IVec2, r: i32) -> bool {
    let lo = (p - IVec2::splat(r)).div_euclid(IVec2::splat(5));
    let hi = (p + IVec2::splat(r)).div_euclid(IVec2::splat(5));
    (lo.y..=hi.y).any(|cz| {
        (lo.x..=hi.x).any(|cx| {
            let cand = trees::candidate(g, IVec2::new(cx, cz));
            let t = cand.trunk;
            (t - p).abs().max_element() <= r && trees::grows(g, &cand, &sample_column(g, t.x, t.y))
        })
    })
}

/// A flat grass column on land near `origin` with no tree right there.
fn land_column(g: &Generator, origin: IVec2) -> IVec2 {
    let flat = |c: &ColumnInfo, _: i32, _: i32| {
        matches!(c.biome, Biome::Plains | Biome::Forest) && c.h > SEA_LEVEL + 2 && c.slope <= 1
    };
    let p = find_column(g, origin, flat, 16_384).unwrap_or(origin);
    // Step to the nearest column within 6 blocks clear of trees.
    let mut near: Vec<IVec2> = (-6..=6)
        .flat_map(|z| (-6..=6).map(move |x| IVec2::new(x, z)))
        .filter(|d| d.length_squared() <= 36)
        .collect();
    near.sort_by_key(|d| (d.length_squared(), d.y, d.x));
    near.into_iter()
        .map(|d| p + d)
        .find(|&q| !tree_near(g, q, 3))
        .unwrap_or(p)
}

/// The spawn column: the first flat plains or forest column found from the
/// origin, nudged clear of trees.
pub fn spawn_column(g: &Generator) -> IVec2 {
    land_column(g, IVec2::ZERO)
}

/// A camera `dist` blocks west of `target` (looking +X), high enough to clear
/// the terrain in between, aimed at the target's surface.
fn overlook(g: &Generator, target: IVec2, dist: i32) -> CamPose {
    let h = sample_column(g, target.x, target.y).h;
    let clear = (0..dist)
        .step_by(4)
        .map(|d| sample_column(g, target.x - dist + d, target.y).h)
        .max()
        .unwrap_or(h);
    let y = (clear + 12).max(h + 6);
    let pitch = -((y - h) as f32).atan2(dist as f32).to_degrees();
    pose(
        (target.x - dist) as f64 + 0.5,
        y as f64,
        target.y as f64 + 0.5,
        0.0,
        pitch,
    )
}

fn pose(x: f64, y: f64, z: f64, yaw_deg: f32, pitch_deg: f32) -> CamPose {
    CamPose {
        pos: DVec3::new(x, y, z),
        yaw_deg,
        pitch_deg,
    }
}

/// Camera above the spawn column, looking out over the land. Phase 4 puts
/// the player at `h + 1` here.
pub fn spawn_pose(g: &Generator) -> CamPose {
    let p = spawn_column(g);
    let h = sample_column(g, p.x, p.y).h;
    pose(
        p.x as f64 + 0.5,
        (h + 24) as f64,
        p.y as f64 + 0.5,
        45.0,
        -15.0,
    )
}

/// Where the player starts: feet on top of the spawn column's surface
/// (from the point sampler, so it is known before the column loads), and
/// that surface height. The sim re-places the feet on the loaded column's
/// highest solid block (a tree or an edit may stand there).
pub fn spawn_feet(g: &Generator) -> (DVec3, i32) {
    let p = spawn_column(g);
    let h = sample_column(g, p.x, p.y).h;
    (
        DVec3::new(p.x as f64 + 0.5, (h + 1) as f64, p.y as f64 + 0.5),
        h,
    )
}

/// Columns per side of the static `big` region.
pub const BIG_REGION_COLUMNS: i32 = 16;

/// The columns of the static region: 16×16 centred on the spawn column.
pub fn big_region_columns(g: &Generator) -> Vec<ColumnPos> {
    let c = spawn_column(g);
    let centre = ColumnPos::of_block(c.x, c.y);
    let half = BIG_REGION_COLUMNS / 2;
    let mut cols = Vec::new();
    for dz in -half..half {
        for dx in -half..half {
            cols.push(ColumnPos(centre.0 + IVec2::new(dx, dz)));
        }
    }
    cols
}

/// The static 16×16-column region (2,048 chunks, 512×256×512 blocks) around
/// spawn, generated in parallel. Used by `--scene big` and the static bench.
pub fn big_region(g: &Generator) -> World {
    big_region_timed(g).0
}

/// [`big_region`] plus the time each column took to generate (on its
/// thread, so it includes contention from the others: a pessimistic
/// per-column cost).
pub fn big_region_timed(g: &Generator) -> (World, Vec<std::time::Duration>) {
    let cols = big_region_columns(g);
    let generated = par_map(&cols, |&c| {
        let t = std::time::Instant::now();
        let gc = generate_column_with(g, c, &mut GenScratch::default());
        (gc, t.elapsed())
    });
    let mut world = World::new();
    world.reserve(cols.len() * COLUMN_CHUNKS);
    let mut times = Vec::with_capacity(cols.len());
    for (col, (gc, t)) in cols.into_iter().zip(generated) {
        times.push(t);
        for (cy, chunk) in gc.chunks.into_iter().enumerate() {
            world.insert_chunk_arc(col.chunk(cy as i32), chunk);
        }
    }
    (world, times)
}

/// A cave voxel near `origin`: the first column (spiral) with a carved
/// pocket at least 3 blocks tall more than 12 blocks below its surface.
fn find_cave(g: &Generator, origin: IVec2) -> Option<DVec3> {
    let pocket = |c: &ColumnInfo, x: i32, z: i32| {
        let carved = |y| cave_at(g, x, y, z, c);
        (CAVE_MIN_Y + 1..=c.h - 12)
            .rev()
            .find(|&y| carved(y - 1) && carved(y) && carved(y + 1))
    };
    let p = find_column_step(g, origin, 4, |c, x, z| pocket(c, x, z).is_some(), 200)?;
    let y = pocket(&sample_column(g, p.x, p.y), p.x, p.y)?;
    Some(DVec3::new(
        p.x as f64 + 0.5,
        y as f64 + 0.6,
        p.y as f64 + 0.5,
    ))
}

/// Fixed views for `--bench` and the screenshot checks: spawn, horizon
/// (6 blocks above ground), straight down from high up, and inside a cave.
pub fn bench_cameras(g: &Generator) -> Vec<(&'static str, CamPose)> {
    let p = spawn_column(g);
    let h = sample_column(g, p.x, p.y).h as f64;
    let (x, z) = (p.x as f64 + 0.5, p.y as f64 + 0.5);
    let mut v = vec![
        ("spawn", spawn_pose(g)),
        ("horizon", pose(x, h + 6.0, z, 45.0, -5.0)),
        ("down", pose(x, 250.0, z, 0.0, -89.0)),
    ];
    if let Some(c) = find_cave(g, p) {
        v.push(("cave", pose(c.x, c.y, c.z, 0.0, 0.0)));
    } else {
        log::warn!("no cave found near spawn for the bench camera");
    }
    // Dense trees inside the static region: the cutout (fancy leaves) cost.
    if let Some(t) = find_column_step(g, p, 8, |c, _, _| c.tree_prob > 100, 160) {
        let y = sample_column(g, t.x, t.y).h as f64 + 14.0;
        v.push((
            "forest",
            pose(t.x as f64 - 14.0, y, t.y as f64 + 0.5, 0.0, -32.0),
        ));
    } else {
        log::warn!("no forest found near spawn for the bench camera");
    }
    // Open water filling the view: the water fragment path (shore alpha,
    // sky reflection, glow) the other cameras barely show.
    if let Some(w) = find_column_step(g, p, 8, |c, _, _| c.h < SEA_LEVEL - 6, 200) {
        v.push((
            "ocean_down",
            pose(
                w.x as f64 + 0.5,
                SEA_LEVEL as f64 + 14.0,
                w.y as f64 + 0.5,
                0.0,
                -60.0,
            ),
        ));
    } else {
        log::warn!("no open water found near spawn for the bench camera");
    }
    v
}

/// Named `--cam` poses showing each feature, for `--poses` and the visual
/// checks. Searches are coarse (16-block steps) so this takes about a second.
pub fn named_poses(g: &Generator) -> Vec<(&'static str, CamPose)> {
    const R: i32 = 6_000;
    let find = |pred: &dyn Fn(&ColumnInfo, i32, i32) -> bool| {
        find_column_step(g, IVec2::ZERO, 16, pred, R)
    };
    let mut out = vec![("spawn", spawn_pose(g))];
    // Camera height clear of the terrain under it.
    let above =
        |x: i32, z: i32, min_y: i32, lift: i32| (sample_column(g, x, z).h + lift).max(min_y) as f64;

    if let Some(p) = find(&|c, x, z| {
        c.biome == Biome::Beach && sample_column(g, x + 24, z).biome == Biome::Ocean
    }) {
        let cx = p.x - 16;
        let y = above(cx, p.y, SEA_LEVEL + 10, 10);
        out.push((
            "coast",
            pose(cx as f64 + 0.5, y, p.y as f64 + 0.5, 0.0, -25.0),
        ));
    }
    for (name, biome, min_h) in [
        ("mountain", Biome::Mountains, 140),
        ("snowy", Biome::SnowyPeaks, SNOW_LINE + 10),
    ] {
        if let Some(p) = find(&|c, _, _| c.biome == biome && c.h >= min_h) {
            out.push((name, overlook(g, p, 120)));
        }
    }
    if let Some(p) = find(&|c, _, _| c.biome == Biome::Desert && c.slope <= 2) {
        let y = above(p.x, p.y, 0, 22);
        out.push((
            "desert",
            pose(p.x as f64 + 0.5, y, p.y as f64 + 0.5, 45.0, -22.0),
        ));
    }
    if let Some(p) = find(&|c, _, _| c.biome == Biome::Forest && c.tree_prob > 100) {
        // Look along a chunk border (x ≡ 0 mod 32) so trees crossing it show.
        let bx = (p.x >> 5) << 5;
        let y = above(bx, p.y, 0, 16);
        out.push((
            "forest",
            pose(bx as f64 - 14.0, y, p.y as f64 + 0.5, 0.0, -32.0),
        ));
    }
    if let Some(c) = find_cave(g, spawn_column(g)) {
        out.push(("cave", pose(c.x, c.y, c.z, 0.0, 0.0)));
    }
    if let Some(p) = find(&|c, _, _| c.biome == Biome::Ocean && c.h <= SEA_LEVEL - 10) {
        // 2 blocks below the water surface (y 64 at the top of the sea).
        let y = (SEA_LEVEL + 1 - 2) as f64;
        out.push((
            "underwater",
            pose(p.x as f64 + 0.5, y, p.y as f64 + 0.5, 0.0, 30.0),
        ));
    }
    for (name, origin) in [
        ("far_pos", IVec2::new(1_000_000, 1_000_000)),
        ("far_neg", IVec2::new(-1_000_000, -1_000_000)),
    ] {
        let p = land_column(g, origin);
        let h = sample_column(g, p.x, p.y).h;
        out.push((
            name,
            pose(
                p.x as f64 + 0.5,
                (h + 24) as f64,
                p.y as f64 + 0.5,
                45.0,
                -15.0,
            ),
        ));
    }
    out
}

/// The exact Phase 1 48×24×48 test scene (rolling hills with a sandy pond),
/// written into chunks. Used to check rendering didn't change.
pub fn phase1_scene() -> World {
    let mut world = World::new();
    for x in 0..48 {
        for z in 0..48 {
            let (fx, fz) = (x as f32, z as f32);
            let h = 8.0
                + 3.0 * (fx * 0.15).sin()
                + 2.5 * (fz * 0.11).cos()
                + 1.5 * ((fx + fz) * 0.23).sin();
            let h = h as i32;
            for y in 0..=h {
                let block = if y == h {
                    if h <= 6 { Block::Sand } else { Block::Grass }
                } else if y > h - 3 {
                    if h <= 6 { Block::Sand } else { Block::Dirt }
                } else {
                    Block::Stone
                };
                world.set_block_or_load(IVec3::new(x, y, z), block);
            }
        }
    }
    world
}

/// Camera pose for the Phase 1 scene (unchanged from Phase 1).
pub fn phase1_pose() -> CamPose {
    pose(-6.0, 20.0, -6.0, 45.0, -25.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::ChunkPos;

    fn chunk_eq(a: &Chunk, b: &Chunk) -> bool {
        a.uniform_block() == b.uniform_block()
            && a.as_dense().map(|d| &d[..]) == b.as_dense().map(|d| &d[..])
    }

    /// FNV-1a over every block of 6 fixed columns (spawn, sea, mountain
    /// side, negative and far coordinates) plus, per seed, the column of
    /// every named pose and its diagonal neighbour (coast, mountain ridge,
    /// snowy, desert, forest trees, caves, underwater, ±1,000,000), for
    /// three seeds: a change confined to one biome or feature still shows.
    fn terrain_hash() -> u64 {
        let mut s = GenScratch::default();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for seed in [DEFAULT_SEED, 1, 0xDEAD_BEEF_CAFE] {
            let g = Generator::new(seed);
            let mut cols: Vec<ColumnPos> = [
                (0, 0),
                (-5, 5),
                (7, -3),
                (-40, -40),
                (31, 64),
                (30_000, -30_000),
            ]
            .into_iter()
            .map(|(x, z)| ColumnPos::new(x, z))
            .collect();
            for (_, pose) in named_poses(&g) {
                let p = pose.pos.floor().as_ivec3();
                let c = ColumnPos::of_block(p.x, p.z);
                cols.extend([c, ColumnPos(c.0 + IVec2::ONE)]);
            }
            for col in cols {
                for c in generate_column_with(&g, col, &mut s).chunks {
                    for i in 0..CHUNK_VOLUME {
                        h = (h ^ c.get_index(i) as u64).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
        }
        h
    }

    /// Saved worlds depend on unmodified columns regenerating exactly:
    /// any change to generated terrain must bump [`GENERATOR_VERSION`].
    #[test]
    fn generator_version_is_pinned() {
        let h = terrain_hash();
        assert_eq!(
            (GENERATOR_VERSION, h),
            // Version 1's terrain over the wider sample set (the generator
            // itself is unchanged since the 6-column hash 0x4f77_3339_4247_f38a).
            (1, 0x0a8a_6f23_0841_9937),
            "generated terrain changed: bump GENERATOR_VERSION and record the new hash ({h:#x})"
        );
    }

    #[test]
    fn columns_are_deterministic_across_threads() {
        let g = Generator::new(DEFAULT_SEED);
        let cols: Vec<ColumnPos> = (0..6)
            .map(|i| ColumnPos::new(i * 5 - 9, 3 - i * 4))
            .collect();
        let seq: Vec<_> = cols
            .iter()
            .map(|&c| generate_column_with(&g, c, &mut GenScratch::default()))
            .collect();
        let par = par_map(&cols, |&c| {
            generate_column_with(&g, c, &mut GenScratch::default())
        });
        for (a, b) in seq.iter().zip(&par) {
            for (x, y) in a.chunks.iter().zip(&b.chunks) {
                assert!(chunk_eq(x, y));
            }
        }
        // A different seed gives a different world.
        let other = Generator::new(DEFAULT_SEED + 1);
        let differs = cols.iter().zip(&seq).any(|(&c, a)| {
            let b = generate_column_with(&other, c, &mut GenScratch::default());
            a.chunks.iter().zip(&b.chunks).any(|(x, y)| !chunk_eq(x, y))
        });
        assert!(differs);
    }

    #[test]
    fn water_only_above_the_surface_up_to_sea_level() {
        let g = Generator::new(DEFAULT_SEED);
        let p = find_column(&g, IVec2::ZERO, |c, _, _| c.biome == Biome::Ocean, 8192).unwrap();
        let col = ColumnPos::of_block(p.x, p.y);
        let data = ColumnData::new(&g, col);
        let gc = generate_column_with(&g, col, &mut GenScratch::default());
        let mut water = 0;
        for (cy, chunk) in gc.chunks.iter().enumerate() {
            let o = col.chunk(cy as i32).origin();
            for z in 0..32 {
                for x in 0..32 {
                    let c = data.at(o.x + x, o.z + z);
                    for y in 0..32 {
                        let b = chunk.get(UVec3::new(x as u32, y as u32, z as u32));
                        let wy = o.y + y;
                        if b == Block::Water {
                            water += 1;
                            assert!(wy > c.h && wy <= SEA_LEVEL, "water at {wy}, h {}", c.h);
                        } else if wy > c.h && wy <= SEA_LEVEL {
                            // Only tree parts may stand there (never on water).
                            panic!("{b:?} where water belongs at y {wy}");
                        }
                    }
                }
            }
        }
        assert!(water > 0);
    }

    /// The early-outs produce exactly what the voxel path would.
    #[test]
    fn early_outs_match_the_dense_path() {
        let g = Generator::new(DEFAULT_SEED);
        let mut s = GenScratch::default();
        let mut early = 0;
        for col in [
            ColumnPos::new(0, 0),
            ColumnPos::new(-7, 12),
            ColumnPos::new(30, -2),
        ] {
            let data = ColumnData::new(&g, col);
            for cy in 0..COLUMN_CHUNKS as i32 {
                let a = generate_chunk(&g, col, cy, &data, &mut s);
                let b = generate_chunk_dense(&g, col, cy, &data, &mut s);
                assert!(chunk_eq(&a, &b), "{col:?} cy {cy}");
                early += (a.uniform_block() == Some(Block::Air)) as u32;
            }
        }
        assert!(early > 0);
    }

    #[test]
    fn spawn_is_on_land() {
        let g = Generator::new(DEFAULT_SEED);
        let p = spawn_column(&g);
        let c = sample_column(&g, p.x, p.y);
        assert!(
            matches!(c.biome, Biome::Plains | Biome::Forest),
            "{:?}",
            c.biome
        );
        assert!(c.h > SEA_LEVEL + 2);
        let pose = spawn_pose(&g);
        assert!(pose.pos.y > c.h as f64 + 10.0);
        let _ = ChunkPos::new(0, 0, 0);
    }

    #[test]
    fn named_poses_cover_every_feature() {
        let g = Generator::new(DEFAULT_SEED);
        let names: Vec<&str> = named_poses(&g).iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            [
                "spawn",
                "coast",
                "mountain",
                "snowy",
                "desert",
                "forest",
                "cave",
                "underwater",
                "far_pos",
                "far_neg"
            ]
        );
    }
}
