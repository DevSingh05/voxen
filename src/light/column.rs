//! A column's light, computed on a worker from the 3×3 columns around it.
//!
//! **The light of column C is a pure function of the blocks of C and its 8
//! neighbours** (`docs/design/phase5a-lighting.md` §5.1): every step costs at
//! least 1 except sky light's free fall, which only happens inside the
//! sky-exposed set (computed per vertical line, exactly), so any light ≥ 1 in
//! C comes from a source within 14 blocks along a path that stays within 14
//! blocks. A 15-block margin therefore holds every source and every optimal
//! path: filling a window of C plus 15 blocks (cells outside are opaque)
//! gives C's exact light. The job writes only C's light, so results are
//! deterministic and independent of load order, with no locks or writes into
//! neighbours.
//!
//! The window is 64×256×64 cells: C's 32×32 at x, z ∈ [16, 48), the 15-block
//! margin on each side, and one sentinel ring at 0 and 63 that is opaque, so
//! neighbour lookups need no x/z bounds checks. Cell id =
//! `x | z << 6 | y << 12` (20 bits).

use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustc_hash::FxHashSet;

use super::propagate::{LevelQueue, LightGrid, propagate_add};
use super::{ChunkLight, MAX_LEVEL, Nibbles};
use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, CHUNK_VOLUME, Chunk, ColumnPos};
use crate::parallel::par_map;
use crate::world::{COLUMN_CHUNKS, World};

/// Window side (x and z), sentinels included.
const W: usize = 64;
/// Window x (and z) of C's local 0: the margin plus the sentinel.
const ORIGIN: usize = super::LIGHT_MARGIN as usize + 1;
const LAYER: usize = W * W;
const HEIGHT: usize = COLUMN_CHUNKS * CHUNK_SIZE as usize;
const CELLS: usize = LAYER * HEIGHT;

/// The 256-entry `Block → light_opacity` table used while gathering.
const OPACITY: [u8; 256] = {
    let mut t = [MAX_LEVEL; 256];
    let mut i = 0;
    while i < Block::ALL.len() {
        t[i] = Block::ALL[i].light_opacity();
        i += 1;
    }
    t
};

/// Everything a light job reads: the blocks of the 3×3 columns around
/// `col`, captured on the main thread (72 `Arc` clones).
pub struct LightJob {
    pub col: ColumnPos,
    /// `World::epoch` at capture.
    pub epoch: u64,
    /// The column's `load_epoch` at capture (staleness).
    pub load_epoch: u64,
    /// `[(dz + 1) * 3 + (dx + 1)][cy]`: each column's chunks bottom-up.
    /// `None` = missing (static scenes only), read as air.
    pub chunks: Box<[[Option<Arc<Chunk>>; COLUMN_CHUNKS]; 9]>,
}

impl LightJob {
    /// Captures the 3×3 columns around `col` from `world` (missing chunks
    /// stay `None`).
    pub fn capture(world: &World, col: ColumnPos, load_epoch: u64) -> Self {
        let mut chunks: Box<[[Option<Arc<Chunk>>; COLUMN_CHUNKS]; 9]> = Box::default();
        for dz in -1..=1 {
            for dx in -1..=1 {
                let c = ColumnPos(col.0 + glam::IVec2::new(dx, dz));
                for cy in 0..COLUMN_CHUNKS {
                    chunks[slot(dx, dz)][cy] = world.chunk_arc(c.chunk(cy as i32)).cloned();
                }
            }
        }
        Self {
            col,
            epoch: world.epoch(),
            load_epoch,
            chunks,
        }
    }
}

/// Index into [`LightJob::chunks`] of column offset (dx, dz).
pub const fn slot(dx: i32, dz: i32) -> usize {
    ((dz + 1) * 3 + (dx + 1)) as usize
}

/// A finished light job: the light of `col`'s chunks, bottom-up.
pub struct ColumnLight {
    pub col: ColumnPos,
    pub epoch: u64,
    pub load_epoch: u64,
    pub chunks: [Arc<ChunkLight>; COLUMN_CHUNKS],
    /// Cells popped by the flood fills (work, for the bench).
    pub visits: u32,
}

/// Per-worker buffers (≈ 2.1 MB), reused between jobs.
#[derive(Default)]
pub struct LightScratch {
    op: Vec<u8>,
    level: Vec<u8>,
    /// Highest cell with opacity > 0 per window (x, z); −1 if none.
    top: Vec<i32>,
    queue: LevelQueue,
    /// Emitter cells and their emission.
    emitters: Vec<(u32, u8)>,
    pack: Vec<u8>,
}

/// The flat window as a [`LightGrid`] for one channel. Cells from `limit`
/// up were never gathered (open sky above every line's top, out of reach of
/// every emitter) and read as `above`: 15 for sky, 0 for block light. No fill
/// ever raises them, so they are never written.
struct Window<'a> {
    op: &'a [u8],
    level: &'a mut [u8],
    limit: u32,
    above: u8,
}

impl LightGrid for Window<'_> {
    #[inline]
    fn neighbour(&self, c: u32, dir: usize) -> Option<u32> {
        // Popped cells are never sentinels, so ±x and ±z stay inside.
        let y = c >> 12;
        match dir {
            0 => Some(c + 1),
            1 => Some(c - 1),
            2 => (y < HEIGHT as u32 - 1).then_some(c + LAYER as u32),
            3 => (y > 0).then(|| c - LAYER as u32),
            4 => Some(c + W as u32),
            _ => Some(c - W as u32),
        }
    }
    #[inline]
    fn opacity(&self, c: u32) -> u8 {
        self.op[c as usize]
    }
    fn emission(&self, _: u32) -> u8 {
        0 // only read when removing light, which jobs never do
    }
    #[inline]
    fn get(&self, c: u32) -> u8 {
        if c >= self.limit {
            self.above
        } else {
            self.level[c as usize]
        }
    }
    #[inline]
    fn set(&mut self, c: u32, v: u8) {
        debug_assert!(c < self.limit, "a fill reached ungathered cells");
        self.level[c as usize] = v;
    }
    fn above_top(&self, c: u32) -> bool {
        c >> 12 == HEIGHT as u32 - 1
    }
    /// Emitter cells hold their emission in the window, so the stored
    /// level is the true one everywhere a fill reaches.
    #[inline]
    fn current(&self, c: u32, _: bool) -> u8 {
        self.get(c)
    }
}

/// Local x (or z) range of neighbour column offset `d` inside the window.
fn local_range(d: i32) -> std::ops::Range<usize> {
    match d {
        -1 => 17..32,
        0 => 0..32,
        _ => 0..15,
    }
}

/// Window x (or z) of local coordinate `l` in neighbour column offset `d`.
fn window_coord(d: i32, l: usize) -> usize {
    (ORIGIN as i32 + d * CHUNK_SIZE + l as i32) as usize
}

/// Computes the light of `job.col`. Exact and deterministic (see the module
/// docs).
pub fn light_column(job: &LightJob, s: &mut LightScratch) -> ColumnLight {
    // Sentinel cells are set once (here) and never written again: every job
    // gathers every interior cell it reads.
    s.op.resize(CELLS, MAX_LEVEL);
    s.level.resize(CELLS, 0);
    s.top.clear();
    s.top.resize(LAYER, -1);
    s.emitters.clear();
    s.queue.clear();

    tops(job, s);
    let (mut min_h, mut max_h) = (HEIGHT, 0);
    for z in 1..W - 1 {
        for x in 1..W - 1 {
            let h = (s.top[x + W * z] + 1) as usize;
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
    }
    // Above every line's top is open sky (15) and only block light can
    // differ there, within 15 of an emitter's chunk: nothing above that
    // needs gathering or filling. Usually saves half the window.
    let emit_top = job
        .chunks
        .iter()
        .flat_map(|col| col.iter().enumerate())
        .filter(|(_, c)| c.as_deref().is_some_and(Chunk::has_emitters))
        .map(|(cy, _)| (cy + 1) * CHUNK_SIZE as usize + MAX_LEVEL as usize)
        .max()
        .unwrap_or(0);
    let gather_top = max_h.max(emit_top).min(HEIGHT);
    gather(job, s, gather_top);

    // Sky: every cell above a vertical line's highest non-air block is 15.
    for y in 0..max_h {
        let layer = &mut s.level[y * LAYER..(y + 1) * LAYER];
        if y < min_h {
            layer.fill(0);
        } else {
            for (i, l) in layer.iter_mut().enumerate() {
                *l = if (y as i32) > s.top[i] { MAX_LEVEL } else { 0 };
            }
        }
    }
    seed_sky(s);
    let mut visits = propagate_add(
        &mut Window {
            op: &s.op,
            level: &mut s.level,
            limit: (max_h * LAYER) as u32,
            above: MAX_LEVEL,
        },
        &mut s.queue,
        true,
    );
    let mut sky: [Option<Nibbles>; COLUMN_CHUNKS] = Default::default();
    let centre = &job.chunks[slot(0, 0)];
    for (cy, out) in sky.iter_mut().enumerate() {
        let y0 = cy * CHUNK_SIZE as usize;
        let all_sky = (ORIGIN..ORIGIN + 32)
            .all(|z| (ORIGIN..ORIGIN + 32).all(|x| (s.top[x + W * z] + 1) as usize <= y0));
        *out = Some(if all_sky {
            Nibbles::Uniform(MAX_LEVEL)
        } else {
            pack(s, cy, centre[cy].as_deref(), max_h, MAX_LEVEL)
        });
    }

    // Block light: skipped when no chunk of the window has an emitter.
    let mut block: [Option<Nibbles>; COLUMN_CHUNKS] = Default::default();
    if s.emitters.is_empty() {
        block.fill(Some(Nibbles::Uniform(0)));
    } else {
        s.level[..gather_top * LAYER].fill(0);
        for &(c, e) in &s.emitters {
            s.level[c as usize] = e;
            s.queue.push(c, e);
        }
        visits += propagate_add(
            &mut Window {
                op: &s.op,
                level: &mut s.level,
                limit: (gather_top * LAYER) as u32,
                above: 0,
            },
            &mut s.queue,
            false,
        );
        for (cy, b) in block.iter_mut().enumerate() {
            *b = Some(pack(s, cy, centre[cy].as_deref(), gather_top, 0));
        }
    }

    let chunks = std::array::from_fn(|cy| {
        Arc::new(ChunkLight {
            sky: sky[cy].take().expect("filled above"),
            block: block[cy].take().expect("filled above"),
        })
    });
    ColumnLight {
        col: job.col,
        epoch: job.epoch,
        load_epoch: job.load_epoch,
        chunks,
        visits,
    }
}

/// The highest cell with opacity > 0 per window line (−1 if none), from
/// the chunks top-down, skipping air-uniform chunks without reading voxels.
fn tops(job: &LightJob, s: &mut LightScratch) {
    for dz in -1..=1 {
        for dx in -1..=1 {
            let (xr, zr) = (local_range(dx), local_range(dz));
            let column = &job.chunks[slot(dx, dz)];
            let mut remaining = xr.len() * zr.len();
            for cy in (0..COLUMN_CHUNKS).rev() {
                if remaining == 0 {
                    break;
                }
                let chunk = column[cy].as_deref();
                let uniform = chunk.map_or(Some(Block::Air), Chunk::uniform_block);
                if uniform.is_some_and(|b| b.light_opacity() == 0) {
                    continue;
                }
                let y0 = (cy * CHUNK_SIZE as usize) as i32;
                for lz in zr.clone() {
                    for lx in xr.clone() {
                        let t = &mut s.top[window_coord(dx, lx) + W * window_coord(dz, lz)];
                        if *t >= 0 {
                            continue;
                        }
                        let found = match uniform {
                            Some(_) => Some(31),
                            None => {
                                let dense = chunk.and_then(Chunk::as_dense).expect("dense");
                                (0..CHUNK_SIZE as usize)
                                    .rev()
                                    .find(|&ly| dense[ly * 1024 + lz * 32 + lx].light_opacity() > 0)
                            }
                        };
                        if let Some(ly) = found {
                            *t = y0 + ly as i32;
                            remaining -= 1;
                        }
                    }
                }
            }
        }
    }
}

/// Fills opacity for layers below `top` (sentinels stay opaque) and the
/// emitter list, from the 72 chunks.
fn gather(job: &LightJob, s: &mut LightScratch, top: usize) {
    for dz in -1..=1 {
        for dx in -1..=1 {
            let (xr, zr) = (local_range(dx), local_range(dz));
            let column = &job.chunks[slot(dx, dz)];
            for (cy, chunk) in column.iter().enumerate() {
                let y0 = cy * CHUNK_SIZE as usize;
                if y0 >= top {
                    break;
                }
                let uniform = chunk
                    .as_deref()
                    .map_or(Some(Block::Air), Chunk::uniform_block);
                let dense = chunk.as_deref().and_then(Chunk::as_dense);
                for ly in 0..(CHUNK_SIZE as usize).min(top - y0) {
                    for lz in zr.clone() {
                        let row = (y0 + ly) * LAYER + window_coord(dz, lz) * W;
                        let dst = row + window_coord(dx, xr.start);
                        let dst = &mut s.op[dst..dst + xr.len()];
                        match (uniform, dense) {
                            (Some(b), _) => dst.fill(OPACITY[b as usize]),
                            (None, Some(dense)) => {
                                let src = ly * 1024 + lz * 32;
                                for (o, b) in
                                    dst.iter_mut().zip(&dense[src + xr.start..src + xr.end])
                                {
                                    *o = OPACITY[*b as usize];
                                }
                            }
                            (None, None) => unreachable!("a chunk is uniform or dense"),
                        }
                    }
                }
                if let Some(c) = chunk.as_deref().filter(|c| c.has_emitters()) {
                    for ly in 0..CHUNK_SIZE as usize {
                        for lz in zr.clone() {
                            for lx in xr.clone() {
                                let b = c.get(glam::UVec3::new(lx as u32, ly as u32, lz as u32));
                                if b.emission() > 0 {
                                    let cell = window_coord(dx, lx)
                                        + W * window_coord(dz, lz)
                                        + LAYER * (y0 + ly);
                                    s.emitters.push((cell as u32, b.emission()));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Queues the boundary cells of the sky-exposed set (Starlight's heightmap
/// seeding): the open cell just above leaves or water, and the exposed cells
/// beside a taller neighbouring line. Interior sky cells are never queued,
/// so a plain under open sky costs no flood fill at all.
fn seed_sky(s: &mut LightScratch) {
    for z in 1..W - 1 {
        for x in 1..W - 1 {
            let i = x + W * z;
            let h = (s.top[i] + 1) as usize;
            if h == HEIGHT {
                // The top cell itself is leaves/water/solid under the
                // virtual sky: lit through it.
                let c = i + LAYER * (HEIGHT - 1);
                let op = s.op[c];
                if op < MAX_LEVEL {
                    let v = MAX_LEVEL - op.max(1);
                    s.level[c] = v;
                    s.queue.push(c as u32, v);
                }
                continue;
            }
            if h > 0 && s.op[i + LAYER * (h - 1)] < MAX_LEVEL {
                s.queue.push((i + LAYER * h) as u32, MAX_LEVEL);
            }
            // Beside a taller neighbour line: our exposed cells at heights
            // where it is shaded (and not opaque) light it sideways.
            let nh = [i + 1, i - 1, i + W, i - W].map(|n| {
                if s.top[n] < 0 {
                    0
                } else {
                    (s.top[n] + 1) as usize
                }
            });
            let max_nh = nh.iter().copied().max().unwrap_or(0);
            for y in h..max_nh {
                let lit_side = [i + 1, i - 1, i + W, i - W]
                    .iter()
                    .zip(nh)
                    .any(|(&n, hn)| y < hn && s.op[n + LAYER * y] < MAX_LEVEL);
                if lit_side {
                    s.queue.push((i + LAYER * y) as u32, MAX_LEVEL);
                }
            }
        }
    }
}

/// Packs one chunk of C's levels from the window (layers from `top` up
/// read as `above`) and compacts it against the chunk's blocks.
fn pack(s: &mut LightScratch, cy: usize, blocks: Option<&Chunk>, top: usize, above: u8) -> Nibbles {
    if blocks
        .and_then(Chunk::uniform_block)
        .is_some_and(|b| b.light_opacity() >= MAX_LEVEL)
    {
        return Nibbles::Uniform(0);
    }
    s.pack.resize(CHUNK_VOLUME, 0);
    let y0 = cy * CHUNK_SIZE as usize;
    for ly in 0..CHUNK_SIZE as usize {
        for lz in 0..CHUNK_SIZE as usize {
            let dst = ly * 1024 + lz * 32;
            if y0 + ly >= top {
                s.pack[dst..dst + 32].fill(above);
            } else {
                let src = (y0 + ly) * LAYER + (ORIGIN + lz) * W + ORIGIN;
                s.pack[dst..dst + 32].copy_from_slice(&s.level[src..src + 32]);
            }
        }
    }
    // Most chunks hold one value everywhere (deep rock, sealed air): no
    // packing or compaction needed.
    let first = s.pack[0];
    if s.pack.iter().all(|&v| v == first) {
        return Nibbles::Uniform(first);
    }
    let levels: &[u8; CHUNK_VOLUME] = s.pack[..].try_into().expect("CHUNK_VOLUME long");
    let mut n = Nibbles::from_levels(levels);
    n.compact(blocks.unwrap_or(&Chunk::uniform(Block::Air)));
    n
}

/// Timing of [`light_static`].
#[derive(Default)]
pub struct StaticLightStats {
    pub per_column: Vec<Duration>,
    pub visits: Vec<u32>,
    pub wall: Duration,
}

thread_local! {
    static SCRATCH: RefCell<LightScratch> = RefCell::new(LightScratch::default());
}

/// Lights every chunk of a static world (the `big` and `phase1` scenes,
/// bench regions) in parallel. Missing chunks read as air, as they do for
/// meshing, so a region's outer edge is lit from the side.
pub fn light_static(world: &mut World) -> StaticLightStats {
    let start = Instant::now();
    let mut cols: Vec<ColumnPos> = world
        .sorted_positions()
        .into_iter()
        .map(ColumnPos::of_chunk)
        .collect::<FxHashSet<_>>()
        .into_iter()
        .collect();
    cols.sort_unstable();
    let jobs: Vec<LightJob> = cols
        .iter()
        .map(|&c| LightJob::capture(world, c, 0))
        .collect();
    let results = par_map(&jobs, |job| {
        SCRATCH.with_borrow_mut(|s| {
            let t = Instant::now();
            let out = light_column(job, s);
            (out, t.elapsed())
        })
    });
    drop(jobs);
    let mut stats = StaticLightStats::default();
    for (out, t) in results {
        stats.per_column.push(t);
        stats.visits.push(out.visits);
        for (cy, light) in out.chunks.into_iter().enumerate() {
            let pos = out.col.chunk(cy as i32);
            if world.chunk(pos).is_some() {
                world.set_light(pos, light);
            }
        }
    }
    stats.wall = start.elapsed();
    stats
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::chunk::{ChunkPos, dense_filled, local_index};
    use crate::noise::hash32;
    use glam::{IVec3, UVec3};

    /// From-scratch reference light by Bellman-Ford relaxation over a whole
    /// world of `cols × cols` columns starting at column (x0, z0): slow and
    /// obviously right. Outside the world is air with full sky (as missing
    /// chunks read), below the floor opaque. Returns (sky, block) for any
    /// block of the world.
    pub struct Reference {
        x0: i32,
        z0: i32,
        n: i32,
        sky: Vec<u8>,
        block: Vec<u8>,
    }

    impl Reference {
        /// Cells at or above this height are open sky with no block light
        /// in every test world (blocks stop near y 90, emitters lower).
        const Y_MAX: i32 = 128;

        pub fn new(world: &World, x0: i32, z0: i32, cols: i32) -> Self {
            let n = cols * 32;
            let idx = |x: i32, y: i32, z: i32| (x + n * (z + n * y)) as usize;
            let vol = (n * n * 256) as usize;
            let mut op = vec![0u8; vol];
            let mut sky = vec![0u8; vol];
            let mut block = vec![0u8; vol];
            for y in 0..256 {
                for z in 0..n {
                    for x in 0..n {
                        let b = world.get_block(IVec3::new(x0 + x, y, z0 + z));
                        let i = idx(x, y, z);
                        op[i] = b.light_opacity();
                        block[i] = b.emission();
                    }
                }
            }
            // Sky: exposed lines are 15.
            for z in 0..n {
                for x in 0..n {
                    for y in (0..256).rev() {
                        if op[idx(x, y, z)] > 0 {
                            break;
                        }
                        sky[idx(x, y, z)] = 15;
                    }
                }
            }
            // Pull relaxation to a fixed point (a different algorithm from
            // the push flood fill under test): a cell takes the best its
            // neighbours offer; a change re-queues the neighbours.
            for sky_ch in [true, false] {
                let v = if sky_ch { &mut sky } else { &mut block };
                let mut work: Vec<(i32, i32, i32)> = Vec::new();
                for y in 0..Self::Y_MAX {
                    for z in 0..n {
                        for x in 0..n {
                            work.push((x, y, z));
                        }
                    }
                }
                while let Some((x, y, z)) = work.pop() {
                    let i = idx(x, y, z);
                    if op[i] >= 15 {
                        continue;
                    }
                    let mut best = v[i];
                    for (dx, dy, dz) in [
                        (1, 0, 0),
                        (-1, 0, 0),
                        (0, 1, 0),
                        (0, -1, 0),
                        (0, 0, 1),
                        (0, 0, -1),
                    ] {
                        let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                        let l = if ny < 0 {
                            0
                        } else if ny >= 256 || nx < 0 || nz < 0 || nx >= n || nz >= n {
                            // Above the top, or outside (air, open sky).
                            if sky_ch { 15 } else { 0 }
                        } else {
                            let j = idx(nx, ny, nz);
                            if op[j] >= 15 {
                                if sky_ch { 0 } else { v[j] }
                            } else {
                                v[j]
                            }
                        };
                        let c = if sky_ch && dy == 1 && l == 15 && op[i] == 0 {
                            15
                        } else {
                            l.saturating_sub(op[i].max(1))
                        };
                        best = best.max(c);
                    }
                    if best > v[i] {
                        v[i] = best;
                        for (dx, dy, dz) in [
                            (1, 0, 0),
                            (-1, 0, 0),
                            (0, 1, 0),
                            (0, -1, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                        ] {
                            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                            if (0..n).contains(&nx)
                                && (0..n).contains(&nz)
                                && (0..Self::Y_MAX).contains(&ny)
                            {
                                work.push((nx, ny, nz));
                            }
                        }
                    }
                }
            }
            Self {
                x0,
                z0,
                n,
                sky,
                block,
            }
        }

        /// Effective (sky, block) at world block `p`.
        pub fn at(&self, world: &World, p: IVec3) -> (u8, u8) {
            let (x, z) = (p.x - self.x0, p.z - self.z0);
            let i = (x + self.n * (z + self.n * p.y)) as usize;
            let b = world.get_block(p);
            if b.light_opacity() >= 15 {
                (0, b.emission())
            } else {
                (self.sky[i], self.block[i])
            }
        }
    }

    /// A random block field over `cols × cols` columns: ground with caves
    /// and pockets, leaves, water and emitters, some at column borders.
    pub fn random_world(seed: u32, cols: i32) -> World {
        let mut w = World::new();
        let hsh = |a: i32, b: i32, c: i32| {
            hash32(a as u32, (b as u32) ^ (c as u32).rotate_left(16), seed)
        };
        for cz in 0..cols {
            for cx in 0..cols {
                for cy in 0..COLUMN_CHUNKS as i32 {
                    let pos = ChunkPos::new(cx, cy, cz);
                    let mut blocks = dense_filled(Block::Air);
                    let mut any = false;
                    for ly in 0..32u32 {
                        let y = cy * 32 + ly as i32;
                        if y > 90 {
                            break;
                        }
                        for lz in 0..32u32 {
                            for lx in 0..32u32 {
                                let (x, z) = (cx * 32 + lx as i32, cz * 32 + lz as i32);
                                let ground = 60 + (hsh(x / 6, z / 6, 1) % 8) as i32;
                                let h = hsh(x, y * 7 + 3, z);
                                let b = if y < ground {
                                    // Caves and pockets.
                                    if y > 40 && (hsh(x / 3, y / 3, z / 3) % 5 == 0) {
                                        Block::Air
                                    } else if h % 997 == 0 {
                                        Block::Glowstone
                                    } else if h % 1499 == 0 {
                                        Block::Lamp
                                    } else {
                                        Block::Stone
                                    }
                                } else if y < ground + 6 && hsh(x / 4, y / 2, z / 4) % 7 == 0 {
                                    Block::Leaves
                                } else if y == ground && h % 13 == 0 {
                                    Block::Water
                                } else if y < ground + 3 && h % 401 == 0 {
                                    Block::Glowstone
                                } else {
                                    Block::Air
                                };
                                if b != Block::Air {
                                    any = true;
                                }
                                blocks[local_index(UVec3::new(lx, ly, lz))] = b;
                            }
                        }
                    }
                    let chunk = if any {
                        Chunk::from_dense(blocks)
                    } else {
                        Chunk::uniform(Block::Air)
                    };
                    w.insert_chunk(pos, chunk);
                }
            }
        }
        w
    }

    /// Asserts the stored (effective) light of every voxel of column `col`
    /// equals the reference.
    pub fn assert_column_matches(world: &World, r: &Reference, col: ColumnPos, what: &str) {
        let o = col.origin();
        for y in 0..256 {
            for z in 0..32 {
                for x in 0..32 {
                    let p = IVec3::new(o.x + x, y, o.y + z);
                    let got = world.light_at(p).expect("lit");
                    assert_eq!(got, r.at(world, p), "{what}: {p}");
                }
            }
        }
    }

    fn lit_column(world: &World, col: ColumnPos) -> ColumnLight {
        light_column(
            &LightJob::capture(world, col, 0),
            &mut LightScratch::default(),
        )
    }

    /// The window job equals a brute-force from-scratch fill over a 5×5
    /// world, for random block fields with sources at borders and corners.
    #[test]
    fn window_is_exact() {
        for seed in 0..50 {
            let mut w = random_world(seed, 3);
            let r = Reference::new(&w, 0, 0, 3);
            let col = ColumnPos::new(1, 1);
            let out = lit_column(&w, col);
            for (cy, l) in out.chunks.into_iter().enumerate() {
                w.set_light(col.chunk(cy as i32), l);
            }
            assert_column_matches(&w, &r, col, &format!("seed {seed}"));
        }
    }

    #[test]
    fn sky_basics() {
        let mut w = World::new();
        // Flat ground at y 63 over 3×3 columns; a leaf canopy and a pond.
        for cz in -1..=1 {
            for cx in -1..=1 {
                for cy in 0..COLUMN_CHUNKS as i32 {
                    let b = if cy < 2 { Block::Stone } else { Block::Air };
                    w.insert_chunk(ChunkPos::new(cx, cy, cz), Chunk::uniform(b));
                }
            }
        }
        for x in 4..9 {
            for z in 4..9 {
                w.set_block(IVec3::new(x, 70, z), Block::Leaves);
            }
        }
        w.set_block(IVec3::new(6, 71, 6), Block::Leaves);
        for y in 49..64 {
            w.set_block(IVec3::new(20, y, 20), Block::Water);
        }
        light_static(&mut w);
        let at = |x, y, z| w.light_at(IVec3::new(x, y, z)).unwrap().0;
        assert_eq!(at(0, 64, 0), 15, "open ground");
        assert_eq!(at(0, 255, 0), 15, "world top");
        assert_eq!(at(0, 63, 0), 0, "inside stone");
        assert_eq!(at(6, 70, 6), 13, "a leaf under a leaf");
        assert_eq!(at(6, 69, 6), 12, "under 2 leaves, 2 in from the edge");
        assert_eq!(at(4, 69, 4), 14, "under the canopy edge: lateral 14");
        assert_eq!(at(5, 70, 5), 14, "a leaf next to open sky");
        // The pond: 1 per block, 15 deep → the bottom cell at 0.
        assert_eq!(at(20, 63, 20), 14);
        assert_eq!(at(20, 55, 20), 6);
        assert_eq!(at(20, 49, 20), 0);
        assert_eq!(w.light_at(IVec3::new(0, 300, 0)), Some((15, 0)));
        assert_eq!(w.light_at(IVec3::new(0, -1, 0)), Some((0, 0)), "floor");
    }

    #[test]
    fn block_basics() {
        let mut w = World::new();
        for cz in -1..=1 {
            for cx in -1..=1 {
                for cy in 0..COLUMN_CHUNKS as i32 {
                    w.insert_chunk(ChunkPos::new(cx, cy, cz), Chunk::uniform(Block::Stone));
                }
            }
        }
        // A dark 30×9×30 room with glowstone at its centre and a lamp.
        for x in 1..31 {
            for z in 1..31 {
                for y in 100..109 {
                    w.set_block(IVec3::new(x, y, z), Block::Air);
                }
            }
        }
        w.set_block(IVec3::new(10, 104, 10), Block::Glowstone);
        w.set_block(IVec3::new(25, 104, 25), Block::Lamp);
        light_static(&mut w);
        let bl = |x, y, z| w.light_at(IVec3::new(x, y, z)).unwrap();
        assert_eq!(bl(10, 104, 10), (0, 15), "the emitter's own cell");
        assert_eq!(bl(11, 104, 10), (0, 14));
        assert_eq!(bl(13, 106, 12), (0, 8), "Manhattan diamond: 15 − 7");
        assert_eq!(bl(25, 105, 25), (0, 13), "lamp neighbours");
        assert_eq!(bl(10, 110, 10).1, 0, "stone between: nothing");
        assert_eq!(bl(2, 104, 2).1, 0, "distance 16: dark");
    }

    /// The static pass and a seam: light crossing column corners is
    /// identical whichever column computes it.
    #[test]
    fn static_light_is_seamless_across_columns() {
        let mut w = random_world(77, 5);
        light_static(&mut w);
        let r = Reference::new(&w, 0, 0, 5);
        // The inner 3×3 (the outer ring lacks neighbours: light could leave
        // and re-enter the world through the air beyond, which the
        // reference doesn't model).
        for cz in 1..4 {
            for cx in 1..4 {
                assert_column_matches(&w, &r, ColumnPos::new(cx, cz), &format!("{cx},{cz}"));
            }
        }
    }
}
