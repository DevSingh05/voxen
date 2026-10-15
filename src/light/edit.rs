//! Incremental relighting of block edits, on the main thread.
//!
//! A [`ChunkView`] gives the propagator direct access to the live chunks of
//! the columns around an edit batch: blocks are read in place and light is
//! written through `Arc::make_mut` (copied only while a mesh job still holds
//! the old light), taken lazily on the first write to a chunk. Nothing is
//! gathered. The view covers the edited columns' bounding box (at most 2×2
//! columns: a batch may cross one column border on each axis) plus one
//! column all around, so 3×3 to 4×4 columns. One voxel's change moves light
//! at most 14 blocks sideways, so every change (and every chunk whose mesh
//! padding sees it) stays inside the view. See
//! `docs/design/phase5a-lighting.md` §7.
//!
//! The edits of one call are relit as one batch: the old light of every
//! edited cell is removed together, then the new cells are seeded and the
//! light re-added. Sequential per-edit relighting would read the stale
//! (don't-care) light of later edits' cells, whose blocks are already set.

use std::sync::Arc;
use std::time::Instant;

use glam::{IVec2, IVec3};

use super::propagate::{DOWN, LevelQueue, LightGrid, propagate_remove_until, step_level};
use super::{ChunkLight, LightChannel, MAX_LEVEL, effective_light};
use crate::block::Block;
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos, ColumnPos};
use crate::world::{COLUMN_CHUNKS, World};

/// One applied block edit: where, and what was there before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditRecord {
    pub pos: IVec3,
    pub old: Block,
}

/// Most columns per view side: cell ids have 7 bits per horizontal axis
/// (128 blocks), and the dirty mask is a `u128` (4 × 4 columns × 8 chunks).
pub const MAX_SIDE: i32 = 4;
/// Chunk slots of the largest view.
const SLOTS: usize = (MAX_SIDE * MAX_SIDE) as usize * COLUMN_CHUNKS;
const HEIGHT: i32 = COLUMN_CHUNKS as i32 * CHUNK_SIZE;

/// A view's light slot: absent (reads as open sky, ignores writes), shared
/// with the world map, or made unique for writing.
enum Slot<'a> {
    Missing,
    Shared(&'a mut Arc<ChunkLight>),
    Owned(&'a mut ChunkLight),
}

/// The live chunks of a `sides.x × sides.y` block of columns (3 or 4 each)
/// from `west`, as a [`LightGrid`] for one channel at a time. Cell id =
/// `x | z << 7 | y << 14`, with x and z in blocks from `west`'s origin.
pub struct ChunkView<'a> {
    /// World block of cell (0, 0, 0).
    origin: IVec3,
    /// The west/north column.
    west: ColumnPos,
    /// Columns along x and z.
    sides: IVec2,
    /// Extent in blocks along x and z.
    span: (u32, u32),
    blocks: [Option<&'a Chunk>; SLOTS],
    lights: [Slot<'a>; SLOTS],
    /// A loaded chunk of the view has no light entry.
    unlit: bool,
    ch: LightChannel,
    /// Chunks whose light changed, and whose mesh padding saw a change
    /// (bit = slot).
    dirty: u128,
}

/// Slot index of chunk (sx, sy, sz) within the view (always the 4 × 4
/// layout; a smaller view leaves slots unused).
#[inline]
fn slot_of(sx: i32, sy: i32, sz: i32) -> usize {
    (sx + MAX_SIDE * sz + MAX_SIDE * MAX_SIDE * sy) as usize
}

/// Chunk offset (from the west column, chunk y) of slot `i`.
fn slot_offset(i: usize) -> IVec3 {
    let i = i as i32;
    IVec3::new(
        i % MAX_SIDE,
        i / (MAX_SIDE * MAX_SIDE),
        (i / MAX_SIDE) % MAX_SIDE,
    )
}

/// Mutable light entries for `keys` (distinct), in order.
fn fetch_lights<'a, const N: usize>(
    lights: &'a mut crate::world::LightMap,
    keys: &[ChunkPos],
) -> Vec<Option<&'a mut Arc<ChunkLight>>> {
    let keys: [&ChunkPos; N] = std::array::from_fn(|i| &keys[i]);
    lights.get_disjoint_mut(keys).into_iter().collect()
}

impl<'a> ChunkView<'a> {
    /// The view of `sides` columns (each 3 or 4) from `west`.
    pub fn new(
        chunks: &'a crate::world::ChunkMap,
        lights: &'a mut crate::world::LightMap,
        west: ColumnPos,
        sides: IVec2,
    ) -> Self {
        assert!(
            (3..=MAX_SIDE).contains(&sides.x) && (3..=MAX_SIDE).contains(&sides.y),
            "view sides {sides}"
        );
        let used: Vec<usize> = (0..SLOTS)
            .filter(|&i| {
                let o = slot_offset(i);
                o.x < sides.x && o.z < sides.y
            })
            .collect();
        let pos_of = |i: usize| west.chunk(0).offset(slot_offset(i));
        let positions: Vec<ChunkPos> = used.iter().map(|&i| pos_of(i)).collect();
        let found = match used.len() {
            72 => fetch_lights::<72>(lights, &positions),
            96 => fetch_lights::<96>(lights, &positions),
            128 => fetch_lights::<128>(lights, &positions),
            n => unreachable!("{n} slots"),
        };
        let mut blocks = [None; SLOTS];
        let mut slots: [Slot<'a>; SLOTS] = std::array::from_fn(|_| Slot::Missing);
        let mut unlit = false;
        for ((&i, pos), light) in used.iter().zip(&positions).zip(found) {
            blocks[i] = chunks.get(pos).map(|c| &**c);
            unlit |= blocks[i].is_some() && light.is_none();
            slots[i] = light.map_or(Slot::Missing, Slot::Shared);
        }
        let o = west.origin();
        Self {
            origin: IVec3::new(o.x, 0, o.y),
            west,
            sides,
            span: ((sides.x * CHUNK_SIZE) as u32, (sides.y * CHUNK_SIZE) as u32),
            blocks,
            lights: slots,
            unlit,
            ch: LightChannel::Sky,
            dirty: 0,
        }
    }

    /// The cell of world block `p`, which must lie inside the view.
    pub fn cell(&self, p: IVec3) -> u32 {
        let l = p - self.origin;
        debug_assert!(
            l.x >= 0
                && (l.x as u32) < self.span.0
                && l.z >= 0
                && (l.z as u32) < self.span.1
                && (0..HEIGHT).contains(&l.y)
        );
        (l.x | l.z << 7 | l.y << 14) as u32
    }

    #[inline]
    fn split(c: u32) -> (usize, usize) {
        let (x, z, y) = ((c & 127) as i32, ((c >> 7) & 127) as i32, (c >> 14) as i32);
        let slot = slot_of(x >> 5, y >> 5, z >> 5);
        let local = (x & 31) | (z & 31) << 5 | (y & 31) << 10;
        (slot, local as usize)
    }

    #[inline]
    fn block(&self, c: u32) -> Block {
        let (s, i) = Self::split(c);
        self.blocks[s].map_or(Block::Air, |ch| ch.get_index(i))
    }

    /// Marks the chunk of cell `c` and every chunk whose mesh padding holds
    /// it (up to 8, like `World::set_block`).
    fn mark_dirty(&mut self, c: u32) {
        let (x, z, y) = ((c & 127) as i32, ((c >> 7) & 127) as i32, (c >> 14) as i32);
        let side = |v: i32| match v & 31 {
            0 => -1,
            31 => 1,
            _ => 0,
        };
        let (sx, sy, sz) = (x >> 5, y >> 5, z >> 5);
        let d = IVec3::new(side(x), side(y), side(z));
        for mask in 0..8 {
            let pick = IVec3::new(mask & 1, (mask >> 1) & 1, (mask >> 2) & 1);
            if pick * d.abs() != pick {
                continue;
            }
            let n = IVec3::new(sx, sy, sz) + pick * d;
            if (0..self.sides.x).contains(&n.x)
                && (0..self.sides.y).contains(&n.z)
                && (0..COLUMN_CHUNKS as i32).contains(&n.y)
            {
                self.dirty |= 1 << slot_of(n.x, n.y, n.z);
            }
        }
    }

    /// Compacts every chunk written and returns the dirty chunk positions.
    fn finish(self) -> Vec<ChunkPos> {
        let ChunkView {
            west,
            blocks,
            lights,
            dirty,
            ..
        } = self;
        for (i, slot) in lights.into_iter().enumerate() {
            if let (Slot::Owned(l), Some(b)) = (slot, blocks[i]) {
                l.compact(b);
            }
        }
        let mut out: Vec<ChunkPos> = (0..SLOTS)
            .filter(|&i| dirty & (1 << i) != 0)
            .map(|i| west.chunk(0).offset(slot_offset(i)))
            .collect();
        out.sort_unstable();
        out
    }
}

impl LightGrid for ChunkView<'_> {
    #[inline]
    fn neighbour(&self, c: u32, dir: usize) -> Option<u32> {
        let (x, z, y) = (c & 127, (c >> 7) & 127, c >> 14);
        match dir {
            0 => (x + 1 < self.span.0).then_some(c + 1),
            1 => (x > 0).then(|| c - 1),
            2 => (y + 1 < HEIGHT as u32).then_some(c + (1 << 14)),
            3 => (y > 0).then(|| c - (1 << 14)),
            4 => (z + 1 < self.span.1).then_some(c + (1 << 7)),
            _ => (z > 0).then(|| c - (1 << 7)),
        }
    }
    #[inline]
    fn opacity(&self, c: u32) -> u8 {
        self.block(c).light_opacity()
    }
    #[inline]
    fn emission(&self, c: u32) -> u8 {
        self.block(c).emission()
    }
    #[inline]
    fn get(&self, c: u32) -> u8 {
        let (s, i) = Self::split(c);
        match &self.lights[s] {
            Slot::Missing => match self.ch {
                LightChannel::Sky => MAX_LEVEL,
                LightChannel::Block => 0,
            },
            Slot::Shared(l) => l.channel(self.ch).get(i),
            Slot::Owned(l) => l.channel(self.ch).get(i),
        }
    }
    fn set(&mut self, c: u32, v: u8) {
        let (s, i) = Self::split(c);
        let slot = &mut self.lights[s];
        if let Slot::Shared(_) = slot {
            let Slot::Shared(arc) = std::mem::replace(slot, Slot::Missing) else {
                unreachable!()
            };
            *slot = Slot::Owned(Arc::make_mut(arc));
        }
        let Slot::Owned(l) = slot else {
            // Missing light (only a static scene's edge: a light-required
            // world refuses such a view up front).
            return;
        };
        let n = l.channel_mut(self.ch);
        if n.get(i) != v {
            n.set(i, v);
            self.mark_dirty(c);
        }
    }
    fn above_top(&self, c: u32) -> bool {
        c >> 14 == HEIGHT as u32 - 1
    }
}

/// Reused queues for [`relight_edits`].
#[derive(Default)]
pub struct EditScratch {
    queue: LevelQueue,
    remove: Vec<(u32, u8)>,
}

/// What a relight did.
#[derive(Clone, Debug, Default)]
pub struct Relight {
    /// Chunks whose snapshot (own light or padding) changed, sorted.
    pub dirty: Vec<ChunkPos>,
    /// Cells popped (work).
    pub visits: u32,
    /// False when the deadline cut the flood fill short: the light of the
    /// view's columns is then half-settled and must be recomputed (the
    /// streamer's light jobs), and `dirty` still lists what was written.
    pub complete: bool,
}

/// Why [`relight_edits`] did nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelightRefused {
    /// The edited columns don't fit in 2 × 2 columns.
    TooWide,
    /// The world requires light and a loaded chunk in the view has none.
    Unlit,
}

/// The columns a relight of `edits` reads and writes: the edited columns'
/// bounding box plus one all around, as (west column, sides). `None` when
/// the box is wider than 2 columns on an axis (or there are no edits).
pub fn view_columns(edits: &[EditRecord]) -> Option<(ColumnPos, IVec2)> {
    let first = edits.first()?;
    let c = ColumnPos::of_block(first.pos.x, first.pos.z).0;
    let (mut lo, mut hi) = (c, c);
    for e in edits {
        let c = ColumnPos::of_block(e.pos.x, e.pos.z).0;
        lo = lo.min(c);
        hi = hi.max(c);
    }
    let sides = hi - lo + IVec2::splat(3);
    (sides.max_element() <= MAX_SIDE).then_some((ColumnPos(lo - IVec2::ONE), sides))
}

/// Relights `edits` (already applied to the world's blocks) in place. The
/// edits must fit in 2 × 2 columns ([`view_columns`]), and the light of
/// those columns and the ring around them must be current (the streamer
/// checks). Missing light reads as open sky and ignores writes, which suits
/// static scenes at their edge; a world that requires light refuses
/// instead. Past `deadline` the flood fill stops early (`complete` false).
/// Bumps the world epoch when anything changed, so mesh snapshots taken
/// before are stale.
pub fn relight_edits(
    world: &mut World,
    edits: &[EditRecord],
    s: &mut EditScratch,
    deadline: Option<Instant>,
) -> Result<Relight, RelightRefused> {
    if edits.is_empty() {
        return Ok(Relight {
            complete: true,
            ..Relight::default()
        });
    }
    let (west, sides) = view_columns(edits).ok_or(RelightRefused::TooWide)?;
    let light_required = world.light_required();
    let (chunks, lights) = world.light_parts_mut();
    let mut view = ChunkView::new(chunks, lights, west, sides);
    if light_required && view.unlit {
        debug_assert!(false, "relighting an unlit view at {west:?}");
        return Err(RelightRefused::Unlit);
    }
    let mut visits = 0;
    let mut complete = true;
    for ch in [LightChannel::Sky, LightChannel::Block] {
        let sky = ch == LightChannel::Sky;
        view.ch = ch;
        s.queue.clear();
        s.remove.clear();
        // Every channel change needs removal of the old light first...
        let changed = |e: &EditRecord, new: Block| {
            e.old.light_opacity() != new.light_opacity()
                || (!sky && e.old.emission() != new.emission())
        };
        for e in edits {
            let c = view.cell(e.pos);
            let new = view.block(c);
            if !changed(e, new) {
                continue;
            }
            let old = effective_light(e.old, view.get(c), ch);
            view.set(c, 0);
            if old > 0 {
                s.remove.push((c, old));
            }
        }
        // ...then the new cells are seeded from their neighbours (or their
        // own emission), and one removal + add pass settles everything.
        for e in edits {
            let c = view.cell(e.pos);
            let new = view.block(c);
            if !changed(e, new) {
                continue;
            }
            if !sky && new.emission() > 0 {
                view.set(c, new.emission());
                s.queue.push(c, new.emission());
            } else if new.light_opacity() < MAX_LEVEL {
                for dir in 0..6 {
                    if let Some(n) = view.neighbour(c, dir) {
                        let l = view.current(n, sky);
                        if l > 1 {
                            s.queue.push(n, l);
                        }
                    }
                }
                if sky && view.above_top(c) {
                    let v = step_level(MAX_LEVEL, DOWN, new.light_opacity(), true);
                    view.set(c, v);
                    s.queue.push(c, v);
                }
            }
        }
        let (n, done) =
            propagate_remove_until(&mut view, &mut s.remove, &mut s.queue, sky, deadline);
        visits += n;
        if !done {
            complete = false;
            break;
        }
    }
    let dirty = view.finish();
    if !dirty.is_empty() {
        world.bump_epoch();
    }
    Ok(Relight {
        dirty,
        visits,
        complete,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::column::tests::{Reference, assert_column_matches, random_world};
    use crate::light::column::{LightJob, LightScratch, light_column, light_static};
    use crate::noise::hash32;

    /// Applies `edits` (pos, block) through `World::set_block` and relights.
    fn edit(w: &mut World, s: &mut EditScratch, edits: &[(IVec3, Block)]) -> Relight {
        let mut records = Vec::new();
        for &(p, b) in edits {
            let d = w.set_block(p, b).expect("loaded");
            records.push(EditRecord { pos: p, old: d.old });
        }
        relight_edits(w, &records, s, None).expect("fits")
    }

    /// The light of the 3×3 columns around (2, 2) equals a fresh job's.
    fn assert_fresh(w: &World, cols: &[ColumnPos], what: &str) {
        let mut scratch = LightScratch::default();
        for &col in cols {
            let fresh = light_column(&LightJob::capture(w, col, 0), &mut scratch);
            for (cy, l) in fresh.chunks.iter().enumerate() {
                let pos = col.chunk(cy as i32);
                let have = w.light(pos).expect("lit");
                let chunk = w.chunk(pos).unwrap();
                for i in 0..crate::chunk::CHUNK_VOLUME {
                    let b = chunk.get_index(i);
                    assert_eq!(
                        have.effective(b, i),
                        l.effective(b, i),
                        "{what}: {pos:?} voxel {i}"
                    );
                }
            }
        }
    }

    fn lit_world(seed: u32) -> World {
        let mut w = random_world(seed, 5);
        light_static(&mut w);
        w
    }

    const CENTRE: ColumnPos = ColumnPos::new(2, 2);

    fn around() -> Vec<ColumnPos> {
        (-1..=1)
            .flat_map(|dz| (-1..=1).map(move |dx| ColumnPos(CENTRE.0 + IVec2::new(dx, dz))))
            .collect()
    }

    /// Random place/break edits (caves opened and sealed, leaves, water,
    /// emitters, at column borders and the world's top and bottom) leave
    /// the light equal to a from-scratch computation.
    #[test]
    fn incremental_equals_from_scratch() {
        let mut w = lit_world(5);
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let n = 500;
        let palette = [
            Block::Air,
            Block::Air,
            Block::Stone,
            Block::Leaves,
            Block::Water,
            Block::Glowstone,
            Block::Lamp,
        ];
        for i in 0..n {
            let h = hash32(i, 3, 0x11E7);
            // Bias toward borders, corners and interesting heights.
            let pick = |v: u32| match v % 5 {
                0 => 0,
                1 => 31,
                _ => (v >> 3) % 32,
            };
            let (x, z) = (pick(h), pick(h >> 8));
            let y = match (h >> 16) % 6 {
                0 => 0,
                1 => 255,
                _ => 40 + (h >> 19) % 40,
            } as i32;
            let b = palette[((h >> 24) % palette.len() as u32) as usize];
            let p = IVec3::new(o.x + x as i32, y, o.y + z as i32);
            edit(&mut w, &mut s, &[(p, b)]);
            if i % 10 == 9 {
                assert_fresh(&w, &[CENTRE], &format!("edit {i} at {p} {b:?}"));
            }
        }
        assert_fresh(&w, &around(), "final");
    }

    /// A batch (a filled box) relit at once equals from-scratch too.
    #[test]
    fn batch_edits_equal_from_scratch() {
        let mut w = lit_world(9);
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let mut batch = Vec::new();
        for y in 50..70 {
            for z in 0..4 {
                for x in 28..32 {
                    let b = if (x + y + z) % 3 == 0 {
                        Block::Air
                    } else {
                        Block::Stone
                    };
                    batch.push((IVec3::new(o.x + x, y, o.y + z), b));
                }
            }
        }
        batch.push((IVec3::new(o.x + 30, 72, o.y + 2), Block::Glowstone));
        edit(&mut w, &mut s, &batch);
        assert_fresh(&w, &around(), "batch");
    }

    /// A batch across a column corner (2 × 2 columns, a 4 × 4 view) relit
    /// at once equals from-scratch, over every column of the view.
    #[test]
    fn batch_across_a_column_corner() {
        let mut w = lit_world(13);
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let mut batch = Vec::new();
        for y in 45..75 {
            for d in -6..6 {
                let b = if (d + y) % 4 == 0 {
                    Block::Stone
                } else {
                    Block::Air
                };
                batch.push((IVec3::new(o.x + 32 + d, y, o.y + 31), b));
                batch.push((IVec3::new(o.x + 31, y, o.y + 32 + d), b));
            }
        }
        batch.push((IVec3::new(o.x + 32, 60, o.y + 32), Block::Lamp));
        let records: Vec<_> = batch
            .iter()
            .map(|&(p, b)| EditRecord {
                pos: p,
                old: w.set_block(p, b).expect("loaded").old,
            })
            .collect();
        assert_eq!(view_columns(&records).unwrap().1, IVec2::splat(4));
        relight_edits(&mut w, &records, &mut s, None).unwrap();
        let cols: Vec<ColumnPos> = (1..=4)
            .flat_map(|z| (1..=4).map(move |x| ColumnPos::new(x, z)))
            .collect();
        assert_fresh(&w, &cols, "corner batch");
    }

    /// Wider batches are refused (the streamer relights them by jobs); a
    /// light-required world refuses a view with an unlit chunk; a passed
    /// deadline stops early.
    #[test]
    fn refusals_and_deadline() {
        let rec = |x: i32| EditRecord {
            pos: IVec3::new(x, 70, 5),
            old: Block::Air,
        };
        assert!(view_columns(&[rec(0), rec(40)]).is_some());
        assert_eq!(view_columns(&[rec(0), rec(70)]), None, "3 columns along x");
        let mut w = World::streamed();
        for cz in 0..3 {
            for cx in 0..3 {
                for cy in 0..COLUMN_CHUNKS as i32 {
                    w.insert_chunk(ChunkPos::new(cx, cy, cz), Chunk::uniform(Block::Air));
                }
            }
        }
        let p = IVec3::new(48, 70, 48);
        let old = w.set_block(p, Block::Glowstone).unwrap().old;
        let edits = [EditRecord { pos: p, old }];
        let mut s = EditScratch::default();
        if !cfg!(debug_assertions) {
            assert_eq!(
                relight_edits(&mut w, &edits, &mut s, None).unwrap_err(),
                RelightRefused::Unlit
            );
        }
        light_static(&mut w);
        let r = relight_edits(&mut w, &edits, &mut s, Some(Instant::now())).unwrap();
        assert!(!r.complete && r.visits > 0, "{:?}", r.visits);
    }

    /// A flat stone world (ground top at y 63) over 5×5 columns, lit.
    fn flat() -> World {
        let mut w = World::new();
        for cz in 0..5 {
            for cx in 0..5 {
                for cy in 0..COLUMN_CHUNKS as i32 {
                    let b = if cy < 2 { Block::Stone } else { Block::Air };
                    w.insert_chunk(ChunkPos::new(cx, cy, cz), Chunk::uniform(b));
                }
            }
        }
        light_static(&mut w);
        w
    }

    fn sky(w: &World, p: IVec3) -> u8 {
        w.light_at(p).unwrap().0
    }

    /// Opening a cave ceiling pours sunlight down the shaft (15) and 14
    /// sideways; sealing it again turns the shaft dark (the down-15 rule).
    #[test]
    fn cave_open_and_seal() {
        let mut w = flat();
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let at = |x, y, z| IVec3::new(o.x + x, y, o.y + z);
        // A sealed 5×4×5 room at y 40..44, a shaft from it to the surface.
        let mut dig = Vec::new();
        for y in 40..44 {
            for z in 10..15 {
                for x in 10..15 {
                    dig.push((at(x, y, z), Block::Air));
                }
            }
        }
        for y in 44..63 {
            dig.push((at(12, y, 12), Block::Air));
        }
        edit(&mut w, &mut s, &dig);
        assert_eq!(sky(&w, at(12, 50, 12)), 0, "sealed by the cap at y 63");
        assert_eq!(sky(&w, at(11, 41, 11)), 0);
        // Break the cap.
        edit(&mut w, &mut s, &[(at(12, 63, 12), Block::Air)]);
        assert_eq!(sky(&w, at(12, 63, 12)), 15);
        assert_eq!(sky(&w, at(12, 41, 12)), 15, "straight down the shaft");
        assert_eq!(sky(&w, at(11, 41, 12)), 14, "beside it");
        assert_eq!(sky(&w, at(10, 40, 10)), 11);
        assert_fresh(&w, &around(), "open");
        // Place it back.
        edit(&mut w, &mut s, &[(at(12, 63, 12), Block::Stone)]);
        for y in 40..63 {
            assert_eq!(sky(&w, at(12, y, 12)), 0, "y {y}");
        }
        assert_eq!(sky(&w, at(11, 41, 11)), 0);
        assert_fresh(&w, &around(), "sealed");
    }

    /// Glowstone at a column corner lights all 4 columns, and removing it
    /// clears all 4; the dirty set covers chunks of all 4.
    #[test]
    fn glowstone_across_a_column_corner() {
        let mut w = flat();
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let p = IVec3::new(o.x + 31, 64, o.y + 31);
        let r = edit(&mut w, &mut s, &[(p, Block::Glowstone)]);
        let block = |w: &World, q: IVec3| w.light_at(q).unwrap().1;
        for (d, want) in [
            (IVec3::X, 14),
            (IVec3::Z, 14),
            (IVec3::new(1, 0, 1), 13),
            (IVec3::NEG_X, 14),
            (IVec3::new(1, 3, 1), 10),
        ] {
            assert_eq!(block(&w, p + d), want, "{d}");
        }
        let cols: std::collections::BTreeSet<_> = r.dirty.iter().map(|c| (c.0.x, c.0.z)).collect();
        assert!(cols.contains(&(3, 3)) && cols.contains(&(2, 2)), "{cols:?}");
        assert_fresh(&w, &around(), "lit corner");
        edit(&mut w, &mut s, &[(p, Block::Air)]);
        for d in [IVec3::X, IVec3::Z, IVec3::new(1, 0, 1), IVec3::ZERO] {
            assert_eq!(block(&w, p + d), 0, "{d}");
        }
        assert_fresh(&w, &around(), "removed");
    }

    /// Removing one of two adjacent emitters keeps the other's field.
    #[test]
    fn adjacent_emitters() {
        let mut w = flat();
        let mut s = EditScratch::default();
        let o = CENTRE.origin();
        let p = IVec3::new(o.x + 8, 70, o.y + 8);
        edit(
            &mut w,
            &mut s,
            &[(p, Block::Glowstone), (p + IVec3::X, Block::Lamp)],
        );
        assert_eq!(w.light_at(p - IVec3::X).unwrap().1, 14);
        assert_eq!(w.light_at(p + IVec3::X * 2).unwrap().1, 13);
        edit(&mut w, &mut s, &[(p, Block::Air)]);
        assert_eq!(w.light_at(p).unwrap().1, 13, "the lamp lights the hole");
        assert_eq!(w.light_at(p - IVec3::X).unwrap().1, 12);
        assert_fresh(&w, &around(), "one removed");
    }

    /// The dirty set: a padding cell marks both chunks; a chunk corner up
    /// to 8; nothing outside the 3×3.
    #[test]
    fn dirty_sets() {
        let mut w = flat();
        let (chunks, lights) = w.light_parts_mut();
        let mut v = ChunkView::new(
            chunks,
            lights,
            ColumnPos(CENTRE.0 - IVec2::ONE),
            IVec2::splat(3),
        );
        v.ch = LightChannel::Block;
        let o = CENTRE.origin();
        v.set(v.cell(IVec3::new(o.x + 5, 100, o.y + 5)), 3);
        assert_eq!(v.dirty.count_ones(), 1);
        v.dirty = 0;
        v.set(v.cell(IVec3::new(o.x, 100, o.y + 5)), 3);
        assert_eq!(v.dirty.count_ones(), 2, "x border");
        v.dirty = 0;
        v.set(v.cell(IVec3::new(o.x + 31, 95, o.y + 31)), 3);
        assert_eq!(v.dirty.count_ones(), 8, "chunk corner");
        v.dirty = 0;
        v.set(v.cell(IVec3::new(o.x + 31, 0, o.y + 31)), 3);
        assert_eq!(v.dirty.count_ones(), 4, "nothing below the floor");
        let dirty = v.finish();
        assert!(
            dirty
                .iter()
                .all(|c| (1..=3).contains(&c.0.x) && (1..=3).contains(&c.0.z))
        );
    }

    /// The reference agrees with the static pass on a flat world (sanity
    /// of the test helpers themselves).
    #[test]
    fn reference_agrees_on_flat_world() {
        let w = flat();
        let r = Reference::new(&w, 0, 0, 5);
        assert_column_matches(&w, &r, CENTRE, "flat");
    }
}
