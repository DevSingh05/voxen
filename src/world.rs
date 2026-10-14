//! The voxel world: a sparse map of 32³ chunks.

use glam::{IVec3, UVec3};
use rustc_hash::FxHashMap;

use crate::block::{Block, Face};
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos, local_index, split};
use crate::mesh::{MeshInput, PADDED, padded_index};

/// Everything below this chunk Y is solid, immutable stone: no chunk is ever
/// stored there, `get_block` reads `Stone`, edits are refused and the mesher
/// treats it as opaque, so the world's underside (never visible) makes no
/// faces. One rule by coordinate, so meshing, raycasts and physics agree.
pub const WORLD_FLOOR_CHUNK_Y: i32 = 0;

/// Whether chunk `pos` lies in the solid region below the world floor.
pub fn below_floor(pos: ChunkPos) -> bool {
    pos.0.y < WORLD_FLOOR_CHUNK_Y
}

/// The chunks whose mesh input contains an edited voxel: the owner plus up to
/// 7 neighbours. A fixed array, so `set_block` never allocates.
#[derive(Clone, Copy, Debug)]
pub struct DirtyChunks {
    chunks: [ChunkPos; 8],
    len: usize,
}

impl DirtyChunks {
    pub fn as_slice(&self) -> &[ChunkPos] {
        &self.chunks[..self.len]
    }
}

#[derive(Default)]
pub struct World {
    chunks: FxHashMap<ChunkPos, Chunk>,
    /// Bumped on every change to any chunk (edit, insert, remove). Snapshots
    /// are stamped with it, so of two meshes for one position the higher
    /// epoch saw newer data for all 27 chunks it read, whatever happened in
    /// between (neighbour edits, regeneration, unload and reload). A `u64`
    /// never wraps in practice, so plain `<` is a correct comparison.
    epoch: u64,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a chunk, returning the old one. Chunks below the
    /// floor are refused (a caller bug: that region is defined to be stone).
    ///
    /// Phase 3: inserting a chunk changes the padding of its 26 neighbours,
    /// which must be remeshed once their own neighbourhoods are complete.
    pub fn insert_chunk(&mut self, pos: ChunkPos, chunk: Chunk) -> Option<Chunk> {
        debug_assert!(!below_floor(pos), "chunk {pos:?} is below the floor");
        if below_floor(pos) {
            return None;
        }
        self.epoch += 1;
        self.chunks.insert(pos, chunk)
    }

    #[allow(dead_code, reason = "Phase 3 unloads chunks; used by tests")]
    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Chunk> {
        self.epoch += 1;
        self.chunks.remove(&pos)
    }

    /// The current change counter; see the `epoch` field.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[allow(dead_code, reason = "used by tests; Phase 3 streaming queries it")]
    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        self.chunks.get(&pos)
    }

    pub fn chunks(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)> {
        self.chunks.iter().map(|(p, c)| (*p, c))
    }

    /// Chunk positions in a deterministic (sorted) order, so parallel meshing
    /// and benchmarks don't depend on hash-map iteration order.
    pub fn sorted_positions(&self) -> Vec<ChunkPos> {
        let mut v: Vec<ChunkPos> = self.chunks.keys().copied().collect();
        v.sort_unstable();
        v
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// The block at a world position: `Stone` below the floor, `Air` where
    /// no chunk is loaded.
    pub fn get_block(&self, p: IVec3) -> Block {
        let (c, l) = split(p);
        if below_floor(c) {
            return Block::Stone;
        }
        self.chunks.get(&c).map_or(Block::Air, |chunk| chunk.get(l))
    }

    /// Sets a block in a loaded chunk and returns every chunk whose mesh
    /// input contains this voxel: the owner plus one neighbour per axis where
    /// the local coordinate is 0 or 31, and their combinations (minus any
    /// below the floor, which are never meshed).
    ///
    /// Returns `None` and changes nothing when the chunk isn't loaded or is
    /// below the floor. Silently creating an air chunk would lose the edit
    /// once Phase 3 generation inserts the real chunk over it.
    ///
    /// Dirtying follows the padded snapshot (which includes edge and corner
    /// neighbours for Phase 5 AO), not just face adjacency.
    pub fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
        let (c, l) = split(p);
        self.chunks.get_mut(&c)?.set(l, b);
        self.epoch += 1;

        let side = |v: u32| -> i32 {
            match v {
                0 => -1,
                v if v == CHUNK_SIZE as u32 - 1 => 1,
                _ => 0,
            }
        };
        let d = IVec3::new(side(l.x), side(l.y), side(l.z));
        let mut out = DirtyChunks {
            chunks: [c; 8],
            len: 0,
        };
        // Every subset of the non-zero axes; the empty subset is the owner.
        for mask in 0..8 {
            let pick = IVec3::new(mask & 1, (mask >> 1) & 1, (mask >> 2) & 1);
            if (pick * d.abs()) != pick {
                continue; // picks an axis that isn't on a border
            }
            let n = c.offset(pick * d);
            if below_floor(n) {
                continue;
            }
            out.chunks[out.len] = n;
            out.len += 1;
        }
        Some(out)
    }

    /// Like [`World::set_block`], but first loads an all-air chunk if needed.
    /// For building small scenes and tests from nothing, where no generator
    /// could later overwrite the chunk. Returns `None` only below the floor.
    pub fn set_block_or_load(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
        let c = ChunkPos::of_block(p);
        if !self.chunks.contains_key(&c) && !below_floor(c) {
            self.insert_chunk(c, Chunk::uniform(Block::Air));
        }
        self.set_block(p, b)
    }

    /// Owned, padded 34³ snapshot of a chunk and its 26 neighbours for meshing.
    ///
    /// Returns `None` when the chunk can't produce faces: it is absent, all
    /// air, or fully opaque with every face neighbour's touching border layer
    /// also fully opaque (checked in O(1) from per-chunk counters, so buried
    /// chunks under dense terrain skip the 34³ copy too). Missing neighbours
    /// read as air, except below [`WORLD_FLOOR_CHUNK_Y`], where they read as
    /// stone.
    ///
    /// The snapshot is stamped with [`World::epoch`] for staleness checks.
    pub fn mesh_input(&self, pos: ChunkPos) -> Option<MeshInput> {
        let center = self.chunks.get(&pos)?;
        if center.uniform_block() == Some(Block::Air) {
            return None;
        }

        // The 27 chunks of the 3×3×3 neighbourhood, indexed (dx+1)+(dz+1)*3+(dy+1)*9.
        let mut near: [Option<&Chunk>; 27] = [None; 27];
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    near[nb_index(dx, dy, dz)] =
                        self.chunks.get(&pos.offset(IVec3::new(dx, dy, dz)));
                }
            }
        }
        let missing = |dy: i32| {
            if pos.0.y + dy < WORLD_FLOOR_CHUNK_Y {
                Block::Stone
            } else {
                Block::Air
            }
        };

        if center.is_fully_opaque() {
            // Only border faces are possible; each is hidden if the neighbour
            // across it has a fully opaque layer facing back at us.
            let buried = Face::ALL.iter().all(|&f| {
                let [dx, dy, dz] = f.normal();
                near[nb_index(dx, dy, dz)]
                    .map_or(missing(dy).is_opaque(), |c| c.face_opaque(f.opposite()))
            });
            if buried {
                return None;
            }
        }

        let mut blocks = MeshInput::empty_blocks();
        let n = CHUNK_SIZE as usize;

        // Centre: row copies from dense storage, or a fill for uniform chunks.
        match center.as_dense() {
            Some(dense) => {
                for y in 0..n {
                    for z in 0..n {
                        let src = local_index(UVec3::new(0, y as u32, z as u32));
                        let dst = padded_index(1, y + 1, z + 1);
                        blocks[dst..dst + n].copy_from_slice(&dense[src..src + n]);
                    }
                }
            }
            None => {
                let b = center.uniform_block().expect("non-dense chunk is uniform");
                for y in 0..n {
                    for z in 0..n {
                        let dst = padded_index(1, y + 1, z + 1);
                        blocks[dst..dst + n].fill(b);
                    }
                }
            }
        }

        // Border shell: one layer from each of the 26 neighbours.
        let axis = |p: usize| -> (i32, u32) {
            let d = if p == 0 {
                -1
            } else if p == PADDED - 1 {
                1
            } else {
                0
            };
            (d, (p as i32 - 1).rem_euclid(CHUNK_SIZE) as u32)
        };
        for y in 0..PADDED {
            let y_border = y == 0 || y == PADDED - 1;
            for z in 0..PADDED {
                let z_border = z == 0 || z == PADDED - 1;
                let mut write = |x: usize| {
                    let ((dx, lx), (dy, ly), (dz, lz)) = (axis(x), axis(y), axis(z));
                    let b = near[nb_index(dx, dy, dz)]
                        .map_or(missing(dy), |c| c.get(UVec3::new(lx, ly, lz)));
                    blocks[padded_index(x, y, z)] = b;
                };
                if y_border || z_border {
                    (0..PADDED).for_each(&mut write);
                } else {
                    write(0);
                    write(PADDED - 1);
                }
            }
        }

        Some(MeshInput {
            pos,
            epoch: self.epoch,
            blocks,
        })
    }
}

fn nb_index(dx: i32, dy: i32, dz: i32) -> usize {
    ((dx + 1) + (dz + 1) * 3 + (dy + 1) * 9) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_set_across_negative_chunks() {
        let mut w = World::new();
        for p in [
            IVec3::new(-1, 0, 0),
            IVec3::new(-32, 5, -33),
            IVec3::new(31, 31, 32),
        ] {
            assert_eq!(w.get_block(p), Block::Air);
            w.set_block_or_load(p, Block::Stone);
            assert_eq!(w.get_block(p), Block::Stone);
        }
        assert_eq!(w.get_block(IVec3::new(0, 0, 0)), Block::Air);
        assert!(w.chunk(ChunkPos::new(-1, 0, 0)).is_some());
        assert!(w.chunk(ChunkPos::new(-1, 0, -2)).is_some());
    }

    fn dirty_set(p: IVec3) -> Vec<ChunkPos> {
        let mut w = World::new();
        let mut v = w
            .set_block_or_load(p, Block::Stone)
            .unwrap()
            .as_slice()
            .to_vec();
        let n = v.len();
        v.sort();
        v.dedup();
        assert_eq!(v.len(), n, "dirty chunks must be distinct");
        v
    }

    #[test]
    fn dirty_chunk_counts() {
        assert_eq!(dirty_set(IVec3::new(5, 5, 5)), vec![ChunkPos::new(0, 0, 0)]);
        let face = dirty_set(IVec3::new(0, 5, 5));
        assert_eq!(face, vec![ChunkPos::new(-1, 0, 0), ChunkPos::new(0, 0, 0)]);
        assert_eq!(dirty_set(IVec3::new(0, 31, 5)).len(), 4);
        let corner = dirty_set(IVec3::new(0, 32, 0));
        assert_eq!(corner.len(), 8);
        assert!(corner.contains(&ChunkPos::new(-1, 0, -1)));
        // Chunks below the floor are never meshed, so never dirty.
        let floor = dirty_set(IVec3::ZERO);
        assert_eq!(floor.len(), 4);
        assert!(floor.iter().all(|c| !below_floor(*c)));
        // Negative side: local 31 dirties the +1 neighbour.
        let neg = dirty_set(IVec3::new(-1, 5, 5));
        assert_eq!(neg, vec![ChunkPos::new(-1, 0, 0), ChunkPos::new(0, 0, 0)]);
    }

    /// Each of the 26 neighbours contributes the right voxel to the padding:
    /// place a distinct marker at the neighbour voxel adjacent to the centre
    /// chunk and check it lands in the matching padded cell.
    #[test]
    fn mesh_input_copies_all_26_neighbours() {
        let markers = [Block::Grass, Block::Dirt, Block::Sand];
        let center = ChunkPos::new(-1, 2, 0);
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if (dx, dy, dz) == (0, 0, 0) {
                        continue;
                    }
                    let mut w = World::new();
                    w.set_block_or_load(center.origin() + IVec3::new(5, 5, 5), Block::Stone);
                    let marker = markers[nb_index(dx, dy, dz) % 3];
                    // Padded coordinate on each axis, and the world voxel it mirrors.
                    let pad = |d: i32| match d {
                        -1 => 0usize,
                        1 => PADDED - 1,
                        _ => 7,
                    };
                    let (px, py, pz) = (pad(dx), pad(dy), pad(dz));
                    let world =
                        center.origin() + IVec3::new(px as i32 - 1, py as i32 - 1, pz as i32 - 1);
                    w.set_block_or_load(world, marker);
                    let input = w.mesh_input(center).unwrap();
                    assert_eq!(
                        input.blocks[padded_index(px, py, pz)],
                        marker,
                        "dir {dx},{dy},{dz}"
                    );
                    // And nothing else in the shell picked it up.
                    let count = input.blocks.iter().filter(|&&b| b == marker).count();
                    assert_eq!(count, 1, "dir {dx},{dy},{dz}");
                }
            }
        }
    }

    #[test]
    fn missing_neighbours_follow_floor_rule() {
        let mut w = World::new();
        w.set_block_or_load(IVec3::new(3, 3, 3), Block::Stone);
        let input = w.mesh_input(ChunkPos::new(0, 0, 0)).unwrap();
        assert_eq!(
            input.blocks[padded_index(5, 0, 5)],
            Block::Stone,
            "below floor"
        );
        assert_eq!(
            input.blocks[padded_index(5, PADDED - 1, 5)],
            Block::Air,
            "above"
        );
        assert_eq!(input.blocks[padded_index(0, 5, 5)], Block::Air, "side");
        assert_eq!(input.blocks[padded_index(4, 4, 4)], Block::Stone, "centre");
    }

    /// Edits never create chunks: a write into an unloaded chunk would be
    /// lost when generation later inserts the real one.
    #[test]
    fn set_block_refuses_unloaded_and_below_floor() {
        let mut w = World::new();
        let p = IVec3::new(3, 100, 3);
        assert!(w.set_block(p, Block::Stone).is_none());
        assert_eq!(w.len(), 0, "no chunk was created");
        w.insert_chunk(ChunkPos::of_block(p), Chunk::uniform(Block::Air));
        assert!(w.set_block(p, Block::Stone).is_some());
        assert_eq!(w.get_block(p), Block::Stone);

        // Below the floor: solid stone, read-only, and no chunk appears.
        let below = IVec3::new(3, -1, 3);
        assert_eq!(w.get_block(below), Block::Stone);
        assert!(w.set_block_or_load(below, Block::Air).is_none());
        assert_eq!(w.get_block(below), Block::Stone);
        assert!(w.chunk(ChunkPos::new(0, -1, 0)).is_none());
    }

    /// Every change to any chunk advances the epoch, including wholesale
    /// replacement and removal, so snapshot stamps are strictly ordered.
    #[test]
    fn epoch_advances_on_every_change() {
        let mut w = World::new();
        let pos = ChunkPos::new(0, 1, 0);
        let mut last = w.epoch();
        let mut check = |w: &World, what: &str| {
            assert!(w.epoch() > last, "{what}");
            last = w.epoch();
        };
        w.insert_chunk(pos, Chunk::uniform(Block::Air));
        check(&w, "insert");
        w.set_block(pos.origin(), Block::Stone);
        check(&w, "edit");
        w.insert_chunk(pos, Chunk::uniform(Block::Air));
        check(&w, "replace");
        w.remove_chunk(pos);
        check(&w, "remove");
        let input_epoch = |w: &mut World| {
            w.set_block_or_load(pos.origin(), Block::Dirt);
            w.mesh_input(pos).unwrap().epoch
        };
        assert_eq!(input_epoch(&mut w), w.epoch(), "snapshots carry the epoch");
    }

    /// A dense chunk whose bordering layer is solid hides a uniform-stone
    /// chunk just as well as a uniform one: the snapshot is skipped.
    #[test]
    fn buried_under_dense_neighbours_is_skipped() {
        let mut w = World::new();
        let centre = ChunkPos::new(0, 1, 0);
        for f in Face::ALL {
            let [x, y, z] = f.normal();
            w.insert_chunk(
                centre.offset(IVec3::new(x, y, z)),
                Chunk::uniform(Block::Stone),
            );
        }
        w.insert_chunk(centre, Chunk::uniform(Block::Stone));
        // Terrain above: dense, with air everywhere except its bottom layer.
        let above = centre.offset(IVec3::Y);
        let mut blocks = crate::chunk::dense_filled(Block::Air);
        for z in 0..32 {
            for x in 0..32 {
                blocks[local_index(UVec3::new(x, 0, z))] = Block::Dirt;
            }
        }
        w.insert_chunk(above, Chunk::from_dense(blocks));
        assert!(w.chunk(above).unwrap().as_dense().is_some());
        assert!(w.mesh_input(centre).is_none(), "buried under dense terrain");

        // A hole in that layer exposes the centre's top face.
        w.set_block(above.origin() + IVec3::new(7, 0, 9), Block::Air);
        assert!(w.mesh_input(centre).is_some());
        // Refilling it hides the centre again.
        w.set_block(above.origin() + IVec3::new(7, 0, 9), Block::Stone);
        assert!(w.mesh_input(centre).is_none());

        // A dense but fully opaque centre is skippable too.
        w.set_block(centre.origin() + IVec3::new(4, 4, 4), Block::Dirt);
        assert!(w.chunk(centre).unwrap().as_dense().is_some());
        assert!(w.mesh_input(centre).is_none());
    }

    #[test]
    fn mesh_input_skips_empty_and_buried_chunks() {
        let mut w = World::new();
        assert!(w.mesh_input(ChunkPos::new(0, 0, 0)).is_none(), "absent");
        w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::uniform(Block::Air));
        assert!(w.mesh_input(ChunkPos::new(0, 1, 0)).is_none(), "all air");

        // Uniform stone at y=0 enclosed by stone on 4 sides and above; below
        // is the world floor.
        for d in [
            IVec3::ZERO,
            IVec3::X,
            -IVec3::X,
            IVec3::Z,
            -IVec3::Z,
            IVec3::Y,
        ] {
            w.insert_chunk(ChunkPos(d), Chunk::uniform(Block::Stone));
        }
        assert!(w.mesh_input(ChunkPos::new(0, 0, 0)).is_none(), "buried");
        // Exposing one side makes it meshable.
        w.remove_chunk(ChunkPos::new(1, 0, 0));
        assert!(w.mesh_input(ChunkPos::new(0, 0, 0)).is_some());
    }
}
