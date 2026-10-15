//! The voxel world: a sparse map of 32³ chunks.
//!
//! Chunks are shared as `Arc<Chunk>` so a mesh job can capture its 27-chunk
//! neighbourhood with 27 refcount bumps instead of a copy on the main thread
//! ([`World::mesh_plan`]). Edits go through `Arc::make_mut`, which copies a
//! chunk only while a worker still holds the old one: copy-on-write.
//!
//! Light (Phase 5a) lives in a second map of `Arc<ChunkLight>` beside the
//! blocks, so relighting never copies blocks a mesh job still holds.

use std::sync::Arc;

use glam::{IVec3, UVec3};
use rustc_hash::FxHashMap;

use crate::block::{Block, Face};
use crate::chunk::{CHUNK_SIZE, Chunk, ChunkPos, ColumnPos, local_index, split};
use crate::light::{ChunkLight, MAX_LEVEL};
use crate::mesh::{MeshInput, PADDED, padded_index};
use crate::settings::MeshOpts;

/// Everything below this chunk Y is solid, immutable stone: no chunk is ever
/// stored there, `get_block` reads `Stone`, edits are refused and the mesher
/// treats it as opaque, so the world's underside (never visible) makes no
/// faces. One rule by coordinate, so meshing, raycasts and physics agree.
pub const WORLD_FLOOR_CHUNK_Y: i32 = 0;

/// At or above this chunk Y everything is air by coordinate: nothing is
/// stored, `get_block` reads `Air` and edits are refused. The world is
/// y ∈ [0, 256); terrain is bounded well below the top (worldgen
/// `MAX_HEIGHT` plus tree height). A taller world is this constant plus the
/// terrain bound.
pub const WORLD_TOP_CHUNK_Y: i32 = 8;

/// Chunks per column: every loaded column stores all of them (uniform air
/// costs a few bytes), so vertical neighbours always exist.
pub const COLUMN_CHUNKS: usize = (WORLD_TOP_CHUNK_Y - WORLD_FLOOR_CHUNK_Y) as usize;

/// Whether chunk `pos` lies in the solid region below the world floor.
pub fn below_floor(pos: ChunkPos) -> bool {
    pos.0.y < WORLD_FLOOR_CHUNK_Y
}

/// Whether chunk `pos` lies in the empty region above the world top.
pub fn above_top(pos: ChunkPos) -> bool {
    pos.0.y >= WORLD_TOP_CHUNK_Y
}

/// The block every voxel of an absent chunk at `pos` reads as: stone below
/// the floor, air everywhere else (above the top, or not loaded).
fn missing_block(pos: ChunkPos) -> Block {
    if below_floor(pos) {
        Block::Stone
    } else {
        Block::Air
    }
}

/// The world's chunks by position.
pub type ChunkMap = FxHashMap<ChunkPos, Arc<Chunk>>;
/// The world's light by chunk position.
pub type LightMap = FxHashMap<ChunkPos, Arc<ChunkLight>>;

/// The packed light (`sky << 4 | block`) every voxel of an absent chunk
/// at `pos` reads as: open sky inside the world (unlit or unloaded, the
/// Phase 4 look) and above it, darkness below the floor.
fn missing_light(pos: ChunkPos) -> u8 {
    if below_floor(pos) { 0 } else { MAX_LEVEL << 4 }
}

/// Per block id: the packed light an opaque voxel shows its neighbours'
/// faces (no sky, its emission as block light), or `None` if not opaque.
const OPAQUE_LIGHT: [Option<u8>; 256] = {
    let mut t = [Some(0u8); 256];
    let mut i = 0;
    while i < Block::ALL.len() {
        let b = Block::ALL[i];
        t[i] = if b.light_opacity() >= MAX_LEVEL {
            Some(b.emission())
        } else {
            None
        };
        i += 1;
    }
    t
};

/// What meshing chunk `pos` needs, decided on the main thread in O(1).
#[allow(
    clippy::large_enum_variant,
    reason = "built once per job and moved straight into it; boxing would add an allocation"
)]
pub enum MeshPlan {
    /// No chunk at `pos`: nothing to mesh.
    Absent,
    /// All air, or fully buried: the mesh is empty. Upsert
    /// `ChunkMesh::empty(pos, epoch)` to order it like any other result.
    Empty { epoch: u64 },
    /// Faces are possible: mesh this neighbourhood (on a worker).
    Job(Neighbourhood),
    /// The world requires light ([`World::streamed`]) and a loaded chunk
    /// of the neighbourhood has none yet: wait. Meshing now would show it
    /// as open sky (full-bright caves).
    Unlit,
}

/// Owned, `Send` capture of a chunk and its 26 neighbours, stamped with the
/// world epoch at capture time. Cheap to build (27 `Arc` clones); a worker
/// turns it into the padded [`MeshInput`].
pub struct Neighbourhood {
    pub pos: ChunkPos,
    pub epoch: u64,
    chunks: [Option<Arc<Chunk>>; 27],
    /// Their light (`None` = unlit or absent: reads as [`missing_light`]).
    lights: [Option<Arc<ChunkLight>>; 27],
    opts: MeshOpts,
}

impl Neighbourhood {
    /// Copies the centre chunk and one voxel layer of every neighbour into a
    /// padded 34³ snapshot. Missing neighbours read as [`missing_block`].
    pub fn to_mesh_input(&self) -> MeshInput {
        let pos = self.pos;
        let near = &self.chunks;
        let center = near[nb_index(0, 0, 0)]
            .as_deref()
            .expect("a neighbourhood always has its centre");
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
                    let b = near[nb_index(dx, dy, dz)].as_deref().map_or_else(
                        || missing_block(pos.offset(IVec3::new(dx, dy, dz))),
                        |c| c.get(UVec3::new(lx, ly, lz)),
                    );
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

        let light = self.light_snapshot(&blocks);
        MeshInput {
            pos,
            epoch: self.epoch,
            blocks,
            light,
            opts: self.opts,
        }
    }

    /// The padded light snapshot, `sky << 4 | block` per voxel, with opaque
    /// voxels written as their effective value (no sky, their emission), so
    /// the mesher never sees "don't care" levels.
    fn light_snapshot(
        &self,
        blocks: &[Block; crate::mesh::PADDED_VOLUME],
    ) -> Box<[u8; crate::mesh::PADDED_VOLUME]> {
        let pos = self.pos;
        let n = CHUNK_SIZE as usize;
        let mut light = MeshInput::empty_light();
        let full = ChunkLight::FULL_SKY;
        let centre = self.lights[nb_index(0, 0, 0)].as_deref().unwrap_or(&full);
        match (&centre.sky, &centre.block) {
            (crate::light::Nibbles::Uniform(s), crate::light::Nibbles::Uniform(b)) => {
                let v = s << 4 | b;
                for y in 0..n {
                    for z in 0..n {
                        let dst = padded_index(1, y + 1, z + 1);
                        light[dst..dst + n].fill(v);
                    }
                }
            }
            (sky, block) => {
                for y in 0..n {
                    for z in 0..n {
                        let src = local_index(UVec3::new(0, y as u32, z as u32));
                        let dst = padded_index(1, y + 1, z + 1);
                        for x in 0..n {
                            light[dst + x] = sky.get(src + x) << 4 | block.get(src + x);
                        }
                    }
                }
            }
        }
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
                    let i = nb_index(dx, dy, dz);
                    let v = match (&self.chunks[i], self.lights[i].as_deref()) {
                        (Some(_), Some(l)) => {
                            let li = local_index(UVec3::new(lx, ly, lz));
                            l.sky.get(li) << 4 | l.block.get(li)
                        }
                        _ => missing_light(pos.offset(IVec3::new(dx, dy, dz))),
                    };
                    light[padded_index(x, y, z)] = v;
                };
                if y_border || z_border {
                    (0..PADDED).for_each(&mut write);
                } else {
                    write(0);
                    write(PADDED - 1);
                }
            }
        }
        for (l, b) in light.iter_mut().zip(blocks.iter()) {
            if let Some(v) = OPAQUE_LIGHT[*b as usize] {
                *l = v;
            }
        }
        light
    }
}

/// The chunks whose mesh input contains an edited voxel: the owner plus up to
/// 7 neighbours. A fixed array, so `set_block` never allocates.
#[derive(Clone, Copy, Debug)]
pub struct DirtyChunks {
    chunks: [ChunkPos; 8],
    len: usize,
    /// The block before the edit (the relight needs it).
    pub old: Block,
}

impl DirtyChunks {
    pub fn as_slice(&self) -> &[ChunkPos] {
        &self.chunks[..self.len]
    }
}

#[derive(Default)]
pub struct World {
    chunks: FxHashMap<ChunkPos, Arc<Chunk>>,
    /// Light per chunk. A chunk without an entry is unlit: it reads as open
    /// sky when meshed (tiny scenes and tests that never run a light pass),
    /// unless `light_required`.
    lights: FxHashMap<ChunkPos, Arc<ChunkLight>>,
    /// Missing light is an error, not open sky: `mesh_plan` answers
    /// [`MeshPlan::Unlit`] and the edit relight refuses. Set for streamed
    /// worlds, whose every chunk gets light before it may be meshed.
    light_required: bool,
    /// Settings baked into mesh snapshots (leaves mode).
    mesh_opts: MeshOpts,
    /// Bumped on every change to any chunk (edit, insert, remove). Snapshots
    /// are stamped with it, so of two meshes for one position the higher
    /// epoch saw newer data for all 27 chunks it read, whatever happened in
    /// between (neighbour edits, regeneration, unload and reload). A `u64`
    /// never wraps in practice, so plain `<` is a correct comparison.
    epoch: u64,
    /// Columns changed by [`World::set_block`] since their chunks were
    /// loaded, with the epoch of the last edit. Recorded here, not by each
    /// caller, so every write path (player edits, scripts, later saves)
    /// survives unloading; the streamer drains it with
    /// [`World::take_column_edited`] and checks light results against it
    /// ([`World::last_edit_epoch`]).
    edited_columns: FxHashMap<ColumnPos, u64>,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    /// A world for the streamer: missing light is never read as open sky
    /// (see `light_required`), so a meshing path that skips the light stage
    /// (a later insert path, disk loads) waits instead of showing full-bright
    /// caves.
    pub fn streamed() -> Self {
        Self {
            light_required: true,
            ..Self::default()
        }
    }

    /// Whether missing light is an error ([`World::streamed`]).
    pub fn light_required(&self) -> bool {
        self.light_required
    }

    /// Inserts or replaces a chunk, returning the old one. Chunks below the
    /// floor or above the top are refused (a caller bug: those regions are
    /// defined by coordinate).
    ///
    /// Inserting a chunk changes the padding of its 26 neighbours; the
    /// streamer owns readiness and remeshes them (`stream.rs`).
    pub fn insert_chunk(&mut self, pos: ChunkPos, chunk: Chunk) -> Option<Arc<Chunk>> {
        self.insert_chunk_arc(pos, Arc::new(chunk))
    }

    /// [`World::insert_chunk`] for a chunk that is already shared (worker
    /// output).
    pub fn insert_chunk_arc(&mut self, pos: ChunkPos, chunk: Arc<Chunk>) -> Option<Arc<Chunk>> {
        debug_assert!(
            !below_floor(pos) && !above_top(pos),
            "chunk {pos:?} is outside the world's height"
        );
        if below_floor(pos) || above_top(pos) {
            return None;
        }
        self.epoch += 1;
        // A freshly inserted chunk has no light until its column's job lands.
        self.lights.remove(&pos);
        self.chunks.insert(pos, chunk)
    }

    pub fn remove_chunk(&mut self, pos: ChunkPos) -> Option<Arc<Chunk>> {
        self.epoch += 1;
        self.lights.remove(&pos);
        self.chunks.remove(&pos)
    }

    /// The chunk's light, `None` if unlit.
    pub fn light(&self, pos: ChunkPos) -> Option<&Arc<ChunkLight>> {
        self.lights.get(&pos)
    }

    /// Replaces a loaded chunk's light (a light job's result). Bumps the
    /// epoch, so meshes snapshotted before are older than any after.
    pub fn set_light(&mut self, pos: ChunkPos, light: Arc<ChunkLight>) {
        debug_assert!(self.chunks.contains_key(&pos), "lighting absent {pos:?}");
        self.epoch += 1;
        self.lights.insert(pos, light);
    }

    /// The block and light maps, split for the edit relight view.
    pub fn light_parts_mut(&mut self) -> (&ChunkMap, &mut LightMap) {
        (&self.chunks, &mut self.lights)
    }

    /// Advances the epoch after an in-place relight.
    pub fn bump_epoch(&mut self) {
        self.epoch += 1;
    }

    /// The effective `(sky, block)` light at world block `p`: open sky above
    /// the top, darkness below the floor, `None` where the chunk is
    /// unloaded or unlit. F3 and `expect light` read it.
    pub fn light_at(&self, p: IVec3) -> Option<(u8, u8)> {
        let (c, l) = split(p);
        if above_top(c) {
            return Some((MAX_LEVEL, 0));
        }
        if below_floor(c) {
            return Some((0, 0));
        }
        let light = self.lights.get(&c)?;
        let chunk = self.chunks.get(&c)?;
        Some(light.effective(chunk.get(l), local_index(l)))
    }

    /// Light storage: (dense sky chunks, dense block chunks, heap bytes).
    pub fn light_storage(&self) -> (usize, usize, u64) {
        let (mut sky, mut block, mut bytes) = (0, 0, 0u64);
        for l in self.lights.values() {
            sky += l.sky.is_dense() as usize;
            block += l.block.is_dense() as usize;
            bytes += l.heap_bytes() as u64 + size_of::<ChunkLight>() as u64;
        }
        (sky, block, bytes + self.lights.capacity() as u64 * 24)
    }

    /// Settings baked into mesh snapshots.
    pub fn mesh_opts(&self) -> MeshOpts {
        self.mesh_opts
    }

    /// Changes the settings baked into meshes. The caller remeshes
    /// (`Streamer::set_mesh_opts`).
    pub fn set_mesh_opts(&mut self, opts: MeshOpts) {
        self.mesh_opts = opts;
    }

    /// Makes room for `chunks` in total without rehashing (a rehash of a big
    /// map is a frame spike when the render distance grows).
    pub fn reserve(&mut self, chunks: usize) {
        self.chunks
            .reserve(chunks.saturating_sub(self.chunks.len()));
        self.lights
            .reserve(chunks.saturating_sub(self.lights.len()));
    }

    /// Allocated map entries, for memory estimates.
    pub fn capacity(&self) -> usize {
        self.chunks.capacity()
    }

    /// The current change counter; see the `epoch` field.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[allow(dead_code, reason = "used by tests; Phase 4 queries it")]
    pub fn chunk(&self, pos: ChunkPos) -> Option<&Chunk> {
        self.chunks.get(&pos).map(|c| &**c)
    }

    /// The shared chunk, for capturing light jobs.
    pub fn chunk_arc(&self, pos: ChunkPos) -> Option<&Arc<Chunk>> {
        self.chunks.get(&pos)
    }

    pub fn chunks(&self) -> impl Iterator<Item = (ChunkPos, &Chunk)> {
        self.chunks.iter().map(|(p, c)| (*p, &**c))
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

    /// The block at a world position: `Stone` below the floor, `Air` above
    /// the top and where no chunk is loaded.
    pub fn get_block(&self, p: IVec3) -> Block {
        let (c, l) = split(p);
        self.chunks
            .get(&c)
            .map_or_else(|| missing_block(c), |chunk| chunk.get(l))
    }

    /// Like [`World::get_block`], but `None` inside the world's height where
    /// no chunk is loaded: gameplay must not treat unloaded terrain as air
    /// (the player would fall through it). Below the floor reads `Stone`, at
    /// or above the top `Air`, as everywhere else.
    pub fn block_if_loaded(&self, p: IVec3) -> Option<Block> {
        let (c, l) = split(p);
        match self.chunks.get(&c) {
            Some(chunk) => Some(chunk.get(l)),
            None if below_floor(c) || above_top(c) => Some(missing_block(c)),
            None => None,
        }
    }

    /// The highest solid block at (x, z), or `Some(-1)` (the floor) if the
    /// column has none; `None` if any chunk of the column isn't loaded.
    /// Uniform chunks are skipped without reading voxels.
    pub fn highest_solid(&self, x: i32, z: i32) -> Option<i32> {
        for cy in (WORLD_FLOOR_CHUNK_Y..WORLD_TOP_CHUNK_Y).rev() {
            let pos = ChunkPos::of_block(IVec3::new(x, cy * CHUNK_SIZE, z));
            let chunk = self.chunks.get(&pos)?;
            match chunk.uniform_block() {
                Some(b) if !b.is_solid() => continue,
                Some(_) => return Some(cy * CHUNK_SIZE + CHUNK_SIZE - 1),
                None => {}
            }
            let l = crate::chunk::local_of(IVec3::new(x, 0, z));
            for ly in (0..CHUNK_SIZE as u32).rev() {
                if chunk.get(UVec3::new(l.x, ly, l.z)).is_solid() {
                    return Some(cy * CHUNK_SIZE + ly as i32);
                }
            }
        }
        Some(WORLD_FLOOR_CHUNK_Y * CHUNK_SIZE - 1)
    }

    /// Sets a block in a loaded chunk and returns every chunk whose mesh
    /// input contains this voxel: the owner plus one neighbour per axis where
    /// the local coordinate is 0 or 31, and their combinations (minus any
    /// below the floor, which are never meshed).
    ///
    /// Returns `None` and changes nothing when the chunk isn't loaded (which
    /// includes below the floor and above the top). Silently creating an air
    /// chunk would lose the edit once generation inserts the real chunk.
    ///
    /// A chunk still held by an in-flight mesh job is copied first
    /// (`Arc::make_mut`), so the job keeps seeing its snapshot.
    ///
    /// Dirtying follows the padded snapshot (which includes edge and corner
    /// neighbours for Phase 5 AO), not just face adjacency.
    pub fn set_block(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
        let (c, l) = split(p);
        let chunk = Arc::make_mut(self.chunks.get_mut(&c)?);
        let old = chunk.get(l);
        chunk.set(l, b);
        self.epoch += 1;
        self.edited_columns
            .insert(ColumnPos::of_chunk(c), self.epoch);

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
            old,
        };
        // Every subset of the non-zero axes; the empty subset is the owner.
        for mask in 0..8 {
            let pick = IVec3::new(mask & 1, (mask >> 1) & 1, (mask >> 2) & 1);
            if (pick * d.abs()) != pick {
                continue; // picks an axis that isn't on a border
            }
            let n = c.offset(pick * d);
            if below_floor(n) || above_top(n) {
                continue;
            }
            out.chunks[out.len] = n;
            out.len += 1;
        }
        Some(out)
    }

    /// Columns edited since they loaded (autosave candidates).
    pub fn edited_columns(&self) -> impl Iterator<Item = ColumnPos> + '_ {
        self.edited_columns.keys().copied()
    }

    /// Whether `col` was edited since it loaded, clearing the record (the
    /// streamer calls this as it unloads the column).
    pub fn take_column_edited(&mut self, col: ColumnPos) -> bool {
        self.edited_columns.remove(&col).is_some()
    }

    /// The epoch of the last edit of `col` since it loaded (0 if none): a
    /// light result captured before it is stale.
    pub fn last_edit_epoch(&self, col: ColumnPos) -> u64 {
        self.edited_columns.get(&col).copied().unwrap_or(0)
    }

    /// Like [`World::set_block`], but first loads an all-air chunk if needed.
    /// For building small scenes and tests from nothing, where no generator
    /// could later overwrite the chunk. Returns `None` only below the floor.
    pub fn set_block_or_load(&mut self, p: IVec3, b: Block) -> Option<DirtyChunks> {
        let c = ChunkPos::of_block(p);
        if !self.chunks.contains_key(&c) && !below_floor(c) && !above_top(c) {
            self.insert_chunk(c, Chunk::uniform(Block::Air));
        }
        self.set_block(p, b)
    }

    /// Decides whether chunk `pos` can have faces and, if so, captures its
    /// 27-chunk neighbourhood stamped with the current epoch. O(1): 27 map
    /// lookups and the per-chunk counters, no voxel reads.
    ///
    /// `Empty` when the chunk is all air, or fully opaque with every face
    /// neighbour's touching border layer also fully opaque (buried). Missing
    /// neighbours read as air, except below [`WORLD_FLOOR_CHUNK_Y`], where
    /// they read as stone.
    pub fn mesh_plan(&self, pos: ChunkPos) -> MeshPlan {
        match self.faces_possible(pos) {
            None => return MeshPlan::Absent,
            Some(false) => return MeshPlan::Empty { epoch: self.epoch },
            Some(true) => {}
        }
        // The 27 chunks of the 3×3×3 neighbourhood, indexed by `nb_index`.
        let mut near: [Option<Arc<Chunk>>; 27] = Default::default();
        let mut lights: [Option<Arc<ChunkLight>>; 27] = Default::default();
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let p = pos.offset(IVec3::new(dx, dy, dz));
                    let i = nb_index(dx, dy, dz);
                    near[i] = self.chunks.get(&p).cloned();
                    lights[i] = self.lights.get(&p).cloned();
                    if self.light_required && near[i].is_some() && lights[i].is_none() {
                        return MeshPlan::Unlit;
                    }
                }
            }
        }
        MeshPlan::Job(Neighbourhood {
            pos,
            epoch: self.epoch,
            chunks: near,
            lights,
            opts: self.mesh_opts,
        })
    }

    /// Whether chunk `pos` can have any face, from the O(1) counters: `None`
    /// if absent, `Some(false)` if all air or buried (fully opaque, and every
    /// face neighbour's touching border layer is fully opaque too).
    pub fn faces_possible(&self, pos: ChunkPos) -> Option<bool> {
        let center = self.chunks.get(&pos)?;
        if center.uniform_block() == Some(Block::Air) {
            return Some(false);
        }
        if center.is_fully_opaque() {
            // Only border faces are possible; each is hidden if the neighbour
            // across it has a fully opaque layer facing back at us.
            let buried = Face::ALL.iter().all(|&f| {
                let n = pos.offset(IVec3::from(f.normal()));
                self.chunks.get(&n).map_or_else(
                    || missing_block(n).is_opaque(),
                    |c| c.face_opaque(f.opposite()),
                )
            });
            return Some(!buried);
        }
        Some(true)
    }

    /// Owned, padded 34³ snapshot of a chunk and its 26 neighbours, or `None`
    /// when [`World::mesh_plan`] finds no faces are possible. The Phase 2 API,
    /// kept for the static (startup and bench) path and tests.
    pub fn mesh_input(&self, pos: ChunkPos) -> Option<MeshInput> {
        match self.mesh_plan(pos) {
            MeshPlan::Job(nb) => Some(nb.to_mesh_input()),
            MeshPlan::Absent | MeshPlan::Empty { .. } | MeshPlan::Unlit => None,
        }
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
    fn block_if_loaded_distinguishes_unloaded() {
        let mut w = World::new();
        let p = IVec3::new(-5, 40, 70);
        assert_eq!(w.block_if_loaded(p), None, "not loaded");
        assert_eq!(w.get_block(p), Block::Air, "get_block still says air");
        assert_eq!(
            w.block_if_loaded(IVec3::new(-5, -1, 70)),
            Some(Block::Stone)
        );
        assert_eq!(w.block_if_loaded(IVec3::new(-5, 256, 70)), Some(Block::Air));
        w.set_block_or_load(p, Block::Sand);
        assert_eq!(w.block_if_loaded(p), Some(Block::Sand));
        assert_eq!(w.block_if_loaded(p + IVec3::Y), Some(Block::Air));
    }

    #[test]
    fn highest_solid_scans_the_column() {
        let mut w = World::new();
        assert_eq!(w.highest_solid(3, -4), None);
        let col = crate::chunk::ColumnPos::of_block(3, -4);
        for cy in 0..WORLD_TOP_CHUNK_Y {
            let b = if cy == 0 { Block::Stone } else { Block::Air };
            w.insert_chunk(col.chunk(cy), Chunk::uniform(b));
        }
        assert_eq!(w.highest_solid(3, -4), Some(31), "uniform stone chunk");
        w.set_block(IVec3::new(3, 100, -4), Block::Water);
        assert_eq!(w.highest_solid(3, -4), Some(31), "water isn't solid");
        w.set_block(IVec3::new(3, 70, -4), Block::Leaves);
        assert_eq!(w.highest_solid(3, -4), Some(70));
        assert_eq!(w.highest_solid(4, -4), Some(31), "per block column");
        w.remove_chunk(col.chunk(5));
        assert_eq!(w.highest_solid(3, -4), None, "a missing chunk");
    }

    #[test]
    fn world_top_is_air_and_read_only() {
        let mut w = World::new();
        let top = IVec3::new(3, WORLD_TOP_CHUNK_Y * 32, 3);
        assert_eq!(w.get_block(top), Block::Air);
        assert!(w.set_block_or_load(top, Block::Stone).is_none());
        assert_eq!(w.len(), 0);
        assert!(w.chunk(ChunkPos::new(0, 8, 0)).is_none());
        // An edit on the top layer of the last chunk never dirties above it.
        let dirty = w.set_block_or_load(top - IVec3::Y, Block::Stone).unwrap();
        assert!(dirty.as_slice().iter().all(|c| !above_top(*c)));
        assert_eq!(COLUMN_CHUNKS, 8);
    }

    /// `mesh_plan` agrees with the Phase 2 `mesh_input` semantics.
    /// A light-required world never meshes a chunk whose neighbourhood
    /// holds an unlit chunk (it would read as open sky); a plain one does.
    #[test]
    fn streamed_worlds_wait_for_light() {
        for (mut w, required) in [(World::new(), false), (World::streamed(), true)] {
            w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::uniform(Block::Stone));
            w.insert_chunk(ChunkPos::new(1, 1, 0), Chunk::uniform(Block::Air));
            let plan = w.mesh_plan(ChunkPos::new(0, 1, 0));
            assert_eq!(matches!(plan, MeshPlan::Unlit), required);
            assert_eq!(matches!(plan, MeshPlan::Job(_)), !required);
            for x in 0..2 {
                let pos = ChunkPos::new(x, 1, 0);
                w.set_light(pos, Arc::new(ChunkLight::FULL_SKY));
            }
            assert!(matches!(
                w.mesh_plan(ChunkPos::new(0, 1, 0)),
                MeshPlan::Job(_)
            ));
        }
    }

    #[test]
    fn mesh_plan_matches_mesh_input() {
        let mut w = World::new();
        assert!(matches!(
            w.mesh_plan(ChunkPos::new(0, 1, 0)),
            MeshPlan::Absent
        ));
        w.insert_chunk(ChunkPos::new(0, 1, 0), Chunk::uniform(Block::Air));
        let MeshPlan::Empty { epoch } = w.mesh_plan(ChunkPos::new(0, 1, 0)) else {
            panic!("all air is empty")
        };
        assert_eq!(epoch, w.epoch());
        w.set_block(IVec3::new(4, 40, 4), Block::Stone);
        let MeshPlan::Job(nb) = w.mesh_plan(ChunkPos::new(0, 1, 0)) else {
            panic!("one block has faces")
        };
        assert_eq!(nb.epoch, w.epoch());
        let a = nb.to_mesh_input();
        let b = w.mesh_input(ChunkPos::new(0, 1, 0)).unwrap();
        assert!(a.blocks == b.blocks && a.epoch == b.epoch && a.pos == b.pos);
    }

    /// A captured neighbourhood keeps seeing the data it captured after an
    /// edit (copy-on-write), while the world sees the edit.
    #[test]
    fn neighbourhood_is_copy_on_write() {
        let mut w = World::new();
        let pos = ChunkPos::new(0, 1, 0);
        let p = pos.origin() + IVec3::new(4, 4, 4);
        w.set_block_or_load(p, Block::Stone);
        let MeshPlan::Job(nb) = w.mesh_plan(pos) else {
            panic!()
        };
        w.set_block(p, Block::Dirt);
        w.set_block(p + IVec3::X, Block::Sand);
        assert_eq!(w.get_block(p), Block::Dirt);
        let input = nb.to_mesh_input();
        assert_eq!(input.blocks[padded_index(5, 5, 5)], Block::Stone);
        assert_eq!(input.blocks[padded_index(6, 5, 5)], Block::Air);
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

    #[test]
    fn set_block_records_the_edited_column() {
        let mut w = World::new();
        let p = IVec3::new(40, 5, -3);
        let col = ColumnPos::of_block(p.x, p.z);
        // A refused edit (unloaded chunk) records nothing.
        assert!(w.set_block(p, Block::Stone).is_none());
        assert!(!w.take_column_edited(col));
        w.set_block_or_load(p, Block::Stone);
        assert!(w.take_column_edited(col));
        assert!(!w.take_column_edited(col), "taking clears it");
    }
}
