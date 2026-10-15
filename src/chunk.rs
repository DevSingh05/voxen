//! Cubic 32³ chunks: size constants, chunk coordinates and block storage.
//!
//! 32 is chosen (see `docs/design/phase2-chunks.md` §2) so a padded axis
//! (32 + 2 = 34) fits one `u64` bitmask for Phase 6 binary meshing, local
//! coordinates fit 5 bits in the packed quad format, and the 512×128×512 test
//! world is only 1,024 chunks.

use glam::{IVec2, IVec3, UVec3};

use crate::block::{Block, Face};

pub const CHUNK_BITS: u32 = 5;
pub const CHUNK_SIZE: i32 = 1 << CHUNK_BITS;
pub const CHUNK_MASK: i32 = CHUNK_SIZE - 1;
pub const CHUNK_VOLUME: usize = 1 << (3 * CHUNK_BITS);

/// Chunk coordinate: world block = chunk * 32 + local.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ChunkPos(pub IVec3);

/// Lexicographic (x, y, z) order. glam vectors aren't `Ord`; this exists so
/// chunk lists can be sorted into a deterministic order.
impl Ord for ChunkPos {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.to_array().cmp(&other.0.to_array())
    }
}

impl PartialOrd for ChunkPos {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl ChunkPos {
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self(IVec3::new(x, y, z))
    }

    /// The chunk containing a world block. An arithmetic right shift equals
    /// `div_euclid(32)`, so -1 lands in chunk -1 rather than 0.
    pub fn of_block(world: IVec3) -> Self {
        Self(world >> CHUNK_BITS as i32)
    }

    /// World coordinate of this chunk's (0, 0, 0) block.
    pub fn origin(self) -> IVec3 {
        self.0 << CHUNK_BITS as i32
    }

    pub fn offset(self, d: IVec3) -> Self {
        Self(self.0 + d)
    }
}

/// Horizontal chunk coordinate `(cx, cz)`: a column of chunks. Streaming
/// generates, loads and unloads whole columns.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ColumnPos(pub IVec2);

impl ColumnPos {
    #[allow(dead_code, reason = "constructor for tests and tools")]
    pub const fn new(cx: i32, cz: i32) -> Self {
        Self(IVec2::new(cx, cz))
    }

    pub fn of_chunk(p: ChunkPos) -> Self {
        Self(IVec2::new(p.0.x, p.0.z))
    }

    /// The column containing world block (x, z).
    pub fn of_block(x: i32, z: i32) -> Self {
        Self(IVec2::new(x, z) >> CHUNK_BITS as i32)
    }

    /// The chunk of this column at chunk height `cy`.
    pub fn chunk(self, cy: i32) -> ChunkPos {
        ChunkPos::new(self.0.x, cy, self.0.y)
    }

    /// World x/z of the column's (0, 0) block.
    pub fn origin(self) -> IVec2 {
        self.0 << CHUNK_BITS as i32
    }
}

/// Lexicographic (cx, cz) order, for deterministic lists.
impl Ord for ColumnPos {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.to_array().cmp(&other.0.to_array())
    }
}

impl PartialOrd for ColumnPos {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Position of a world block within its chunk. Masking with 31 equals
/// `rem_euclid(32)` for two's-complement integers, so it's never negative.
pub fn local_of(world: IVec3) -> UVec3 {
    (world & IVec3::splat(CHUNK_MASK)).as_uvec3()
}

/// Splits a world block coordinate into (chunk, local).
///
/// To get the block containing a float position use `pos.floor().as_ivec3()`,
/// never `as i32`: truncation rounds -0.5 to 0 and puts it in the wrong block
/// (and the wrong chunk) on the negative side of every axis.
pub fn split(world: IVec3) -> (ChunkPos, UVec3) {
    (ChunkPos::of_block(world), local_of(world))
}

/// Inverse of [`split`].
#[allow(dead_code, reason = "coordinate API; Phase 4 raycasts use it")]
pub fn join(chunk: ChunkPos, local: UVec3) -> IVec3 {
    chunk.origin() + local.as_ivec3()
}

/// Storage index of a local position: X fastest, then Z, then Y outermost, so
/// horizontal slices are contiguous (handy for generation and top-down skylight).
pub const fn local_index(l: UVec3) -> usize {
    debug_assert!(l.x < CHUNK_SIZE as u32 && l.y < CHUNK_SIZE as u32 && l.z < CHUNK_SIZE as u32);
    (l.x | (l.z << CHUNK_BITS) | (l.y << (2 * CHUNK_BITS))) as usize
}

/// Block storage for one chunk.
///
/// Most chunks in a typical world are all sky or all stone, so `Uniform`
/// stores those in a single byte and lets the mesher skip them cheaply.
#[derive(Clone, Debug)]
pub enum ChunkData {
    Uniform(Block),
    Dense(Box<[Block; CHUNK_VOLUME]>),
}

/// One chunk's blocks plus a few counters kept in sync on every edit, so the
/// mesher can rule out "no faces possible" chunks in O(1) without reading the
/// 32 KB array (see `World::mesh_input`).
///
/// Staleness of meshes is tracked by the world-wide epoch in `World`, not
/// here: a per-chunk counter restarts whenever a chunk is replaced.
#[derive(Clone, Debug)]
pub struct Chunk {
    data: ChunkData,
    /// Voxels that are `Air`. At `CHUNK_VOLUME` the chunk collapses back to
    /// `Uniform(Air)`, so dug-out chunks stop costing a snapshot and 32 KB.
    air: u32,
    /// Voxels that aren't opaque (air included). 0 means fully opaque.
    non_opaque: u32,
    /// Bit `Face::index()` is set when the chunk's border layer on that face
    /// is entirely opaque, i.e. it hides every face of the neighbour behind it.
    opaque_faces: u8,
    /// Voxels that emit block light: light jobs skip the block-light pass
    /// in O(1) when none of their 72 chunks has any (almost always).
    emitters: u32,
}

/// Heap-allocates a full chunk array without building it on the stack first
/// (`Box::new([b; N])` can overflow the stack in debug builds).
pub fn dense_filled(b: Block) -> Box<[Block; CHUNK_VOLUME]> {
    vec![b; CHUNK_VOLUME]
        .into_boxed_slice()
        .try_into()
        .expect("length is CHUNK_VOLUME")
}

const ALL_FACES: u8 = (1 << 6) - 1;

/// The faces whose border layer contains local position `l` (0 to 3 of them).
fn border_faces(l: UVec3) -> u8 {
    let last = CHUNK_SIZE as u32 - 1;
    let mut bits = 0;
    for axis in 0..3 {
        // Face indices come in (+axis, -axis) pairs: PosX=0, NegX=1, ...
        if l[axis] == last {
            bits |= 1 << (2 * axis);
        }
        if l[axis] == 0 {
            bits |= 1 << (2 * axis + 1);
        }
    }
    bits
}

impl Chunk {
    pub fn uniform(b: Block) -> Self {
        let all = CHUNK_VOLUME as u32;
        Self {
            data: ChunkData::Uniform(b),
            air: if b == Block::Air { all } else { 0 },
            non_opaque: if b.is_opaque() { 0 } else { all },
            opaque_faces: if b.is_opaque() { ALL_FACES } else { 0 },
            emitters: if b.emission() > 0 { all } else { 0 },
        }
    }

    pub fn from_dense(blocks: Box<[Block; CHUNK_VOLUME]>) -> Self {
        let air = blocks.iter().filter(|&&b| b == Block::Air).count() as u32;
        let non_opaque = blocks.iter().filter(|b| !b.is_opaque()).count() as u32;
        let emitters = blocks.iter().filter(|b| b.emission() > 0).count() as u32;
        let mut chunk = Self {
            data: ChunkData::Dense(blocks),
            air,
            non_opaque,
            opaque_faces: 0,
            emitters,
        };
        for f in Face::ALL {
            if chunk.scan_face_opaque(f) {
                chunk.opaque_faces |= 1 << f.index();
            }
        }
        chunk.compact();
        chunk
    }

    pub fn get(&self, l: UVec3) -> Block {
        match &self.data {
            ChunkData::Uniform(b) => *b,
            ChunkData::Dense(blocks) => blocks[local_index(l)],
        }
    }

    /// The block at storage index `i` (`local_index` order).
    #[inline]
    pub fn get_index(&self, i: usize) -> Block {
        match &self.data {
            ChunkData::Uniform(b) => *b,
            ChunkData::Dense(blocks) => blocks[i],
        }
    }

    /// Sets one block, promoting `Uniform` storage to `Dense` when needed and
    /// collapsing back to `Uniform` when the chunk becomes all air or all one
    /// opaque block again.
    pub fn set(&mut self, l: UVec3, b: Block) {
        let old = self.get(l);
        if old == b {
            return;
        }
        match &mut self.data {
            ChunkData::Uniform(u) => {
                let mut blocks = dense_filled(*u);
                blocks[local_index(l)] = b;
                self.data = ChunkData::Dense(blocks);
            }
            ChunkData::Dense(blocks) => blocks[local_index(l)] = b,
        }

        self.air = self.air + (b == Block::Air) as u32 - (old == Block::Air) as u32;
        self.emitters = self.emitters + (b.emission() > 0) as u32 - (old.emission() > 0) as u32;
        if old.is_opaque() != b.is_opaque() {
            let faces = border_faces(l);
            if b.is_opaque() {
                self.non_opaque -= 1;
                // This voxel was the (or a) hole; rescan only the touched layers.
                for f in Face::ALL {
                    if faces & (1 << f.index()) != 0 && self.scan_face_opaque(f) {
                        self.opaque_faces |= 1 << f.index();
                    }
                }
            } else {
                self.non_opaque += 1;
                self.opaque_faces &= !faces;
            }
        }

        if self.air == CHUNK_VOLUME as u32 {
            self.data = ChunkData::Uniform(Block::Air);
        } else if self.non_opaque == 0 && !old.is_opaque() {
            // Just became fully opaque: may be uniform again (a refilled hole).
            // Scanning only on this transition keeps ordinary edits O(1).
            self.compact();
        }
    }

    /// Collapses `Dense` storage back to `Uniform` when every voxel is equal.
    pub fn compact(&mut self) {
        if let ChunkData::Dense(blocks) = &self.data {
            let first = blocks[0];
            if blocks.iter().all(|&b| b == first) {
                self.data = ChunkData::Uniform(first);
            }
        }
    }

    pub fn uniform_block(&self) -> Option<Block> {
        match self.data {
            ChunkData::Uniform(b) => Some(b),
            ChunkData::Dense(_) => None,
        }
    }

    pub fn as_dense(&self) -> Option<&[Block; CHUNK_VOLUME]> {
        match &self.data {
            ChunkData::Uniform(_) => None,
            ChunkData::Dense(blocks) => Some(blocks),
        }
    }

    /// Some voxel emits block light.
    pub fn has_emitters(&self) -> bool {
        self.emitters > 0
    }

    /// Every voxel is opaque, so the chunk can only have faces on its border.
    pub fn is_fully_opaque(&self) -> bool {
        self.non_opaque == 0
    }

    /// The border layer on face `f` is entirely opaque, so a neighbour across
    /// that face shows no faces toward this chunk.
    pub fn face_opaque(&self, f: Face) -> bool {
        self.opaque_faces & (1 << f.index()) != 0
    }

    /// Recomputes whether face `f`'s 32×32 border layer is fully opaque.
    fn scan_face_opaque(&self, f: Face) -> bool {
        let ChunkData::Dense(blocks) = &self.data else {
            return self.get(UVec3::ZERO).is_opaque();
        };
        let axis = f.index() / 2;
        let layer = if f.normal()[axis] > 0 {
            CHUNK_SIZE as u32 - 1
        } else {
            0
        };
        let n = CHUNK_SIZE as u32;
        (0..n).all(|u| {
            (0..n).all(|v| {
                let mut l = UVec3::ZERO;
                l[axis] = layer;
                l[(axis + 1) % 3] = u;
                l[(axis + 2) % 3] = v;
                blocks[local_index(l)].is_opaque()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_handles_negative_coordinates() {
        let cases = [
            (-1, -1, 31),
            (-32, -1, 0),
            (-33, -2, 31),
            (31, 0, 31),
            (32, 1, 0),
            (0, 0, 0),
        ];
        for (world, chunk, local) in cases {
            let (c, l) = split(IVec3::new(world, world, world));
            assert_eq!(c, ChunkPos(IVec3::splat(chunk)), "chunk of {world}");
            assert_eq!(l, UVec3::splat(local), "local of {world}");
        }
    }

    #[test]
    fn shift_and_mask_match_euclid() {
        for v in -100..100 {
            for axis in 0..3 {
                let mut p = IVec3::new(7, -45, 70);
                p[axis] = v;
                let (c, l) = split(p);
                assert_eq!(c.0[axis], v.div_euclid(CHUNK_SIZE));
                assert_eq!(l[axis] as i32, v.rem_euclid(CHUNK_SIZE));
                assert_eq!(join(c, l), p);
            }
        }
    }

    #[test]
    fn local_index_is_a_bijection() {
        let mut seen = vec![false; CHUNK_VOLUME];
        for y in 0..32 {
            for z in 0..32 {
                for x in 0..32 {
                    let i = local_index(UVec3::new(x, y, z));
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
        // Y outermost, X fastest.
        assert_eq!(local_index(UVec3::new(1, 0, 0)), 1);
        assert_eq!(local_index(UVec3::new(0, 0, 1)), 32);
        assert_eq!(local_index(UVec3::new(0, 1, 0)), 1024);
    }

    #[test]
    fn uniform_promotes_and_compacts() {
        let mut c = Chunk::uniform(Block::Air);
        let p = UVec3::new(3, 4, 5);
        c.set(p, Block::Air); // same block: stays uniform
        assert_eq!(c.uniform_block(), Some(Block::Air));
        c.set(p, Block::Stone);
        assert!(c.as_dense().is_some());
        assert_eq!(c.get(p), Block::Stone);
        assert_eq!(c.get(UVec3::ZERO), Block::Air);
        c.set(p, Block::Air);
        c.compact();
        assert_eq!(c.uniform_block(), Some(Block::Air));
    }

    /// The O(1) counters and face bits must always equal a from-scratch
    /// recount, through promotion, holes, refills and compaction.
    #[test]
    fn counters_track_random_edits() {
        // Rebuild the chunk from its voxels; `from_dense` counts from scratch.
        let recount = |c: &Chunk| {
            let mut blocks = dense_filled(Block::Air);
            for (i, b) in blocks.iter_mut().enumerate() {
                let i = i as u32;
                *b = c.get(UVec3::new(i & 31, i >> 10, (i >> 5) & 31));
            }
            let fresh = Chunk::from_dense(blocks);
            (
                fresh.air,
                fresh.non_opaque,
                fresh.opaque_faces,
                fresh.emitters,
            )
        };
        for start in [Block::Air, Block::Stone] {
            let mut c = Chunk::uniform(start);
            // Edits clustered near a corner so border layers fill and empty.
            for i in 0..400u32 {
                let h = crate::noise::hash32(i, start as u32, 0xC0DE);
                let l = UVec3::new(h & 1, (h >> 1) & 1, (h >> 2) & 1) * 31;
                let b = [Block::Air, Block::Stone, Block::Dirt, Block::Glowstone]
                    [(h >> 3) as usize % 4];
                c.set(l, b);
                if i % 50 == 0 || i == 399 {
                    assert_eq!(
                        (c.air, c.non_opaque, c.opaque_faces, c.emitters),
                        recount(&c),
                        "edit {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn edits_collapse_back_to_uniform() {
        // Place and remove one block in sky: back to Uniform(Air) on its own.
        let mut c = Chunk::uniform(Block::Air);
        c.set(UVec3::new(3, 4, 5), Block::Stone);
        assert!(c.as_dense().is_some());
        c.set(UVec3::new(3, 4, 5), Block::Air);
        assert_eq!(c.uniform_block(), Some(Block::Air));

        // Dig and refill deep stone: back to Uniform(Stone) and fully opaque.
        let mut c = Chunk::uniform(Block::Stone);
        c.set(UVec3::ZERO, Block::Air);
        assert!(!c.is_fully_opaque());
        assert!(!c.face_opaque(Face::NegX) && c.face_opaque(Face::PosX));
        c.set(UVec3::ZERO, Block::Stone);
        assert_eq!(c.uniform_block(), Some(Block::Stone));
        assert!(Face::ALL.iter().all(|&f| c.face_opaque(f)));

        // Mixed opaque blocks stay dense but are fully opaque.
        c.set(UVec3::ONE, Block::Dirt);
        assert!(c.as_dense().is_some() && c.is_fully_opaque());
    }
}
