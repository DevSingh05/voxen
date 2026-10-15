//! Sky light and block light: storage, rules and propagation. Pure.
//!
//! Every voxel has two 4-bit levels (0-15): sky light (sunlight, scaled by
//! time of day in the shader) and block light (from emitters). The rules are
//! Minecraft Java's (`docs/design/phase5a-lighting.md` §3): entering a cell
//! costs `max(1, light_opacity)`, opaque cells receive nothing, sky light 15
//! falls straight down for free through air, glowstone emits 15 and the lamp
//! 14.
//!
//! - [`propagate`]: the flood fill (add, and Minecraft-style removal).
//! - [`column`]: a column's light computed on a worker from the 3×3 columns
//!   around it (exact: §5.1), and the static-scene pass.
//! - [`edit`]: incremental relighting of block edits on the main thread.
//!
//! Storage is per chunk ([`ChunkLight`]), kept by `World` beside the blocks
//! (not inside `Chunk`, so a relight never copies 32 KiB of blocks that a
//! mesh job still holds). **Stored light inside opaque cells is "don't
//! care"**: readers go through [`effective_light`], which lets a chunk of
//! surface air collapse to `Uniform(15)` and rock to `Uniform(0)`.

pub mod column;
pub mod edit;
pub mod propagate;

use crate::block::Block;
use crate::chunk::{CHUNK_VOLUME, Chunk};

/// The brightest level (sunlight, glowstone).
pub const MAX_LEVEL: u8 = 15;

/// Columns of blocks around a column that its light depends on: a level
/// ≥ 1 travels at most 14 steps, so 15 blocks of margin hold every source
/// and every optimal path (§5.1). It fits inside the 8 neighbour columns.
pub const LIGHT_MARGIN: i32 = 15;

/// Which of the two light channels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LightChannel {
    Sky,
    Block,
}

/// The only legal read of a stored level: opaque cells hold "don't care"
/// values, and their effective light is their emission (block channel) or
/// 0 (sky).
#[inline]
pub fn effective_light(b: Block, stored: u8, ch: LightChannel) -> u8 {
    if b.light_opacity() >= MAX_LEVEL {
        match ch {
            LightChannel::Sky => 0,
            LightChannel::Block => b.emission(),
        }
    } else {
        stored
    }
}

/// Bytes of a dense nibble array (two voxels per byte).
pub const NIBBLE_BYTES: usize = CHUNK_VOLUME / 2;

/// 4-bit levels for one chunk: one value for the whole chunk, or a packed
/// array (byte `i >> 1`, low nibble = even `i`), indexed like blocks
/// (`chunk::local_index`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Nibbles {
    Uniform(u8),
    Dense(Box<[u8; NIBBLE_BYTES]>),
}

/// Heap-allocates a nibble array without building it on the stack.
fn dense_nibbles(v: u8) -> Box<[u8; NIBBLE_BYTES]> {
    vec![v | v << 4; NIBBLE_BYTES]
        .into_boxed_slice()
        .try_into()
        .expect("length is NIBBLE_BYTES")
}

impl Nibbles {
    #[inline]
    pub fn get(&self, i: usize) -> u8 {
        match self {
            Nibbles::Uniform(v) => *v,
            Nibbles::Dense(d) => (d[i >> 1] >> ((i & 1) * 4)) & 15,
        }
    }

    /// Sets one level, densifying a `Uniform` on the first differing write.
    #[inline]
    pub fn set(&mut self, i: usize, v: u8) {
        debug_assert!(v <= MAX_LEVEL);
        match self {
            Nibbles::Uniform(u) if *u == v => {}
            Nibbles::Uniform(u) => {
                let mut d = dense_nibbles(*u);
                set_nibble(&mut d, i, v);
                *self = Nibbles::Dense(d);
            }
            Nibbles::Dense(d) => set_nibble(d, i, v),
        }
    }

    /// Packs 32,768 levels (one byte each, ≤ 15).
    pub fn from_levels(levels: &[u8; CHUNK_VOLUME]) -> Self {
        let mut d = dense_nibbles(0);
        for (out, [a, b]) in d.iter_mut().zip(levels.as_chunks::<2>().0) {
            *out = a | b << 4;
        }
        Nibbles::Dense(d)
    }

    /// Collapses to `Uniform(v)` when every *non-opaque* voxel of `blocks`
    /// holds `v` (opaque voxels are don't-care; a fully opaque chunk
    /// becomes `Uniform(0)`). O(32,768) at worst, run once per job output
    /// or edit.
    pub fn compact(&mut self, blocks: &Chunk) {
        let Nibbles::Dense(d) = self else {
            return;
        };
        if let Some(b) = blocks.uniform_block() {
            if b.light_opacity() >= MAX_LEVEL {
                *self = Nibbles::Uniform(0);
                return;
            }
            // Every voxel counts: uniform iff every byte is one doubled nibble.
            let v = d[0] & 15;
            if d.iter().all(|&x| x == v | v << 4) {
                *self = Nibbles::Uniform(v);
            }
            return;
        }
        let dense = blocks.as_dense().expect("non-uniform chunk is dense");
        let mut value: Option<u8> = None;
        for (i, b) in dense.iter().enumerate() {
            if b.light_opacity() >= MAX_LEVEL {
                continue;
            }
            let v = (d[i >> 1] >> ((i & 1) * 4)) & 15;
            match value {
                None => value = Some(v),
                Some(u) if u == v => {}
                Some(_) => return,
            }
        }
        *self = Nibbles::Uniform(value.unwrap_or(0));
    }

    pub fn is_dense(&self) -> bool {
        matches!(self, Nibbles::Dense(_))
    }

    /// Heap bytes held.
    pub fn heap_bytes(&self) -> usize {
        if self.is_dense() { NIBBLE_BYTES } else { 0 }
    }
}

#[inline]
fn set_nibble(d: &mut [u8; NIBBLE_BYTES], i: usize, v: u8) {
    let shift = (i & 1) * 4;
    let b = &mut d[i >> 1];
    *b = (*b & !(15 << shift)) | v << shift;
}

/// Both light channels of one chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkLight {
    pub sky: Nibbles,
    pub block: Nibbles,
}

impl ChunkLight {
    /// Open sky, no block light: what an absent light entry reads as
    /// (the Phase 4 look, for tiny test scenes that never run a light pass).
    pub const FULL_SKY: ChunkLight = ChunkLight {
        sky: Nibbles::Uniform(MAX_LEVEL),
        block: Nibbles::Uniform(0),
    };

    pub fn channel(&self, ch: LightChannel) -> &Nibbles {
        match ch {
            LightChannel::Sky => &self.sky,
            LightChannel::Block => &self.block,
        }
    }

    pub fn channel_mut(&mut self, ch: LightChannel) -> &mut Nibbles {
        match ch {
            LightChannel::Sky => &mut self.sky,
            LightChannel::Block => &mut self.block,
        }
    }

    /// The effective `(sky, block)` of voxel `i` holding block `b`.
    #[inline]
    pub fn effective(&self, b: Block, i: usize) -> (u8, u8) {
        (
            effective_light(b, self.sky.get(i), LightChannel::Sky),
            effective_light(b, self.block.get(i), LightChannel::Block),
        )
    }

    /// Compacts both channels against the chunk's blocks.
    pub fn compact(&mut self, blocks: &Chunk) {
        self.sky.compact(blocks);
        self.block.compact(blocks);
    }

    pub fn heap_bytes(&self) -> usize {
        self.sky.heap_bytes() + self.block.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{dense_filled, local_index};
    use glam::UVec3;

    #[test]
    fn nibbles_roundtrip_and_densify() {
        let mut n = Nibbles::Uniform(15);
        n.set(7, 15);
        assert!(!n.is_dense(), "same value: stays uniform");
        n.set(7, 3);
        assert!(n.is_dense());
        n.set(8, 12);
        n.set(CHUNK_VOLUME - 1, 1);
        assert_eq!((n.get(6), n.get(7), n.get(8), n.get(9)), (15, 3, 12, 15));
        assert_eq!(n.get(CHUNK_VOLUME - 1), 1);
        let mut levels = [0u8; CHUNK_VOLUME];
        for (i, l) in levels.iter_mut().enumerate() {
            *l = (i % 16) as u8;
        }
        let p = Nibbles::from_levels(&levels);
        assert!((0..CHUNK_VOLUME).all(|i| p.get(i) == levels[i]));
    }

    #[test]
    fn compact_ignores_opaque_cells() {
        // Air above stone: sky 15 in the air, garbage in the stone.
        let mut blocks = dense_filled(Block::Air);
        for i in 0..1024 {
            blocks[i] = Block::Stone; // y = 0 layer
        }
        blocks[local_index(UVec3::new(4, 0, 4))] = Block::Glowstone;
        let chunk = Chunk::from_dense(blocks);
        let mut n = Nibbles::Uniform(15);
        n.set(3, 7); // inside stone: don't care
        n.compact(&chunk);
        assert_eq!(n, Nibbles::Uniform(15));
        // An air cell that differs keeps it dense.
        let mut n = Nibbles::Uniform(15);
        n.set(2000, 14);
        n.compact(&chunk);
        assert!(n.is_dense());
        // The emitter inside stays readable via `effective_light`.
        let light = ChunkLight::FULL_SKY;
        let i = local_index(UVec3::new(4, 0, 4));
        assert_eq!(light.effective(Block::Glowstone, i), (0, 15));
        assert_eq!(light.effective(Block::Stone, 0), (0, 0));
        assert_eq!(light.effective(Block::Air, 5000), (15, 0));
        // Fully opaque uniform chunks: Uniform(0); uniform air: one value.
        let mut n = Nibbles::Uniform(9);
        n.set(1, 2);
        n.compact(&Chunk::uniform(Block::Stone));
        assert_eq!(n, Nibbles::Uniform(0));
        let mut n = Nibbles::Uniform(9);
        n.set(1, 2);
        n.set(1, 9);
        n.compact(&Chunk::uniform(Block::Air));
        assert_eq!(n, Nibbles::Uniform(9));
    }
}
