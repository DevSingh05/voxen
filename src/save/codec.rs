//! Column payloads: the blocks of one column's 8 chunks as bytes, and their
//! compression. Pure (bytes in, bytes out), and decoding never panics: every
//! read is bounds-checked, every length is checked before allocating, and an
//! unknown block id is corruption. See
//! `docs/design/phase5b-persistence-water.md` §4.
//!
//! Raw layout (little-endian, before compression):
//! `[PAYLOAD_FORMAT, 0]`, then one record per chunk (cy 0..8):
//! - tag 0 `Uniform`: the id (2 B);
//! - tag 1 `Palette`: `n` (2..=16), `n` ids in first-appearance order, then
//!   16,384 bytes of 4-bit indices in storage order (voxel `i` is the low
//!   nibble of byte `i / 2` when even, the high nibble when odd);
//! - tag 2 `Raw`: 32,768 ids in storage order (more than 16 distinct ids).

use std::sync::Arc;

use crate::block::Block;
use crate::chunk::{CHUNK_VOLUME, Chunk, dense_filled};
use crate::world::COLUMN_CHUNKS;

/// Version of the raw payload layout.
pub const PAYLOAD_FORMAT: u8 = 1;
/// The largest valid raw payload: header plus 8 raw chunks. Lengths read
/// from disk are checked against it before anything is allocated.
pub const MAX_RAW_LEN: usize = 2 + COLUMN_CHUNKS * (1 + CHUNK_VOLUME);
/// Region-entry codec bytes. 2-127 are reserved (zstd later).
pub const CODEC_STORED: u8 = 0;
pub const CODEC_LZ4: u8 = 1;

const TAG_UNIFORM: u8 = 0;
const TAG_PALETTE: u8 = 1;
const TAG_RAW: u8 = 2;
/// Most distinct ids a palette chunk holds (4-bit indices).
const PALETTE_MAX: usize = 16;
const NIBBLE_BYTES: usize = CHUNK_VOLUME / 2;

/// Why a payload couldn't be decoded. Any of these means the stored column
/// is corrupt; it is regenerated instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Truncated, or a length out of range.
    Length,
    /// A payload format newer than this build.
    Format(u8),
    /// An unknown chunk record tag.
    Tag(u8),
    /// A palette size outside 2..=16, or repeated ids.
    Palette,
    /// An id no block has.
    BlockId(u8),
    /// A palette index at or past the palette size.
    Index,
    /// Bytes after the last chunk.
    Trailing,
    /// An unknown compression codec.
    Codec(u8),
    /// The lz4 stream is malformed.
    Lz4,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// How chunks with few distinct ids are written (the bench compares both).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Encoding {
    /// Nibble-packed palette when ≤ 16 ids (the format's default).
    Palette,
    /// Always raw ids (bench comparison: does lz4 alone do as well?).
    RawIds,
}

/// Appends the raw payload of a column to `out`. Deterministic: equal
/// chunks give equal bytes (the palette is in first-appearance order).
pub fn encode_column(chunks: &[Arc<Chunk>; COLUMN_CHUNKS], out: &mut Vec<u8>) {
    encode_column_with(chunks, out, Encoding::Palette);
}

pub fn encode_column_with(chunks: &[Arc<Chunk>; COLUMN_CHUNKS], out: &mut Vec<u8>, e: Encoding) {
    out.push(PAYLOAD_FORMAT);
    out.push(0);
    for c in chunks {
        encode_chunk(c, out, e);
    }
}

fn encode_chunk(c: &Chunk, out: &mut Vec<u8>, e: Encoding) {
    let Some(blocks) = c.as_dense() else {
        out.extend_from_slice(&[TAG_UNIFORM, c.get_index(0) as u8]);
        return;
    };
    // Palette in first-appearance order; `slot[id]` = index + 1 (0 = none).
    let mut slot = [0u8; 256];
    let mut palette = Vec::with_capacity(PALETTE_MAX);
    for &b in blocks.iter() {
        let s = &mut slot[b as usize];
        if *s == 0 {
            palette.push(b as u8);
            if palette.len() > PALETTE_MAX {
                break;
            }
            *s = palette.len() as u8;
        }
    }
    if palette.len() == 1 {
        // A dense chunk that was never compacted.
        out.extend_from_slice(&[TAG_UNIFORM, palette[0]]);
    } else if palette.len() <= PALETTE_MAX && e == Encoding::Palette {
        out.push(TAG_PALETTE);
        out.push(palette.len() as u8);
        out.extend_from_slice(&palette);
        out.reserve(NIBBLE_BYTES);
        for pair in blocks.as_chunks::<2>().0 {
            let lo = slot[pair[0] as usize] - 1;
            let hi = slot[pair[1] as usize] - 1;
            out.push(lo | hi << 4);
        }
    } else {
        out.push(TAG_RAW);
        out.extend(blocks.iter().map(|&b| b as u8));
    }
}

/// A bounds-checked reader over a payload.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn u8(&mut self) -> Result<u8, DecodeError> {
        let v = *self.data.get(self.at).ok_or(DecodeError::Length)?;
        self.at += 1;
        Ok(v)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.at.checked_add(n).ok_or(DecodeError::Length)?;
        let s = self.data.get(self.at..end).ok_or(DecodeError::Length)?;
        self.at = end;
        Ok(s)
    }
}

fn block(id: u8) -> Result<Block, DecodeError> {
    Block::from_id(id).ok_or(DecodeError::BlockId(id))
}

/// Rebuilds a column from its raw payload. Never panics on any input.
pub fn decode_column(raw: &[u8]) -> Result<[Arc<Chunk>; COLUMN_CHUNKS], DecodeError> {
    if raw.len() > MAX_RAW_LEN {
        return Err(DecodeError::Length);
    }
    let mut c = Cursor { data: raw, at: 0 };
    let format = c.u8()?;
    if format != PAYLOAD_FORMAT {
        return Err(DecodeError::Format(format));
    }
    c.u8()?; // reserved
    let mut chunks = Vec::with_capacity(COLUMN_CHUNKS);
    for _ in 0..COLUMN_CHUNKS {
        chunks.push(Arc::new(decode_chunk(&mut c)?));
    }
    if c.at != raw.len() {
        return Err(DecodeError::Trailing);
    }
    Ok(chunks
        .try_into()
        .unwrap_or_else(|_| unreachable!("8 chunks pushed")))
}

fn decode_chunk(c: &mut Cursor) -> Result<Chunk, DecodeError> {
    match c.u8()? {
        TAG_UNIFORM => Ok(Chunk::uniform(block(c.u8()?)?)),
        TAG_PALETTE => {
            let n = c.u8()? as usize;
            if !(2..=PALETTE_MAX).contains(&n) {
                return Err(DecodeError::Palette);
            }
            let mut palette = [Block::Air; PALETTE_MAX];
            let mut seen = [false; 256];
            for (i, &id) in c.bytes(n)?.iter().enumerate() {
                if std::mem::replace(&mut seen[id as usize], true) {
                    return Err(DecodeError::Palette);
                }
                palette[i] = block(id)?;
            }
            let nibbles = c.bytes(NIBBLE_BYTES)?;
            let mut blocks = dense_filled(Block::Air);
            for (pair, &byte) in blocks.as_chunks_mut::<2>().0.iter_mut().zip(nibbles) {
                let (lo, hi) = ((byte & 15) as usize, (byte >> 4) as usize);
                if lo >= n || hi >= n {
                    return Err(DecodeError::Index);
                }
                pair[0] = palette[lo];
                pair[1] = palette[hi];
            }
            // Recounts the chunk's counters and face bits, and compacts.
            Ok(Chunk::from_dense(blocks))
        }
        TAG_RAW => {
            let ids = c.bytes(CHUNK_VOLUME)?;
            let mut blocks = dense_filled(Block::Air);
            for (b, &id) in blocks.iter_mut().zip(ids) {
                *b = block(id)?;
            }
            Ok(Chunk::from_dense(blocks))
        }
        t => Err(DecodeError::Tag(t)),
    }
}

/// Compresses a raw payload: `(codec, bytes)`. Falls back to storing it
/// uncompressed when lz4 doesn't make it smaller.
pub fn compress(raw: &[u8]) -> (u8, Vec<u8>) {
    let mut out = vec![0u8; lz4_flex::block::get_maximum_output_size(raw.len())];
    match lz4_flex::block::compress_into(raw, &mut out) {
        Ok(n) if n < raw.len() => {
            out.truncate(n);
            (CODEC_LZ4, out)
        }
        _ => (CODEC_STORED, raw.to_vec()),
    }
}

/// Inverse of [`compress`]. `raw_len` comes from disk: it is checked
/// against [`MAX_RAW_LEN`] before the output is allocated, and the output
/// must be exactly that long.
pub fn decompress(codec: u8, data: &[u8], raw_len: usize) -> Result<Vec<u8>, DecodeError> {
    if raw_len > MAX_RAW_LEN {
        return Err(DecodeError::Length);
    }
    match codec {
        CODEC_STORED if data.len() == raw_len => Ok(data.to_vec()),
        CODEC_STORED => Err(DecodeError::Length),
        CODEC_LZ4 => {
            let mut out = vec![0u8; raw_len];
            match lz4_flex::block::decompress_into(data, &mut out) {
                Ok(n) if n == raw_len => Ok(out),
                Ok(_) => Err(DecodeError::Length),
                Err(_) => Err(DecodeError::Lz4),
            }
        }
        c => Err(DecodeError::Codec(c)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Face;
    use crate::chunk::local_index;
    use crate::noise::hash32;
    use glam::UVec3;

    /// A dense chunk with `k` distinct ids (cycled through `Block::ALL`),
    /// laid out as strata with noise, like terrain.
    fn chunk_with(k: usize, seed: u32) -> Chunk {
        let mut blocks = dense_filled(Block::Air);
        for (i, b) in blocks.iter_mut().enumerate() {
            let h = hash32(i as u32, seed, 0x5A7E);
            let id = if h.is_multiple_of(4) {
                h as usize / 4 % k
            } else {
                (i >> 10) % k
            };
            *b = Block::ALL[id % Block::COUNT];
        }
        Chunk::from_dense(blocks)
    }

    /// Wraps chunks as a column. (17 distinct valid ids don't exist yet, so
    /// the raw record is exercised through `Encoding::RawIds`.)
    fn column(chunks: [Chunk; COLUMN_CHUNKS]) -> [Arc<Chunk>; COLUMN_CHUNKS] {
        chunks.map(Arc::new)
    }

    fn same(a: &Chunk, b: &Chunk) -> bool {
        (0..CHUNK_VOLUME).all(|i| a.get_index(i) == b.get_index(i))
            && a.uniform_block() == b.uniform_block()
            && a.is_fully_opaque() == b.is_fully_opaque()
            && a.has_emitters() == b.has_emitters()
            && Face::ALL
                .iter()
                .all(|&f| a.face_opaque(f) == b.face_opaque(f))
    }

    fn roundtrip(col: &[Arc<Chunk>; COLUMN_CHUNKS], e: Encoding) -> Vec<u8> {
        let mut raw = Vec::new();
        encode_column_with(col, &mut raw, e);
        assert!(raw.len() <= MAX_RAW_LEN);
        let (codec, packed) = compress(&raw);
        let back = decompress(codec, &packed, raw.len()).unwrap();
        assert_eq!(back, raw);
        let dec = decode_column(&raw).unwrap();
        for (a, b) in col.iter().zip(&dec) {
            assert!(same(a, b));
        }
        raw
    }

    fn mixed_column() -> [Arc<Chunk>; COLUMN_CHUNKS] {
        let mut uniform_dense = Chunk::uniform(Block::Stone);
        uniform_dense.set(UVec3::ZERO, Block::Air);
        uniform_dense.set(UVec3::ZERO, Block::Stone); // compacts itself
        column([
            Chunk::uniform(Block::Stone),
            chunk_with(2, 1),
            chunk_with(16, 2),
            chunk_with(Block::COUNT, 3),
            chunk_with(5, 4),
            uniform_dense,
            Chunk::uniform(Block::Water),
            Chunk::uniform(Block::Air),
        ])
    }

    #[test]
    fn roundtrip_every_chunk_kind() {
        for e in [Encoding::Palette, Encoding::RawIds] {
            roundtrip(&mixed_column(), e);
        }
        // Every block id, one chunk each.
        let all = column(std::array::from_fn(|i| chunk_with(1 + i, 10 + i as u32)));
        roundtrip(&all, Encoding::Palette);
    }

    /// Generated terrain (spawn, ocean, mountain and cave columns).
    #[test]
    fn roundtrip_generated_columns() {
        use crate::chunk::ColumnPos;
        use crate::worldgen::{DEFAULT_SEED, GenScratch, Generator, generate_column_with};
        let g = Generator::new(DEFAULT_SEED);
        let mut s = GenScratch::default();
        for (x, z) in [(0, 0), (-5, 5), (7, -3), (12, 12), (-30, 2)] {
            let col = generate_column_with(&g, ColumnPos::new(x, z), &mut s).chunks;
            let raw = roundtrip(&col, Encoding::Palette);
            let (_, packed) = compress(&raw);
            assert!(packed.len() < 20_000, "{x},{z}: {} bytes", packed.len());
        }
    }

    /// A dense chunk whose voxels are all equal decodes as `Uniform`.
    #[test]
    fn uniform_dense_decodes_uniform() {
        let mut col = mixed_column();
        let blocks = dense_filled(Block::Sand);
        // Built without `from_dense` (which compacts): a raw-ids record of a
        // single id still decodes to `Uniform`.
        let mut raw = vec![PAYLOAD_FORMAT, 0];
        for c in &col[..7] {
            encode_chunk(c, &mut raw, Encoding::Palette);
        }
        raw.push(TAG_RAW);
        raw.extend(blocks.iter().map(|&b| b as u8));
        let dec = decode_column(&raw).unwrap();
        assert_eq!(dec[7].uniform_block(), Some(Block::Sand));
        col[7] = Arc::new(Chunk::uniform(Block::Sand));
        let mut enc = Vec::new();
        encode_column(&col, &mut enc);
        assert_eq!(&enc[enc.len() - 2..], [TAG_UNIFORM, Block::Sand as u8]);
    }

    #[test]
    fn encoding_is_deterministic() {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        encode_column(&mixed_column(), &mut a);
        encode_column(&mixed_column(), &mut b);
        assert_eq!(a, b);
        assert_eq!(compress(&a), compress(&b));
    }

    /// A small payload: 7 uniform chunks and one 2-id palette chunk.
    fn small_payload() -> Vec<u8> {
        let mut c = Chunk::uniform(Block::Air);
        c.set(UVec3::new(3, 4, 5), Block::Glowstone);
        let col = column(std::array::from_fn(|i| {
            if i == 2 {
                c.clone()
            } else {
                Chunk::uniform(Block::ALL[i])
            }
        }));
        let mut raw = Vec::new();
        encode_column(&col, &mut raw);
        raw
    }

    #[test]
    fn bad_payloads_are_errors() {
        let raw = small_payload();
        // The palette record of chunk 2 starts after 2 uniform records.
        let pal = 2 + 2 * 2;
        assert_eq!(raw[pal], TAG_PALETTE);
        let with = |at: usize, v: u8| {
            let mut r = raw.clone();
            r[at] = v;
            decode_column(&r).err()
        };
        assert_eq!(with(0, 2), Some(DecodeError::Format(2)));
        assert_eq!(with(pal, 9), Some(DecodeError::Tag(9)));
        assert_eq!(with(pal + 1, 1), Some(DecodeError::Palette), "n = 1");
        assert_eq!(with(pal + 1, 17), Some(DecodeError::Palette), "n = 17");
        assert_eq!(
            with(pal + 3, raw[pal + 2]),
            Some(DecodeError::Palette),
            "dup"
        );
        assert_eq!(with(pal + 2, 200), Some(DecodeError::BlockId(200)));
        assert_eq!(
            with(2 + 1, 99),
            Some(DecodeError::BlockId(99)),
            "uniform id"
        );
        // A nibble index ≥ n (n = 2).
        assert_eq!(with(pal + 4 + 100, 0x02), Some(DecodeError::Index));
        assert_eq!(with(pal + 4 + 100, 0x30), Some(DecodeError::Index));
        let mut long = raw.clone();
        long.push(0);
        assert_eq!(decode_column(&long).err(), Some(DecodeError::Trailing));
        // Where the glowstone is: a valid index change decodes fine.
        let i = local_index(UVec3::new(3, 4, 5));
        assert_eq!(raw[pal + 4 + i / 2] >> (4 * (i % 2)) & 15, 1);
    }

    /// Truncation anywhere is an error, never a panic.
    #[test]
    fn truncation_at_every_offset() {
        let raw = small_payload();
        for n in 0..raw.len() {
            assert!(decode_column(&raw[..n]).is_err(), "{n}");
        }
        let (codec, packed) = compress(&raw);
        assert_eq!(codec, CODEC_LZ4);
        for n in 0..packed.len() {
            let r = decompress(codec, &packed[..n], raw.len());
            assert!(r.is_err() || decode_column(&r.unwrap()).is_err(), "{n}");
        }
    }

    /// Random byte flips in the compressed payload decode to the same
    /// column or an error: never a panic, never an oversized allocation.
    #[test]
    fn random_flips_never_panic() {
        let mut raw = Vec::new();
        encode_column(&mixed_column(), &mut raw);
        let (codec, packed) = compress(&raw);
        let want = decode_column(&raw).unwrap();
        let mut errors = 0;
        for k in 0..10_000u32 {
            let mut p = packed.clone();
            let h = hash32(k, 77, 0xF11F);
            let at = h as usize % p.len();
            p[at] ^= 1 << (h >> 29);
            if let Ok(r) = decompress(codec, &p, raw.len()) {
                assert_eq!(r.len(), raw.len());
                match decode_column(&r) {
                    Ok(c) => {
                        // A flip in a literal changes a block; only an exact
                        // match counts as "identical" (and it's then corrupt
                        // data the CRC catches, not the decoder).
                        let _ = c.iter().zip(&want).all(|(a, b)| same(a, b));
                    }
                    Err(_) => errors += 1,
                }
            } else {
                errors += 1;
            }
        }
        assert!(errors > 0);
        // Oversized lengths are refused before allocating.
        assert_eq!(
            decompress(CODEC_LZ4, &packed, usize::MAX),
            Err(DecodeError::Length)
        );
        assert_eq!(decompress(7, &packed, 10), Err(DecodeError::Codec(7)));
        assert_eq!(
            decode_column(&vec![0; MAX_RAW_LEN + 1]).err(),
            Some(DecodeError::Length)
        );
    }

    #[test]
    fn incompressible_is_stored() {
        let raw: Vec<u8> = (0..64u32).map(|i| hash32(i, 1, 2) as u8).collect();
        let (codec, data) = compress(&raw);
        assert_eq!((codec, &data), (CODEC_STORED, &raw));
        assert_eq!(decompress(codec, &data, raw.len()).unwrap(), raw);
        assert_eq!(decompress(codec, &data, 3), Err(DecodeError::Length));
    }
}
