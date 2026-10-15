//! Region files: up to 32×32 stored columns per file, with a sparse entry
//! table, a CRC32 over header + table and one per payload. Pure (bytes in,
//! bytes out); parsing never panics and never trusts an offset before the
//! table CRC passed. See `docs/design/phase5b-persistence-water.md` §5.
//!
//! Layout (format 1, little-endian):
//! ```text
//! 0        4   magic "VXRG"
//! 4        2   REGION_FORMAT
//! 6        2   flags (0)
//! 8        4   rx (i32)
//! 12       4   rz (i32)
//! 16       4   n = entry count (≤ 1024)
//! 20       4   reserved (0)
//! 24       32n entries, strictly increasing idx
//! 24+32n   4   table_crc = crc32(bytes[0 .. 24+32n])
//! 28+32n   …   payloads, in entry order, contiguous
//! ```
//! Entry: `idx u16, codec u8, 0 u8, offset u32, len u32, raw_len u32,
//! crc u32, 0 u32, save_tick u64`.

use std::collections::BTreeMap;

use glam::IVec2;

use super::codec::{CODEC_LZ4, CODEC_STORED, MAX_RAW_LEN};
use crate::chunk::ColumnPos;

pub const REGION_FORMAT: u16 = 1;
pub const MAGIC: [u8; 4] = *b"VXRG";
/// Columns per region side (32×32 columns, 1024×1024 blocks).
pub const REGION_BITS: i32 = 5;
pub const REGION_COLUMNS: usize = 1 << (2 * REGION_BITS);
const HEADER: usize = 24;
const ENTRY: usize = 32;

/// Region coordinate: column `>> 5` on both axes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct RegionPos(pub i32, pub i32);

impl RegionPos {
    /// The region holding `col` (an arithmetic shift: right for negatives).
    pub fn of(col: ColumnPos) -> Self {
        Self(col.0.x >> REGION_BITS, col.0.y >> REGION_BITS)
    }

    /// `col`'s index within its region: `(x & 31) + (z & 31) * 32`.
    pub fn index(col: ColumnPos) -> u16 {
        let m = (1 << REGION_BITS) - 1;
        ((col.0.x & m) + (col.0.y & m) * (1 << REGION_BITS)) as u16
    }

    /// The column at index `idx` of this region.
    pub fn column(self, idx: u16) -> ColumnPos {
        let side = 1 << REGION_BITS;
        let (lx, lz) = (idx as i32 % side, idx as i32 / side);
        ColumnPos(IVec2::new(self.0 << REGION_BITS, self.1 << REGION_BITS) + IVec2::new(lx, lz))
    }

    /// `r.<rx>.<rz>.vxr`.
    pub fn file_name(self) -> String {
        format!("r.{}.{}.vxr", self.0, self.1)
    }

    /// Parses a region file name strictly (`r.-3.12.vxr`); anything else,
    /// including `.tmp`/`.bak`/`.corrupt-*` siblings, is `None`.
    pub fn from_file_name(name: &str) -> Option<Self> {
        let rest = name.strip_prefix("r.")?.strip_suffix(".vxr")?;
        let (x, z) = rest.split_once('.')?;
        let num = |s: &str| -> Option<i32> {
            // No '+', no leading zeros: one spelling per region.
            let digits = s.strip_prefix('-').unwrap_or(s);
            let ok = !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && (digits == "0" || !digits.starts_with('0'))
                && s != "-0";
            ok.then(|| s.parse().ok()).flatten()
        };
        Some(Self(num(x)?, num(z)?))
    }
}

/// One stored column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub codec: u8,
    pub raw_len: u32,
    pub crc: u32,
    /// Sim tick of the snapshot (informational).
    pub save_tick: u64,
    /// The compressed payload.
    pub data: Vec<u8>,
}

impl Entry {
    pub fn new(codec: u8, raw_len: u32, save_tick: u64, data: Vec<u8>) -> Self {
        Self {
            codec,
            raw_len,
            crc: crc32fast::hash(&data),
            save_tick,
            data,
        }
    }
}

/// A region in memory: its stored columns by index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionFile {
    pub entries: BTreeMap<u16, Entry>,
}

impl RegionFile {
    /// Payload bytes held (the I/O thread's cache bound).
    pub fn payload_bytes(&self) -> usize {
        self.entries.values().map(|e| e.data.len()).sum()
    }
}

/// A region whose header or table can't be trusted: the whole file is set
/// aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    Short,
    Magic,
    Version(u16),
    Flags,
    /// The stored rx/rz don't match the file name.
    Pos,
    Count,
    TableCrc,
    /// Entry indices not strictly increasing, or ≥ 1024.
    Order,
}

impl std::fmt::Display for RegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Checks the header and table and returns the entry count. Every index
/// used afterwards is below `HEADER + ENTRY * n + 4 ≤ bytes.len()`.
fn check_header(pos: RegionPos, bytes: &[u8]) -> Result<usize, RegionError> {
    if bytes.len() < HEADER + 4 {
        return Err(RegionError::Short);
    }
    if bytes[0..4] != MAGIC {
        return Err(RegionError::Magic);
    }
    let version = u16_at(bytes, 4);
    if version == 0 || version > REGION_FORMAT {
        return Err(RegionError::Version(version));
    }
    if u16_at(bytes, 6) != 0 {
        return Err(RegionError::Flags);
    }
    if (u32_at(bytes, 8) as i32, u32_at(bytes, 12) as i32) != (pos.0, pos.1) {
        return Err(RegionError::Pos);
    }
    let n = u32_at(bytes, 16) as usize;
    if n > REGION_COLUMNS {
        return Err(RegionError::Count);
    }
    let table_end = HEADER + ENTRY * n;
    if table_end + 4 > bytes.len() {
        return Err(RegionError::Short);
    }
    if crc32fast::hash(&bytes[..table_end]) != u32_at(bytes, table_end) {
        return Err(RegionError::TableCrc);
    }
    let mut last: Option<u16> = None;
    for k in 0..n {
        let idx = u16_at(bytes, HEADER + ENTRY * k);
        if idx as usize >= REGION_COLUMNS || last.is_some_and(|l| idx <= l) {
            return Err(RegionError::Order);
        }
        last = Some(idx);
    }
    Ok(n)
}

/// Reads only the header and entry table of a region file (plus its CRC):
/// all [`scan_region`] needs, so the open-time scan costs O(columns), not
/// O(world bytes). A short file yields a short prefix, which the checks
/// reject as `Short`.
pub fn read_table_prefix(r: &mut impl std::io::Read) -> std::io::Result<Vec<u8>> {
    use std::io::Read as _;
    let mut out = Vec::with_capacity(HEADER);
    r.by_ref().take(HEADER as u64).read_to_end(&mut out)?;
    if out.len() == HEADER {
        let n = u32_at(&out, 16) as usize;
        // A bad count reads just enough for `check_header` to say `Count`.
        let more = if n <= REGION_COLUMNS {
            ENTRY * n + 4
        } else {
            4
        };
        r.by_ref().take(more as u64).read_to_end(&mut out)?;
    }
    Ok(out)
}

/// The column indices a region file lists (header and table checked, the
/// payloads not): the open-time index scan.
pub fn scan_region(pos: RegionPos, bytes: &[u8]) -> Result<Vec<u16>, RegionError> {
    let n = check_header(pos, bytes)?;
    Ok((0..n).map(|k| u16_at(bytes, HEADER + ENTRY * k)).collect())
}

/// Parses a region. `Ok((file, bad))`: `bad` lists entries whose payload is
/// out of bounds, has an unknown codec or fails its CRC; they are left out
/// of `file`. `Err`: the header or table is unusable.
pub fn parse_region(pos: RegionPos, bytes: &[u8]) -> Result<(RegionFile, Vec<u16>), RegionError> {
    let n = check_header(pos, bytes)?;
    let data_start = HEADER + ENTRY * n + 4;
    let mut file = RegionFile::default();
    let mut bad = Vec::new();
    for k in 0..n {
        let e = &bytes[HEADER + ENTRY * k..HEADER + ENTRY * (k + 1)];
        let idx = u16_at(e, 0);
        let codec = e[2];
        let offset = u32_at(e, 4) as usize;
        let len = u32_at(e, 8) as usize;
        let raw_len = u32_at(e, 12);
        let crc = u32_at(e, 16);
        let save_tick = u64_at(e, 24);
        let payload = offset
            .checked_add(len)
            .filter(|&end| offset >= data_start && end <= bytes.len())
            .map(|end| &bytes[offset..end]);
        let ok = payload.filter(|p| {
            matches!(codec, CODEC_STORED | CODEC_LZ4)
                && raw_len as usize <= MAX_RAW_LEN
                && crc32fast::hash(p) == crc
        });
        match ok {
            Some(p) => {
                file.entries.insert(
                    idx,
                    Entry {
                        codec,
                        raw_len,
                        crc,
                        save_tick,
                        data: p.to_vec(),
                    },
                );
            }
            None => bad.push(idx),
        }
    }
    Ok((file, bad))
}

/// Serializes a region: entries in index order, payloads contiguous, no
/// gaps. Deterministic.
pub fn serialize_region(pos: RegionPos, r: &RegionFile) -> Vec<u8> {
    let n = r.entries.len();
    let data_start = HEADER + ENTRY * n + 4;
    let mut out = Vec::with_capacity(data_start + r.payload_bytes());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&REGION_FORMAT.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&pos.0.to_le_bytes());
    out.extend_from_slice(&pos.1.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut offset = data_start;
    for (&idx, e) in &r.entries {
        out.extend_from_slice(&idx.to_le_bytes());
        out.push(e.codec);
        out.push(0);
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        out.extend_from_slice(&(e.data.len() as u32).to_le_bytes());
        out.extend_from_slice(&e.raw_len.to_le_bytes());
        out.extend_from_slice(&e.crc.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&e.save_tick.to_le_bytes());
        offset += e.data.len();
    }
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    for e in r.entries.values() {
        out.extend_from_slice(&e.data);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::hash32;

    const P: RegionPos = RegionPos(-3, 7);

    fn region(n: usize) -> RegionFile {
        let mut r = RegionFile::default();
        for k in 0..n {
            let idx = (k * 1024 / n.max(1)) as u16;
            let len = 1 + hash32(k as u32, 0, 9) as usize % 40;
            let data: Vec<u8> = (0..len)
                .map(|i| hash32(i as u32, k as u32, 3) as u8)
                .collect();
            r.entries.insert(
                idx,
                Entry::new(CODEC_LZ4, 100 + k as u32, k as u64 * 7, data),
            );
        }
        r
    }

    #[test]
    fn roundtrip() {
        for n in [0, 1, 37, 1024] {
            let r = region(n);
            let bytes = serialize_region(P, &r);
            let (back, bad) = parse_region(P, &bytes).unwrap();
            assert!(bad.is_empty());
            assert_eq!(back, r, "n {n}");
            assert_eq!(serialize_region(P, &back), bytes, "deterministic");
            assert_eq!(
                scan_region(P, &bytes).unwrap(),
                r.entries.keys().copied().collect::<Vec<_>>()
            );
        }
    }

    /// The scan reads only header + table, and gets the same answer as on
    /// the whole file (also for truncated and bad-count files).
    #[test]
    fn table_prefix_scan() {
        for n in [0, 1, 37, 1024] {
            let bytes = serialize_region(P, &region(n));
            let prefix = read_table_prefix(&mut &bytes[..]).unwrap();
            assert_eq!(prefix.len(), HEADER + ENTRY * n + 4, "n {n}");
            assert_eq!(scan_region(P, &prefix), scan_region(P, &bytes));
            for cut in [0, 10, HEADER, HEADER + 5, prefix.len() - 1] {
                if cut >= prefix.len() {
                    continue;
                }
                let p = read_table_prefix(&mut &bytes[..cut]).unwrap();
                assert_eq!(scan_region(P, &p), Err(RegionError::Short), "cut {cut}");
            }
        }
        let mut bytes = serialize_region(P, &region(3));
        bytes[16..20].copy_from_slice(&5000u32.to_le_bytes());
        let p = read_table_prefix(&mut &bytes[..]).unwrap();
        assert_eq!(p.len(), HEADER + 4);
        assert_eq!(scan_region(P, &p), Err(RegionError::Count));
        assert_eq!(scan_region(P, &bytes), Err(RegionError::Count));
    }

    #[test]
    fn header_checks() {
        let good = serialize_region(P, &region(5));
        let fix_crc = |b: &mut Vec<u8>| {
            let n = u32_at(b, 16) as usize;
            let end = HEADER + ENTRY * n;
            if end + 4 <= b.len() {
                let c = crc32fast::hash(&b[..end]);
                b[end..end + 4].copy_from_slice(&c.to_le_bytes());
            }
        };
        let case = |f: &dyn Fn(&mut Vec<u8>), crc: bool| {
            let mut b = good.clone();
            f(&mut b);
            if crc {
                fix_crc(&mut b);
            }
            parse_region(P, &b).err()
        };
        use RegionError::*;
        assert_eq!(case(&|b| b.truncate(20), false), Some(Short));
        assert_eq!(case(&|b| b[0] = b'X', true), Some(Magic));
        assert_eq!(case(&|b| b[4] = 2, true), Some(Version(2)));
        assert_eq!(case(&|b| b[6] = 1, true), Some(Flags));
        assert_eq!(case(&|b| b[8] = 9, true), Some(Pos));
        assert_eq!(case(&|b| b[17] = 9, false), Some(Count));
        assert_eq!(case(&|b| b[16] = 200, false), Some(Short));
        assert_eq!(case(&|b| b[30] ^= 1, false), Some(TableCrc));
        // Second index equal to the first.
        assert_eq!(
            case(
                &|b| {
                    let first = [b[HEADER], b[HEADER + 1]];
                    b[HEADER + ENTRY..HEADER + ENTRY + 2].copy_from_slice(&first);
                },
                true
            ),
            Some(Order)
        );
        assert_eq!(
            case(
                &|b| b[HEADER..HEADER + 2].copy_from_slice(&2000u16.to_le_bytes()),
                true
            ),
            Some(Order)
        );
        assert_eq!(parse_region(RegionPos(0, 0), &good).err(), Some(Pos));
    }

    /// A bad payload drops only its entry; bad ranges are caught.
    #[test]
    fn payload_checks() {
        let r = region(4);
        let good = serialize_region(P, &r);
        let idx: Vec<u16> = r.entries.keys().copied().collect();
        // Flip a byte in the last payload.
        let mut b = good.clone();
        let last = b.len() - 1;
        b[last] ^= 0x40;
        let (f, bad) = parse_region(P, &b).unwrap();
        assert_eq!(bad, [idx[3]]);
        assert_eq!(f.entries.len(), 3);
        // Entry 0's offset + len past the end, and overflowing; unknown codec;
        // offset inside the table.
        let set = |k: usize, field: usize, v: u32, b: &mut Vec<u8>| {
            let at = HEADER + ENTRY * k + field;
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            let end = HEADER + ENTRY * 4;
            let c = crc32fast::hash(&b[..end]);
            b[end..end + 4].copy_from_slice(&c.to_le_bytes());
        };
        for (field, v) in [
            (8, 1 << 30),
            (8, u32::MAX),
            (4, u32::MAX),
            (4, 10),
            (12, u32::MAX),
        ] {
            let mut b = good.clone();
            set(0, field, v, &mut b);
            let (f, bad) = parse_region(P, &b).unwrap();
            assert_eq!(bad, [idx[0]], "field {field} = {v}");
            assert_eq!(f.entries.len(), 3);
        }
        let mut b = good.clone();
        b[HEADER + 2] = 9;
        let end = HEADER + ENTRY * 4;
        let c = crc32fast::hash(&b[..end]);
        b[end..end + 4].copy_from_slice(&c.to_le_bytes());
        assert_eq!(parse_region(P, &b).unwrap().1, [idx[0]], "codec");
    }

    /// Every truncation is an error or a subset, never a panic.
    #[test]
    fn truncation_never_panics() {
        let good = serialize_region(P, &region(6));
        for n in 0..good.len() {
            if let Ok((f, _)) = parse_region(P, &good[..n]) {
                assert!(f.entries.len() < 6);
            }
        }
    }

    #[test]
    fn coordinates() {
        for (x, z) in [
            (0, 0),
            (31, 31),
            (32, 0),
            (-1, -1),
            (-32, -33),
            (1_000_000, -7),
        ] {
            let col = ColumnPos::new(x, z);
            let r = RegionPos::of(col);
            assert_eq!(r, RegionPos(x.div_euclid(32), z.div_euclid(32)));
            let i = RegionPos::index(col);
            assert_eq!(i as i32, x.rem_euclid(32) + z.rem_euclid(32) * 32);
            assert_eq!(r.column(i), col);
            assert_eq!(RegionPos::from_file_name(&r.file_name()), Some(r));
        }
        for bad in [
            "r.1.2.vxr.tmp",
            "r.1.2.vxr.bak",
            "r.1.vxr",
            "r.a.2.vxr",
            "r.01.2.vxr",
            "r.-0.2.vxr",
            "r.+1.2.vxr",
            "r.1.2.vxr.corrupt-17",
            "x.1.2.vxr",
            "r..2.vxr",
        ] {
            assert_eq!(RegionPos::from_file_name(bad), None, "{bad}");
        }
        assert_eq!(
            RegionPos::from_file_name("r.-3.12.vxr"),
            Some(RegionPos(-3, 12))
        );
    }
}
