//! Bitmask face culling and greedy merging (Phase 6a,
//! `docs/design/phase6a-performance.md` §3).
//!
//! Pass 1 turns the padded 34³ snapshot into three `u64` row masks per
//! padded (y, z) row, one per block class (opaque, leaves, water). Shifting
//! and AND-ing rows gives every visible face of a chunk without a single
//! per-face neighbour lookup ([`visible_row`]); the table it implements is a
//! *derived* form of [`super::face_visible`], which stays the one place the
//! face rule is decided (an exhaustive test pins the two together).
//!
//! The mesher then fills one [`SliceGrid`] per face direction and slice with
//! each visible face's packed attribute words, and [`merge_slice`] merges
//! rectangles of equal keys. Chunks and far-terrain LOD tiles share it.

use crate::block::{Block, RenderLayer};

use super::{PADDED, PADDED_VOLUME};

/// Block classes for the row masks.
pub const OPAQUE: u8 = 1;
pub const LEAVES: u8 = 2;
pub const WATER: u8 = 4;

/// Class of every block id ([`RenderLayer`] → bit). A new layer or a second
/// translucent block must be added here; `masks_match_face_visible` fails
/// until it is.
pub const CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < Block::ALL.len() {
        t[i] = match Block::ALL[i].layer() {
            RenderLayer::Opaque => OPAQUE,
            RenderLayer::Cutout => LEAVES,
            RenderLayer::Translucent => WATER,
            RenderLayer::Invisible => 0,
        };
        i += 1;
    }
    t
};

/// Padded rows: one per (y, z) in 0..34².
const ROWS: usize = PADDED * PADDED;

/// Row index of padded (y, z); the row's bit x is padded x.
const fn row(y: usize, z: usize) -> usize {
    z + y * PADDED
}

/// Class row masks of a padded snapshot: bit x of `o[row(y, z)]` is set
/// when padded voxel (x, y, z) is opaque, and likewise for leaves and water.
pub struct Masks {
    o: Box<[u64]>,
    l: Box<[u64]>,
    w: Box<[u64]>,
}

impl Default for Masks {
    fn default() -> Self {
        let rows = || vec![0u64; ROWS].into_boxed_slice();
        Self {
            o: rows(),
            l: rows(),
            w: rows(),
        }
    }
}

impl Masks {
    /// Fills the masks from a padded snapshot (34³ class lookups).
    pub fn build(&mut self, blocks: &[Block; PADDED_VOLUME]) {
        for r in 0..ROWS {
            // Padded index x + z·34 + y·34² = x + 34·row(y, z).
            let cells = &blocks[r * PADDED..(r + 1) * PADDED];
            let (mut o, mut l, mut w) = (0u64, 0u64, 0u64);
            for (x, &b) in cells.iter().enumerate() {
                let c = CLASS[b as usize] as u64;
                o |= (c & 1) << x;
                l |= ((c >> 1) & 1) << x;
                w |= ((c >> 2) & 1) << x;
            }
            self.o[r] = o;
            self.l[r] = l;
            self.w[r] = w;
        }
    }

    /// Visible faces toward face `f` (`Face::index`) of the chunk row at
    /// chunk-local (y, z): bit x set when the block at (x, y, z) shows that
    /// face. The derived form of `face_visible`:
    ///
    /// | layer | visible toward f |
    /// |---|---|
    /// | opaque | `o & !hides_n` |
    /// | leaves, fancy | `l & !o_n` |
    /// | leaves, fast | `l & !hides_n` |
    /// | water | `w & !w_n & !hides_n` |
    ///
    /// with `hides = o | (fast ? l : 0)` and `_n` the neighbour across f.
    #[inline]
    pub fn visible_row(&self, fancy: bool, f: usize, y: usize, z: usize) -> u32 {
        let r = row(y + 1, z + 1);
        let nr = match f {
            2 => row(y + 2, z + 1),
            3 => row(y, z + 1),
            4 => row(y + 1, z + 2),
            5 => row(y + 1, z),
            _ => r,
        };
        // ±X: the neighbour is in the same row, one bit over.
        let shift = |v: u64| match f {
            0 => v >> 1,
            1 => v << 1,
            _ => v,
        };
        let (on, ln, wn) = (shift(self.o[nr]), shift(self.l[nr]), shift(self.w[nr]));
        let hides = on | if fancy { 0 } else { ln };
        let leaves_hidden = if fancy { on } else { hides };
        let vis = (self.o[r] & !hides) | (self.l[r] & !leaves_hidden) | (self.w[r] & !wn & !hides);
        // Padded bits 1..=32 are the chunk's x 0..31.
        (vis >> 1) as u32
    }
}

/// In-place transpose of a 32×32 bit matrix: bit j of `a[i]` moves to bit
/// i of `a[j]` (Hacker's Delight `transpose32`, LSB-first). Turns rows of
/// x bits (one per z) into rows of z bits (one per x) for the ±X slices.
pub fn transpose32(a: &mut [u32; 32]) {
    let mut j = 16;
    let mut m: u32 = 0x0000_FFFF;
    while j != 0 {
        let mut k = 0;
        while k < 32 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k + j] ^= t;
            a[k] ^= t << j;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Merge permission flags of one face, a function of its key: may merge
/// along u (every channel has c0 == c1 and c3 == c2, so it varies only
/// along v) and along v (c0 == c3, c1 == c2).
pub const FLAG_U: u8 = 1;
pub const FLAG_V: u8 = 2;

/// One slice of visible faces: row masks (bit u of `rows[v]`), each face's
/// packed attribute words (quad words 1-3) and flags. Only cells with a set
/// bit are meaningful. About 13.5 KB, reused from the mesher's scratch.
#[derive(Default)]
pub struct SliceGrid {
    pub rows: [u32; 32],
    pub keys: [[[u32; 3]; 32]; 32],
    /// [`FLAG_U`] | [`FLAG_V`] plus caller bits (bit 2 up), which travel
    /// with the key to `emit`.
    pub flags: [[u8; 32]; 32],
}

/// Greedy merge of one slice. Consumes `grid.rows` and calls
/// `emit(u, v, w, h, key, flags)` for each rectangle in (v, u) order of its
/// first cell, so output is deterministic.
///
/// A w × h rectangle merges iff all its keys are equal, w > 1 only with
/// [`FLAG_U`] and h > 1 only with [`FLAG_V`]. `cut_u`/`cut_v`: bit k set =
/// no merge across the line between cells k − 1 and k (LOD quadrant lines;
/// 0 for chunks). `nv` ≤ 32 rows are used. With `greedy` false every face
/// is emitted alone.
///
/// Why the result shades exactly like the unit faces (the proof the design
/// relies on, `docs/design/phase6a-performance.md` §3.2):
/// - With `FLAG_U`, every channel (AO, sky, block, depth) has c0 = c1 = a
///   and c3 = c2 = b: each unit face interpolates a → b along v only, and so
///   does the merged quad with the same corners. Both triangulations of an
///   affine function of v are that function, so they agree at every point.
/// - `flip_diagonal` weighs k(i) = 15·ao + max(sky, block); then k0 + k2 =
///   k1 + k3, so neither the unit faces nor the merged quad flip.
/// - `FLAG_V` is the same argument with u and v swapped; both together
///   mean a constant field.
/// - Texture: block j of the quad gets uv ∈ [j, j + 1] along each axis,
///   which the repeating sampler wraps onto the unit face's texels in the
///   same orientation (position and uv both come from `UVS[corner] · size`).
#[allow(clippy::too_many_arguments, reason = "the merge's whole contract")]
pub fn merge_slice(
    grid: &mut SliceGrid,
    nv: usize,
    greedy: bool,
    cut_u: u32,
    cut_v: u32,
    emit: &mut impl FnMut(u32, u32, u32, u32, &[u32; 3], u8),
) {
    debug_assert!(nv <= 32);
    for v in 0..nv {
        while grid.rows[v] != 0 {
            let u = grid.rows[v].trailing_zeros() as usize;
            let k = grid.keys[v][u];
            let f = grid.flags[v][u];
            let mut w = 1;
            if greedy && f & FLAG_U != 0 {
                while u + w < 32
                    && cut_u >> (u + w) & 1 == 0
                    && grid.rows[v] >> (u + w) & 1 == 1
                    && grid.keys[v][u + w] == k
                {
                    w += 1;
                }
            }
            let span = (((1u64 << w) - 1) << u) as u32;
            grid.rows[v] &= !span;
            let mut h = 1;
            if greedy && f & FLAG_V != 0 {
                while v + h < nv
                    && cut_v >> (v + h) & 1 == 0
                    && grid.rows[v + h] & span == span
                    && grid.keys[v + h][u..u + w].iter().all(|kk| *kk == k)
                {
                    grid.rows[v + h] &= !span;
                    h += 1;
                }
            }
            emit(u as u32, v as u32, w as u32, h as u32, &k, f);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Face;
    use crate::mesh::{MeshInput, face_visible, padded_index};
    use crate::settings::MeshOpts;

    #[test]
    fn transpose_matches_naive() {
        let mut a = [0u32; 32];
        for (i, v) in a.iter_mut().enumerate() {
            *v = crate::noise::hash32(i as u32, 7, 99);
        }
        let orig = a;
        transpose32(&mut a);
        for (i, row) in orig.iter().enumerate() {
            for (j, col) in a.iter().enumerate() {
                assert_eq!(col >> i & 1, row >> j & 1, "({i}, {j})");
            }
        }
        transpose32(&mut a);
        assert_eq!(a, orig, "an involution");
    }

    /// The bitmask table is `face_visible`: for every (block, neighbour)
    /// pair, both leaf modes and every face, a snapshot with the block at a
    /// chunk corner or middle and the neighbour across the face shows the
    /// face iff `face_visible` says so.
    #[test]
    fn masks_match_face_visible() {
        for fancy in [true, false] {
            let opts = MeshOpts {
                fancy_leaves: fancy,
                ..MeshOpts::default()
            };
            for b in Block::ALL {
                for n in Block::ALL {
                    for face in Face::ALL {
                        for at in [[0usize; 3], [31, 31, 31], [5, 17, 30]] {
                            let mut blocks = MeshInput::empty_blocks();
                            let [x, y, z] = at;
                            let i = padded_index(x + 1, y + 1, z + 1);
                            blocks[i] = b;
                            let d = face.normal();
                            let j = padded_index(
                                (x as i32 + 1 + d[0]) as usize,
                                (y as i32 + 1 + d[1]) as usize,
                                (z as i32 + 1 + d[2]) as usize,
                            );
                            blocks[j] = n;
                            let mut m = Masks::default();
                            m.build(&blocks);
                            let shown = m.visible_row(fancy, face.index(), y, z) >> x & 1 == 1;
                            assert_eq!(
                                shown,
                                face_visible(b, n, opts),
                                "{b:?} | {n:?} {face:?} fancy {fancy} at {at:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn grid_of(cells: &[(usize, usize, [u32; 3], u8)]) -> SliceGrid {
        let mut g = SliceGrid::default();
        for &(u, v, k, f) in cells {
            g.rows[v] |= 1 << u;
            g.keys[v][u] = k;
            g.flags[v][u] = f;
        }
        g
    }

    fn run(g: &mut SliceGrid, greedy: bool, cu: u32, cv: u32) -> Vec<(u32, u32, u32, u32)> {
        let mut out = Vec::new();
        merge_slice(g, 32, greedy, cu, cv, &mut |u, v, w, h, _, _| {
            out.push((u, v, w, h))
        });
        out
    }

    #[test]
    fn merges_rectangles_of_equal_keys() {
        let both = FLAG_U | FLAG_V;
        let mut cells = Vec::new();
        for v in 0..3 {
            for u in 0..4 {
                cells.push((u, v, [1, 2, 3], both));
            }
        }
        // A different key in the middle of a fourth row.
        cells.push((0, 3, [1, 2, 3], both));
        cells.push((1, 3, [9, 9, 9], both));
        let mut g = grid_of(&cells);
        assert_eq!(
            run(&mut g, true, 0, 0),
            [(0, 0, 4, 3), (0, 3, 1, 1), (1, 3, 1, 1)]
        );
        assert_eq!(g.rows, [0; 32], "consumed");
        let mut g = grid_of(&cells);
        assert_eq!(run(&mut g, false, 0, 0).len(), 14, "greedy off");
    }

    #[test]
    fn uniformity_flags_limit_the_direction() {
        let row = |f| (0..4).map(move |u| (u, 0, [5, 5, 5], f));
        let col = |f| (0..4).map(move |v| (0, v, [5, 5, 5], f));
        let mut g = grid_of(&row(FLAG_V).collect::<Vec<_>>());
        assert_eq!(
            run(&mut g, true, 0, 0).len(),
            4,
            "no u merge without FLAG_U"
        );
        let mut g = grid_of(&col(FLAG_U).collect::<Vec<_>>());
        assert_eq!(
            run(&mut g, true, 0, 0).len(),
            4,
            "no v merge without FLAG_V"
        );
        let mut g = grid_of(&row(FLAG_U).collect::<Vec<_>>());
        assert_eq!(run(&mut g, true, 0, 0), [(0, 0, 4, 1)]);
        let mut g = grid_of(&col(FLAG_V).collect::<Vec<_>>());
        assert_eq!(run(&mut g, true, 0, 0), [(0, 0, 1, 4)]);
    }

    #[test]
    fn merge_respects_cuts() {
        let both = FLAG_U | FLAG_V;
        let cells: Vec<_> = (0..32)
            .flat_map(|v| (0..32).map(move |u| (u, v, [1, 1, 1], both)))
            .collect();
        let mut g = grid_of(&cells);
        assert_eq!(run(&mut g, true, 0, 0), [(0, 0, 32, 32)], "full slice");
        let mut g = grid_of(&cells);
        let out = run(&mut g, true, 1 << 16, 1 << 16);
        assert_eq!(
            out,
            [
                (0, 0, 16, 16),
                (16, 0, 16, 16),
                (0, 16, 16, 16),
                (16, 16, 16, 16)
            ]
        );
    }
}
