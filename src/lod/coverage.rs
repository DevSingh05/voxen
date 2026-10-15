//! Who draws what: ownership of LOD tile quadrants (pure;
//! `docs/design/phase6a-performance.md` §7.5).
//!
//! - `drawn(c)`: full-detail column `c` is shown (sticky across remeshes).
//! - `ready(t)`: tile `t`'s mesh is applied.
//! - `covered(Column c) = drawn(c)`;
//!   `covered(Tile t) = ready(t) || every quadrant's footprint is covered`.
//! - `owned(t, q) = ready(t) && !covered(t.footprint(q))`.
//!
//! So covered ground is never left undrawn, and once the finer level is
//! ready (level 1 always covers the full-detail disc) owned quadrants and
//! drawn columns partition it: no two representations overlap. While a
//! finer tile is missing, a coarse quadrant over partly drawn columns
//! overlaps them for a moment rather than leave a hole. The streamer keeps the masks current event by event: a change
//! of `drawn(c)` or `ready(t)` dirties the chain of tiles containing it.

use glam::{IVec2, Vec2};

use super::{Footprint, LodKey, square_distance};
use crate::chunk::ColumnPos;

/// What coverage reads.
pub trait CoverageInput {
    fn drawn(&self, col: ColumnPos) -> bool;
    fn ready(&self, key: LodKey) -> bool;
}

/// Whether a footprint is covered by some representation.
pub fn covered(input: &impl CoverageInput, f: Footprint) -> bool {
    match f {
        Footprint::Column(c) => input.drawn(c),
        Footprint::Tile(t) => input.ready(t) || (0..4).all(|q| covered(input, t.footprint(q))),
    }
}

/// The owner mask of tile `t` (bit q = quadrant q drawn by `t`).
pub fn owner_mask(input: &impl CoverageInput, t: LodKey) -> u8 {
    if !input.ready(t) {
        return 0;
    }
    (0..4u8)
        .filter(|&q| !covered(input, t.footprint(q)))
        .fold(0, |m, q| m | 1 << q)
}

/// The tiles whose masks can change when column `c`'s `drawn` changes:
/// the containing tile of every level up to `levels`.
pub fn chain_of_column(c: ColumnPos, levels: u8) -> impl Iterator<Item = LodKey> {
    let o = c.origin();
    (1..=levels).map(move |l| LodKey::containing(l, o.x, o.y))
}

/// The tiles whose masks can change when tile `t`'s `ready` changes: `t`
/// and its ancestors up to `levels`.
pub fn chain_of_tile(t: LodKey, levels: u8) -> impl Iterator<Item = LodKey> {
    std::iter::successors(Some(t), |k| Some(k.parent())).take_while(move |k| k.level <= levels)
}

/// The nearest uncovered ground inside `t` (horizontal blocks from `eye`),
/// skipping pieces `skip` rejects (e.g. out of view). `None`: all covered.
pub fn nearest_uncovered_in(
    input: &impl CoverageInput,
    f: Footprint,
    eye: Vec2,
    best: Option<f32>,
    skip: &impl Fn(IVec2, i32) -> bool,
) -> Option<f32> {
    let (min, size) = f.square();
    let d = square_distance(eye, min, size);
    if best.is_some_and(|b| d >= b) || skip(min, size) {
        return best;
    }
    match f {
        Footprint::Column(c) => {
            if input.drawn(c) {
                best
            } else {
                Some(d)
            }
        }
        Footprint::Tile(t) => {
            if input.ready(t) {
                return best;
            }
            let mut b = best;
            for q in 0..4 {
                b = nearest_uncovered_in(input, t.footprint(q), eye, b, skip);
            }
            b
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use rustc_hash::FxHashSet;

    #[derive(Default)]
    pub struct Fake {
        pub drawn: FxHashSet<ColumnPos>,
        pub ready: FxHashSet<LodKey>,
    }
    impl CoverageInput for Fake {
        fn drawn(&self, c: ColumnPos) -> bool {
            self.drawn.contains(&c)
        }
        fn ready(&self, k: LodKey) -> bool {
            self.ready.contains(&k)
        }
    }

    /// Point-wise: covered ground is always shown, and with every level-1
    /// tile ready exactly one representation shows each column.
    #[test]
    fn owned_partitions_the_covered_area() {
        for seed in 0..60u32 {
            let all_l1 = seed % 2 == 1;
            let mut f = Fake::default();
            let h = |k: u32| crate::noise::hash32(seed, k, 5);
            for c in 0..16 {
                for r in 0..16 {
                    if h(c * 16 + r) % 3 == 0 {
                        f.drawn.insert(ColumnPos::new(c as i32, r as i32));
                    }
                }
            }
            for level in 1..=3u8 {
                let n = 16 >> level;
                for x in 0..n {
                    for z in 0..n {
                        if (all_l1 && level == 1)
                            || h(1000 * level as u32 + (x * n + z) as u32) % 2 == 0
                        {
                            f.ready.insert(LodKey::new(level, x, z));
                        }
                    }
                }
            }
            for cx in 0..16 {
                for cz in 0..16 {
                    let c = ColumnPos::new(cx, cz);
                    let mut shown = f.drawn(c) as u32;
                    let mut any_ready = f.drawn(c);
                    for level in 1..=3u8 {
                        let t = LodKey::containing(level, cx * 32, cz * 32);
                        any_ready |= f.ready(t);
                        let m = owner_mask(&f, t);
                        // The quadrant of t containing c.
                        let shift = level as i32 - 1;
                        let q = (((cx >> shift) & 1) | ((cz >> shift) & 1) << 1) as u8;
                        shown += (m >> q & 1) as u32;
                    }
                    assert_eq!(shown > 0, any_ready, "seed {seed} column {cx},{cz}");
                    if all_l1 {
                        assert_eq!(shown, 1, "seed {seed} column {cx},{cz}");
                    }
                }
            }
        }
    }

    #[test]
    fn chains() {
        let c = ColumnPos::new(-3, 9);
        let v: Vec<LodKey> = chain_of_column(c, 3).collect();
        assert_eq!(v[0], LodKey::new(1, -2, 4));
        assert_eq!(v[2], LodKey::new(3, -1, 1));
        let t: Vec<LodKey> = chain_of_tile(v[0], 3).collect();
        assert_eq!(t, v);
    }

    #[test]
    fn nearest_uncovered_matches_brute_force() {
        let mut f = Fake::default();
        f.ready.insert(LodKey::new(1, 0, 0));
        f.drawn.insert(ColumnPos::new(2, 0));
        let eye = Vec2::new(10.0, 10.0);
        let none = |_: IVec2, _: i32| false;
        let t = Footprint::Tile(LodKey::new(2, 0, 0));
        // Covered: L1 (0,0) = columns 0..2 × 0..2, column (2, 0).
        // Uncovered nearest: column (3, 0) or (2, 1)/(0, 2): (2, 1) at x 64.., z 32..
        let d = nearest_uncovered_in(&f, t, eye, None, &none).unwrap();
        let brute = (0..4)
            .flat_map(|x| (0..4).map(move |z| ColumnPos::new(x, z)))
            .filter(|c| !f.drawn(*c) && !f.ready(LodKey::containing(1, c.origin().x, c.origin().y)))
            .map(|c| square_distance(eye, c.origin(), 32))
            .fold(f32::MAX, f32::min);
        assert_eq!(d, brute);
        f.ready.insert(LodKey::new(2, 0, 0));
        assert_eq!(nearest_uncovered_in(&f, t, eye, None, &none), None);
    }
}
