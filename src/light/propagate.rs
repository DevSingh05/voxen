//! The light flood fill, generic over a [`LightGrid`] so the worker's flat
//! window (`column.rs`) and the edit view over live chunks (`edit.rs`) share
//! one implementation (monomorphised: no virtual calls in the inner loop).
//!
//! Adding light uses a 16-bucket queue popped from level 15 down (Dial's
//! algorithm): every step lowers the level except sky light's free 15-down,
//! which stays in the same bucket, so each cell is final the first time it
//! is popped. Removal is the two-phase scheme of Seed of Andromeda /
//! Starlight: clear everything that depended on the removed light, collect
//! the brighter independent sources on the border of the cleared region, then
//! re-add from them. See `docs/design/phase5a-lighting.md` §5.4.

use std::time::Instant;

use super::MAX_LEVEL;
use crate::block::Face;

/// Direction index of "down" (the `Face` order: +X −X +Y −Y +Z −Z).
pub const DOWN: usize = Face::NegY as usize;

/// A grid of cells the propagator walks. Cell ids are grid-specific packed
/// coordinates.
pub trait LightGrid {
    /// The neighbour across face `dir` (a `Face` index), `None` outside.
    fn neighbour(&self, cell: u32, dir: usize) -> Option<u32>;
    /// `Block::light_opacity` of the cell's block.
    fn opacity(&self, cell: u32) -> u8;
    /// `Block::emission` of the cell's block.
    fn emission(&self, cell: u32) -> u8;
    /// The stored level of this grid's channel (don't-care in opaque cells).
    fn get(&self, cell: u32) -> u8;
    /// Stores a level; grids record what they changed themselves.
    fn set(&mut self, cell: u32, v: u8);
    /// The cell's up neighbour is the virtual sky above the world top.
    fn above_top(&self, cell: u32) -> bool;

    /// The cell's true level: opaque cells hold their emission (block
    /// light) or nothing (sky), whatever is stored there.
    #[inline]
    fn current(&self, cell: u32, sky: bool) -> u8 {
        if self.opacity(cell) >= MAX_LEVEL {
            if sky { 0 } else { self.emission(cell) }
        } else {
            self.get(cell)
        }
    }
}

/// Pending light additions, bucketed by level and popped brightest first.
#[derive(Default)]
pub struct LevelQueue {
    buckets: [Vec<u32>; 16],
    /// Highest bucket that may be non-empty.
    top: usize,
}

impl LevelQueue {
    #[inline]
    pub fn push(&mut self, cell: u32, level: u8) {
        debug_assert!((1..=MAX_LEVEL).contains(&level));
        let l = level as usize;
        self.buckets[l].push(cell);
        self.top = self.top.max(l);
    }

    #[inline]
    pub fn pop(&mut self) -> Option<(u32, u8)> {
        while self.top > 0 {
            if let Some(c) = self.buckets[self.top].pop() {
                return Some((c, self.top as u8));
            }
            self.top -= 1;
        }
        None
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.buckets.iter().all(Vec::is_empty)
    }

    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
        self.top = 0;
    }
}

/// The level a cell at `l` gives its neighbour across `dir` whose opacity
/// is `op` (< 15): one less per step (more through leaves/water), except
/// sky light 15 falling into open air, which stays 15.
#[inline]
pub fn step_level(l: u8, dir: usize, op: u8, sky: bool) -> u8 {
    if sky && dir == DOWN && l == MAX_LEVEL && op == 0 {
        MAX_LEVEL
    } else {
        l.saturating_sub(op.max(1))
    }
}

/// Floods light outward from the queued cells until nothing brightens.
/// Returns the number of cells popped (work done, for the bench).
pub fn propagate_add<G: LightGrid>(g: &mut G, q: &mut LevelQueue, sky: bool) -> u32 {
    propagate_add_until(g, q, sky, None).0
}

/// Pops between deadline checks (a clock read per ~10 µs of work).
const CHECK_EVERY: u32 = 1024;

/// [`propagate_add`] that gives up at `deadline`, leaving the queue
/// unfinished. Returns (pops, finished).
fn propagate_add_until<G: LightGrid>(
    g: &mut G,
    q: &mut LevelQueue,
    sky: bool,
    deadline: Option<Instant>,
) -> (u32, bool) {
    let mut pops = 0;
    while let Some((c, l)) = q.pop() {
        pops += 1;
        if pops % CHECK_EVERY == 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            return (pops, false);
        }
        // Raised again (or cleared) after it was queued: a newer entry rules.
        if g.current(c, sky) != l {
            continue;
        }
        for dir in 0..6 {
            let Some(n) = g.neighbour(c, dir) else {
                continue;
            };
            let op = g.opacity(n);
            if op >= MAX_LEVEL {
                continue;
            }
            let cand = step_level(l, dir, op, sky);
            if cand > g.get(n) {
                g.set(n, cand);
                q.push(n, cand);
            }
        }
    }
    (pops, true)
}

/// Removes the light that flowed out of the cells in `rq` (each with the
/// level it had; the cells themselves are already cleared), then re-adds
/// from every brighter independent source found on the way, plus whatever
/// `q` already holds. Returns the cells popped by both phases.
///
/// Two rules beyond the textbook version:
/// - **down-15:** with sky light, a 15 directly below a removed 15 depended
///   on it (light falls for free), so it goes too; otherwise sealing a
///   shaft would leave the column below lit;
/// - **opaque emitters** next to the cleared region are re-queued with their
///   emission, so removing one of two neighbouring lamps keeps the other's
///   light.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "the edit path passes a deadline")
)]
pub fn propagate_remove<G: LightGrid>(
    g: &mut G,
    rq: &mut Vec<(u32, u8)>,
    q: &mut LevelQueue,
    sky: bool,
) -> u32 {
    propagate_remove_until(g, rq, q, sky, None).0
}

/// [`propagate_remove`] that gives up at `deadline` (checked every few
/// thousand cells), leaving the light half-settled: the caller must then
/// recompute it some other way. Returns (pops, finished).
pub fn propagate_remove_until<G: LightGrid>(
    g: &mut G,
    rq: &mut Vec<(u32, u8)>,
    q: &mut LevelQueue,
    sky: bool,
    deadline: Option<Instant>,
) -> (u32, bool) {
    let mut pops = 0;
    // Cleared cells right under the virtual sky: it re-feeds them.
    let mut tops = Vec::new();
    while let Some((c, old)) = rq.pop() {
        pops += 1;
        if pops % CHECK_EVERY == 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            return (pops, false);
        }
        for dir in 0..6 {
            let Some(n) = g.neighbour(c, dir) else {
                continue;
            };
            let op = g.opacity(n);
            if op >= MAX_LEVEL {
                let e = g.emission(n);
                if !sky && e > 0 {
                    q.push(n, e);
                }
                continue;
            }
            let nl = g.get(n);
            if nl == 0 {
                continue;
            }
            let fed_from_above = sky && dir == DOWN && old == MAX_LEVEL && nl == MAX_LEVEL;
            if nl < old || fed_from_above {
                g.set(n, 0);
                rq.push((n, nl));
                if sky && g.above_top(n) {
                    tops.push(n);
                }
            } else {
                q.push(n, nl);
            }
        }
    }
    for n in tops {
        let v = step_level(MAX_LEVEL, DOWN, g.opacity(n), true);
        if v > g.get(n) {
            g.set(n, v);
            q.push(n, v);
        }
    }
    let (added, done) = propagate_add_until(g, q, sky, deadline);
    (pops + added, done)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A tiny dense grid for unit tests: `n³` cells, x fastest; the top
    /// layer is under the virtual sky.
    pub struct TestGrid {
        pub n: u32,
        pub op: Vec<u8>,
        pub emit: Vec<u8>,
        pub level: Vec<u8>,
    }

    impl TestGrid {
        pub fn new(n: u32) -> Self {
            let v = (n * n * n) as usize;
            Self {
                n,
                op: vec![0; v],
                emit: vec![0; v],
                level: vec![0; v],
            }
        }
        pub fn id(&self, x: u32, y: u32, z: u32) -> u32 {
            x + self.n * (z + self.n * y)
        }
        fn xyz(&self, c: u32) -> (u32, u32, u32) {
            (c % self.n, c / (self.n * self.n), (c / self.n) % self.n)
        }
    }

    impl LightGrid for TestGrid {
        fn neighbour(&self, c: u32, dir: usize) -> Option<u32> {
            let (x, y, z) = self.xyz(c);
            let [dx, dy, dz] = Face::from_index(dir).normal();
            let (x, y, z) = (
                x.checked_add_signed(dx)?,
                y.checked_add_signed(dy)?,
                z.checked_add_signed(dz)?,
            );
            (x < self.n && y < self.n && z < self.n).then(|| self.id(x, y, z))
        }
        fn opacity(&self, c: u32) -> u8 {
            self.op[c as usize]
        }
        fn emission(&self, c: u32) -> u8 {
            self.emit[c as usize]
        }
        fn get(&self, c: u32) -> u8 {
            self.level[c as usize]
        }
        fn set(&mut self, c: u32, v: u8) {
            self.level[c as usize] = v;
        }
        fn above_top(&self, c: u32) -> bool {
            self.xyz(c).1 == self.n - 1
        }
    }

    #[test]
    fn queue_pops_brightest_first() {
        let mut q = LevelQueue::default();
        q.push(1, 3);
        q.push(2, 15);
        q.push(3, 7);
        q.push(4, 15);
        let levels: Vec<u8> = std::iter::from_fn(|| q.pop()).map(|(_, l)| l).collect();
        assert_eq!(levels, [15, 15, 7, 3]);
        assert!(q.is_empty());
    }

    #[test]
    fn block_light_diamond_and_walls() {
        let mut g = TestGrid::new(31);
        let c = g.id(15, 15, 15);
        g.op[c as usize] = 15;
        g.emit[c as usize] = 15;
        g.level[c as usize] = 15;
        let mut q = LevelQueue::default();
        q.push(c, 15);
        propagate_add(&mut g, &mut q, false);
        for (x, y, z) in [(16, 15, 15), (15, 15, 3), (20, 20, 20), (0, 15, 15)] {
            let d = 15u32.abs_diff(x) + 15u32.abs_diff(y) + 15u32.abs_diff(z);
            assert_eq!(
                g.level[g.id(x, y, z) as usize] as u32,
                15u32.saturating_sub(d)
            );
        }
        // Leaves cost 1 like air; a wall blocks.
        let mut g = TestGrid::new(8);
        for z in 0..8 {
            for y in 0..8 {
                let w = g.id(4, y, z) as usize;
                g.op[w] = 15;
            }
        }
        let s = g.id(1, 3, 3);
        g.level[s as usize] = 14;
        q.push(s, 14);
        propagate_add(&mut g, &mut q, false);
        assert_eq!(g.level[g.id(3, 3, 3) as usize], 12);
        assert_eq!(g.level[g.id(5, 3, 3) as usize], 0, "behind the wall");
    }

    #[test]
    fn sky_falls_free_through_air_but_not_leaves() {
        let mut g = TestGrid::new(8);
        let leaf = g.id(2, 5, 2) as usize;
        g.op[leaf] = 1;
        let mut q = LevelQueue::default();
        for z in 0..8 {
            for x in 0..8 {
                let c = g.id(x, 7, z);
                g.level[c as usize] = 15;
                q.push(c, 15);
            }
        }
        propagate_add(&mut g, &mut q, true);
        assert_eq!(g.level[g.id(5, 0, 5) as usize], 15, "open air");
        assert_eq!(g.level[leaf], 14);
        // Below the leaf: 14 from the lateral neighbours beats 13 from above.
        assert_eq!(g.level[g.id(2, 4, 2) as usize], 14);
    }

    /// Removing the only source clears everything; the down-15 rule clears
    /// a lit shaft below a removed 15.
    #[test]
    fn removal_clears_dependants() {
        let mut g = TestGrid::new(9);
        let mut q = LevelQueue::default();
        // Opaque everywhere except a vertical 1×1 shaft at (4, *, 4).
        g.op.fill(15);
        for y in 0..9 {
            let c = g.id(4, y, 4);
            g.op[c as usize] = 0;
        }
        let top = g.id(4, 8, 4);
        g.level[top as usize] = 15;
        q.push(top, 15);
        propagate_add(&mut g, &mut q, true);
        assert_eq!(g.level[g.id(4, 0, 4) as usize], 15);
        // Seal the top: the top cell becomes opaque.
        g.op[top as usize] = 15;
        g.level[top as usize] = 0;
        let mut rq = vec![(top, 15)];
        propagate_remove(&mut g, &mut rq, &mut q, true);
        for y in 0..8 {
            assert_eq!(g.level[g.id(4, y, 4) as usize], 0, "y {y}");
        }
    }

    /// Two neighbouring emitters: removing one keeps the other's field
    /// (the opaque-emitter refill).
    #[test]
    fn removing_one_of_two_emitters() {
        let mut g = TestGrid::new(12);
        let mut q = LevelQueue::default();
        let (a, b) = (g.id(5, 5, 5), g.id(6, 5, 5));
        for (c, e) in [(a, 15), (b, 14)] {
            g.op[c as usize] = 15;
            g.emit[c as usize] = e;
            g.level[c as usize] = e;
            q.push(c, e);
        }
        propagate_add(&mut g, &mut q, false);
        assert_eq!(g.level[g.id(7, 5, 5) as usize], 13);
        assert_eq!(g.level[g.id(4, 5, 5) as usize], 14);
        // Remove `a` (glowstone → air).
        g.op[a as usize] = 0;
        g.emit[a as usize] = 0;
        g.level[a as usize] = 0;
        let mut rq = vec![(a, 15)];
        propagate_remove(&mut g, &mut rq, &mut q, false);
        assert_eq!(g.level[a as usize], 13, "lit by the lamp now");
        assert_eq!(g.level[g.id(4, 5, 5) as usize], 12);
        assert_eq!(g.level[g.id(7, 5, 5) as usize], 13);
    }
}
