//! Axis-aligned box vs voxel collision, specialised for unit blocks.
//!
//! Minecraft-style axis clipping: a move is split into Y, then the larger of
//! X/Z, then the other, and each axis is clipped against the first solid
//! layer of cells the box would sweep through. The sweep covers the whole
//! displacement, so nothing tunnels at any speed. Cell ranges are shrunk by
//! [`EPS`], so a box exactly touching a face never counts that neighbour:
//! no snagging on seams between blocks, corners or chunk borders.
//!
//! Unloaded terrain (`BlockSource::block` = `None`) is solid. Pure: tested
//! against a fake world. See `docs/design/phase4-player.md` §4.4.

use glam::{BVec3, DVec3, IVec2, IVec3};

use crate::block::Block;
use crate::world::World;

/// Block reads for gameplay. `None` means not loaded: solid for collision and
/// a stop for the raycast (never "air", or the player falls through terrain
/// that hasn't streamed in yet).
pub trait BlockSource {
    fn block(&self, p: IVec3) -> Option<Block>;

    /// The highest solid block of column (x, z) (`-1` if none), or `None` if
    /// the column isn't loaded. Used to place the player at spawn.
    fn highest_solid(&self, x: i32, z: i32) -> Option<i32> {
        for y in (0..256).rev() {
            if self.block(IVec3::new(x, y, z))?.is_solid() {
                return Some(y);
            }
        }
        Some(-1)
    }

    /// Whether block column (x, z) is loaded.
    fn column_loaded(&self, x: i32, z: i32) -> bool {
        self.block(IVec3::new(x, 0, z)).is_some()
    }
}

impl BlockSource for World {
    fn block(&self, p: IVec3) -> Option<Block> {
        self.block_if_loaded(p)
    }

    fn highest_solid(&self, x: i32, z: i32) -> Option<i32> {
        World::highest_solid(self, x, z)
    }
}

/// Tolerance on cell ranges: a box within `EPS` of a face doesn't overlap
/// the cell behind it, and moves shorter than `EPS` are dropped. Far above
/// the f64 resolution of positions at ±1e6 (about 1.2e-10).
pub const EPS: f64 = 1e-7;

/// The longest move per axis in one step. The sweep is exact at any length;
/// this only bounds the cells scanned (turbo sprint fly is 10.9 blocks/tick).
pub const MAX_MOVE: f64 = 64.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    /// A box standing on `feet` (bottom centre).
    pub fn from_feet(feet: DVec3, half_width: f64, height: f64) -> Self {
        Self {
            min: feet - DVec3::new(half_width, 0.0, half_width),
            max: feet + DVec3::new(half_width, height, half_width),
        }
    }

    pub fn translate(&self, d: DVec3) -> Self {
        Self {
            min: self.min + d,
            max: self.max + d,
        }
    }

    /// Grows the box along `d` (the volume it sweeps moving by `d`).
    pub fn expand_towards(&self, d: DVec3) -> Self {
        Self {
            min: self.min + d.min(DVec3::ZERO),
            max: self.max + d.max(DVec3::ZERO),
        }
    }

    /// Grows (or, negative, shrinks) every side by `r`.
    pub fn inflate(&self, r: f64) -> Self {
        Self {
            min: self.min - DVec3::splat(r),
            max: self.max + DVec3::splat(r),
        }
    }

    /// Whether the boxes share volume (touching faces don't count).
    pub fn intersects(&self, o: &Aabb) -> bool {
        self.min.cmplt(o.max).all() && o.min.cmplt(self.max).all()
    }

    /// Cells overlapped on each axis, inclusive, ignoring faces within `EPS`.
    fn cells(&self) -> (IVec3, IVec3) {
        let lo = (self.min + DVec3::splat(EPS)).floor().as_ivec3();
        let hi = (self.max - DVec3::splat(EPS)).ceil().as_ivec3() - IVec3::ONE;
        (lo, hi)
    }
}

fn solid(src: &impl BlockSource, p: IVec3) -> bool {
    src.block(p).is_none_or(Block::is_solid)
}

/// How far `b` can move along `axis` (0 = x, 1 = y, 2 = z) toward `d`, and
/// the integer plane it stopped against, if a solid layer was in the way.
///
/// Scans the cell layers the leading face sweeps, nearest first; cells the
/// box already overlaps are never in range, so an embedded box can move out.
pub fn clip_axis(src: &impl BlockSource, b: &Aabb, axis: usize, d: f64) -> (f64, Option<i32>) {
    if d == 0.0 {
        return (0.0, None);
    }
    let (lo, hi) = b.cells();
    let (u, v) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let layer_solid = |c: i32| {
        (lo[u]..=hi[u]).any(|a| {
            (lo[v]..=hi[v]).any(|bb| {
                let mut p = IVec3::ZERO;
                p[axis] = c;
                p[u] = a;
                p[v] = bb;
                solid(src, p)
            })
        })
    };
    let (moved, plane) = if d > 0.0 {
        let max = b.max[axis];
        let first = (max - EPS).ceil() as i32;
        let last = (max + d - EPS).floor() as i32;
        match (first..=last).find(|&c| layer_solid(c)) {
            Some(c) => (c as f64 - max, Some(c)),
            None => (d, None),
        }
    } else {
        let min = b.min[axis];
        let first = (min + EPS).floor() as i32 - 1;
        let last = (min + d + EPS).floor() as i32;
        match (last..=first).rev().find(|&c| layer_solid(c)) {
            Some(c) => ((c + 1) as f64 - min, Some(c + 1)),
            None => (d, None),
        }
    };
    if moved.abs() < EPS {
        return (0.0, plane);
    }
    (moved, plane)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveResult {
    /// The displacement actually applied.
    pub moved: DVec3,
    /// Axes that were clipped.
    pub hit: BVec3,
    /// The plane a clipped Y move stopped at: the new `min.y` when falling,
    /// the new `max.y` when rising.
    pub snapped_y: Option<i32>,
}

/// Moves `b` by `d` with collision: Y first, then the larger of |dx|/|dz|,
/// then the other, moving the box after each. A clipped Y move snaps the box
/// exactly onto the integer plane (so resting feet are exact integers).
pub fn move_box(src: &impl BlockSource, b: Aabb, d: DVec3) -> (Aabb, MoveResult) {
    let d = d.clamp(DVec3::splat(-MAX_MOVE), DVec3::splat(MAX_MOVE));
    let mut b = b;
    let mut moved = DVec3::ZERO;
    let mut hit = BVec3::FALSE;
    let mut snapped_y = None;

    let (dy, plane) = clip_axis(src, &b, 1, d.y);
    if let Some(p) = plane {
        hit.y = true;
        let h = b.max.y - b.min.y;
        let old = b.min.y;
        if d.y < 0.0 {
            b.min.y = p as f64;
            b.max.y = p as f64 + h;
        } else {
            b.max.y = p as f64;
            b.min.y = p as f64 - h;
        }
        moved.y = b.min.y - old;
        snapped_y = Some(p);
    } else {
        b = b.translate(DVec3::new(0.0, dy, 0.0));
        moved.y = dy;
    }

    let order = if d.x.abs() >= d.z.abs() {
        [0, 2]
    } else {
        [2, 0]
    };
    for axis in order {
        let (m, plane) = clip_axis(src, &b, axis, d[axis]);
        let mut step = DVec3::ZERO;
        step[axis] = m;
        b = b.translate(step);
        moved[axis] = m;
        if axis == 0 {
            hit.x = plane.is_some();
        } else {
            hit.z = plane.is_some();
        }
    }
    (
        b,
        MoveResult {
            moved,
            hit,
            snapped_y,
        },
    )
}

/// Whether `b` overlaps no solid (or unloaded) cell, faces within `EPS`
/// excluded.
pub fn box_free(src: &impl BlockSource, b: &Aabb) -> bool {
    let (lo, hi) = b.cells();
    for y in lo.y..=hi.y {
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if solid(src, IVec3::new(x, y, z)) {
                    return false;
                }
            }
        }
    }
    true
}

/// How far below the feet the sneak edge probe looks: a drop deeper than
/// this counts as an edge. Minecraft's step height (no auto-step here).
pub const STEP: f64 = 0.6;
/// The sneak back-off shrinks a move by this much per probe.
const BACK_OFF: f64 = 0.05;

/// Sneaking never walks off an edge: shrinks the horizontal move `(dx, dz)`
/// until the box moved by it still has ground within [`STEP`] below.
/// Minecraft's `maybeBackOffFromEdge`; unloaded cells count as ground, so it
/// never sneaks into an unloaded column either.
pub fn sneak_back_off(src: &impl BlockSource, b: &Aabb, dx: &mut f64, dz: &mut f64) {
    let shrink = |v: &mut f64| {
        if v.abs() <= BACK_OFF {
            *v = 0.0;
        } else {
            *v -= BACK_OFF * v.signum();
        }
    };
    let over_air = |x: f64, z: f64| box_free(src, &b.translate(DVec3::new(x, -STEP, z)));
    while *dx != 0.0 && over_air(*dx, 0.0) {
        shrink(dx);
    }
    while *dz != 0.0 && over_air(0.0, *dz) {
        shrink(dz);
    }
    while *dx != 0.0 && *dz != 0.0 && over_air(*dx, *dz) {
        shrink(dx);
        shrink(dz);
    }
}

/// Whether every block column that `b` covers horizontally is loaded.
pub fn region_loaded(src: &impl BlockSource, b: &Aabb) -> bool {
    let lo = b.min.floor().as_ivec3();
    let hi = b.max.floor().as_ivec3();
    let lo = IVec2::new(lo.x, lo.z);
    let hi = IVec2::new(hi.x, hi.z);
    (lo.y..=hi.y).all(|z| (lo.x..=hi.x).all(|x| src.column_loaded(x, z)))
}

/// The water surface inside a water block (`FLAG_LOWERED_TOP`: 14/16).
pub const WATER_TOP: f64 = 0.875;

/// Whether the box is in water: any cell of the box (shrunk by 0.001) is
/// water whose lowered surface is above the box's bottom.
pub fn in_water(src: &impl BlockSource, b: &Aabb) -> bool {
    let s = b.inflate(-0.001);
    let lo = s.min.floor().as_ivec3();
    let hi = s.max.floor().as_ivec3();
    for y in lo.y..=hi.y {
        if s.min.y >= y as f64 + WATER_TOP {
            continue;
        }
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if src.block(IVec3::new(x, y, z)) == Some(Block::Water) {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether the eye is under the water surface. The same 14/16 rule as
/// [`in_water`], so the underwater view and swimming agree at the surface.
pub fn eye_in_water(src: &impl BlockSource, eye: DVec3) -> bool {
    let cell = eye.floor();
    src.block(cell.as_ivec3()) == Some(Block::Water) && eye.y < cell.y + WATER_TOP
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    /// A sparse fake world: listed blocks, air elsewhere, stone below y 0,
    /// and optionally unloaded block columns.
    #[derive(Default, Clone)]
    pub struct Fake {
        pub blocks: HashMap<IVec3, Block>,
        pub unloaded: HashSet<IVec2>,
        /// When set, every column outside these bounds (inclusive, xz) is
        /// unloaded.
        pub loaded_box: Option<(IVec2, IVec2)>,
    }

    impl Fake {
        pub fn set(&mut self, p: IVec3, b: Block) {
            self.blocks.insert(p, b);
        }

        /// A floor of `b` at height `y` over `[x0, x1] × [z0, z1]`.
        pub fn floor(&mut self, y: i32, x0: i32, x1: i32, z0: i32, z1: i32, b: Block) {
            for z in z0..=z1 {
                for x in x0..=x1 {
                    self.set(IVec3::new(x, y, z), b);
                }
            }
        }
    }

    impl BlockSource for Fake {
        fn block(&self, p: IVec3) -> Option<Block> {
            let c = IVec2::new(p.x, p.z);
            if self.unloaded.contains(&c) {
                return None;
            }
            if let Some((lo, hi)) = self.loaded_box
                && (c.cmplt(lo).any() || c.cmpgt(hi).any())
            {
                return None;
            }
            if p.y < 0 {
                return Some(Block::Stone);
            }
            if p.y >= 256 {
                return Some(Block::Air);
            }
            Some(*self.blocks.get(&p).unwrap_or(&Block::Air))
        }
    }

    fn player_box(feet: DVec3) -> Aabb {
        Aabb::from_feet(feet, 0.3, 1.8)
    }

    #[test]
    fn falling_onto_a_floor_snaps_exactly() {
        for x in [0.5f64, 31.999, 32.0, -0.3, -1e6 + 0.5, 1e6 + 0.25] {
            let mut w = Fake::default();
            let xi = x.floor() as i32;
            w.floor(63, xi - 1, xi + 1, -1, 1, Block::Stone);
            for speed in [0.1f64, 3.92, 30.0, 1000.0] {
                let b = player_box(DVec3::new(x, 64.0 + 0.6 * speed.min(3.0), 0.5));
                let (nb, r) = move_box(&w, b, DVec3::new(0.0, -speed, 0.0));
                assert_eq!(nb.min.y, 64.0, "x {x} speed {speed}");
                assert!(r.hit.y && r.snapped_y == Some(64));
                assert!(!r.hit.x && !r.hit.z);
            }
        }
    }

    #[test]
    fn ceiling_stops_the_head_at_the_plane() {
        let mut w = Fake::default();
        w.set(IVec3::new(0, 66, 0), Block::Dirt);
        let b = player_box(DVec3::new(0.5, 64.0, 0.5));
        let (nb, r) = move_box(&w, b, DVec3::new(0.0, 0.42, 0.0));
        assert_eq!(nb.max.y, 66.0);
        assert!(r.hit.y && r.snapped_y == Some(66));
        assert!((nb.min.y - 64.2).abs() < 1e-12);
    }

    #[test]
    fn walls_stop_any_speed_without_tunnelling() {
        let mut w = Fake::default();
        for y in 64..66 {
            w.set(IVec3::new(10, y, 0), Block::Stone);
        }
        for speed in [0.2f64, 5.0, 63.0, 500.0] {
            // Start half the (clamped) move away from the wall.
            let gap = speed.min(MAX_MOVE) / 2.0;
            let b = player_box(DVec3::new(10.0 - 0.3 - gap, 64.0, 0.5));
            let (nb, r) = move_box(&w, b, DVec3::new(speed, 0.0, 0.0));
            assert!(r.hit.x, "speed {speed}");
            assert!((nb.max.x - 10.0).abs() < 1e-9, "{}", nb.max.x);
            // And from the other side, toward -X.
            let b = player_box(DVec3::new(11.0 + 0.3 + gap, 64.0, 0.5));
            let (nb, r) = move_box(&w, b, DVec3::new(-speed, 0.0, 0.0));
            assert!(r.hit.x);
            assert!((nb.min.x - 11.0).abs() < 1e-9);
        }
    }

    /// Sliding along a wall keeps the parallel component; an inside corner
    /// stops both axes without sticking afterwards.
    #[test]
    fn slides_along_walls_and_into_corners() {
        let mut w = Fake::default();
        for z in -5..5 {
            for y in 64..66 {
                w.set(IVec3::new(2, y, z), Block::Stone);
            }
        }
        let b = player_box(DVec3::new(1.7, 64.0, 0.5));
        let (nb, r) = move_box(&w, b, DVec3::new(0.3, 0.0, 0.25));
        assert!(r.hit.x && !r.hit.z);
        assert!((r.moved.z - 0.25).abs() < 1e-12, "parallel motion kept");
        assert!((nb.max.x - 2.0).abs() < 1e-12);
        // Now pressed against the wall, keep sliding: no snag at all.
        let (nb2, r2) = move_box(&w, nb, DVec3::new(0.1, 0.0, 0.25));
        assert!((r2.moved.z - 0.25).abs() < 1e-12);
        assert!((nb2.max.x - 2.0).abs() < 1e-9);

        // Inside corner: a second wall along x at z = 3.
        for x in -5..2 {
            for y in 64..66 {
                w.set(IVec3::new(x, y, 3), Block::Stone);
            }
        }
        let b = player_box(DVec3::new(1.5, 64.0, 2.5));
        let (nb, r) = move_box(&w, b, DVec3::new(0.4, 0.0, 0.4));
        assert!(r.hit.x && r.hit.z);
        assert!((nb.max.x - 2.0).abs() < 1e-12 && (nb.max.z - 3.0).abs() < 1e-12);
        // Backing out of the corner is free.
        let (_, r) = move_box(&w, nb, DVec3::new(-0.4, 0.0, -0.4));
        assert!(!r.hit.x && !r.hit.z);
    }

    /// The seam between two floor blocks (and a chunk border at x = 32) never
    /// catches a sliding box.
    #[test]
    fn seams_and_chunk_borders_dont_snag() {
        let mut w = Fake::default();
        w.floor(63, 25, 40, -2, 2, Block::Stone);
        let mut b = player_box(DVec3::new(28.0, 64.0, 0.5));
        for _ in 0..40 {
            let (nb, r) = move_box(&w, b, DVec3::new(0.2159, -0.0784, 0.0));
            assert!(!r.hit.x, "snagged at {}", b.min.x);
            assert!(r.hit.y);
            assert!((r.moved.x - 0.2159).abs() < 1e-12);
            b = nb;
        }
        assert!(b.min.x > 32.0 + 3.0);
    }

    #[test]
    fn embedded_box_moves_out() {
        let mut w = Fake::default();
        for y in 64..66 {
            w.set(IVec3::new(1, y, 0), Block::Stone);
        }
        // Box overlaps the wall by 0.2 on +X.
        let b = player_box(DVec3::new(0.9, 64.0, 0.5));
        assert!(!box_free(&w, &b));
        let (_, r) = move_box(&w, b, DVec3::new(-0.5, 0.0, 0.0));
        assert!(!r.hit.x && (r.moved.x + 0.5).abs() < 1e-12);
        // Moving further in is blocked at once (nothing beyond the overlap).
        let (_, r) = move_box(&w, b, DVec3::new(0.0, 0.0, 0.3));
        assert!(!r.hit.z, "along the wall is fine");
    }

    #[test]
    fn unloaded_columns_are_solid() {
        let mut w = Fake::default();
        w.floor(63, -3, 3, -3, 3, Block::Stone);
        w.unloaded.insert(IVec2::new(2, 0));
        let b = player_box(DVec3::new(0.5, 64.0, 0.5));
        let (nb, r) = move_box(&w, b, DVec3::new(3.0, 0.0, 0.0));
        assert!(r.hit.x);
        assert!((nb.max.x - 2.0).abs() < 1e-12);
        assert!(region_loaded(&w, &b));
        assert!(!region_loaded(
            &w,
            &b.expand_towards(DVec3::new(2.0, 0.0, 0.0))
        ));
    }

    /// The same moves give the same relative results at the origin and at
    /// ±1e6 (f64 positions, `floor` cells).
    #[test]
    fn translation_invariance() {
        for off in [
            IVec3::new(1_000_000, 0, -1_000_000),
            IVec3::new(-1_000_000, 0, 999_999),
        ] {
            let mut a = Fake::default();
            let mut b = Fake::default();
            for (p, blk) in [
                (IVec3::new(0, 63, 0), Block::Stone),
                (IVec3::new(1, 63, 0), Block::Stone),
                (IVec3::new(2, 64, 0), Block::Stone),
                (IVec3::new(1, 66, 1), Block::Stone),
            ] {
                a.set(p, blk);
                b.set(p + off, blk);
            }
            let o = off.as_dvec3();
            let mut ba = player_box(DVec3::new(0.4, 64.7, 0.3));
            let mut bb = ba.translate(o);
            for d in [
                DVec3::new(0.3, -0.5, 0.1),
                DVec3::new(0.5, 0.0, 0.4),
                DVec3::new(-0.2, 0.42, 0.3),
                DVec3::new(0.6, -0.2, -0.5),
            ] {
                let (na, ra) = move_box(&a, ba, d);
                let (nb, rb) = move_box(&b, bb, d);
                assert_eq!(ra.hit, rb.hit);
                assert!((nb.min - o - na.min).length() < 1e-9);
                ba = na;
                bb = nb;
            }
        }
    }

    #[test]
    fn sneak_back_off_stops_at_every_edge() {
        let mut w = Fake::default();
        w.set(IVec3::new(0, 63, 0), Block::Stone);
        // From the block's centre, push 1 block in each direction and corners.
        for (dx, dz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7)] {
            let b = player_box(DVec3::new(0.5, 64.0, 0.5));
            let (mut x, mut z) = (dx, dz);
            sneak_back_off(&w, &b, &mut x, &mut z);
            let nb = b.translate(DVec3::new(x, 0.0, z));
            // The box still overlaps the top face's column.
            assert!(nb.max.x > 0.0 && nb.min.x < 1.0, "{dx},{dz}: {x}");
            assert!(nb.max.z > 0.0 && nb.min.z < 1.0, "{dx},{dz}: {z}");
            // Feet centre within the top face plus the half width.
            let c = (nb.min + nb.max) * 0.5;
            assert!(c.x > -0.3 - 1e-9 && c.x < 1.3 + 1e-9 && c.z > -0.3 - 1e-9 && c.z < 1.3 + 1e-9);
        }
        // Next to an unloaded column the probe sees ground: no back-off.
        let mut w2 = Fake::default();
        w2.set(IVec3::new(0, 63, 0), Block::Stone);
        w2.unloaded.insert(IVec2::new(1, 0));
        let b = player_box(DVec3::new(0.5, 64.0, 0.5));
        let (mut x, mut z) = (0.6, 0.0);
        sneak_back_off(&w2, &b, &mut x, &mut z);
        assert_eq!(x, 0.6, "unloaded counts as ground (and blocks the move)");
    }

    #[test]
    fn water_tests_use_the_lowered_surface() {
        let mut w = Fake::default();
        w.set(IVec3::new(0, 63, 0), Block::Water);
        let at = |y: f64| in_water(&w, &player_box(DVec3::new(0.5, y, 0.5)));
        assert!(at(63.0));
        assert!(at(63.8));
        assert!(!at(63.9), "above the 14/16 surface");
        assert!(!at(64.0));
        assert!(eye_in_water(&w, DVec3::new(0.5, 63.5, 0.5)));
        assert!(!eye_in_water(&w, DVec3::new(0.5, 63.9, 0.5)));
        assert!(!eye_in_water(&w, DVec3::new(0.5, 64.5, 0.5)));
    }

    #[test]
    fn default_highest_solid() {
        let mut w = Fake::default();
        assert_eq!(w.highest_solid(0, 0), Some(-1));
        w.set(IVec3::new(0, 70, 0), Block::Log);
        w.set(IVec3::new(0, 90, 0), Block::Water);
        assert_eq!(w.highest_solid(0, 0), Some(70));
        w.unloaded.insert(IVec2::ZERO);
        assert_eq!(w.highest_solid(0, 0), None);
    }
}
