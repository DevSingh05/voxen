//! Voxel raycast (Amanatides & Woo DDA) for picking the targeted block.
//!
//! All f64, so rays far from the origin step through cells exactly. Ties
//! (a ray through an edge or corner) step x, then y, then z: deterministic
//! and Minecraft's order. See `docs/design/phase4-player.md` §5.2.

use glam::{DVec3, IVec3};

use super::physics::BlockSource;
use crate::block::{Block, Face};

/// The most cells a ray visits (reach 5 crosses at most 16; this only
/// bounds a pathological input).
const MAX_STEPS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub pos: IVec3,
    pub block: Block,
    /// The face the ray entered through; `None` when the ray starts inside
    /// the block.
    pub face: Option<Face>,
    /// Distance along the (normalised) ray to the entry point.
    pub t: f64,
}

/// The first targetable block along the ray within `reach` (inclusive).
/// `dir` need not be normalised. An unloaded cell or the world floor ends
/// the ray with no hit (nothing is drawn there to outline).
pub fn raycast(src: &impl BlockSource, origin: DVec3, dir: DVec3, reach: f64) -> Option<Hit> {
    let d = dir.try_normalize()?;
    let mut cell = origin.floor().as_ivec3();
    let start = src.block(cell)?;
    if start.is_targetable() {
        return Some(Hit {
            pos: cell,
            block: start,
            face: None,
            t: 0.0,
        });
    }
    let mut step = IVec3::ZERO;
    let mut t_max = DVec3::splat(f64::INFINITY);
    let mut t_delta = DVec3::splat(f64::INFINITY);
    for a in 0..3 {
        if d[a] > 0.0 {
            step[a] = 1;
            t_delta[a] = 1.0 / d[a];
            t_max[a] = (origin[a].floor() + 1.0 - origin[a]) / d[a];
        } else if d[a] < 0.0 {
            step[a] = -1;
            t_delta[a] = -1.0 / d[a];
            t_max[a] = (origin[a] - origin[a].floor()) / -d[a];
        }
    }
    for _ in 0..MAX_STEPS {
        // Smallest t_max; ties go to the earlier axis.
        let a = if t_max.x <= t_max.y && t_max.x <= t_max.z {
            0
        } else if t_max.y <= t_max.z {
            1
        } else {
            2
        };
        let t = t_max[a];
        if t > reach {
            return None;
        }
        cell[a] += step[a];
        if cell.y < 0 {
            return None;
        }
        let block = src.block(cell)?;
        if block.is_targetable() {
            // Entering along +axis means hitting the block's negative face.
            let face = match (a, step[a] > 0) {
                (0, true) => Face::NegX,
                (0, false) => Face::PosX,
                (1, true) => Face::NegY,
                (1, false) => Face::PosY,
                (_, true) => Face::NegZ,
                (_, false) => Face::PosZ,
            };
            return Some(Hit {
                pos: cell,
                block,
                face: Some(face),
                t,
            });
        }
        t_max[a] += t_delta[a];
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::physics::tests::Fake;
    use glam::IVec2;

    fn world_with(blocks: &[IVec3]) -> Fake {
        let mut w = Fake::default();
        for &p in blocks {
            w.set(p, Block::Stone);
        }
        w
    }

    #[test]
    fn axis_rays_hit_the_facing_face() {
        let o = DVec3::new(0.5, 100.5, 0.5);
        for (dir, pos, face) in [
            (DVec3::X, IVec3::new(3, 100, 0), Face::NegX),
            (DVec3::NEG_X, IVec3::new(-3, 100, 0), Face::PosX),
            (DVec3::Y, IVec3::new(0, 103, 0), Face::NegY),
            (DVec3::NEG_Y, IVec3::new(0, 97, 0), Face::PosY),
            (DVec3::Z, IVec3::new(0, 100, 3), Face::NegZ),
            (DVec3::NEG_Z, IVec3::new(0, 100, -3), Face::PosZ),
        ] {
            let w = world_with(&[pos]);
            let h = raycast(&w, o, dir * 7.0, 5.0).expect("hit");
            assert_eq!((h.pos, h.face), (pos, Some(face)), "{dir}");
            assert!((h.t - 2.5).abs() < 1e-12);
            // The hit face's normal points back at the origin's cell.
            let n = IVec3::from(face.normal());
            assert_eq!(n, -dir.as_ivec3());
        }
    }

    #[test]
    fn diagonals_tie_break_x_then_y_then_z() {
        // From a cell centre at 45° in XY the ray crosses the corner exactly.
        let w = world_with(&[IVec3::new(1, 100, 0), IVec3::new(0, 101, 0)]);
        let h = raycast(
            &w,
            DVec3::new(0.5, 100.5, 0.5),
            DVec3::new(1.0, 1.0, 0.0),
            5.0,
        )
        .unwrap();
        assert_eq!((h.pos, h.face), (IVec3::new(1, 100, 0), Some(Face::NegX)));
        let w = world_with(&[IVec3::new(0, 101, 0), IVec3::new(0, 100, 1)]);
        let h = raycast(
            &w,
            DVec3::new(0.5, 100.5, 0.5),
            DVec3::new(0.0, 1.0, 1.0),
            5.0,
        )
        .unwrap();
        assert_eq!((h.pos, h.face), (IVec3::new(0, 101, 0), Some(Face::NegY)));
        // 3D diagonal through cell corners: each corner steps x, y, z in
        // turn, so the far block is entered last along z.
        let w = world_with(&[IVec3::new(2, 102, 2)]);
        let h = raycast(&w, DVec3::new(0.5, 100.5, 0.5), DVec3::ONE, 5.0).unwrap();
        assert_eq!(h.pos, IVec3::new(2, 102, 2));
        assert_eq!(h.face, Some(Face::NegZ));
        assert!((h.t - 1.5 * 3f64.sqrt()).abs() < 1e-9, "{}", h.t);
        // A block at the first x step of that corner wins over the others.
        let w = world_with(&[IVec3::new(1, 100, 0), IVec3::new(0, 101, 0)]);
        let h = raycast(&w, DVec3::new(0.5, 100.5, 0.5), DVec3::ONE, 5.0).unwrap();
        assert_eq!(h.pos, IVec3::new(1, 100, 0));
        assert!((h.t - 0.5 * 3f64.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn origins_on_integer_planes() {
        let w = world_with(&[IVec3::new(2, 100, 0), IVec3::new(-3, 100, 0)]);
        // Exactly on x = 0 (both directions).
        let o = DVec3::new(0.0, 100.5, 0.5);
        let h = raycast(&w, o, DVec3::X, 5.0).unwrap();
        assert_eq!(h.pos.x, 2);
        assert!((h.t - 2.0).abs() < 1e-12);
        let h = raycast(&w, o, DVec3::NEG_X, 5.0).unwrap();
        assert_eq!((h.pos.x, h.face), (-3, Some(Face::PosX)));
        assert!((h.t - 2.0).abs() < 1e-12);
    }

    #[test]
    fn negative_and_far_coordinates() {
        for base in [
            IVec3::new(-1, 100, -1),
            IVec3::new(-1_000_000, 100, -1_000_000),
        ] {
            let target = base + IVec3::new(-2, -1, 0);
            let w = world_with(&[target]);
            let o = base.as_dvec3() + DVec3::new(0.25, 0.5, 0.5);
            let dir = (target.as_dvec3() + DVec3::splat(0.5)) - o;
            let h = raycast(&w, o, dir, 5.0).expect("hit");
            assert_eq!(h.pos, target);
        }
    }

    #[test]
    fn reach_is_inclusive() {
        let w = world_with(&[IVec3::new(5, 100, 0)]);
        // Entry at x = 5 is exactly 5.0 away from x = 0.0.
        let o = DVec3::new(0.0, 100.5, 0.5);
        assert!(raycast(&w, o, DVec3::X, 5.0).is_some());
        assert!(raycast(&w, o - DVec3::X * 1e-9, DVec3::X, 5.0).is_none());
    }

    #[test]
    fn special_cases() {
        let mut w = world_with(&[IVec3::new(0, 100, 0)]);
        // Starting inside a block: no face.
        let h = raycast(&w, DVec3::new(0.5, 100.5, 0.5), DVec3::X, 5.0).unwrap();
        assert_eq!((h.face, h.t), (None, 0.0));
        // Zero direction.
        assert!(raycast(&w, DVec3::new(0.5, 102.5, 0.5), DVec3::ZERO, 5.0).is_none());
        // Air and water pass through.
        w.set(IVec3::new(0, 101, 3), Block::Water);
        w.set(IVec3::new(0, 101, 4), Block::Sand);
        let h = raycast(&w, DVec3::new(0.5, 101.5, 0.5), DVec3::Z, 5.0).unwrap();
        assert_eq!(h.block, Block::Sand);
        // Unloaded stops the ray with no hit.
        w.unloaded.insert(IVec2::new(0, 2));
        assert!(raycast(&w, DVec3::new(0.5, 101.5, 0.5), DVec3::Z, 5.0).is_none());
        // Below the floor: no target.
        let w = Fake::default();
        assert!(raycast(&w, DVec3::new(0.5, 1.5, 0.5), DVec3::NEG_Y, 5.0).is_none());
        // Pure vertical ray with zero x/z components never computes 0·∞.
        let w = world_with(&[IVec3::new(0, 3, 0)]);
        let h = raycast(&w, DVec3::new(0.5, 6.0, 0.5), DVec3::NEG_Y, 5.0).unwrap();
        assert_eq!((h.pos.y, h.face), (3, Some(Face::PosY)));
    }
}
