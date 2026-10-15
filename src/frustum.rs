//! View-frustum and face-direction culling for chunk bounding boxes.

use glam::{IVec3, Mat4, Vec3, Vec4, Vec4Swizzles};

/// The planes of a view frustum: left, right, bottom, top, near, far. For
/// the camera's infinite reversed-Z projection the far plane is degenerate
/// (its normal is zero, and normalising it would produce NaN), so it is the
/// pass-all plane `(0, 0, 0, 1)`; an orthographic view (Phase 6b shadow
/// cascades) has a real one ([`Frustum::from_planes`]).
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    /// A point is inside when `n·p + d >= 0` for every plane.
    planes: [Vec4; 6],
    /// Planes the CPU test needs (5 when the far one is pass-all).
    tested: usize,
}

/// A plane every point is inside.
const PASS_ALL: Vec4 = Vec4::new(0.0, 0.0, 0.0, 1.0);

impl Frustum {
    /// Gribb/Hartmann plane extraction for a DirectX-style (0..1 depth),
    /// reversed-Z infinite projection, where the near plane is `w - z >= 0`.
    pub fn from_view_proj(m: Mat4) -> Self {
        let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
        let p = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2].map(|p| p / p.xyz().length());
        Self {
            planes: [p[0], p[1], p[2], p[3], p[4], PASS_ALL],
            tested: 5,
        }
    }

    /// A frustum from explicit (normalised) planes, e.g. an orthographic
    /// light view with a real far plane.
    pub fn from_planes(planes: [Vec4; 6]) -> Self {
        Self { planes, tested: 6 }
    }

    /// Conservative box test: false only if the box is entirely outside one
    /// plane. Checks the "positive vertex", the corner furthest along each
    /// plane normal.
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.planes[..self.tested].iter().all(|p| {
            let n = p.xyz();
            let v = Vec3::select(n.cmpge(Vec3::ZERO), max, min);
            n.dot(v) + p.w >= 0.0
        })
    }

    pub fn planes(&self) -> &[Vec4; 6] {
        &self.planes
    }
}

/// Which faces a view culls by direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceCull {
    /// Faces that can't face the eye at `cam_frac` ([`visible_face_mask`]).
    Eye,
    /// None (e.g. a depth pass that must keep back faces).
    #[allow(dead_code, reason = "kept for depth views that keep every face")]
    Off,
    /// A fixed mask (bit per `Face`): a shadow cascade draws only faces
    /// pointing away from the sun (`shadow::light_face_mask`).
    Light(u8),
}

/// One view's culling inputs, shared by the direct path
/// (`ChunkStore::collect_draws`), the GPU cull (`gpu_cull.rs`) and its CPU
/// reference (`meshlet::meshlet_list`), so another view (a shadow cascade)
/// is one more value of this, not a new code path.
#[derive(Clone, Copy, Debug)]
pub struct ViewCull {
    /// Relative to `cam_block`, like the shader's camera-relative positions.
    pub frustum: Frustum,
    /// Integer block of the eye; boxes are made relative to it with integer
    /// math first (exact at any distance from the origin).
    pub cam_block: IVec3,
    /// The eye inside `cam_block`.
    pub cam_frac: Vec3,
    /// Boxes wholly farther than this horizontally are skipped (past the
    /// fog end they are the sky's colour); `f32::INFINITY` = no limit.
    pub max_dist: f32,
    pub faces: FaceCull,
}

impl ViewCull {
    /// Whether the box `[min, max]` (relative to `cam_block`) is drawn.
    pub fn box_visible(&self, min: Vec3, max: Vec3) -> bool {
        horizontal_distance(self.cam_frac, min, max) <= self.max_dist
            && self.frustum.intersects_aabb(min, max)
    }

    /// Face directions inside the box that can be drawn (bit per `Face`).
    pub fn face_mask(&self, min: Vec3, max: Vec3) -> u8 {
        match self.faces {
            FaceCull::Eye => visible_face_mask(self.cam_frac, min, max),
            FaceCull::Off => 0x3F,
            FaceCull::Light(mask) => mask,
        }
    }
}

/// Horizontal distance from `eye` to the nearest point of the box: the fog
/// is cylindrical, so a box farther than the fog end is entirely sky-coloured
/// and need not be drawn.
pub fn horizontal_distance(eye: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - eye.x).max(eye.x - max.x).max(0.0);
    let dz = (min.z - eye.z).max(eye.z - max.z).max(0.0);
    (dx * dx + dz * dz).sqrt()
}

/// Bit `f` (in `Face` order: +X −X +Y −Y +Z −Z) is set when faces pointing in
/// direction `f` inside the box `[min, max]` can face a camera at `cam`.
/// A +a face can only be front-facing if the camera is past the box's minimum
/// on that axis, and a −a face if it's before the maximum.
pub fn visible_face_mask(cam: Vec3, min: Vec3, max: Vec3) -> u8 {
    let mut mask = 0;
    for axis in 0..3 {
        if cam[axis] > min[axis] {
            mask |= 1 << (axis * 2);
        }
        if cam[axis] < max[axis] {
            mask |= 1 << (axis * 2 + 1);
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    /// Camera at the origin looking down +X (yaw 0), via the same relative
    /// matrix the renderer uses.
    fn frustum(yaw_deg: f32) -> Frustum {
        let cam = Camera::new(glam::DVec3::splat(0.5), yaw_deg.to_radians(), 0.0);
        let (vp, block, _) = cam.relative_view_proj(16.0 / 9.0);
        assert_eq!(block, glam::IVec3::ZERO);
        Frustum::from_view_proj(vp)
    }

    fn unit_box(c: Vec3) -> (Vec3, Vec3) {
        (c - 0.5, c + 0.5)
    }

    #[test]
    fn far_points_are_inside_and_behind_is_outside() {
        let f = frustum(0.0);
        let (a, b) = unit_box(Vec3::new(1e6, 0.5, 0.5));
        assert!(f.intersects_aabb(a, b), "no far plane");
        let (a, b) = unit_box(Vec3::new(-10.0, 0.5, 0.5));
        assert!(!f.intersects_aabb(a, b), "behind");
    }

    #[test]
    fn boxes_off_to_each_side_are_outside() {
        let f = frustum(0.0);
        for off in [
            Vec3::Z * 100.0,
            Vec3::Z * -100.0,
            Vec3::Y * 100.0,
            Vec3::Y * -100.0,
        ] {
            let (a, b) = unit_box(Vec3::new(10.0, 0.5, 0.5) + off);
            assert!(!f.intersects_aabb(a, b), "{off}");
        }
    }

    #[test]
    fn straddling_and_containing_boxes_are_inside() {
        let f = frustum(0.0);
        // Straddles the left plane: mostly outside, partly in view.
        assert!(f.intersects_aabb(Vec3::new(10.0, 0.0, -100.0), Vec3::new(11.0, 1.0, 0.5)));
        // Contains the eye.
        assert!(f.intersects_aabb(Vec3::splat(-1.0), Vec3::splat(2.0)));
    }

    #[test]
    fn planes_are_finite() {
        for p in frustum(37.0).planes() {
            assert!(p.is_finite(), "{p}");
        }
    }

    #[test]
    fn yaw_rotation_changes_visible_boxes() {
        let ahead_x = unit_box(Vec3::new(20.0, 0.5, 0.5));
        let ahead_z = unit_box(Vec3::new(0.5, 0.5, 20.0));
        let f0 = frustum(0.0);
        let f90 = frustum(90.0); // yaw 90° looks down +Z
        assert!(f0.intersects_aabb(ahead_x.0, ahead_x.1));
        assert!(!f0.intersects_aabb(ahead_z.0, ahead_z.1));
        assert!(f90.intersects_aabb(ahead_z.0, ahead_z.1));
        assert!(!f90.intersects_aabb(ahead_x.0, ahead_x.1));
    }

    #[test]
    fn face_mask() {
        let (min, max) = (Vec3::ZERO, Vec3::splat(32.0));
        let above = visible_face_mask(Vec3::new(16.0, 50.0, 16.0), min, max);
        assert_eq!(above & (1 << 3), 0, "-Y hidden from above");
        assert_ne!(above & (1 << 2), 0, "+Y visible from above");
        assert_eq!(visible_face_mask(Vec3::splat(16.0), min, max), 0b11_1111);
    }
}
