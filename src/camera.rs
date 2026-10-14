use glam::{DVec3, IVec3, Mat4, Vec3};

const MAX_PITCH: f32 = 89.0_f32.to_radians();

/// A camera placement in human units (degrees), used for spawn points, CLI
/// `--cam` arguments and the fixed benchmark views. The position is f64 so a
/// pose at ±1,000,000 keeps its fractional digits.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CamPose {
    pub pos: DVec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
}

/// First-person camera. Right-handed, +Y up; yaw 0 looks toward +X.
///
/// The position is f64: exact to well under a micrometre anywhere in the i32
/// world, so movement far from the origin doesn't quantise or jitter. It is
/// split into an integer block plus an f32 fraction only at render time
/// ([`Camera::eye_split`]); the GPU never sees large floats.
pub struct Camera {
    pub pos: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    pub fn new(pos: DVec3, yaw: f32, pitch: f32) -> Self {
        Self {
            pos,
            yaw,
            pitch,
            fov_y: 70.0_f32.to_radians(),
        }
    }

    pub fn from_pose(p: CamPose) -> Self {
        Self::new(p.pos, p.yaw_deg.to_radians(), p.pitch_deg.to_radians())
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, sy * cp)
    }

    /// Forward direction flattened onto the ground plane.
    #[cfg(test)]
    fn horizontal_forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy)
    }

    /// Reversed-Z infinite perspective: depth 1 at the near plane, 0 at
    /// infinity. Spreads float precision evenly, so far terrain won't z-fight
    /// once render distances get large.
    fn projection(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective_infinite_reverse(self.fov_y, aspect, 0.05)
    }

    /// Integer eye block and the eye's offset inside it, in [0, 1) per axis.
    /// The only place the f64 position is split for rendering.
    pub fn eye_split(&self) -> (IVec3, Vec3) {
        let b = self.pos.floor();
        // `pos - b` is exact in f64 and < 1, so the f32 rounding is at most
        // 2^-24 and the fraction can only round *up* to 1.0 for values within
        // that of the next block; clamp so it stays in [0, 1).
        let frac = (self.pos - b)
            .as_vec3()
            .min(Vec3::splat(1.0 - f32::EPSILON / 2.0));
        (b.as_ivec3(), frac)
    }

    /// View-projection with the eye at the fraction, plus the integer block
    /// and the fraction itself. Shader positions are made relative to that
    /// block with integer math first, so precision doesn't degrade far from
    /// the origin.
    pub fn relative_view_proj(&self, aspect: f32) -> (Mat4, IVec3, Vec3) {
        let (block, frac) = self.eye_split();
        let view = glam::camera::rh::view::look_to_mat4(frac, self.forward(), Vec3::Y);
        (self.projection(aspect) * view, block, frac)
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw + dx).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch - dy).clamp(-MAX_PITCH, MAX_PITCH);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f64 reference view-projection with the eye at its true position.
    fn view_proj_f64(cam: &Camera, aspect: f32) -> glam::DMat4 {
        let proj = cam.projection(aspect).as_dmat4();
        let view =
            glam::dcamera::rh::view::look_to_mat4(cam.pos, cam.forward().as_dvec3(), DVec3::Y);
        proj * view
    }

    #[test]
    fn yaw_zero_looks_down_positive_x() {
        let cam = Camera::new(DVec3::ZERO, 0.0, 0.0);
        assert!(cam.forward().abs_diff_eq(Vec3::X, 1e-6));
    }

    #[test]
    fn mouse_right_turns_right() {
        let mut cam = Camera::new(DVec3::ZERO, 0.0, 0.0);
        let right_before = cam.horizontal_forward().cross(Vec3::Y);
        cam.rotate(0.1, 0.0);
        assert!(cam.forward().dot(right_before) > 0.0);
    }

    #[test]
    fn relative_view_proj_matches_absolute() {
        for base in [
            DVec3::new(-1000.25, 70.5, 333.75),
            DVec3::new(1_000_000.3, 90.7, -1_000_000.6),
            DVec3::new(-1_000_000.9, 120.01, 1_000_000.02),
        ] {
            let cam = Camera::new(base, 0.7, -0.3);
            let (rel, block, frac) = cam.relative_view_proj(1.5);
            assert_eq!(block, base.floor().as_ivec3());
            assert!(frac.cmpge(Vec3::ZERO).all() && frac.cmplt(Vec3::ONE).all());
            // A nearby point, expressed relative to the eye block in integers.
            for off in [IVec3::new(10, -5, 7), IVec3::new(-3, 2, 40)] {
                let p = block + off;
                let a = view_proj_f64(&cam, 1.5).project_point3(p.as_dvec3());
                let b = rel.project_point3(off.as_vec3());
                assert!(a.as_vec3().abs_diff_eq(b, 1e-4), "{base}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn eye_split_carries_negative_coordinates() {
        for (x, block, frac) in [
            (-1_000_000.25, -1_000_001, 0.75),
            (-1_000_001.0, -1_000_001, 0.0),
            (-0.5, -1, 0.5),
            (1_000_000.5, 1_000_000, 0.5),
        ] {
            let cam = Camera::new(DVec3::new(x, 0.0, 0.0), 0.0, 0.0);
            let (b, f) = cam.eye_split();
            assert_eq!(b.x, block, "{x}");
            assert!((f.x - frac).abs() < 1e-6, "{x}: {}", f.x);
            assert!((0.0..1.0).contains(&f.x));
        }
        // Just below an integer: the fraction must not round up to 1.0.
        let cam = Camera::new(DVec3::new(5.0 - 1e-12, 0.0, 0.0), 0.0, 0.0);
        let (b, f) = cam.eye_split();
        assert_eq!(b.x, 4);
        assert!(f.x < 1.0);
    }

    /// Chunk AABBs relative to the camera are integer subtractions, so they
    /// are exact at 1e6 (the f32 conversion happens on small numbers).
    #[test]
    fn relative_chunk_boxes_are_exact_far_out() {
        let cam = Camera::new(DVec3::new(1_000_000.5, 70.25, -999_999.75), 0.0, 0.0);
        let (block, _) = cam.eye_split();
        let chunk_origin = IVec3::new(1_000_032, 64, -1_000_000);
        let min = (chunk_origin - block).as_vec3();
        assert_eq!(min, Vec3::new(32.0, -6.0, 0.0));
    }

    #[test]
    fn pitch_is_clamped() {
        let mut cam = Camera::new(DVec3::ZERO, 0.0, 0.0);
        cam.rotate(0.0, -100.0);
        assert!(cam.pitch <= MAX_PITCH);
        assert!(cam.forward().y < 1.0);
    }
}
