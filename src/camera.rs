use glam::{Mat4, Vec3};
use winit::keyboard::KeyCode;

use crate::input::Input;

const MAX_PITCH: f32 = 89.0_f32.to_radians();

/// First-person camera. Right-handed, +Y up; yaw 0 looks toward +X.
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    pub fn new(pos: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            pos,
            yaw,
            pitch,
            fov_y: 70.0_f32.to_radians(),
        }
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cy * cp, sp, sy * cp)
    }

    /// Forward direction flattened onto the ground plane.
    fn horizontal_forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy)
    }

    /// Reversed-Z infinite perspective: depth 1 at the near plane, 0 at
    /// infinity. Spreads float precision evenly, so far terrain won't z-fight
    /// once render distances get large.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let proj =
            glam::camera::rh::proj::directx::perspective_infinite_reverse(self.fov_y, aspect, 0.05);
        let view = glam::camera::rh::view::look_to_mat4(self.pos, self.forward(), Vec3::Y);
        proj * view
    }

    pub fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw = (self.yaw + dx).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch - dy).clamp(-MAX_PITCH, MAX_PITCH);
    }
}

/// Free-fly controls: WASD to move, Space/Shift for up/down, Ctrl to sprint.
pub struct FlyController {
    pub speed: f32,
    pub sensitivity: f32,
}

impl Default for FlyController {
    fn default() -> Self {
        Self {
            speed: 10.0,
            sensitivity: 0.002,
        }
    }
}

impl FlyController {
    pub fn update(&self, cam: &mut Camera, input: &Input, dt: f32) {
        let fwd = cam.horizontal_forward();
        let right = fwd.cross(Vec3::Y);
        let axis = |pos: KeyCode, neg: KeyCode| {
            input.held(pos) as i32 as f32 - input.held(neg) as i32 as f32
        };

        let dir = fwd * axis(KeyCode::KeyW, KeyCode::KeyS)
            + right * axis(KeyCode::KeyD, KeyCode::KeyA)
            + Vec3::Y * axis(KeyCode::Space, KeyCode::ShiftLeft);
        let sprint = if input.held(KeyCode::ControlLeft) {
            3.0
        } else {
            1.0
        };
        cam.pos += dir.normalize_or_zero() * self.speed * sprint * dt;
    }

    pub fn look(&self, cam: &mut Camera, dx: f64, dy: f64) {
        cam.rotate(dx as f32 * self.sensitivity, dy as f32 * self.sensitivity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_zero_looks_down_positive_x() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0);
        assert!(cam.forward().abs_diff_eq(Vec3::X, 1e-6));
    }

    #[test]
    fn mouse_right_turns_right() {
        let mut cam = Camera::new(Vec3::ZERO, 0.0, 0.0);
        let right_before = cam.horizontal_forward().cross(Vec3::Y);
        cam.rotate(0.1, 0.0);
        assert!(cam.forward().dot(right_before) > 0.0);
    }

    #[test]
    fn pitch_is_clamped() {
        let mut cam = Camera::new(Vec3::ZERO, 0.0, 0.0);
        cam.rotate(0.0, -100.0);
        assert!(cam.pitch <= MAX_PITCH);
        assert!(cam.forward().y < 1.0);
    }
}
