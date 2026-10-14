//! Sky colours and distance fog. Pure, so the fog guarantee is unit tested.
//!
//! The sky is a vertical gradient from the horizon colour to the zenith
//! colour; the fog colour is the sky colour along the same view ray, so fully
//! fogged terrain matches the sky behind it exactly. Fixed noon until the
//! Phase 5 day/night cycle, which only changes these uniform values.

use glam::Vec3;

/// sRGB sky colour at (and below) the horizon.
pub const SKY_HORIZON_SRGB: [f64; 3] = [0.72, 0.84, 0.96];
/// sRGB sky colour straight up.
pub const SKY_ZENITH_SRGB: [f64; 3] = [0.33, 0.56, 0.92];

pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear RGB of an sRGB constant (the render target is sRGB, so shader
/// inputs and outputs are linear).
pub fn linear(srgb: [f64; 3]) -> Vec3 {
    let [r, g, b] = srgb.map(srgb_to_linear);
    Vec3::new(r as f32, g as f32, b as f32)
}

/// Fog distances `(start, end)` in blocks for mesh radius `r` chunks.
///
/// Every point within `end` horizontally of any eye position in the camera's
/// column lies in a column within `r` of it (the worst case is the eye in a
/// cell corner: a √2-chunk offset, and 1.5 ≥ √2), so terrain that isn't
/// meshed is never visible unfogged. The fade is at least 32 blocks, or a
/// quarter of the distance, so it reads as haze rather than a wall.
pub fn fog_range(r: u32) -> (f32, f32) {
    fog_ending_at(((r as f32) - 1.5).max(0.5) * 32.0)
}

/// Fog distances `(start, end)` for a fog that ends at `end` blocks: the
/// same fade shape as [`fog_range`], for ends between two radii.
pub fn fog_ending_at(end: f32) -> (f32, f32) {
    ((end - (end / 4.0).max(32.0)).max(0.0), end)
}

/// Where the fog should end this frame while it follows a render distance
/// change toward `target` (the end of `fog_range(R)`).
///
/// `fog_range(R)` is only safe once the disc of radius R is meshed. When R
/// shrinks, the fog moves in at once; when it grows, the end moves out only
/// as far as the nearest unmeshed column in any direction (`hole`, `None` =
/// none left), never back in, until it reaches `target`. So a raised render
/// distance never shows the new ring's missing terrain through thin fog.
pub fn follow_fog_end(current: f32, target: f32, hole: Option<f32>) -> f32 {
    if target <= current {
        return target;
    }
    current.max(hole.map_or(target, |h| h.min(target)))
}

/// CPU mirror of `sky()` in shader.wgsl: the colour seen along `dir`.
#[allow(
    dead_code,
    reason = "CPU reference for the shader's sky(); used by tests"
)]
pub fn sky_color(dir: Vec3) -> Vec3 {
    let s = 1.0 - dir.normalize().y.clamp(0.0, 1.0);
    let t = 1.0 - s * s;
    linear(SKY_HORIZON_SRGB).lerp(linear(SKY_ZENITH_SRGB), t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute force the guarantee: eyes on a 4×4 grid inside the camera
    /// column (including its far corner), points on the circle of radius
    /// `end` around each, every point's column within `r`.
    #[test]
    fn fog_end_never_reveals_unmeshed_columns() {
        for r in 2..=40u32 {
            let (_, end) = fog_range(r);
            for ex in [0.0, 10.7, 21.3, 31.999] {
                for ez in [0.0, 10.7, 21.3, 31.999] {
                    for k in 0..720 {
                        let a = (k as f32 / 720.0) * std::f32::consts::TAU;
                        let px = ex + end * a.cos();
                        let pz = ez + end * a.sin();
                        let dx = (px / 32.0).floor() as i32;
                        let dz = (pz / 32.0).floor() as i32;
                        assert!(
                            (dx * dx + dz * dz) as u32 <= r * r,
                            "r {r} eye {ex},{ez} angle {a}: column {dx},{dz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fog_follows_a_raised_radius_only_as_far_as_the_holes() {
        let (old, new) = (fog_range(12).1, fog_range(14).1);
        // Shrinking: in at once.
        assert_eq!(follow_fog_end(new, old, Some(10.0)), old);
        // Growing: held at the nearest hole, never pulled back in.
        assert_eq!(follow_fog_end(old, new, Some(362.0)), 362.0);
        assert_eq!(follow_fog_end(362.0, new, Some(340.0)), 362.0);
        assert_eq!(follow_fog_end(old, new, Some(1000.0)), new);
        assert_eq!(follow_fog_end(362.0, new, None), new);
        assert_eq!(follow_fog_end(new, new, Some(0.0)), new);
    }

    #[test]
    fn fog_range_values() {
        assert_eq!(fog_range(12), (252.0, 336.0));
        assert_eq!(fog_range(24), (540.0, 720.0));
        assert_eq!(fog_ending_at(336.0), fog_range(12));
        for r in 2..=64 {
            let (s, e) = fog_range(r);
            assert!(s < e && s >= 0.0, "r {r}: {s} {e}");
        }
    }

    /// The shader's `sky()` is `mix(horizon, zenith, 1 − (1 − y)²)`; pin
    /// the formula at three directions so the two stay in step, and check
    /// the curve has no crease (bounded slope) at the horizon.
    #[test]
    fn sky_gradient() {
        let h = linear(SKY_HORIZON_SRGB);
        let z = linear(SKY_ZENITH_SRGB);
        assert!(sky_color(Vec3::X).abs_diff_eq(h, 1e-6));
        assert!(
            sky_color(-Vec3::Y + Vec3::X * 0.1).abs_diff_eq(h, 1e-6),
            "below"
        );
        assert!(sky_color(Vec3::Y).abs_diff_eq(z, 1e-6));
        let mid = sky_color(Vec3::new(3f32.sqrt() / 2.0, 0.5, 0.0));
        assert!(mid.abs_diff_eq(h.lerp(z, 0.75), 1e-5));
        // Slope in t per unit of dir.y just above the horizon: about 2.
        let y = 1e-3f32;
        let up = sky_color(Vec3::new((1.0 - y * y).sqrt(), y, 0.0));
        let dt = (up - h).length() / (z - h).length() / y;
        assert!((dt - 2.0).abs() < 0.01, "slope {dt}");
        let src = include_str!("shader.wgsl");
        assert!(src.contains("let s = 1.0 - clamp(dir.y, 0.0, 1.0);"));
        assert!(src.contains("let t = 1.0 - s * s;"));
        assert!(src.contains("mix(camera.sky_horizon.rgb, camera.sky_zenith.rgb, t)"));
    }
}
